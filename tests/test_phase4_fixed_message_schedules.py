"""Deterministic tests for Phase 4 Step 4 (A5): ``action.type: fixed_message`` schedules.

Covers:
- Explicit ``action_type`` default (``'task'``) and validation on ``ScheduledMessage`` (C09);
- SQLite ``ScheduleStore`` isolation: agent ``claim_next_due`` never claims ``fixed_message``
  schedules while ``claim_next_due_fixed_message`` claims only ``fixed_message`` rows (C07);
- ``team_services/schedules.py`` ``schedules.install`` + ``schedules.list`` + client round-trip;
- 0-turn ``FixedMessageScheduleRunner`` emitting ``person.notify(reason.code='fixed_reminder')``
  and advancing recurring + one-time schedules without any ``task.request`` or model turn (C07);
- Gateway ``_handle_person_notify`` B13 inbound routing & sender enforcement (C12);
- Settings -> Schedules API projection (``GatewayScheduleView`` / ``WebScheduleV1``) & UI syntax (C09).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import uuid

import pytest
from pydantic import ValidationError

from assistant_gateway.application.delivery_projection import ResolvedProtocol1Delivery
from assistant_gateway.application.schedule_management import (
    GatewayScheduleCreateRequest,
    GatewayScheduleView,
)
from assistant_gateway.application.website_application import (
    WebScheduleV1,
    WebScheduleWorkerAssignmentV1,
)
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from custom_agents.schedule_install_client import schedule_install_body
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ScheduleManagementClass
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import body_model
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from protocol1_durable.durable_receiver import DeliveryRefused, DurableDelivery
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from team_services.people import CommandPerson, InstallActorCheck
from team_services.scheduler import FixedMessageScheduleRunner
from team_services.schedules import (
    ScheduleInstallDefaults,
    ScheduleInstallRefused,
    ScheduleOperations,
)
from tests.test_protocol1_trust_kernel import example_identity

INSTALL_EX = "install_example"
TEAM_EX = "team_example"
DELIVERY_REF_EX = "dr_Wm9vbVJvb21XZWJDaGF0"


def _sqlite_settings(tmp_path: Path, name: str) -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))


def _uuid7_like() -> str:
    raw = uuid.uuid4().hex
    return f"{raw[0:8]}-{raw[8:12]}-7{raw[13:16]}-a{raw[17:20]}-{raw[20:32]}"


class _FakeJetStream:
    def __init__(self) -> None:
        self.published: list[tuple[str, bytes]] = []

    async def publish(self, subject: str, payload: bytes, **_kwargs: Any) -> SimpleNamespace:
        self.published.append((subject, payload))
        return SimpleNamespace(stream="UA1", seq=len(self.published))


def test_fixed_message_contract_validation_and_store_claim_isolation(tmp_path: Path) -> None:
    """C07 & C09: action_type defaults to 'task'; agent claim_next_due never claims fixed_message rows."""

    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    past = (now - timedelta(minutes=2)).isoformat()

    # Default action_type is 'task'
    task_sched = ScheduledMessage(
        schedule_id="sched_task_1",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Run daily check"),
        interval_ms=3600_000,
        repeat_count=None,
        next_fire_at=past,
        claim_team_id=TEAM_EX,
        claim_named_agent_type="TeamArchitect",
    )
    assert task_sched.action_type == "task"

    # fixed_message requires non-empty text and forbids SYSTEM management_class
    with pytest.raises(ValidationError, match="fixed_message_text"):
        ScheduledMessage(
            schedule_id="sched_bad_empty",
            management_class=ScheduleManagementClass.USER,
            action_type="fixed_message",
            fixed_message_text="   ",
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="x"),
        )
    with pytest.raises(ValidationError, match="system-managed"):
        ScheduledMessage(
            schedule_id="sched_bad_sys",
            management_class=ScheduleManagementClass.SYSTEM,
            action_type="fixed_message",
            fixed_message_text="Reminder",
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Reminder"),
        )

    fixed_sched = ScheduledMessage(
        schedule_id="sched_fixed_1",
        schedule_name="Hydration reminder",
        management_class=ScheduleManagementClass.USER,
        action_type="fixed_message",
        fixed_message_text="Drink a glass of water!",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Drink a glass of water!"),
        payload_meta=MessageMeta(
            conversation_id="conv_fixed_1",
            gateway_context=GatewayContext(delivery_ref=DELIVERY_REF_EX, canonical_user_id="user-alice"),
        ),
        interval_ms=3600_000,
        repeat_count=None,
        next_fire_at=past,
        claim_team_id=TEAM_EX,
    )

    store = ScheduleStore(storage_settings=_sqlite_settings(tmp_path, "sched_iso.db"))
    store.add(fixed_sched)

    # Agent claim_next_due MUST NOT claim fixed_message schedules (0-turn guarantee C07)!
    assert (
        store.claim_next_due(
            claimer_agent_id="lead-1",
            claimer_named_agent_type="TeamArchitect",
            claimer_team_id=TEAM_EX,
            allow_unscoped=True,
        )
        is None
    )

    # Fixed-message claimer claims ONLY fixed_message schedules!
    claimed = store.claim_next_due_fixed_message(claimer_id=f"team_services:{TEAM_EX}", team_id=TEAM_EX, now=now)
    assert claimed is not None
    assert claimed["schedule_id"] == "sched_fixed_1"
    assert claimed["action_type"] == "fixed_message"

    # Adding a due task schedule does NOT get claimed by fixed_message claimer!
    store.add(task_sched)
    assert store.claim_next_due_fixed_message(claimer_id=f"team_services:{TEAM_EX}", team_id=TEAM_EX, now=now) is None


def test_schedules_install_and_list_support_fixed_message(tmp_path: Path) -> None:
    """schedules.install accepts action.type='fixed_message', persists it, lists it, and round-trips cleanly."""

    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    store = ScheduleStore(storage_settings=_sqlite_settings(tmp_path, "sched_ops.db"))
    ops = ScheduleOperations(
        store,
        SimpleNamespace(),  # type: ignore[arg-type]
        None,
        lambda _p: True,
        lambda: now,
        SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),  # type: ignore[arg-type]
        install_defaults=ScheduleInstallDefaults(instance_name="inst", lead_agent_type="TeamArchitect"),
        edge_for_gateway_runtime=lambda rt: "edge_gw_2" if rt == "gw_rt_2" else None,
    )
    person = CommandPerson(person_id="user-alice", team_id=TEAM_EX, roles=("admin",))
    actor = InstallActorCheck(
        person=person,
        person_id="user-alice",
        from_gateway=True,
        from_agent=False,
        is_lead_host=False,
        session_agent_role=None,
        owner_vouched=True,
        reason="",
        gateway_runtime_id="gw_rt_2",
    )

    install_body: dict[str, Any] = {
        "request_id": "req_fm_1",
        "schedule_id": "sched_fm_install_1",
        "mode": "create",
        "name": "Standup ping",
        "management_class": "user",
        "timing": {"kind": "interval", "interval_ms": 3600_000},
        "repeat_count": 0,
        "enabled": True,
        "action": {
            "type": "fixed_message",
            "text": {"type": "inline", "text": "Daily standup starts in 5 minutes."},
        },
        "deliver_to": {"delivery_ref": DELIVERY_REF_EX, "conversation_id": "conv_fm_1", "time_zone": "UTC"},
    }
    typed_install = body_model("schedules.install")[0].validate_python(install_body)

    sched, dref = ops._build_schedule_from_install(actor, typed_install, resolved_instruction=None)
    assert sched.action_type == "fixed_message"
    assert sched.fixed_message_text == "Daily standup starts in 5 minutes."
    assert sched.fixed_message_edge_id == "edge_gw_2"
    assert dref == DELIVERY_REF_EX
    assert sched.claim_named_agent_type is None

    # F11: Replacing without a gateway runtime lookup still preserves fixed_message_edge_id
    actor_no_rt = InstallActorCheck(
        person=person,
        person_id="user-alice",
        from_gateway=True,
        from_agent=False,
        is_lead_host=False,
        session_agent_role=None,
        owner_vouched=True,
        reason="",
    )
    replaced, _ = ops._build_schedule_from_install(
        actor_no_rt,
        body_model("schedules.install")[0].validate_python(dict(install_body, mode="replace")),
        resolved_instruction=None,
        existing=sched,
    )
    assert replaced.fixed_message_edge_id == "edge_gw_2"

    # Round-trip via schedule_install_body preserves action.type='fixed_message'
    rt_body = schedule_install_body(
        sched,
        mode="replace",
        request_id="req_fm_rt",
        delivery_ref=DELIVERY_REF_EX,
    )
    assert rt_body["action"] == {
        "type": "fixed_message",
        "text": {"type": "inline", "text": "Daily standup starts in 5 minutes."},
    }
    body_model("schedules.install")[0].validate_python(rt_body)

    # schedules.list wire row advertises action.type='fixed_message' and instruction_preview
    wire_row = ops._wire_schedule(sched, person)
    assert wire_row["action"] == {"type": "fixed_message"}
    assert wire_row["instruction_preview"] == "Daily standup starts in 5 minutes."

    # Missing deliver_to.delivery_ref is refused
    missing_ref = dict(install_body)
    missing_ref.pop("deliver_to")
    with pytest.raises(ScheduleInstallRefused) as ref_exc:
        ops._build_schedule_from_install(
            actor,
            body_model("schedules.install")[0].validate_python(missing_ref),
            resolved_instruction=None,
        )
    assert ref_exc.value.outcome == "invalid_request"


@pytest.mark.asyncio
async def test_fixed_message_schedule_runner_delivers_zero_turn_person_notify(tmp_path: Path) -> None:
    """C07: FixedMessageScheduleRunner delivers person.notify(fixed_reminder) with 0 model turns and advances schedule."""

    storage = _sqlite_settings(tmp_path, "runner.db")
    store = ScheduleStore(storage_settings=storage)
    now = datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)
    past = (now - timedelta(minutes=1)).isoformat()

    # 1. Recurring fixed_message schedule
    rec_sched = ScheduledMessage(
        schedule_id="sched_fm_rec",
        schedule_name="Water break",
        management_class=ScheduleManagementClass.USER,
        action_type="fixed_message",
        fixed_message_text="Take a quick water break!",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Take a quick water break!"),
        payload_meta=MessageMeta(
            conversation_id="conv_rec",
            gateway_context=GatewayContext(delivery_ref=DELIVERY_REF_EX, canonical_user_id="user-alice"),
        ),
        interval_ms=3600_000,
        repeat_count=None,
        next_fire_at=past,
        claim_team_id=TEAM_EX,
    )
    # 2. One-shot fixed_message schedule
    once_sched = ScheduledMessage(
        schedule_id="sched_fm_once",
        schedule_name="Call Bob",
        management_class=ScheduleManagementClass.USER,
        action_type="fixed_message",
        fixed_message_text="Reminder: call Bob at 12:00.",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Reminder: call Bob at 12:00."),
        payload_meta=MessageMeta(
            conversation_id="conv_once",
            gateway_context=GatewayContext(delivery_ref=DELIVERY_REF_EX, canonical_user_id="user-alice"),
        ),
        repeat_count=1,
        next_fire_at=past,
        claim_team_id=TEAM_EX,
    )
    store.add(rec_sched)
    store.add(once_sched)

    js = _FakeJetStream()
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(storage),
        js,
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_id,
        clock=lambda: now,
    )
    runner = FixedMessageScheduleRunner(
        store=store,
        team_id=TEAM_EX,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        edges_fn=lambda: ("edge_main",),
        clock=lambda: now,
    )

    delivered = await runner.run_due_pass()
    assert set(delivered) == {"sched_fm_rec", "sched_fm_once"}

    frames = [json.loads(payload.decode("utf-8")) for _subj, payload in js.published]
    # Zero task.request frames; ONLY person.notify(fixed_reminder) to edge_main!
    assert len(frames) == 2
    assert all(f["kind"] == "person.notify" for f in frames)
    assert all(f["audience"]["target"] == "edge" and f["audience"]["id"] == "edge_main" for f in frames)
    assert all(f["body"]["reason"] == {"source": "code", "code": "fixed_reminder"} for f in frames)
    texts = {f["body"]["text"] for f in frames}
    assert texts == {"Take a quick water break!", "Reminder: call Bob at 12:00."}

    # Recurring schedule advanced into the future; one-shot schedule completed/removed; second pass delivers nothing!
    updated_rec = store.get_scheduled_message("sched_fm_rec")
    assert updated_rec is not None and updated_rec.next_fire_at is not None
    assert updated_rec.next_fire_at > now.isoformat()
    assert await runner.run_due_pass() == []


@pytest.mark.asyncio
async def test_gateway_b13_fixed_reminder_routing_and_sender_enforcement(tmp_path: Path) -> None:
    """C12 (B13): Gateway delivers team_services person.notify(fixed_reminder) and refuses non-team_services senders."""

    storage = _sqlite_settings(tmp_path, "gw_b13.db")
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    gw_id = example_identity("team-services-1", "test-services-key-1", 2)
    outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(storage),
        _FakeJetStream(),
        owner_scope=f"gateway:{TEAM_EX}",
        identity_provider=lambda: gw_id,
        clock=lambda: now,
    )
    replay = Protocol1ReplayLedger(storage, receiver_scope="gateway:edge_main")

    delivered_envelopes: list[Any] = []

    class _FakeManagerClient:
        async def handle_response(self, envelope: Any) -> None:
            delivered_envelopes.append(envelope)

    from ua_kernel.gateway_domain.sessions import SessionRecord

    session_rec = SessionRecord(
        session_key="webchat:alice",
        session_alias="alice",
        conversation_id="conv_rec",
        last_task_id=None,
        manager_agent_id=None,
        channel_name="webchat",
        user_id="alice",
        chat_id="chat-1",
        thread_id=None,
        status="active",
        created_at=now.isoformat(),
        updated_at=now.isoformat(),
        owner_canonical_user_id="user-alice",
    )
    resolved_target = ResolvedProtocol1Delivery(
        session_key="webchat:alice",
        session=session_rec,
        delivery_ref=DELIVERY_REF_EX,
        conversation_id="conv_rec",
        correlation_id="corr-fm-1",
        scheduled_job_id="sched_fm_rec",
        original_message_id=None,
        owner_canonical_user_id="user-alice",
        request_record=None,
    )

    class _FakeProjection:
        def resolve_protocol1_delivery(self, **_kwargs: Any) -> ResolvedProtocol1Delivery:
            return resolved_target

    bridge = GatewayProtocol1WorkBridge(
        team_id=TEAM_EX,
        edge_ids=("edge_main",),
        outbox=outbox,
        replay_ledger=replay,
        projection=_FakeProjection(),  # type: ignore[arg-type]
        requests=SimpleNamespace(get_by_task_id=lambda _tid: None),  # type: ignore[arg-type]
        manager_client=_FakeManagerClient(),  # type: ignore[arg-type]
        identity_provider=lambda: gw_id,
        admin_targets_resolver=lambda: (),
        clock=lambda: now,
    )

    def _notify_delivery(*, cert_roles: tuple[str, ...], issuer_agent: str | None, agent_role: str | None) -> DurableDelivery:
        msg_id = _uuid7_like()
        body = {
            "notice_id": f"fixed_rem:{msg_id[:8]}",
            "recipient": {"type": "person", "delivery_ref": DELIVERY_REF_EX},
            "conversation_id": "conv_rec",
            "text": "Take a quick water break!",
            "urgency": "normal",
            "reason": {"source": "code", "code": "fixed_reminder"},
        }
        frame = SimpleNamespace(
            message_id=msg_id,
            kind="person.notify",
            issuer=SimpleNamespace(
                installation=INSTALL_EX,
                team=TEAM_EX,
                runtime="rt_ts" if issuer_agent is None else "rt_worker",
                agent=issuer_agent,
                session="sess_1" if issuer_agent else None,
            ),
            audience=SimpleNamespace(installation=INSTALL_EX, team=TEAM_EX, target="edge", id="edge_main"),
            causation_id=None,
            idempotency_key=f"person.notify:{msg_id}",
            issued_at=format_timestamp(now),
            expires_at=format_timestamp(now + timedelta(hours=1)),
        )
        from custom_messages.wire.frame import ReplayKey, VerifiedFrame
        from custom_messages.wire.models import PersonNotifyBody

        verified = VerifiedFrame(
            frame=frame,  # type: ignore[arg-type]
            body=PersonNotifyBody.model_validate(body),
            raw={"body": body, "kind": "person.notify", "message_id": msg_id},
            certificate=SimpleNamespace(installation=INSTALL_EX, roles=cert_roles),  # type: ignore[arg-type]
            session=SimpleNamespace(agent_role=agent_role, agent_type="Researcher") if agent_role else None,  # type: ignore[arg-type]
            authority=None,
            replay_key=ReplayKey(INSTALL_EX, frame.issuer.runtime, 1, msg_id),
            frame_digest="0" * 64,
        )
        admission = ReplayAdmission(
            receiver_scope="gateway:edge_main",
            installation=INSTALL_EX,
            runtime=frame.issuer.runtime,
            membership_epoch=1,
            message_id=msg_id,
            kind="person.notify",
            frame_digest="0" * 64,
            idempotency_key=f"person.notify:{msg_id}",
            admitted_at_utc=now,
            keep_until_utc=now + timedelta(hours=1),
        )
        return DurableDelivery(
            verified=verified,  # type: ignore[arg-type]
            admission=admission,
            message=None,
            stored_at=now,
            arrived_on="work.edge.edge_main",
        )

    # 1. Spoofed fixed_reminder from worker_host or lead_host is REFUSED!
    with pytest.raises(DeliveryRefused) as exc_bad:
        await bridge.handle_edge_delivery(
            _notify_delivery(cert_roles=("lead_host",), issuer_agent="lead-1", agent_role="lead")
        )
    assert exc_bad.value.reason == "edge_not_allowed"
    assert delivered_envelopes == []

    # 2. Verified team_services person.notify(fixed_reminder) delivers cleanly to the person!
    st = await bridge.handle_edge_delivery(
        _notify_delivery(cert_roles=("team_services",), issuer_agent=None, agent_role=None)
    )
    assert st is ReplayStatus.NEW
    assert len(delivered_envelopes) == 1
    assert "Take a quick water break!" in str(delivered_envelopes[0].msg_content.text)
    assert delivered_envelopes[0].msg_content.reason == "fixed_reminder"


def test_settings_schedules_view_and_ui_badge_for_fixed_message() -> None:
    """C09: GatewayScheduleView, WebScheduleV1, and chat_runtime_views.mjs expose action_type badge & filter."""

    view = GatewayScheduleView.from_wire(
        {
            "schedule_id": "sched_ui_1",
            "name": "Stretch break",
            "management_class": "user",
            "action": {"type": "fixed_message"},
            "enabled": True,
            "instruction_preview": "Stand up and stretch.",
            "seen_version": "a" * 64,
            "worker": {"automatic_creation": "not_configured"},
        }
    )
    assert view.action_type == "fixed_message"

    default_req = GatewayScheduleCreateRequest(name="Default", instruction="Run check", interval_seconds=3600)
    assert default_req.action_type == "task"

    web_model = WebScheduleV1(
        schedule_id="sched_ui_1",
        record_digest="a" * 64,
        schedule_name="Stretch break",
        management_class="user",
        action_type="fixed_message",
        enabled=True,
        worker_assignment=WebScheduleWorkerAssignmentV1(
            agent_type=None,
            agent_id=None,
            automatic_creation="not_configured",
        ),
    )
    assert web_model.action_type == "fixed_message"

    ui_path = Path(__file__).resolve().parents[1] / "assistant_gateway/onboarding_web/assets/chat_runtime_views.mjs"
    ui_source = ui_path.read_text(encoding="utf-8")
    assert "Fixed reminder (0 turns)" in ui_source
    assert "Delivered by: Team services (no model turn)" in ui_source
    assert "runtime-schedule-type-filter" in ui_source
    assert "Switch to agent task" in ui_source
    assert "Switch to fixed reminder" in ui_source


def test_tasks_inventory_surfaces_fixed_message_action_type() -> None:
    """A5: tasks.inventory _schedule_action_for returns fixed_message vs task accurately."""
    from team_services.tasks import _schedule_action_for

    task_sched = ScheduledMessage(
        schedule_id="sched_inv_task",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Check status"),
    )
    fixed_sched = ScheduledMessage(
        schedule_id="sched_inv_fixed",
        management_class=ScheduleManagementClass.USER,
        action_type="fixed_message",
        fixed_message_text="Standup in 5 minutes",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Standup in 5 minutes"),
    )
    assert _schedule_action_for(task_sched) == {"type": "task"}
    assert _schedule_action_for(fixed_sched) == {"type": "fixed_message"}


@pytest.mark.asyncio
async def test_fixed_message_runner_shared_firing_checks_inactive_owner_and_stopped(tmp_path: Path) -> None:
    """C07: FixedMessageScheduleRunner skips inactive owners without sending person.notify and advances."""
    from access_control.people_directory import PersonNow, PersonStanding

    storage = _sqlite_settings(tmp_path, "runner_checks.db")
    store = ScheduleStore(storage_settings=storage)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    past = (now - timedelta(minutes=2)).isoformat()

    inactive_sched = ScheduledMessage(
        schedule_id="sched_fm_inactive_owner",
        management_class=ScheduleManagementClass.USER,
        action_type="fixed_message",
        fixed_message_text="Should not fire for disabled user",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Should not fire for disabled user"),
        payload_meta=MessageMeta(
            conversation_id="conv_inact",
            gateway_context=GatewayContext(delivery_ref=DELIVERY_REF_EX, canonical_user_id="user-disabled"),
        ),
        interval_ms=3600_000,
        repeat_count=None,
        next_fire_at=past,
        claim_team_id=TEAM_EX,
    )
    store.add(inactive_sched)

    class _FakePeople:
        def person(self, person_id: str) -> PersonNow:
            if person_id == "user-disabled":
                return PersonNow(
                    person_id="user-disabled",
                    person_ref="pref_disabled",
                    roles=(),
                    standing=PersonStanding.DISABLED,
                )
            return PersonNow(person_id=person_id, standing=None, roles=())

    js = _FakeJetStream()
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(storage),
        js,
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_id,
        clock=lambda: now,
    )
    runner = FixedMessageScheduleRunner(
        store=store,
        team_id=TEAM_EX,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        edges_fn=lambda: ("edge_main",),
        people=_FakePeople(),  # type: ignore[arg-type]
        clock=lambda: now,
    )

    assert await runner.run_due_pass() == []
    assert js.published == []
    # Occurrence advanced past now so inactive owner doesn't spin tightly on the same due time.
    refreshed = store.get_scheduled_message("sched_fm_inactive_owner")
    assert refreshed is not None and refreshed.next_fire_at is not None
    assert refreshed.next_fire_at > now.isoformat()


@pytest.mark.asyncio
async def test_b13_prepare_install_records_zero_repair_anomalies_for_task_and_fixed_message() -> None:
    """C12 / B13: prepare_install applies verified inbound routing by design with 0 repair anomalies."""
    import logging
    from custom_agents.agent_runtime_state import AgentStoreRegistry
    from custom_agents.schedule_installation import prepare_install
    from custom_agents.task_operation_runtime import TaskOperationRuntime
    from custom_messages.contracts.routing_v1 import MessageHeader

    repairs: list[str] = []

    class _Agent:
        id = "lead-1"
        name = "TeamLead"
        team_id = TEAM_EX
        named_agent_type = "TeamArchitect"
        logger = logging.getLogger("test_b13")
        stores = AgentStoreRegistry()
        task_manager = SimpleNamespace(operations_runtime=TaskOperationRuntime())

        async def _record_runtime_repair_anomaly(self, event: str, *_args: Any, **_kwargs: Any) -> None:
            repairs.append(event)

    inbound_header = MessageHeader(
        from_agent_id="gateway",
        to_routing_path="lead-1",
        response_routing_key="gateway_resp",
    )
    inbound_meta = MessageMeta(
        msg_correlation_id="corr_verified",
        conversation_id="conv_verified",
        gateway_context=GatewayContext(delivery_ref=DELIVERY_REF_EX, canonical_user_id="user-alice"),
    )

    # 1) task schedule with omitted routing AND model-supplied spoofed routing -> both use verified inbound, 0 repairs!
    spoofed_task = ScheduledMessage(
        schedule_id="sched_b13_task",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Daily check"),
        payload_header=MessageHeader(
            from_agent_id="spoofed",
            to_routing_path="spoofed",
            response_routing_key="spoofed_route",
        ),
        payload_meta=MessageMeta(
            msg_correlation_id="corr_spoofed",
            conversation_id="conv_spoofed",
            decisions_ahead=[{"decision": "forward_result_to_person"}],
        ),
        interval_ms=3600_000,
    )
    prepared_task, _ = await prepare_install(_Agent(), spoofed_task, inbound_header, inbound_meta)
    assert prepared_task.payload_header is not None
    assert prepared_task.payload_header.response_routing_key == "gateway_resp"
    assert prepared_task.payload_meta is not None
    assert prepared_task.payload_meta.conversation_id == "conv_verified"
    assert prepared_task.payload_meta.decisions_ahead == [{"decision": "forward_result_to_person"}]

    # 2) fixed_message schedule with omitted routing -> verified inbound applied, 0 repairs!
    fm_sched = ScheduledMessage(
        schedule_id="sched_b13_fm",
        management_class=ScheduleManagementClass.USER,
        action_type="fixed_message",
        fixed_message_text="Stretch!",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Stretch!"),
        interval_ms=3600_000,
    )
    prepared_fm, _ = await prepare_install(_Agent(), fm_sched, inbound_header, inbound_meta)
    assert prepared_fm.payload_header is not None
    assert prepared_fm.payload_header.response_routing_key == "gateway_resp"
    assert prepared_fm.payload_meta is not None
    assert prepared_fm.payload_meta.gateway_context is not None
    assert prepared_fm.payload_meta.gateway_context.delivery_ref == DELIVERY_REF_EX
    assert repairs == []


def test_team_transfer_fixed_message_with_attachment_markdown_roundtrip() -> None:
    """C08: Team-transfer Markdown round-trips fixed_message with attachment; allows text edit, forbids tampering."""
    from ua_kernel.transfer.errors import TransferError
    from team_transfer.schedule_markdown import edited_schedule, parse_schedule, render_schedule

    doc = ScheduledMessage(
        schedule_id="sched_xfer_fm_1",
        schedule_name="Weekly report reminder",
        management_class=ScheduleManagementClass.USER,
        action_type="fixed_message",
        fixed_message_text="Time to review the attached weekly checklist.",
        fixed_message_attachments=[
            {
                "blob_id": "blob_checklist_1",
                "filename": "checklist.pdf",
                "content_type": "application/pdf",
                "size_bytes": 4096,
            }
        ],
        payload=Task(
            task_type=MessageMetaType.REQUEST,
            problem_statement="Time to review the attached weekly checklist.",
        ),
        interval_ms=86400_000,
    ).model_dump(mode="json")

    rendered = render_schedule(doc)
    parsed = parse_schedule(rendered)
    assert parsed["action_type"] == "fixed_message"
    assert parsed["fixed_message_text"] == "Time to review the attached weekly checklist."
    assert parsed["fixed_message_attachments"] == [
        {
            "blob_id": "blob_checklist_1",
            "filename": "checklist.pdf",
            "content_type": "application/pdf",
            "size_bytes": 4096,
        }
    ]

    # Operator may edit fixed_message_text during review.
    edited_text_md = rendered.replace(
        "Time to review the attached weekly checklist.",
        "Updated reminder to check the weekly checklist.",
    )
    accepted = edited_schedule(rendered, edited_text_md)
    assert accepted["fixed_message_text"] == "Updated reminder to check the weekly checklist."

    # Tampering with action_type or attachments is refused.
    tampered_md = rendered.replace("action_type: fixed_message", "action_type: task")
    with pytest.raises(TransferError, match="action_type"):
        edited_schedule(rendered, tampered_md)


@pytest.mark.asyncio
async def test_gateway_schedule_action_type_toggle_preserves_long_text_and_enforces_auth(tmp_path: Path) -> None:
    """C09: switch_to_fixed_message / switch_to_task preserves >500-char text & worker and refuses system/foreign schedules."""
    from assistant_gateway.application.request_context import GatewayRequestRoute
    from assistant_gateway.application.schedule_management import (
        GatewayScheduleApplication,
        GatewayScheduleSettings,
        ScheduleControlRefused,
    )
    from custom_agents.schedule_store import schedule_record_digest
    from storage.operation_outcomes import CommandOutcome

    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    store = ScheduleStore(storage_settings=_sqlite_settings(tmp_path, "toggle_ops.db"))
    ops = ScheduleOperations(
        store,
        SimpleNamespace(),  # type: ignore[arg-type]
        None,
        lambda _p: True,
        lambda: now,
        SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),  # type: ignore[arg-type]
        install_defaults=ScheduleInstallDefaults(instance_name="inst", lead_agent_type="TeamArchitect"),
    )
    alice = CommandPerson(person_id="user-alice", team_id=TEAM_EX, roles=("member",))
    bob = CommandPerson(person_id="user-bob", team_id=TEAM_EX, roles=("member",))

    long_text = "Long schedule body: " + ("check all metrics carefully; " * 25)
    assert len(long_text) > 500
    orig_sched = ScheduledMessage(
        schedule_id="sched_toggle_1",
        schedule_name="Metrics check",
        management_class=ScheduleManagementClass.USER,
        action_type="task",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement=long_text),
        payload_meta=MessageMeta(
            conversation_id="conv_toggle",
            to_named_agent_type="AnalystAgent",
            gateway_context=GatewayContext(delivery_ref=DELIVERY_REF_EX, canonical_user_id="user-alice"),
        ),
        interval_ms=3600_000,
        repeat_count=None,
        next_fire_at=(now + timedelta(hours=1)).isoformat(),
        claim_team_id=TEAM_EX,
        claim_named_agent_type="AnalystAgent",
    )
    store.add(orig_sched)

    sys_sched = ScheduledMessage(
        schedule_id="sched_toggle_sys",
        schedule_name="System check",
        management_class=ScheduleManagementClass.SYSTEM,
        action_type="task",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="System run"),
        payload_meta=MessageMeta(
            gateway_context=GatewayContext(delivery_ref=DELIVERY_REF_EX, canonical_user_id="user-alice"),
        ),
        interval_ms=3600_000,
        next_fire_at=(now + timedelta(hours=1)).isoformat(),
        claim_team_id=TEAM_EX,
        claim_named_agent_type="TeamArchitect",
    )
    store.add(sys_sched)

    class _DirectTeamCommands:
        async def request(self, kind: str, body: dict[str, Any], *, person_id: str) -> dict[str, Any]:
            person = alice if person_id == "user-alice" else bob
            if kind == "schedules.list":
                rows = [
                    ops._wire_schedule(s, person)
                    for s in store.list_scheduled_messages(team_id=TEAM_EX)
                    if getattr(getattr(s.payload_meta, "gateway_context", None), "canonical_user_id", None) == person.person_id
                ]
                return {"outcome": "ok", "schedules": rows, "total": len(rows)}
            if kind == "schedules.install":
                actor = InstallActorCheck(
                    person=person,
                    person_id=person.person_id,
                    from_gateway=True,
                    from_agent=False,
                    is_lead_host=False,
                    session_agent_role=None,
                    owner_vouched=True,
                    reason="",
                )
                captured: list[Any] = []
                outcome = CommandOutcome(
                    team_id=TEAM_EX,
                    retry_key=f"req_{uuid.uuid4().hex[:8]}",
                    person_id=person.person_id,
                    kind="schedules.install",
                    body_digest="0" * 64,
                    now=now,
                    reply_for=lambda write: {
                        "outcome": "ok",
                        "schedule_id": write.result.schedule_id,
                        "state": write.result.state,
                    },
                )
                return ops._install(
                    actor,
                    body_model("schedules.install")[0].validate_python(dict(body, request_id=outcome.retry_key)),
                    outcome,
                    None,
                    resolved_instruction=None,
                    captured=captured,
                )
            raise AssertionError(f"Unexpected command {kind}")

    class _FakeReqContext:
        users_enabled = True

        def canonical_user_id(self, route: GatewayRequestRoute) -> str | None:
            return route.canonical_user_id

        def manager_principal(self, route: GatewayRequestRoute) -> Any:
            return SimpleNamespace(canonical_user_id=route.canonical_user_id)

    app = GatewayScheduleApplication(
        settings=GatewayScheduleSettings(
            instance_name="inst",
            response_route="gw",
            user_display_name="Alice",
            request_timezone="UTC",
            default_session_key="webchat:alice",
            default_owner_canonical_user_id="user-alice",
            manager_unavailable_text="down",
        ),
        sessions=SimpleNamespace(),  # type: ignore[arg-type]
        request_context=_FakeReqContext(),  # type: ignore[arg-type]
        delivery=SimpleNamespace(),  # type: ignore[arg-type]
        manager=SimpleNamespace(manager_id="lead-1"),  # type: ignore[arg-type]
        team_commands=_DirectTeamCommands(),  # type: ignore[arg-type]
        id_generator=SimpleNamespace(),  # type: ignore[arg-type]
    )
    alice_route = GatewayRequestRoute(channel_name="webchat", user_id="alice", canonical_user_id="user-alice")
    bob_route = GatewayRequestRoute(channel_name="webchat", user_id="bob", canonical_user_id="user-bob")

    # 1) Bob cannot toggle Alice's schedule (not_found / refused).
    with pytest.raises(ScheduleControlRefused):
        await app.switch_to_fixed_message("sched_toggle_1", route=bob_route)

    # 2) Alice cannot toggle a SYSTEM schedule.
    with pytest.raises(ScheduleControlRefused) as sys_exc:
        await app.switch_to_fixed_message("sched_toggle_sys", route=alice_route)
    assert sys_exc.value.outcome == "not_allowed"

    # 3) Alice toggles task -> fixed_message: full >500-char text preserved, delivery_ref preserved, claim worker cleared!
    digest1 = schedule_record_digest(store.get_scheduled_message("sched_toggle_1"))  # type: ignore[arg-type]
    assert await app.switch_to_fixed_message(
        "sched_toggle_1", route=alice_route, expected_record_digest=digest1
    )
    after_fm = store.get_scheduled_message("sched_toggle_1")
    assert after_fm is not None
    assert after_fm.action_type == "fixed_message"
    assert after_fm.fixed_message_text == long_text.strip()
    assert after_fm.claim_named_agent_type is None

    # 4) Alice toggles fixed_message -> task: full >500-char text preserved AND stored worker restored!
    digest2 = schedule_record_digest(after_fm)
    assert await app.switch_to_task(
        "sched_toggle_1", route=alice_route, expected_record_digest=digest2
    )
    after_task = store.get_scheduled_message("sched_toggle_1")
    assert after_task is not None
    assert after_task.action_type == "task"
    assert after_task.payload.problem_statement == long_text.strip()
    assert after_task.claim_named_agent_type == "AnalystAgent"


def test_create_scheduled_job_explicit_action_type_and_plain_reminder_default() -> None:
    """C09: create_scheduled_job defaults to fixed_message only when fixed_message_text is passed without instruction."""
    from custom_tools.providers.schedules import create_scheduled_job
    from custom_tools.runtime_context import get_agent_ref, set_agent_ref

    import inspect

    sig = inspect.signature(create_scheduled_job)
    assert "action_type" in sig.parameters
    assert "fixed_message_text" in sig.parameters

    prev_agent = get_agent_ref()
    set_agent_ref(SimpleNamespace())  # type: ignore[arg-type]
    try:
        res_task = create_scheduled_job(instruction="", interval_seconds=60)
        assert isinstance(res_task, dict) and "instruction is required" in json.dumps(res_task)
        res_fm = create_scheduled_job(action_type="fixed_message", fixed_message_text="", interval_seconds=60)
        assert isinstance(res_fm, dict) and "fixed_message_text" in json.dumps(res_fm)
        res_bad = create_scheduled_job(instruction="hi", action_type="bogus", interval_seconds=60)
        assert isinstance(res_bad, dict) and "action_type must be" in json.dumps(res_bad)
    finally:
        set_agent_ref(prev_agent)


@pytest.mark.asyncio
async def test_c34_fixed_message_runner_dedicated_loop_fires_promptly_via_scheduler_family(tmp_path: Path) -> None:
    """C34: FixedMessageScheduleRunner runs on its own SchedulerOperations.family().runners loop (not 30-min upkeep)."""
    import asyncio
    from team_services.scheduler import SchedulerOperations

    storage = _sqlite_settings(tmp_path, "c34_loop.db")
    store = ScheduleStore(storage_settings=storage)
    now = datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)
    past = (now - timedelta(seconds=10)).isoformat()

    sched = ScheduledMessage(
        schedule_id="sched_c34_fast",
        management_class=ScheduleManagementClass.USER,
        action_type="fixed_message",
        fixed_message_text="Prompt reminder!",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Prompt reminder!"),
        payload_meta=MessageMeta(
            conversation_id="conv_c34",
            gateway_context=GatewayContext(delivery_ref=DELIVERY_REF_EX, canonical_user_id="user-alice"),
        ),
        repeat_count=1,
        next_fire_at=past,
        claim_team_id=TEAM_EX,
    )
    store.add(sched)

    js = _FakeJetStream()
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(storage),
        js,
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_id,
        clock=lambda: now,
    )
    scheduler_ops = SchedulerOperations(
        store,
        SimpleNamespace(),  # type: ignore[arg-type]
        TEAM_EX,
        identity_fn=lambda: ts_id,
        verifier_fn=lambda: None,
        heartbeat_store_fn=lambda: SimpleNamespace(),  # type: ignore[arg-type]
        clock=lambda: now,
        logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None, exception=lambda *a, **k: None),  # type: ignore[arg-type]
    )
    runner = FixedMessageScheduleRunner(
        store=store,
        team_id=TEAM_EX,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        edges_fn=lambda: ("edge_main",),
        clock=lambda: now,
        poll_interval_seconds=0.05,
    )
    scheduler_ops.set_fixed_message_runner(runner)

    fam = scheduler_ops.family()
    assert fam.run is not None

    stop = asyncio.Event()
    task = asyncio.create_task(fam.run(stop))
    try:
        for _ in range(40):
            if js.published:
                break
            await asyncio.sleep(0.02)
        assert len(js.published) == 1
        frame = json.loads(js.published[0][1].decode("utf-8"))
        assert frame["kind"] == "person.notify"
        assert frame["body"]["text"] == "Prompt reminder!"
    finally:
        stop.set()
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_c37_broken_fixed_message_row_does_not_starve_good_row_and_bad_attachments_refused(tmp_path: Path) -> None:
    """C37: One broken fixed_message row (earlier due time, missing delivery_ref) never blocks later valid reminders."""
    storage = _sqlite_settings(tmp_path, "c37_iso.db")
    store = ScheduleStore(storage_settings=storage)
    now = datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)

    # Broken row due EARLIER (missing delivery_ref)
    broken = ScheduledMessage(
        schedule_id="sched_c37_broken",
        management_class=ScheduleManagementClass.USER,
        action_type="fixed_message",
        fixed_message_text="Broken reminder with no route",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Broken reminder with no route"),
        payload_meta=MessageMeta(
            conversation_id="conv_broken",
            gateway_context=GatewayContext(delivery_ref=None, canonical_user_id="user-alice"),
        ),
        repeat_count=1,
        next_fire_at=(now - timedelta(minutes=5)).isoformat(),
        claim_team_id=TEAM_EX,
    )
    # Valid row due LATER
    good = ScheduledMessage(
        schedule_id="sched_c37_good",
        management_class=ScheduleManagementClass.USER,
        action_type="fixed_message",
        fixed_message_text="Valid reminder still fires!",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Valid reminder still fires!"),
        payload_meta=MessageMeta(
            conversation_id="conv_good",
            gateway_context=GatewayContext(delivery_ref=DELIVERY_REF_EX, canonical_user_id="user-alice"),
        ),
        repeat_count=1,
        next_fire_at=(now - timedelta(minutes=1)).isoformat(),
        claim_team_id=TEAM_EX,
    )
    store.add(broken)
    store.add(good)

    js = _FakeJetStream()
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(storage),
        js,
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_id,
        clock=lambda: now,
    )
    runner = FixedMessageScheduleRunner(
        store=store,
        team_id=TEAM_EX,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        edges_fn=lambda: ("edge_main",),
        clock=lambda: now,
    )
    delivered = await runner.run_due_pass()
    assert delivered == ["sched_c37_good"]
    assert len(js.published) == 1
    frame = json.loads(js.published[0][1].decode("utf-8"))
    assert frame["body"]["text"] == "Valid reminder still fires!"

    # Also verify malformed fixed_message attachments are refused at schedules.install time!
    ops = ScheduleOperations(
        store,
        SimpleNamespace(),  # type: ignore[arg-type]
        None,
        lambda _p: True,
        lambda: now,
        SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),  # type: ignore[arg-type]
        install_defaults=ScheduleInstallDefaults(instance_name="inst", lead_agent_type="TeamArchitect"),
    )
    person = CommandPerson(person_id="user-alice", team_id=TEAM_EX, roles=("member",))
    actor = InstallActorCheck(
        person=person,
        person_id="user-alice",
        from_gateway=True,
        from_agent=False,
        is_lead_host=False,
        session_agent_role=None,
        owner_vouched=True,
        reason="",
    )
    bad_attach_body: dict[str, Any] = {
        "request_id": "req_bad_att",
        "schedule_id": "sched_bad_att",
        "mode": "create",
        "management_class": "user",
        "timing": {"kind": "interval", "interval_ms": 3600_000},
        "enabled": True,
        "action": {
            "type": "fixed_message",
            "text": {"type": "inline", "text": "Hi"},
            "attachments": [{"not_a_valid_field": 123}],
        },
        "deliver_to": {"delivery_ref": DELIVERY_REF_EX, "time_zone": "UTC"},
    }
    from tests.team_services_support import make_test_verified_frame

    with pytest.raises(ScheduleInstallRefused) as att_exc:
        ops._build_schedule_from_install(
            actor,
            # Intentionally non-strict: exercises defensive refusal of malformed attachment dicts.
            make_test_verified_frame("schedules.install", bad_attach_body, strict=False).body,
            resolved_instruction=None,
        )
    assert att_exc.value.outcome == "invalid_request"


@pytest.mark.asyncio
async def test_c38_crash_before_update_after_fire_deduplicates_at_gateway_by_notice_id(tmp_path: Path) -> None:
    """C38: Crash after outbox enqueue before update_after_fire yields a retry frame with same notice_id; gateway delivers ONCE."""
    storage = _sqlite_settings(tmp_path, "c38_dedupe.db")
    store = ScheduleStore(storage_settings=storage)
    now = datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)
    past = (now - timedelta(minutes=1)).isoformat()

    sched = ScheduledMessage(
        schedule_id="sched_c38_once",
        management_class=ScheduleManagementClass.USER,
        action_type="fixed_message",
        fixed_message_text="Exactly-once reminder!",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Exactly-once reminder!"),
        payload_meta=MessageMeta(
            conversation_id="conv_c38",
            gateway_context=GatewayContext(delivery_ref=DELIVERY_REF_EX, canonical_user_id="user-alice"),
        ),
        repeat_count=1,
        next_fire_at=past,
        claim_team_id=TEAM_EX,
    )
    store.add(sched)

    js = _FakeJetStream()
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(storage),
        js,
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_id,
        clock=lambda: now,
    )

    # Crash simulation: first pass fails right at update_after_fire AFTER enqueue_and_publish succeeded!
    orig_update = store.update_after_fire
    crashed = {"done": False}

    def _crash_once(*args: Any, **kwargs: Any) -> Any:
        if not crashed["done"]:
            crashed["done"] = True
            # Release claim to simulate claim expiry after crash without advancing next_fire_at.
            store.release_claim(
                "sched_c38_once",
                claim_token=kwargs.get("claim_token"),
                claimer_agent_id=kwargs.get("claimer_agent_id"),
            )
            raise RuntimeError("simulated crash before advance")
        return orig_update(*args, **kwargs)

    store.update_after_fire = _crash_once  # type: ignore[method-assign]
    runner = FixedMessageScheduleRunner(
        store=store,
        team_id=TEAM_EX,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        edges_fn=lambda: ("edge_main",),
        clock=lambda: now,
    )
    with pytest.raises(RuntimeError, match="simulated crash"):
        await runner.run_due_pass()

    # Second pass retries and advances; both published frames carry identical deterministic notice_id.
    delivered = await runner.run_due_pass()
    assert delivered == ["sched_c38_once"]
    assert len(js.published) == 2
    f1 = json.loads(js.published[0][1].decode("utf-8"))
    f2 = json.loads(js.published[1][1].decode("utf-8"))
    assert f1["message_id"] != f2["message_id"]
    assert f1["body"]["notice_id"] == f2["body"]["notice_id"]

    # Deliver BOTH frames through GatewayProtocol1WorkBridge -> person receives EXACTLY ONE reminder!
    gw_replay = Protocol1ReplayLedger(storage, receiver_scope="gateway:c38_edge")
    delivered_envelopes: list[Any] = []

    class _FakeManagerClient:
        async def handle_response(self, envelope: Any) -> None:
            delivered_envelopes.append(envelope)

    from ua_kernel.gateway_domain.sessions import SessionRecord

    session_rec = SessionRecord(
        session_key="webchat:alice",
        session_alias="alice",
        conversation_id="conv_c38",
        last_task_id=None,
        manager_agent_id=None,
        channel_name="webchat",
        user_id="alice",
        chat_id="chat-1",
        thread_id=None,
        status="active",
        created_at=now.isoformat(),
        updated_at=now.isoformat(),
        owner_canonical_user_id="user-alice",
    )
    resolved_target = ResolvedProtocol1Delivery(
        session_key="webchat:alice",
        session=session_rec,
        delivery_ref=DELIVERY_REF_EX,
        conversation_id="conv_c38",
        correlation_id="corr-c38",
        scheduled_job_id="sched_c38_once",
        original_message_id=None,
        owner_canonical_user_id="user-alice",
        request_record=None,
    )
    bridge = GatewayProtocol1WorkBridge(
        team_id=TEAM_EX,
        edge_ids=("edge_main",),
        outbox=outbox,
        replay_ledger=gw_replay,
        projection=SimpleNamespace(resolve_protocol1_delivery=lambda **_k: resolved_target),  # type: ignore[arg-type]
        requests=SimpleNamespace(get_by_task_id=lambda _tid: None),  # type: ignore[arg-type]
        manager_client=_FakeManagerClient(),  # type: ignore[arg-type]
        identity_provider=lambda: ts_id,
        admin_targets_resolver=lambda: (),
        clock=lambda: now,
    )

    def _to_delivery(raw_frame: dict[str, Any]) -> DurableDelivery:
        mid = raw_frame["message_id"]
        frame = SimpleNamespace(
            message_id=mid,
            kind="person.notify",
            issuer=SimpleNamespace(installation=INSTALL_EX, team=TEAM_EX, runtime="rt_ts", agent=None, session=None),
            audience=SimpleNamespace(installation=INSTALL_EX, team=TEAM_EX, target="edge", id="edge_main"),
            causation_id=None,
            idempotency_key=f"person.notify:{mid}",
            issued_at=format_timestamp(now),
            expires_at=format_timestamp(now + timedelta(hours=1)),
        )
        from custom_messages.wire.frame import ReplayKey, VerifiedFrame
        from custom_messages.wire.models import PersonNotifyBody

        verified = VerifiedFrame(
            frame=frame,  # type: ignore[arg-type]
            body=PersonNotifyBody.model_validate(raw_frame["body"]),
            raw=raw_frame,
            certificate=SimpleNamespace(installation=INSTALL_EX, roles=("team_services",)),  # type: ignore[arg-type]
            session=None,
            authority=None,
            replay_key=ReplayKey(INSTALL_EX, "rt_ts", 1, mid),
            frame_digest="0" * 64,
        )
        admission = ReplayAdmission(
            receiver_scope="gateway:c38_edge",
            installation=INSTALL_EX,
            runtime="rt_ts",
            membership_epoch=1,
            message_id=mid,
            kind="person.notify",
            frame_digest="0" * 64,
            idempotency_key=f"person.notify:{mid}",
            admitted_at_utc=now,
            keep_until_utc=now + timedelta(hours=1),
        )
        return DurableDelivery(verified=verified, admission=admission, message=None, stored_at=now, arrived_on="work.edge.edge_main")  # type: ignore[arg-type]

    assert await bridge.handle_edge_delivery(_to_delivery(f1)) is ReplayStatus.NEW
    assert await bridge.handle_edge_delivery(_to_delivery(f2)) is ReplayStatus.DUPLICATE
    assert len(delivered_envelopes) == 1


@pytest.mark.asyncio
async def test_c39_toggle_from_different_session_preserves_original_delivery_ref(tmp_path: Path) -> None:
    """C39: Toggling a chat-app schedule from a different web session never overwrites its original delivery_ref."""
    from assistant_gateway.application.request_context import GatewayRequestRoute
    from assistant_gateway.application.schedule_management import GatewayScheduleApplication, GatewayScheduleSettings
    from custom_agents.schedule_store import schedule_record_digest
    from storage.operation_outcomes import CommandOutcome

    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    store = ScheduleStore(storage_settings=_sqlite_settings(tmp_path, "c39_dref.db"))
    ops = ScheduleOperations(
        store,
        SimpleNamespace(),  # type: ignore[arg-type]
        None,
        lambda _p: True,
        lambda: now,
        SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),  # type: ignore[arg-type]
        install_defaults=ScheduleInstallDefaults(instance_name="inst", lead_agent_type="TeamArchitect"),
    )
    alice = CommandPerson(person_id="user-alice", team_id=TEAM_EX, roles=("member",))
    orig_ref = "dr_OriginalTelegramChatRef"
    web_ref = "dr_DifferentWebChatRef"

    store.add(
        ScheduledMessage(
            schedule_id="sched_c39_1",
            management_class=ScheduleManagementClass.USER,
            action_type="task",
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Check calendar"),
            payload_meta=MessageMeta(
                conversation_id="conv_telegram",
                gateway_context=GatewayContext(delivery_ref=orig_ref, canonical_user_id="user-alice"),
            ),
            interval_ms=3600_000,
            next_fire_at=(now + timedelta(hours=1)).isoformat(),
            claim_team_id=TEAM_EX,
            claim_named_agent_type="TeamArchitect",
        )
    )

    class _DirectTeamCommands:
        async def request(self, kind: str, body: dict[str, Any], *, person_id: str) -> dict[str, Any]:
            if kind == "schedules.list":
                rows = [ops._wire_schedule(s, alice) for s in store.list_scheduled_messages(team_id=TEAM_EX)]
                return {"outcome": "ok", "schedules": rows, "total": len(rows)}
            if kind == "schedules.install":
                assert "deliver_to" not in body, "C39: toggle must not send deliver_to"
                actor = InstallActorCheck(
                    person=alice,
                    person_id=alice.person_id,
                    from_gateway=True,
                    from_agent=False,
                    is_lead_host=False,
                    session_agent_role=None,
                    owner_vouched=True,
                    reason="",
                )
                outcome = CommandOutcome(
                    team_id=TEAM_EX,
                    retry_key=f"req_{uuid.uuid4().hex[:8]}",
                    person_id=alice.person_id,
                    kind="schedules.install",
                    body_digest="0" * 64,
                    now=now,
                    reply_for=lambda write: {"outcome": "ok", "schedule_id": write.result.schedule_id, "state": write.result.state},
                )
                return ops._install(
                    actor,
                    body_model("schedules.install")[0].validate_python(dict(body, request_id=outcome.retry_key)),
                    outcome,
                    None,
                    resolved_instruction=None,
                    captured=[],
                )
            raise AssertionError(kind)

    web_session = SimpleNamespace(
        session_key="webchat:alice",
        channel_name="webchat",
        user_id="alice",
        chat_id="web",
        thread_id=None,
        owner_canonical_user_id="user-alice",
    )
    app = GatewayScheduleApplication(
        settings=GatewayScheduleSettings(
            instance_name="inst",
            response_route="gw",
            user_display_name="Alice",
            request_timezone="UTC",
            default_session_key="webchat:alice",
            default_owner_canonical_user_id="user-alice",
            manager_unavailable_text="down",
        ),
        sessions=SimpleNamespace(resolve_session=lambda **_k: web_session),  # type: ignore[arg-type]
        request_context=SimpleNamespace(
            users_enabled=True,
            canonical_user_id=lambda route: route.canonical_user_id,
            manager_principal=lambda route: SimpleNamespace(canonical_user_id=route.canonical_user_id),
        ),  # type: ignore[arg-type]
        delivery=SimpleNamespace(),  # type: ignore[arg-type]
        manager=SimpleNamespace(manager_id="lead-1"),  # type: ignore[arg-type]
        team_commands=_DirectTeamCommands(),  # type: ignore[arg-type]
        id_generator=SimpleNamespace(),  # type: ignore[arg-type]
        delivery_refs=SimpleNamespace(ref=lambda _sk: web_ref),  # type: ignore[arg-type]
    )
    route = GatewayRequestRoute(channel_name="webchat", user_id="alice", canonical_user_id="user-alice")
    digest = schedule_record_digest(store.get_scheduled_message("sched_c39_1"))  # type: ignore[arg-type]
    assert await app.switch_to_fixed_message(
        "sched_c39_1", route=route, session_key="webchat:alice", expected_record_digest=digest
    )
    updated = store.get_scheduled_message("sched_c39_1")
    assert updated is not None
    assert updated.action_type == "fixed_message"
    assert updated.payload_meta is not None and updated.payload_meta.gateway_context is not None
    assert updated.payload_meta.gateway_context.delivery_ref == orig_ref


def test_c40_structured_schedule_message_action_defaults_plain_reminder_to_fixed_message() -> None:
    """C40: ModelScheduledMessagePayload creates a 0-turn fixed_message ScheduledMessage for plain reminders."""
    from custom_agents.structured_llm_messages import ModelScheduledMessagePayload

    model_payload = ModelScheduledMessagePayload(
        fixed_message_text="Call the bank at 9:00 AM.",
        cron_expression="0 9 * * *",
        repeat_count=1,
    )
    structured = model_payload.to_structured_scheduled_message_payload()
    assert structured.action_type == "fixed_message"
    assert structured.fixed_message_text == "Call the bank at 9:00 AM."
    sched = structured.to_scheduled_message()
    assert sched.action_type == "fixed_message"
    assert sched.fixed_message_text == "Call the bank at 9:00 AM."
    assert sched.payload.problem_statement == "Call the bank at 9:00 AM."
