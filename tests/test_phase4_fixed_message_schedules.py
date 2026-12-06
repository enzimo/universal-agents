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
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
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
    body_model("schedules.install")[0].validate_python(install_body)

    sched, dref = ops._build_schedule_from_install(actor, install_body, resolved_instruction=None)
    assert sched.action_type == "fixed_message"
    assert sched.fixed_message_text == "Daily standup starts in 5 minutes."
    assert dref == DELIVERY_REF_EX
    assert sched.claim_named_agent_type is None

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
        ops._build_schedule_from_install(actor, missing_ref, resolved_instruction=None)
    assert ref_exc.value.outcome == "invalid_request"


@pytest.mark.asyncio
async def test_fixed_message_schedule_runner_delivers_zero_turn_person_notify(tmp_path: Path) -> None:
    """C07: FixedMessageScheduleRunner delivers person.notify(fixed_reminder) with 0 model turns and advances schedule."""

    storage = _sqlite_settings(tmp_path, "runner.db")
    store = ScheduleStore(storage_settings=storage)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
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

    from assistant_gateway.domain.sessions import SessionRecord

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
        verified = SimpleNamespace(
            frame=frame,
            raw={"body": body, "kind": "person.notify", "message_id": msg_id},
            certificate=SimpleNamespace(installation=INSTALL_EX, roles=cert_roles),
            session=SimpleNamespace(agent_role=agent_role, agent_type="Researcher") if agent_role else None,
            authority=None,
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
