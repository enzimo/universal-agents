"""End-to-end gateway cutover tests for Step 8 Checkpoint 5 (A1–A6, C11, C28).

Exercises the real gateway application services (``UserGateway``,
``GatewayOperationalControlApplication``, ``GatewayTaskProgressService``,
``GatewayClarificationCoordinator``, ``GatewayThreadGuidance``,
``GatewayPersonLifecycle``, ``GatewayPersonDeparture``) directly against the
real protocol 1 ``team_services`` handlers (``TaskOperations``,
``ObjectiveOperations``, ``PersonStandingOperations``) over signed protocol 1
command frames and ``UA1_BLOBS``.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from assistant_gateway.application.identity_service import ResolvedGatewayUser
from assistant_gateway.application.operational_control import GatewayStopControlRequest
from assistant_gateway.application.task_progress import GatewayTaskProgressRequest
from assistant_gateway.application.team_commands import TeamCommandRefused, TeamServicesUnavailable
from runtime_settings.instance_config import GatewayInstanceConfig
from ua_kernel.gateway_domain.request_state import RUN_STATE_RUNNING
from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.access_v2 import PersonStanding
from custom_messages.enums import ObjectiveStatus
from custom_messages.records.objectives import ObjectiveScheduleLink, ObjectiveSuccessCriterion
from custom_messages.wire.frame import Receiver, sign_frame, verify_frame
from custom_transport.protocol1.authority_tokens import command_token
from custom_transport.protocol1.live import build_frame
from storage.person_departure_repository import PersonDepartureLockTimeout, PersonDepartureRepository
from storage.team_custody_repository import STATE_QUEUED, TeamCustodyRepository
from team_services.person_steering import PersonSteeringService
from team_services.tasks import TaskOperations
from tests.protocol1_work_support import attach_gateway_protocol1_work
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM
from tests.test_step8_objectives_operations import LEAD_TYPE, _seed_objective, _seed_objective_schedule
from tests.test_step8_people_set_standing import _set_person_standing, _standing_env
from tests.test_step8_tasks_inventory_cancel import _seed_task

NOW = datetime(2026, 12, 3, 18, 0, 0, tzinfo=timezone.utc)
ALICE_ID = "usr_alice_cutover"
ADMIN_ID = "usr_admin_cutover"


class _RealTeamServicesAdapter:
    """Signs gateway commands into real protocol 1 frames and dispatches to real team_services handlers."""

    def __init__(self, *, env: dict[str, Any], handlers: dict[str, Any]) -> None:
        self._env = env
        self._handlers = handlers
        self.calls: list[tuple[str, dict[str, Any], str, str]] = []

    async def command(
        self,
        kind: str,
        body: dict[str, Any],
        *,
        person_ref: str,
        request_id: str,
    ) -> dict[str, Any]:
        self.calls.append((kind, dict(body), person_ref, request_id))
        handler = self._handlers.get(kind)
        if handler is None and kind == "team.delete_person_data":
            return {
                "outcome": "ok",
                "owners_removed": 0,
                "blobs_deleted": 0,
                "blobs_kept": 0,
                "dlq_copies_deleted": 0,
                "dlq_copies_kept": 0,
            }
        if handler is None and kind == "schedules.install":
            return {"outcome": "ok", "schedule_id": "sched_mem_1", "created": True}
        assert handler is not None, f"Unhandled command {kind!r}"
        gw_id = self._env["gw_id"]
        clock = self._env["clock"]
        tok = command_token(
            gw_id,
            team=TEAM,
            command_id=request_id,
            person_ref=person_ref,
            issued=clock.now,
        )
        subject = f"ua.v1.{TEAM}.{gw_id.certificate.runtime}.svc.team"
        unsigned = build_frame(
            kind,
            dict(body),
            {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            issuer=gw_id.issuer(TEAM),
            issued=clock.now,
            subject=subject,
            authority=tok,
        )
        signed = sign_frame(unsigned, gw_id.keys.application_key)
        verified = verify_frame(
            json.dumps(signed, separators=(",", ":")).encode("utf-8"),
            trust=self._env["trust"].store,
            receiver=Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services"),
            arrived_on=subject,
            now=clock.now,
            replay=lambda _key: None,
        )
        return await handler.handle(verified)


def _build_cutover_world(tmp_path: Path, *, mid_turn_steering_enabled: bool = True) -> dict[str, Any]:
    """Wire a real ``UserGateway`` to real protocol 1 ``team_services`` sharing one SQLite database."""

    config = GatewayInstanceConfig.create(
        instance_name="step8_cutover",
        instance_root=str(tmp_path / "instance"),
        team_id=TEAM,
        timezone="UTC",
        manager_agent_id="lead_1",
        response_queue_name=f"{TEAM}_gateway_responses",
        heartbeat_enabled=False,
        quiet_hours_enabled=False,
    )
    config.user.canonical_user_id = ALICE_ID
    config.user.display_name = "Alice"

    storage = config.manager_storage_settings
    env = _standing_env(storage, tmp_path)
    gw_store = GatewayStateStore(str(tmp_path / "gateway.db"))
    alice = gw_store.create_gateway_user(
        display_name="Alice",
        timezone="UTC",
        canonical_user_id=ALICE_ID,
    )
    gw_store.create_team_membership(
        canonical_user_id=alice.canonical_user_id,
        team_id=TEAM,
        role="member",
    )
    admin = gw_store.create_gateway_user(
        display_name="Admin",
        timezone="UTC",
        canonical_user_id=ADMIN_ID,
    )
    gw_store.create_team_membership(
        canonical_user_id=admin.canonical_user_id,
        team_id=TEAM,
        role="owner",
    )

    alice_ref = _set_person_standing(
        env["access_repo"],
        person_id=ALICE_ID,
        standing=PersonStanding.ACTIVE,
        roles=("member",),
        now=env["clock"].now,
    )
    admin_ref = _set_person_standing(
        env["access_repo"],
        person_id=ADMIN_ID,
        standing=PersonStanding.ACTIVE,
        roles=("owner", "admin"),
        now=env["clock"].now,
    )

    steering_service = PersonSteeringService(
        team_id=TEAM,
        repository=env["custody_repo"],
        outbox_fn=lambda: env["outbox"],
        installation_fn=lambda: INSTALLATION,
        clock=lambda: env["clock"].now,
    )
    task_ops = TaskOperations(
        team_id=TEAM,
        custody_repository=env["custody_repo"],
        custody_service=env["custody_service"],
        stopper=env["stopper"],
        people=env["people"],
        schedule_store=env["schedule_store"],
        plan_repository=env["plan_repo"],
        activity=env["activity"],
        steering=steering_service,
        mid_turn_steering_for=lambda _agent_type: {"enabled": mid_turn_steering_enabled},
        lead_agent_type=LEAD_TYPE,
        clock=lambda: env["clock"].now,
    )

    handlers: dict[str, Any] = {}
    for kind in ("tasks.inventory", "tasks.cancel", "tasks.progress", "tasks.probe", "tasks.steer"):
        handlers[kind] = task_ops
    for kind in (
        "objectives.list",
        "objectives.pause",
        "objectives.resume",
        "objectives.stop",
        "objectives.abandon",
        "objectives.delete",
    ):
        handlers[kind] = env["obj_ops"]
    handlers["people.set_standing"] = env["ops"]

    adapter = _RealTeamServicesAdapter(env=env, handlers=handlers)
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=gw_store,
        team_services=adapter,
    )
    p1_gw = attach_gateway_protocol1_work(gateway)
    gateway._operational_controls._blobs = env["obj_ops"]._blobs
    gateway._task_progress_service._delivery_refs = p1_gw.delivery_refs

    return {
        **env,
        "config": config,
        "gateway": gateway,
        "gw_store": gw_store,
        "adapter": adapter,
        "p1_gw": p1_gw,
        "alice_ref": alice_ref,
        "admin_ref": admin_ref,
    }


@pytest.mark.asyncio
async def test_gateway_stop_inventory_and_cancel_against_real_task_operations(tmp_path: Path) -> None:
    """A1 + C11: gateway /stop inventory and cancel run over signed svc.team.tasks.* against real TaskOperations."""

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    custody_repo: TeamCustodyRepository = w["custody_repo"]
    session = gateway.application.start_new_session()
    now = w["clock"].now

    _seed_task(
        custody_repo,
        task_id="task_queued_1",
        person_ref=w["alice_ref"],
        now=now,
        conversation_id=session.conversation_id,
        delivery_ref="dr_alice_1",
    )
    _seed_task(
        custody_repo,
        task_id="task_claimed_1",
        person_ref=w["alice_ref"],
        now=now,
        conversation_id=session.conversation_id,
        delivery_ref="dr_alice_1",
        claim_by=("lead_1", LEAD_TYPE, "lead"),
    )

    inv_resp = await gateway._operational_controls.stop(
        GatewayStopControlRequest(session_key=session.session_key)
    )
    assert inv_resp.message_type == "runtime_work_control"
    assert "task_queued_1" in inv_resp.text
    assert "task_claimed_1" in inv_resp.text
    assert w["adapter"].calls[-1][0] == "tasks.inventory"

    cancel_q = await gateway._operational_controls.stop(
        GatewayStopControlRequest(
            session_key=session.session_key,
            action="cancel",
            scope="task",
            target_task_id="task_queued_1",
        )
    )
    assert w["adapter"].calls[-1][0] == "tasks.cancel"
    assert w["adapter"].calls[-1][1]["selector"] == {"by": "task", "task_id": "task_queued_1"}
    assert "task_queued_1" in cancel_q.text
    assert "1 task(s) withdrawn" in cancel_q.text
    assert custody_repo.get(TEAM, "task_queued_1").state != STATE_QUEUED
    assert custody_repo.get(TEAM, "task_claimed_1").stop_requested is False

    bad_scope_calls = len(w["adapter"].calls)
    bad_scope = await gateway._operational_controls.stop(
        GatewayStopControlRequest(
            session_key=session.session_key,
            action="cancel",
            scope="bogus",
            target_task_id="task_claimed_1",
        )
    )
    assert "Control incomplete: unsupported cancel scope 'bogus'." in bad_scope.text
    assert len(w["adapter"].calls) == bad_scope_calls
    assert custody_repo.get(TEAM, "task_claimed_1").stop_requested is False

    cancel_c = await gateway._operational_controls.stop(
        GatewayStopControlRequest(
            session_key=session.session_key,
            action="cancel",
            scope="task",
            target_task_id="task_claimed_1",
        )
    )
    assert w["adapter"].calls[-1][1]["selector"] == {"by": "task", "task_id": "task_claimed_1"}
    assert "task_claimed_1" in cancel_c.text
    assert "1 active task(s) awaiting stop confirmation" in cancel_c.text
    assert custody_repo.get(TEAM, "task_claimed_1").stop_requested is True


@pytest.mark.asyncio
async def test_gateway_objectives_list_hydrates_details_blob_and_controls_with_digest(tmp_path: Path) -> None:
    """A2: gateway objectives.list hydrates UA1_BLOBS details_file and objectives.pause/resume enforces seen_version."""

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    obj_repo = w["obj_repo"]
    session = gateway.application.start_new_session()

    huge_outcome = "All gateway ops run over signed svc.team.* " + ("x" * 16_000)
    _seed_objective_schedule(
        w["schedule_store"],
        schedule_id="sched_obj_1",
        objective_id="obj_cutover_1",
        owner_id=ALICE_ID,
    )
    _seed_objective(
        obj_repo,
        objective_id="obj_cutover_1",
        owner_canonical_user_id=ALICE_ID,
        title="Ship Step 8 Gateway Cutover",
        desired_outcome=huge_outcome,
        status=ObjectiveStatus.ACTIVE,
        success_criteria=[
            ObjectiveSuccessCriterion(
                criterion_id="sc_1",
                description="Zero .operational traffic",
                status="open",
            )
        ],
        schedule_links=[
            ObjectiveScheduleLink(
                schedule_id="sched_obj_1",
                schedule_name="Daily cutover check",
            )
        ],
    )

    objectives = await gateway._operational_controls.list_objectives(
        session_key=session.session_key
    )
    assert len(objectives) == 1
    view = objectives[0]
    assert view.objective_id == "obj_cutover_1"
    assert view.title == "Ship Step 8 Gateway Cutover"
    assert view.desired_outcome == huge_outcome
    assert [sc.criterion_id for sc in view.success_criteria] == ["sc_1"]
    assert list(view.schedule_ids) == ["sched_obj_1"]
    assert view.record_digest

    paused = await gateway._operational_controls.control_objective(
        action="pause",
        objective_id="obj_cutover_1",
        expected_digest=view.record_digest,
        session_key=session.session_key,
    )
    assert paused.success is True
    assert paused.status == ObjectiveStatus.PAUSED.value

    stale = await gateway._operational_controls.control_objective(
        action="resume",
        objective_id="obj_cutover_1",
        expected_digest=view.record_digest,
        session_key=session.session_key,
    )
    assert stale.success is False
    assert "changed" in stale.message.lower()


@pytest.mark.asyncio
async def test_gateway_progress_probe_and_steer_against_real_task_operations(tmp_path: Path) -> None:
    """A3: tasks.progress, tasks.probe (including outage resilience), and tasks.steer run end-to-end."""

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    custody_repo: TeamCustodyRepository = w["custody_repo"]
    session = gateway.application.start_new_session()
    now = w["clock"].now

    idle_resp = await gateway._task_progress_service.request(
        GatewayTaskProgressRequest(session_key=session.session_key)
    )
    assert idle_resp.text == "No task is currently running for this conversation."
    assert w["adapter"].calls[-1][0] == "tasks.progress"

    _seed_task(
        custody_repo,
        task_id="task_live_a3",
        person_ref=w["alice_ref"],
        now=now,
        conversation_id=session.conversation_id,
        delivery_ref=w["p1_gw"].delivery_refs.ref(session.session_key),
        claim_by=("lead_1", LEAD_TYPE, "lead"),
    )

    active_resp = await gateway._task_progress_service.request(
        GatewayTaskProgressRequest(session_key=session.session_key)
    )
    assert active_resp.message_type == "task_progress_status"
    assert "No task is currently running" not in active_resp.text

    gateway.state_store.record_request(
        correlation_id="corr_live_a3",
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Start task",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id="task_live_a3",
        run_state=RUN_STATE_RUNNING,
    )
    running = gateway.state_store.get_request("corr_live_a3")
    assert running is not None
    held = gateway._thread_guidance.held_record(
        correlation_id="corr_steer_a3",
        running=running,
        text="Focus on the API layer first",
        attachments=(),
        replied_message=None,
    )
    gateway._request_service.record_guidance(
        correlation_id="corr_steer_a3",
        session_key=session.session_key,
        request_text="Focus on the API layer first",
        conversation_id=session.conversation_id,
        target=running,
        held=held,
    )
    steer_reply = await gateway._thread_guidance.deliver("corr_steer_a3")
    assert steer_reply.text == "👍"
    assert gateway._request_service.get_held_guidance("corr_steer_a3") is None
    assert w["adapter"].calls[-1][0] == "tasks.steer"

    gateway.state_store.add_pending_query(
        session_key=session.session_key,
        correlation_id="corr_live_a3",
        task_query_id="q_a3_1",
        parent_task_id="task_live_a3",
        conversation_id=session.conversation_id,
        query_text="Which environment?",
    )
    gateway.state_store.mark_pending_query_shown("q_a3_1")
    assert await gateway.application.waiting_question_id(session.session_key) == "q_a3_1"
    assert w["adapter"].calls[-1][0] == "tasks.probe"

    orig_cmd = w["adapter"].command
    w["adapter"].command = AsyncMock(side_effect=TeamServicesUnavailable("temporary outage"))  # type: ignore[method-assign]
    try:
        assert await gateway.application.waiting_question_id(session.session_key) == "q_a3_1"
    finally:
        w["adapter"].command = orig_cmd  # type: ignore[method-assign]

    custody_repo.record_task_result_copy(
        team_id=TEAM,
        task_id="task_live_a3",
        sender_agent_id="lead_1",
        sender_is_team_services=False,
        outcome_state="completed",
        outcome_custody_token=1,
        now=now + timedelta(seconds=5),
    )
    assert await gateway.application.waiting_question_id(session.session_key) is None


@pytest.mark.asyncio
async def test_gateway_person_lifecycle_and_c28_departure_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A4 + C28: people.set_standing runs end-to-end and GatewayPersonDeparture.hold/restore take person_departure_lock."""

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    dep_repo: PersonDepartureRepository = w["dep_repo"]
    lifecycle = gateway._person_lifecycle
    departure = gateway._person_lifecycle._records
    admin_user = gateway.state_store.get_gateway_user(ADMIN_ID)
    assert admin_user is not None
    actor = ResolvedGatewayUser(
        user=admin_user,
        memberships=tuple(gateway.state_store.list_team_memberships(ADMIN_ID)),
    )

    disabled_text = await lifecycle.set_enabled(
        actor=actor,
        target=ALICE_ID,
        enabled=False,
        channel_name="website",
        chat_scope="web-chat",
    )
    assert "disabled" in disabled_text.lower()
    assert any(call[0] == "people.set_standing" for call in w["adapter"].calls)
    assert w["access_repo"].team_person(TEAM, ALICE_ID).standing == PersonStanding.DISABLED

    orig_lock = PersonDepartureRepository.person_departure_lock

    def _fast_timeout_lock(
        self: PersonDepartureRepository,
        team_id: str,
        person_id: str,
        *,
        timeout_seconds: float = 0.05,
        lease_seconds: float = 30.0,
    ) -> Any:
        return orig_lock(self, team_id, person_id, timeout_seconds=0.05, lease_seconds=lease_seconds)

    lease = dep_repo.acquire_person_departure_lease(TEAM, ALICE_ID, timeout_seconds=1.0)
    try:
        monkeypatch.setattr(PersonDepartureRepository, "person_departure_lock", _fast_timeout_lock)
        with pytest.raises(PersonDepartureLockTimeout):
            departure.hold(ALICE_ID, until=NOW + timedelta(days=30))
        with pytest.raises(PersonDepartureLockTimeout):
            departure.restore(ALICE_ID)
    finally:
        monkeypatch.setattr(PersonDepartureRepository, "person_departure_lock", orig_lock)
        dep_repo.release_person_departure_lease(lease)

    removed_text = await lifecycle.remove(
        actor=actor,
        target=ALICE_ID,
        channel_name="website",
        chat_scope="web-chat",
    )
    assert "removed" in removed_text.lower()
    assert dep_repo.hold_of(TEAM, ALICE_ID) is not None

    restored_text = await lifecycle.restore(
        actor=actor,
        target=ALICE_ID,
        channel_name="website",
        chat_scope="web-chat",
    )
    assert "back to the team" in restored_text.lower()
    assert w["access_repo"].team_person(TEAM, ALICE_ID).standing == PersonStanding.ACTIVE


@pytest.mark.asyncio
async def test_c29_person_departure_restore_rechecks_restorable_inside_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C29: if team_services purges a hold before GatewayPersonDeparture.restore takes the lock, restore refuses."""

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    dep_repo: PersonDepartureRepository = w["dep_repo"]
    lifecycle = gateway._person_lifecycle
    departure = gateway._person_lifecycle._records
    admin_user = gateway.state_store.get_gateway_user(ADMIN_ID)
    assert admin_user is not None
    actor = ResolvedGatewayUser(
        user=admin_user,
        memberships=tuple(gateway.state_store.list_team_memberships(ADMIN_ID)),
    )

    removed_text = await lifecycle.remove(
        actor=actor,
        target=ALICE_ID,
        channel_name="website",
        chat_scope="web-chat",
    )
    assert "removed" in removed_text.lower()
    assert dep_repo.hold_of(TEAM, ALICE_ID) is not None

    # Simulate team_services purging the hold right after GatewayPersonLifecycle.restore's
    # pre-lock held() check and before GatewayPersonDeparture.restore() acquires the lock.
    orig_restore = departure.restore

    def _race_purge_then_restore(person_id: str, *, on_folder_restored: Any = None) -> Any:
        dep_repo.mark_purged(TEAM, person_id, at=NOW + timedelta(seconds=1))
        return orig_restore(person_id, on_folder_restored=on_folder_restored)

    monkeypatch.setattr(departure, "restore", _race_purge_then_restore)
    result_text = await lifecycle.restore(
        actor=actor,
        target=ALICE_ID,
        channel_name="website",
        chat_scope="web-chat",
    )

    assert "expired and was already deleted" in result_text.lower()
    assert "still removed" in result_text.lower()
    hold_after = dep_repo.hold_of(TEAM, ALICE_ID)
    assert hold_after is not None
    assert hold_after.purged_at is not None
    assert hold_after.restored_at is None
    assert w["access_repo"].team_person(TEAM, ALICE_ID).standing == PersonStanding.REMOVED


@pytest.mark.asyncio
async def test_c30_invalid_guidance_settles_refused_without_blocking_later_guidance(
    tmp_path: Path,
) -> None:
    """C30: empty, overlong (>32768), or locally invalid guidance settles as refused without blocking later messages."""

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    custody_repo: TeamCustodyRepository = w["custody_repo"]
    session = gateway.application.start_new_session()
    now = NOW

    _seed_task(
        custody_repo,
        task_id="task_live_c30",
        person_ref=w["alice_ref"],
        now=now,
        conversation_id=session.conversation_id,
        delivery_ref=w["p1_gw"].delivery_refs.ref(session.session_key),
        claim_by=("lead_1", LEAD_TYPE, "lead"),
    )
    gateway.state_store.record_request(
        correlation_id="corr_live_c30",
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Start task",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id="task_live_c30",
        run_state=RUN_STATE_RUNNING,
    )
    running = gateway.state_store.get_request("corr_live_c30")
    assert running is not None

    # 1) Overlong (>32768 chars) guidance settles immediately as refused, not held.
    overlong_text = "x" * 32769
    held_overlong = gateway._thread_guidance.held_record(
        correlation_id="corr_steer_overlong",
        running=running,
        text=overlong_text,
        attachments=(),
        replied_message=None,
    )
    gateway._request_service.record_guidance(
        correlation_id="corr_steer_overlong",
        session_key=session.session_key,
        request_text=overlong_text,
        conversation_id=session.conversation_id,
        target=running,
        held=held_overlong,
    )
    calls_before = len(w["adapter"].calls)
    overlong_reply = await gateway._thread_guidance.deliver("corr_steer_overlong")
    assert "too long" in overlong_reply.text.lower()
    assert gateway._request_service.get_held_guidance("corr_steer_overlong") is None
    assert len(w["adapter"].calls) == calls_before

    # 2) Empty guidance settles immediately as refused, not held.
    held_empty = gateway._thread_guidance.held_record(
        correlation_id="corr_steer_empty",
        running=running,
        text="",
        attachments=(),
        replied_message=None,
    )
    gateway._request_service.record_guidance(
        correlation_id="corr_steer_empty",
        session_key=session.session_key,
        request_text="",
        conversation_id=session.conversation_id,
        target=running,
        held=held_empty,
    )
    empty_reply = await gateway._thread_guidance.deliver("corr_steer_empty")
    assert "empty" in empty_reply.text.lower()
    assert gateway._request_service.get_held_guidance("corr_steer_empty") is None
    assert len(w["adapter"].calls) == calls_before

    # 3) Local ValueError from transport/frame validation settles as refused instead of holding forever.
    held_local_err = gateway._thread_guidance.held_record(
        correlation_id="corr_steer_local_err",
        running=running,
        text="Bad local field",
        attachments=(),
        replied_message=None,
    )
    gateway._request_service.record_guidance(
        correlation_id="corr_steer_local_err",
        session_key=session.session_key,
        request_text="Bad local field",
        conversation_id=session.conversation_id,
        target=running,
        held=held_local_err,
    )
    orig_cmd = w["adapter"].command
    w["adapter"].command = AsyncMock(side_effect=ValueError("bad wire field"))  # type: ignore[method-assign]
    try:
        local_err_reply = await gateway._thread_guidance.deliver("corr_steer_local_err")
    finally:
        w["adapter"].command = orig_cmd  # type: ignore[method-assign]
    assert "format limits" in local_err_reply.text.lower()
    assert gateway._request_service.get_held_guidance("corr_steer_local_err") is None

    # 3b) Unsigned TeamCommandRefused (invalid_body, not_allowed, wrong_sender) is NEVER treated as a
    #     final decision: the record stays held for retry, and settles once team_services answers.
    for code in ("invalid_body", "not_allowed", "wrong_sender"):
        corr_id = f"corr_steer_unsigned_{code}"
        held_unsigned = gateway._thread_guidance.held_record(
            correlation_id=corr_id,
            running=running,
            text=f"Unsigned header {code}",
            attachments=(),
            replied_message=None,
        )
        gateway._request_service.record_guidance(
            correlation_id=corr_id,
            session_key=session.session_key,
            request_text=f"Unsigned header {code}",
            conversation_id=session.conversation_id,
            target=running,
            held=held_unsigned,
        )
        w["adapter"].command = AsyncMock(side_effect=TeamCommandRefused("tasks.steer", code))  # type: ignore[method-assign]
        try:
            unsigned_reply = await gateway._thread_guidance.deliver(corr_id)
        finally:
            w["adapter"].command = orig_cmd  # type: ignore[method-assign]
        assert "will be passed" in unsigned_reply.text.lower()
        assert gateway._request_service.get_held_guidance(corr_id) is not None
        # Once the unsigned refusal clears, retrying delivers and settles the held guidance.
        retried_reply = await gateway._thread_guidance.deliver(corr_id)
        assert retried_reply.text == "👍"
        assert gateway._request_service.get_held_guidance(corr_id) is None

    # 3c) Transient TeamCommandRefused (handler_failed) also keeps the record held for retry.
    held_handler_failed = gateway._thread_guidance.held_record(
        correlation_id="corr_steer_handler_failed",
        running=running,
        text="Retry me after transient handler failure",
        attachments=(),
        replied_message=None,
    )
    gateway._request_service.record_guidance(
        correlation_id="corr_steer_handler_failed",
        session_key=session.session_key,
        request_text="Retry me after transient handler failure",
        conversation_id=session.conversation_id,
        target=running,
        held=held_handler_failed,
    )
    w["adapter"].command = AsyncMock(side_effect=TeamCommandRefused("tasks.steer", "handler_failed"))  # type: ignore[method-assign]
    try:
        handler_failed_reply = await gateway._thread_guidance.deliver("corr_steer_handler_failed")
    finally:
        w["adapter"].command = orig_cmd  # type: ignore[method-assign]
    assert "will be passed" in handler_failed_reply.text.lower()
    assert gateway._request_service.get_held_guidance("corr_steer_handler_failed") is not None
    # Once the transient error clears, retrying delivers and settles the held guidance.
    retried_reply = await gateway._thread_guidance.deliver("corr_steer_handler_failed")
    assert retried_reply.text == "👍"
    assert gateway._request_service.get_held_guidance("corr_steer_handler_failed") is None

    # 4) Subsequent valid guidance in the same thread succeeds without being head-of-line blocked.
    held_valid = gateway._thread_guidance.held_record(
        correlation_id="corr_steer_valid_after_invalid",
        running=running,
        text="Proceed with the valid update",
        attachments=(),
        replied_message=None,
    )
    gateway._request_service.record_guidance(
        correlation_id="corr_steer_valid_after_invalid",
        session_key=session.session_key,
        request_text="Proceed with the valid update",
        conversation_id=session.conversation_id,
        target=running,
        held=held_valid,
    )
    valid_reply = await gateway._thread_guidance.deliver("corr_steer_valid_after_invalid")
    assert valid_reply.text == "👍"
    assert gateway._request_service.get_held_guidance("corr_steer_valid_after_invalid") is None
    assert w["adapter"].calls[-1][0] == "tasks.steer"


@pytest.mark.asyncio
async def test_c35_concurrent_restore_reports_already_restored_even_after_hold_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C35: concurrent restore after another request marks restored_at reports already restored (not still removed or expired)."""

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    dep_repo: PersonDepartureRepository = w["dep_repo"]
    lifecycle = gateway._person_lifecycle
    departure = gateway._person_lifecycle._records
    admin_user = gateway.state_store.get_gateway_user(ADMIN_ID)
    assert admin_user is not None
    actor = ResolvedGatewayUser(
        user=admin_user,
        memberships=tuple(gateway.state_store.list_team_memberships(ADMIN_ID)),
    )

    removed_text = await lifecycle.remove(
        actor=actor,
        target=ALICE_ID,
        channel_name="website",
        chat_scope="web-chat",
    )
    assert "removed" in removed_text.lower()
    hold_before = dep_repo.hold_of(TEAM, ALICE_ID)
    assert hold_before is not None

    # 1) Simulate a concurrent restore winning between GatewayPersonLifecycle.restore's pre-lock
    #    held() check and GatewayPersonDeparture.restore() acquiring the lock.
    orig_restore = departure.restore

    def _race_restore_then_restore(person_id: str, *args: Any, **kwargs: Any) -> Any:
        dep_repo.mark_restored(TEAM, person_id, at=NOW + timedelta(seconds=1))
        return orig_restore(person_id, *args, **kwargs)

    monkeypatch.setattr(departure, "restore", _race_restore_then_restore)
    calls_before = len(w["adapter"].calls)
    result_text = await lifecycle.restore(
        actor=actor,
        target=ALICE_ID,
        channel_name="website",
        chat_scope="web-chat",
    )

    assert "was already restored by another request" in result_text.lower()
    assert "still removed" not in result_text.lower()
    assert "expired" not in result_text.lower()
    assert len(w["adapter"].calls) == calls_before

    # 2) Even after now >= hold_until, a hold with restored_at set reports already_restored, not expired.
    monkeypatch.setattr(departure, "restore", orig_restore)
    past_expiry = hold_before.hold_until + timedelta(hours=1)
    monkeypatch.setattr(departure._clock, "now_utc", lambda: past_expiry)
    late_result = departure.restore(ALICE_ID)
    assert late_result.already_restored is True
    assert late_result.restored is True
    assert late_result.problem is not None
    assert "already restored" in late_result.problem.lower()
    assert "expired" not in late_result.problem.lower()


@pytest.mark.asyncio
async def test_f8_gateway_inventory_collects_schedules_on_later_pages_and_objectives_paginate_past_10_pages(
    tmp_path: Path,
) -> None:
    """F8 / DOC-1 & DOC-2: _run_inventory collects schedules on every page and _fetch_objectives paginates 15 1-item frames."""

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    controls = gateway._operational_controls

    # 1) _run_inventory receives roots on page 0 and schedules on page 1.
    pages = {
        0: {
            "outcome": "ok",
            "roots": [{"root_task_id": "task_1", "state": "in_progress"}],
            "schedules": [],
            "total": 2,
            "next_offset": 1,
        },
        1: {
            "outcome": "ok",
            "roots": [],
            "schedules": [{"schedule_id": "sched_late_page", "schedule_name": "Daily digest"}],
            "total": 2,
            "next_offset": None,
        },
    }

    async def _fake_request(kind: str, body: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if kind == "tasks.inventory":
            return pages[int(body.get("offset", 0))]
        if kind == "objectives.list":
            idx = int(body.get("offset", 0))
            next_off = idx + 1 if idx < 14 else None
            return {
                "outcome": "ok",
                "objectives": [
                    {
                        "objective_id": f"obj_{idx:02d}",
                        "seen_version": f"{idx:064x}",
                        "title": f"Objective {idx}",
                        "status": "active",
                    }
                ],
                "total": 15,
                "next_offset": next_off,
            }
        raise AssertionError(f"Unexpected kind {kind}")

    orig_team_commands = controls._team_commands
    controls._team_commands = AsyncMock(request=AsyncMock(side_effect=_fake_request))  # type: ignore[assignment]
    try:
        from assistant_gateway.application.operational_control import GatewayStopControlRequest
        from assistant_gateway.application.request_context import GatewayRequestRoute

        route = GatewayRequestRoute(
            channel_name="website",
            user_id="alice_web",
            chat_id="web-chat",
            canonical_user_id=ALICE_ID,
        )
        reply = await controls.stop(GatewayStopControlRequest(session_key="sess_f8", route=route))
        assert "task_1" in reply.text
        assert "1 scheduled item" in reply.text

        # 2) _fetch_objectives paginates 15 1-item-per-frame pages (exceeding old _MAX_LIST_PAGES=10 cap).
        objs = await controls._fetch_objectives(person_id=ALICE_ID)
        assert len(objs) == 15
        assert objs[0].objective_id == "obj_00"
        assert objs[-1].objective_id == "obj_14"
    finally:
        controls._team_commands = orig_team_commands


@pytest.mark.asyncio
async def test_f16_thread_guidance_malformed_steering_json_and_in_flight_covers_settle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F16 / CON-6: _unused_notice handles malformed steering_json safely; _in_flight stays held through _settle."""

    import asyncio
    from assistant_gateway.application.thread_guidance import (
        GatewayThreadGuidance,
        GuidanceDelivery,
        _Attempt,
    )

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    tg: GatewayThreadGuidance = gateway._thread_guidance

    # 1) Malformed steering_json does not crash _unused_notice.
    notice = tg._unused_notice(
        AsyncMock(steering_json="{not-valid-json", text="Fallback text"),
        _Attempt(GuidanceDelivery.REQUEST_FINISHED, "The request already finished."),
    )
    assert "was not used" in notice.lower()

    # 2) _in_flight stays held across BOTH _attempt and _settle so a concurrent deliver() waits/dedupes.
    session = gateway.application.start_new_session()
    _seed_task(
        w["custody_repo"],
        task_id="task_f16",
        person_ref=w["alice_ref"],
        now=NOW,
        conversation_id=session.conversation_id,
        delivery_ref=w["p1_gw"].delivery_refs.ref(session.session_key),
        claim_by=("lead_1", LEAD_TYPE, "lead"),
    )
    gateway.state_store.record_request(
        correlation_id="corr_run_f16",
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Run work",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id="task_f16",
        run_state=RUN_STATE_RUNNING,
    )
    running = gateway.state_store.get_request("corr_run_f16")
    assert running is not None
    held = tg.held_record(
        correlation_id="corr_steer_f16",
        running=running,
        text="Update approach",
        attachments=(),
        replied_message=None,
    )
    gateway._request_service.record_guidance(
        correlation_id="corr_steer_f16",
        session_key=session.session_key,
        request_text="Update approach",
        conversation_id=session.conversation_id,
        target=running,
        held=held,
    )

    entered_settle = asyncio.Event()
    release_settle = asyncio.Event()
    in_flight_during_settle: list[bool] = []
    orig_settle = tg._settle

    async def _slow_settle(*args: Any, **kwargs: Any) -> Any:
        in_flight_during_settle.append("corr_steer_f16" in tg._in_flight)
        entered_settle.set()
        await release_settle.wait()
        return await orig_settle(*args, **kwargs)

    monkeypatch.setattr(tg, "_settle", _slow_settle)
    t1 = asyncio.create_task(tg.deliver("corr_steer_f16"))
    await asyncio.wait_for(entered_settle.wait(), timeout=2.0)
    assert "corr_steer_f16" in tg._in_flight
    # Concurrent retry_held() while first deliver is inside _settle must NOT duplicate-deliver.
    calls_before = len(w["adapter"].calls)
    await tg.retry_held()
    assert len(w["adapter"].calls) == calls_before
    release_settle.set()
    res = await t1
    assert res.text == "👍"
    assert in_flight_during_settle == [True]
    assert "corr_steer_f16" not in tg._in_flight


@pytest.mark.asyncio
async def test_f17_objectives_list_non_ok_and_details_file_failures_surface_unavailable(
    tmp_path: Path,
) -> None:
    """F17 / CON-8 & TST-7: non-ok objectives.list and details_file blob/JSON errors become TeamServicesUnavailable."""

    from assistant_gateway.application.operational_control import GatewayStopControlRequest
    from assistant_gateway.application.request_context import GatewayRequestRoute

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    controls = gateway._operational_controls
    orig_tc = controls._team_commands
    orig_blobs = controls._blobs
    route = GatewayRequestRoute(
        channel_name="website",
        user_id="alice_web",
        chat_id="web-chat",
        canonical_user_id=ALICE_ID,
    )
    try:
        # 1) Non-ok objectives.list reply raises TeamServicesUnavailable and marks /stop failed with warning.
        controls._team_commands = AsyncMock(
            request=AsyncMock(return_value={"outcome": "error", "message": "db down"})
        )  # type: ignore[assignment]
        with pytest.raises(TeamServicesUnavailable):
            await controls._fetch_objectives(person_id=ALICE_ID)
        resp = await controls.stop(
            GatewayStopControlRequest(session_key="sess_f17_1", action="list_objectives", route=route)
        )
        assert resp.message_level == "warning"
        assert "db down" in resp.text.lower()

        # 2) details_file with blobs=None raises TeamServicesUnavailable.
        controls._team_commands = AsyncMock(
            request=AsyncMock(
                return_value={
                    "outcome": "ok",
                    "objectives": [{"objective_id": "obj_1", "details_file": {"blob_sha256": "a" * 64}}],
                    "total": 1,
                }
            )
        )  # type: ignore[assignment]
        controls._blobs = None
        with pytest.raises(TeamServicesUnavailable, match="blob storage"):
            await controls._fetch_objectives(person_id=ALICE_ID)

        # 3) details_file with failing blobs.get raises TeamServicesUnavailable.
        controls._blobs = AsyncMock(get=AsyncMock(side_effect=RuntimeError("blob missing")))  # type: ignore[assignment]
        with pytest.raises(TeamServicesUnavailable, match="blob storage"):
            await controls._fetch_objectives(person_id=ALICE_ID)
    finally:
        controls._team_commands = orig_tc
        controls._blobs = orig_blobs


@pytest.mark.asyncio
async def test_f23_and_f24_departure_command_order_and_locked_restore_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F23 & F24: disable/remove call people.set_standing BEFORE team.delete_person_data; restore rolls back folder under lock."""

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    dep_repo: PersonDepartureRepository = w["dep_repo"]
    lifecycle = gateway._person_lifecycle
    admin_user = gateway.state_store.get_gateway_user(ADMIN_ID)
    assert admin_user is not None
    actor = ResolvedGatewayUser(
        user=admin_user,
        memberships=tuple(gateway.state_store.list_team_memberships(ADMIN_ID)),
    )

    # Seed Alice's personal workspace folder so restore_folder / rollback has real files on disk.
    alice_folder = gateway.config.layout.person_dir(ALICE_ID)
    alice_folder.mkdir(parents=True, exist_ok=True)
    (alice_folder / "note.txt").write_text("alice secret", encoding="utf-8")

    # 1) F23: disable calls people.set_standing BEFORE team.delete_person_data.
    w["adapter"].calls.clear()
    await lifecycle.set_enabled(
        actor=actor, target=ALICE_ID, enabled=False, channel_name="website", chat_scope="web-chat"
    )
    disable_kinds = [c[0] for c in w["adapter"].calls]
    assert "people.set_standing" in disable_kinds
    assert "team.delete_person_data" in disable_kinds
    assert disable_kinds.index("people.set_standing") < disable_kinds.index("team.delete_person_data")

    # 2) F23: remove calls people.set_standing BEFORE team.delete_person_data.
    w["adapter"].calls.clear()
    await lifecycle.remove(actor=actor, target=ALICE_ID, channel_name="website", chat_scope="web-chat")
    remove_kinds = [c[0] for c in w["adapter"].calls]
    assert "people.set_standing" in remove_kinds
    assert "team.delete_person_data" in remove_kinds
    assert remove_kinds.index("people.set_standing") < remove_kinds.index("team.delete_person_data")
    assert not alice_folder.exists()
    hold_after_remove = dep_repo.hold_of(TEAM, ALICE_ID)
    assert hold_after_remove is not None and hold_after_remove.restored_at is None

    # 3) F24: if identity.restore_user fails during restore(), person_departure_lock is held,
    #    folder is rolled back into hold, and restored_at remains None.
    lock_held_inside_restore_user: list[bool] = []

    def _failing_restore_user(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        with pytest.raises(PersonDepartureLockTimeout):
            dep_repo.acquire_person_departure_lease(TEAM, ALICE_ID, timeout_seconds=0.05)
        lock_held_inside_restore_user.append(True)
        raise RuntimeError("identity db write failed")

    monkeypatch.setattr(lifecycle._identity, "restore_user", _failing_restore_user)
    restore_reply = await lifecycle.restore(
        actor=actor, target=ALICE_ID, channel_name="website", chat_scope="web-chat"
    )
    assert "still removed" in restore_reply.lower() or "could not" in restore_reply.lower()
    assert lock_held_inside_restore_user == [True]
    assert not alice_folder.exists()
    hold_after_failed_restore = dep_repo.hold_of(TEAM, ALICE_ID)
    from ua_kernel.instance_layout import person_folder_name

    assert hold_after_failed_restore is not None and hold_after_failed_restore.restored_at is None
    held_dir = gateway.config.layout.held_people_dir / person_folder_name(ALICE_ID)
    assert (held_dir / "note.txt").read_text(encoding="utf-8") == "alice secret"


@pytest.mark.asyncio
async def test_unsigned_ua_refused_backs_off_alerts_and_signed_refusal_settles(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A1 + C04/LEAD-2: unsigned UA-Refused keeps guidance held with monotonic exponential backoff and
    ERROR alert, while a signed team_services refusal still settles it."""

    import logging

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    tg = gateway._thread_guidance
    session = gateway.application.start_new_session()
    _seed_task(
        w["custody_repo"],
        task_id="task_unsigned_backoff",
        person_ref=w["alice_ref"],
        now=NOW,
        conversation_id=session.conversation_id,
        delivery_ref=w["p1_gw"].delivery_refs.ref(session.session_key),
        claim_by=("lead_1", LEAD_TYPE, "lead"),
    )
    gateway.state_store.record_request(
        correlation_id="corr_run_unsigned",
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Run task",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id="task_unsigned_backoff",
        run_state=RUN_STATE_RUNNING,
    )
    running = gateway.state_store.get_request("corr_run_unsigned")
    assert running is not None

    mono = {"now": 100.0}
    tg._monotonic = lambda: mono["now"]

    held = tg.held_record(
        correlation_id="corr_steer_backoff",
        running=running,
        text="Check the logs first",
        attachments=(),
        replied_message=None,
    )
    gateway._request_service.record_guidance(
        correlation_id="corr_steer_backoff",
        session_key=session.session_key,
        request_text="Check the logs first",
        conversation_id=session.conversation_id,
        target=running,
        held=held,
    )

    emitted: list[Any] = []
    tg._event_output = AsyncMock(emit=AsyncMock(side_effect=emitted.append))
    mock_cmd = AsyncMock(side_effect=TeamCommandRefused("tasks.steer", "invalid_body"))
    orig_cmd = w["adapter"].command
    w["adapter"].command = mock_cmd  # type: ignore[method-assign]
    try:
        with caplog.at_level(logging.WARNING):
            # Attempts 1 & 2: WARNING, held, no backoff yet.
            r1 = await tg.deliver("corr_steer_backoff")
            assert "will be passed" in r1.text.lower()
            assert gateway._request_service.get_held_guidance("corr_steer_backoff") is not None
            await tg.retry_held()
            assert mock_cmd.await_count == 2
            assert not any(
                "event=gateway_held_guidance_repeated_refusal" in rec.getMessage()
                for rec in caplog.records
            )

            # Attempt 3 (refusal_alert_after=3): ERROR alert + 30s backoff (15 * 2**1) + one-time stuck notice (F3).
            await tg.retry_held()
            assert mock_cmd.await_count == 3
            error_recs = [
                rec
                for rec in caplog.records
                if "event=gateway_held_guidance_repeated_refusal" in rec.getMessage()
            ]
            assert len(error_recs) == 1
            assert error_recs[0].levelno == logging.ERROR
            assert "backoff_seconds=30.0" in error_recs[0].getMessage()
            assert gateway._request_service.get_held_guidance("corr_steer_backoff") is not None
            assert len(emitted) == 1
            stuck_lower = emitted[0].text.lower()
            assert "hasn't reached your running request yet" in stuck_lower
            assert "will wait until it goes through or the request finishes" in stuck_lower
            assert "team services" not in stuck_lower
            assert "gateway" not in stuck_lower

            # Within 30s backoff window: retry_held() skips sending (no hammering).
            mono["now"] = 129.0
            await tg.retry_held()
            assert mock_cmd.await_count == 3

            # Past 30s backoff window: Attempt 4 runs -> 60s backoff (15 * 2**2), no duplicate stuck notice.
            mono["now"] = 130.5
            await tg.retry_held()
            assert mock_cmd.await_count == 4
            error_recs = [
                rec
                for rec in caplog.records
                if "event=gateway_held_guidance_repeated_refusal" in rec.getMessage()
            ]
            assert len(error_recs) == 2
            assert "backoff_seconds=60.0" in error_recs[1].getMessage()
            assert len(emitted) == 1

            # Within 60s window: skipped.
            mono["now"] = 190.0
            await tg.retry_held()
            assert mock_cmd.await_count == 4
    finally:
        w["adapter"].command = orig_cmd  # type: ignore[method-assign]

    # Once backoff expires, a real SIGNED refusal from team_services settles the held copy and clears backoff.
    mono["now"] = 191.0
    w["adapter"].command = AsyncMock(  # type: ignore[method-assign]
        return_value={"outcome": "not_allowed", "message": "Signed refusal from team services."}
    )
    try:
        await tg.retry_held()
    finally:
        w["adapter"].command = orig_cmd  # type: ignore[method-assign]
    assert gateway._request_service.get_held_guidance("corr_steer_backoff") is None
    assert "corr_steer_backoff" not in tg._refusal_state
    assert len(emitted) == 2
    assert "Signed refusal from team services." in emitted[1].text

    # Also verify real signed feature_off from TaskOperations settles held guidance immediately.
    w_off = _build_cutover_world(tmp_path / "feature_off", mid_turn_steering_enabled=False)
    gw_off: UserGateway = w_off["gateway"]
    sess_off = gw_off.application.start_new_session()
    _seed_task(
        w_off["custody_repo"],
        task_id="task_feature_off",
        person_ref=w_off["alice_ref"],
        now=NOW,
        conversation_id=sess_off.conversation_id,
        delivery_ref=w_off["p1_gw"].delivery_refs.ref(sess_off.session_key),
        claim_by=("lead_1", LEAD_TYPE, "lead"),
    )
    gw_off.state_store.record_request(
        correlation_id="corr_run_off",
        session_key=sess_off.session_key,
        request_kind="interactive",
        request_text="Run task",
        conversation_id=sess_off.conversation_id,
        followup_to_task_id=None,
        active_task_id="task_feature_off",
        run_state=RUN_STATE_RUNNING,
    )
    running_off = gw_off.state_store.get_request("corr_run_off")
    assert running_off is not None
    held_off = gw_off._thread_guidance.held_record(
        correlation_id="corr_steer_off",
        running=running_off,
        text="Steering when feature is off",
        attachments=(),
        replied_message=None,
    )
    gw_off._request_service.record_guidance(
        correlation_id="corr_steer_off",
        session_key=sess_off.session_key,
        request_text="Steering when feature is off",
        conversation_id=sess_off.conversation_id,
        target=running_off,
        held=held_off,
    )
    off_reply = await gw_off._thread_guidance.deliver("corr_steer_off")
    assert "will be passed" not in off_reply.text.lower()
    assert gw_off._request_service.get_held_guidance("corr_steer_off") is None

    # C07 + C08: TRANSIENT_REFUSAL_CODES matches the contract's temporary refusal codes plus
    # handler_failed; transient codes stay on the plain retry path (no refusal count, no mismatch
    # backoff, no repeated_refusal ERROR alert), while every non-transient code (including codes
    # outside the old four, e.g. unknown_key) enters backoff and emits repeated_refusal ERROR.
    from assistant_gateway.application.team_commands import TRANSIENT_REFUSAL_CODES
    from custom_messages.wire.kinds import TEMPORARY_REFUSALS
    from custom_messages.wire.refusals import HANDLER_FAILED

    assert TRANSIENT_REFUSAL_CODES == frozenset({HANDLER_FAILED, *TEMPORARY_REFUSALS})

    held_transient = tg.held_record(
        correlation_id="corr_steer_handler_failed",
        running=running,
        text="Transient handler fault test",
        attachments=(),
        replied_message=None,
    )
    gateway._request_service.record_guidance(
        correlation_id="corr_steer_handler_failed",
        session_key=session.session_key,
        request_text="Transient handler fault test",
        conversation_id=session.conversation_id,
        target=running,
        held=held_transient,
    )
    transient_cmd = AsyncMock(side_effect=TeamCommandRefused("tasks.steer", "handler_failed"))
    w["adapter"].command = transient_cmd  # type: ignore[method-assign]
    caplog.clear()
    try:
        with caplog.at_level(logging.WARNING):
            r_transient = await tg.deliver("corr_steer_handler_failed")
            assert "will be passed" in r_transient.text.lower()
            for _ in range(4):
                await tg.retry_held()
            assert transient_cmd.await_count == 5
            assert tg._in_refusal_backoff("corr_steer_handler_failed") is False
            assert "corr_steer_handler_failed" not in tg._refusal_state
            assert not any(
                "event=gateway_held_guidance_repeated_refusal" in rec.getMessage()
                for rec in caplog.records
            )
            assert not any(
                "event=gateway_held_guidance_repeated_transient_refusal" in rec.getMessage()
                for rec in caplog.records
            )
            # F2 + C15: Persistent transient refusals stay on plain retry cadence and log ERROR
            # once at transient_refusal_alert_after (10), then WARNING for attempts 11..15 (and
            # ERROR again every 10 attempts, e.g. at 20).
            for _ in range(10):
                await tg.retry_held()
            assert transient_cmd.await_count == 15
            assert tg._in_refusal_backoff("corr_steer_handler_failed") is False
            assert "corr_steer_handler_failed" not in tg._refusal_state
            transient_err_recs = [
                rec
                for rec in caplog.records
                if rec.levelno == logging.ERROR
                and "event=gateway_held_guidance_repeated_transient_refusal" in rec.getMessage()
            ]
            assert len(transient_err_recs) == 1
            assert "consecutive_refusals=10" in transient_err_recs[0].getMessage()
            for _ in range(5):
                await tg.retry_held()
            assert transient_cmd.await_count == 20
            transient_err_recs = [
                rec
                for rec in caplog.records
                if rec.levelno == logging.ERROR
                and "event=gateway_held_guidance_repeated_transient_refusal" in rec.getMessage()
            ]
            assert len(transient_err_recs) == 2
            assert "consecutive_refusals=20" in transient_err_recs[1].getMessage()
    finally:
        w["adapter"].command = orig_cmd  # type: ignore[method-assign]
    await tg.retry_held()
    assert gateway._request_service.get_held_guidance("corr_steer_handler_failed") is None
    assert "corr_steer_handler_failed" not in tg._transient_refusal_counts

    held_unknown_key = tg.held_record(
        correlation_id="corr_steer_unknown_key",
        running=running,
        text="Key rotation mismatch test",
        attachments=(),
        replied_message=None,
    )
    gateway._request_service.record_guidance(
        correlation_id="corr_steer_unknown_key",
        session_key=session.session_key,
        request_text="Key rotation mismatch test",
        conversation_id=session.conversation_id,
        target=running,
        held=held_unknown_key,
    )
    unknown_key_cmd = AsyncMock(side_effect=TeamCommandRefused("tasks.steer", "unknown_key"))
    w["adapter"].command = unknown_key_cmd  # type: ignore[method-assign]
    caplog.clear()
    try:
        with caplog.at_level(logging.WARNING):
            await tg.deliver("corr_steer_unknown_key")
            await tg.retry_held()
            await tg.retry_held()
            assert unknown_key_cmd.await_count == 3
            assert tg._in_refusal_backoff("corr_steer_unknown_key") is True
            # Still inside backoff window -> skipped.
            await tg.retry_held()
            assert unknown_key_cmd.await_count == 3
            assert any(
                rec.levelno == logging.ERROR
                and "event=gateway_held_guidance_repeated_refusal" in rec.getMessage()
                and "code=unknown_key" in rec.getMessage()
                for rec in caplog.records
            )
    finally:
        w["adapter"].command = orig_cmd  # type: ignore[method-assign]
    mono["now"] += 600.0
    before_accept_count = len(emitted)
    await tg.retry_held()
    assert gateway._request_service.get_held_guidance("corr_steer_unknown_key") is None
    assert len(emitted) == before_accept_count + 1
    assert "has now reached your request." in emitted[-1].text.lower()


@pytest.mark.asyncio
async def test_unsigned_refusal_two_held_messages_flow_when_request_finishes_or_recovers(
    tmp_path: Path,
) -> None:
    """C04 + LEAD-2: two held messages wait in order during unsigned refusal backoff and both settle
    immediately once the request finishes (even during backoff) or both flow once the first recovers."""

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    tg = gateway._thread_guidance
    session = gateway.application.start_new_session()
    _seed_task(
        w["custody_repo"],
        task_id="task_two_held",
        person_ref=w["alice_ref"],
        now=NOW,
        conversation_id=session.conversation_id,
        delivery_ref=w["p1_gw"].delivery_refs.ref(session.session_key),
        claim_by=("lead_1", LEAD_TYPE, "lead"),
    )
    gateway.state_store.record_request(
        correlation_id="corr_run_two_held",
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Run task",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id="task_two_held",
        run_state=RUN_STATE_RUNNING,
    )
    running = gateway.state_store.get_request("corr_run_two_held")
    assert running is not None

    mono = {"now": 500.0}
    tg._monotonic = lambda: mono["now"]
    emitted: list[Any] = []
    tg._event_output = AsyncMock(emit=AsyncMock(side_effect=emitted.append))

    for cid, text in (("corr_held_1", "First message"), ("corr_held_2", "Second message")):
        held = tg.held_record(
            correlation_id=cid,
            running=running,
            text=text,
            attachments=(),
            replied_message=None,
        )
        gateway._request_service.record_guidance(
            correlation_id=cid,
            session_key=session.session_key,
            request_text=text,
            conversation_id=session.conversation_id,
            target=running,
            held=held,
        )

    mock_cmd = AsyncMock(side_effect=TeamCommandRefused("tasks.steer", "invalid_body"))
    orig_cmd = w["adapter"].command
    w["adapter"].command = mock_cmd  # type: ignore[method-assign]
    try:
        # Drive corr_held_1 into backoff (3 unsigned refusals) -> emits one-time stuck notice (F3).
        await tg.deliver("corr_held_1")
        await tg.retry_held()
        await tg.retry_held()
        assert mock_cmd.await_count == 3
        assert tg._in_refusal_backoff("corr_held_1") is True
        assert len(emitted) == 1
        assert "hasn't reached your running request yet" in emitted[0].text.lower()
        assert "will wait until it goes through or the request finishes" in emitted[0].text.lower()

        # Delivering corr_held_2 while corr_held_1 is in backoff does not hammer team_services,
        # does not duplicate the stuck notice, and keeps both held in order.
        r2 = await tg.deliver("corr_held_2")
        assert "will be passed" in r2.text.lower()
        assert mock_cmd.await_count == 3
        assert len(emitted) == 1
        assert gateway._request_service.get_held_guidance("corr_held_1") is not None
        assert gateway._request_service.get_held_guidance("corr_held_2") is not None
    finally:
        w["adapter"].command = orig_cmd  # type: ignore[method-assign]

    # Case 1: Request finishes while corr_held_1 is STILL inside its backoff window ->
    # both messages settle immediately as REQUEST_FINISHED and notify the person.
    assert gateway._request_service.finish("corr_run_two_held") is True
    await tg.retry_held()
    assert gateway._request_service.get_held_guidance("corr_held_1") is None
    assert gateway._request_service.get_held_guidance("corr_held_2") is None
    assert tg._refusal_state == {}
    assert tg._stuck_notified == set()
    assert len(emitted) == 3
    assert all("finished before" in event.text.lower() for event in emitted[1:])

    # Case 2: New running request where first held message recovers after backoff expires ->
    # both messages flow through in order on the same retry_held() pass.
    _seed_task(
        w["custody_repo"],
        task_id="task_two_held_recover",
        person_ref=w["alice_ref"],
        now=NOW,
        conversation_id=session.conversation_id,
        delivery_ref=w["p1_gw"].delivery_refs.ref(session.session_key),
        claim_by=("lead_1", LEAD_TYPE, "lead"),
    )
    gateway.state_store.record_request(
        correlation_id="corr_run_two_recover",
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Second run task",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id="task_two_held_recover",
        run_state=RUN_STATE_RUNNING,
    )
    running2 = gateway.state_store.get_request("corr_run_two_recover")
    assert running2 is not None
    for cid, text in (("corr_rec_1", "First recovered"), ("corr_rec_2", "Second recovered")):
        held = tg.held_record(
            correlation_id=cid,
            running=running2,
            text=text,
            attachments=(),
            replied_message=None,
        )
        gateway._request_service.record_guidance(
            correlation_id=cid,
            session_key=session.session_key,
            request_text=text,
            conversation_id=session.conversation_id,
            target=running2,
            held=held,
        )
    w["adapter"].command = AsyncMock(side_effect=TeamCommandRefused("tasks.steer", "invalid_body"))  # type: ignore[method-assign]
    try:
        await tg.deliver("corr_rec_1")
        await tg.retry_held()
        await tg.retry_held()
    finally:
        w["adapter"].command = orig_cmd  # type: ignore[method-assign]
    assert tg._in_refusal_backoff("corr_rec_1") is True
    # Advance past 30s backoff -> real adapter accepts corr_rec_1 and immediately flows corr_rec_2.
    # corr_rec_1 was stuck-notified, so it emits one "has now reached your request." notice;
    # corr_rec_2 was never stuck-notified, so it emits none.
    mono["now"] = 535.0
    w["adapter"].calls.clear()
    before_recover_emitted = len(emitted)
    await tg.retry_held()
    assert gateway._request_service.get_held_guidance("corr_rec_1") is None
    assert gateway._request_service.get_held_guidance("corr_rec_2") is None
    assert tg._refusal_state == {}
    assert tg._stuck_notified == set()
    steer_texts = [call[1]["text"] for call in w["adapter"].calls if call[0] == "tasks.steer"]
    assert steer_texts == ["First recovered", "Second recovered"]
    assert len(emitted) == before_recover_emitted + 1
    assert "first recovered" in emitted[-1].text.lower()
    assert "has now reached your request." in emitted[-1].text.lower()


@pytest.mark.asyncio
async def test_stuck_notice_survives_non_final_signed_reply_and_prunes_when_stale(
    tmp_path: Path,
) -> None:
    """C19: a non-final signed reply (not_started) resets unsigned refusal backoff without
    forgetting that the person already got a stuck notice, so a resumed refusal streak does not
    duplicate the stuck notice and later acceptance still emits the one-line confirmation."""

    w = _build_cutover_world(tmp_path)
    gateway: UserGateway = w["gateway"]
    tg = gateway._thread_guidance
    session = gateway.application.start_new_session()
    _seed_task(
        w["custody_repo"],
        task_id="task_c19",
        person_ref=w["alice_ref"],
        now=NOW,
        conversation_id=session.conversation_id,
        delivery_ref=w["p1_gw"].delivery_refs.ref(session.session_key),
        claim_by=("lead_1", LEAD_TYPE, "lead"),
    )
    gateway.state_store.record_request(
        correlation_id="corr_run_c19",
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Run C19",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id="task_c19",
        run_state=RUN_STATE_RUNNING,
    )
    running = gateway.state_store.get_request("corr_run_c19")
    assert running is not None
    held = tg.held_record(
        correlation_id="corr_steer_c19",
        running=running,
        text="Check the billing logs",
        attachments=(),
        replied_message=None,
    )
    gateway._request_service.record_guidance(
        correlation_id="corr_steer_c19",
        session_key=session.session_key,
        request_text="Check the billing logs",
        conversation_id=session.conversation_id,
        target=running,
        held=held,
    )

    mono = {"now": 100.0}
    tg._monotonic = lambda: mono["now"]
    emitted: list[Any] = []
    tg._event_output = AsyncMock(emit=AsyncMock(side_effect=emitted.append))

    orig_cmd = w["adapter"].command
    w["adapter"].command = AsyncMock(side_effect=TeamCommandRefused("tasks.steer", "invalid_body"))  # type: ignore[method-assign]
    try:
        # 3 unsigned refusals -> backoff + one stuck notice.
        await tg.deliver("corr_steer_c19")
        await tg.retry_held()
        await tg.retry_held()
        assert tg._in_refusal_backoff("corr_steer_c19") is True
        assert len(emitted) == 1
        assert "hasn't reached your running request yet" in emitted[0].text.lower()

        # Advance past backoff, receive a non-final signed reply (not_started).
        mono["now"] += 600.0
        w["adapter"].command = AsyncMock(return_value={"outcome": "not_started"})  # type: ignore[method-assign]
        await tg.retry_held()
        assert gateway._request_service.get_held_guidance("corr_steer_c19") is not None
        assert "corr_steer_c19" not in tg._refusal_state
        assert "corr_steer_c19" in tg._stuck_notified
        assert len(emitted) == 1

        # Unsigned refusals resume for 3 more attempts -> backoff re-engages, no duplicate stuck notice.
        w["adapter"].command = AsyncMock(side_effect=TeamCommandRefused("tasks.steer", "invalid_body"))  # type: ignore[method-assign]
        await tg.retry_held()
        await tg.retry_held()
        await tg.retry_held()
        assert tg._in_refusal_backoff("corr_steer_c19") is True
        assert len(emitted) == 1
    finally:
        w["adapter"].command = orig_cmd  # type: ignore[method-assign]

    # Advance past backoff -> real adapter accepts -> emits exactly one confirmation and clears state.
    mono["now"] += 600.0
    await tg.retry_held()
    assert gateway._request_service.get_held_guidance("corr_steer_c19") is None
    assert tg._refusal_state == {}
    assert tg._stuck_notified == set()
    assert len(emitted) == 2
    assert "has now reached your request." in emitted[-1].text.lower()

    # Stale id pruning: if a stuck-notified row is released out-of-band, retry_held() prunes it.
    tg._stuck_notified.add("corr_stale_gone")
    await tg.retry_held()
    assert "corr_stale_gone" not in tg._stuck_notified


def test_gateway_delivery_presentation_rejects_legacy_task_steering() -> None:
    """Feature 2: legacy TaskSteering envelopes are no longer supported by GatewayDeliveryPresentation."""

    from assistant_gateway.application.delivery_presentation import GatewayDeliveryPresentation
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import TaskSteering
    from custom_messages.enums import TaskSteeringType

    steering = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id="task_legacy",
        guidance_text="Legacy guidance",
    )
    assert GatewayDeliveryPresentation.supports_user_delivery(steering) is False
    envelope = MessageEnvelope(
        msg_content=steering,
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="gw", agent_signature=""),
        msg_meta=MessageMeta(),
    )
    with pytest.raises(ValueError, match="Unsupported gateway delivery content type: TaskSteering"):
        GatewayDeliveryPresentation.render_envelope(envelope)


def test_thread_guidance_validate_steer_payload_uses_shared_replied_message_codec() -> None:
    """Feature 3 / C05 / F4: pin literal wire output and refusal rules for gateway tasks.steer validation."""

    from assistant_gateway.application.thread_guidance import _validate_steer_payload
    from custom_messages.contracts.replied_message_v1 import RepliedMessage
    from custom_messages.contracts.task_v1 import TaskSteering
    from custom_messages.enums import TaskSteeringType

    replied = RepliedMessage(
        author="other",
        author_name="Bob   Jones",
        text="  Quoted report line  ",
        quoted_text="  report line  ",
        sent_at="2026-10-12T15:03:00.456789+02:00",
    )
    steering = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id="task_codec",
        guidance_text="Check this",
        replied_message=replied,
    )
    refusal, encoded = _validate_steer_payload(steering)
    assert refusal is None
    assert encoded == {
        "author": "other",
        "author_name": "Bob Jones",
        "text": "  Quoted report line  ",
        "quoted_text": "  report line  ",
        "sent_at": "2026-10-12T13:03:00.456Z",
        "shortened": False,
    }

    # Whitespace-only text and naive/date-only timestamps are accepted and normalized to literal wire values.
    for edge_replied, expected_wire in (
        (
            RepliedMessage(author="assistant", text="   "),
            {"author": "assistant", "text": "   ", "shortened": False},
        ),
        (
            RepliedMessage(author="assistant", text="t", sent_at="2026-10-12T13:03:00"),
            {"author": "assistant", "text": "t", "sent_at": "2026-10-12T13:03:00.000Z", "shortened": False},
        ),
        (
            RepliedMessage(author="assistant", text="t", sent_at="2026-10-12"),
            {"author": "assistant", "text": "t", "sent_at": "2026-10-12T00:00:00.000Z", "shortened": False},
        ),
    ):
        err, out = _validate_steer_payload(steering.model_copy(update={"replied_message": edge_replied}))
        assert err is None
        assert out == expected_wire

    # Unparseable, whitespace-only, or pre-1970 sent_at (outside protocol 1 common.schema.json#/$defs/timestamp
    # 1970-9999 UTC range) refuses locally instead of silently dropping sent_at or failing wire validation.
    for bad_ts in ("not-a-timestamp", "   ", "1960-01-01T00:00:00Z"):
        bad_replied = replied.model_copy(update={"sent_at": bad_ts})
        bad_steering = steering.model_copy(update={"replied_message": bad_replied})
        err, out = _validate_steer_payload(bad_steering)
        assert err == "The replied message timestamp could not be read, so this guidance was not sent."
        assert out is None

    # Unsupported author still refuses locally.
    bad_author = RepliedMessage.model_construct(author="invalid", text="hi")
    err, out = _validate_steer_payload(steering.model_copy(update={"replied_message": bad_author}))
    assert err == "The replied message author is not supported, so this guidance was not sent."
    assert out is None
