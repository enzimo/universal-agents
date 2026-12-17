"""Schedule tools and the scheduler loop.

The tools work on the schedules of the person the task works for, taken from
the task's gateway-signed context. Changes to schedules the runtime manages
are covered with real Cedar in tests/test_system_schedule_changes.py.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.conversation_store import ConversationStore
from custom_agents.schedule_store import AdvanceOutcome, ScheduleStore
from custom_agents.scheduled_runtime import (
    _idle_sleep_seconds,
    _schedule_claim_scope,
    scheduler_loop,
)
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    RequesterType,
    ScheduleManagementClass,
)
from custom_tools.providers import communication as communication_provider
from custom_tools.providers.schedules import (
    create_scheduled_job,
    disable_scheduled_job,
    list_scheduled_jobs,
    pause_scheduled_job,
    record_scheduled_run,
    remove_scheduled_job,
    resume_scheduled_job,
    update_scheduled_job,
)
from storage.config import resolve_storage_settings
from tests.change_approval_support import use_signed_contexts
from tests.pending_work_support import call_tool_on_agent_loop
from tests.task_work_support import set_agent_ref
from tests.tool_result_support import tool_json


@pytest.fixture(autouse=True)
def signed_contexts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trust the test gateway's signature on task contexts."""

    use_signed_contexts(monkeypatch)


def signed_gateway_context(canonical_user_id: str, **fields) -> GatewayContext:
    """A gateway context signed for the person, as the gateway sends it."""

    from tests.broker_access_support import signed_task_token

    return GatewayContext(
        canonical_user_id=canonical_user_id,
        task_context=signed_task_token(
            canonical_user_id, team_id="team_1", roles=("owner",)
        ),
        **fields,
    )


@pytest.fixture(autouse=True)
def configured_tool_registry():
    # These tests exercise real policy normalization. Compose the trusted
    # registry explicitly instead of relying on another test module's imports.
    import custom_tools.registry  # noqa: F401


class _FakeTaskManager:
    def __init__(self, db_path: str, task_info):
        from custom_agents.task_operation_runtime import TaskOperationRuntime

        self.operations_runtime = TaskOperationRuntime()
        self._db_path = db_path
        self.storage_settings = resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": db_path}},
            base_dir=str(Path(db_path).parent),
        )
        self.current_task_id = "task_current"
        self._task_info = task_info
        self.history_entries = []

    def get_task_info(self, task_id: str):
        if task_id != "task_current":
            return None
        return self._task_info

    def append_history_entry(self, task_id: str, summary: str, **kwargs):
        self.history_entries.append((task_id, summary, kwargs))


class _FakeWake:
    def __init__(self):
        self.was_set = False

    def set(self):
        self.was_set = True


class _FakeAgent:
    def __init__(self, db_path: str, canonical_user_id: str = "usr_sched_a"):
        header = MessageHeader(
            from_agent_id="gateway_queue",
            to_routing_path="manager_id",
            response_routing_key="gateway_queue",
            agent_signature="",
        )
        meta = MessageMeta(
            from_agent_name="user",
            conversation_id="conversation_id_sched",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=signed_gateway_context(
                canonical_user_id,
                user_id=canonical_user_id,
                session_key="session_sched",
                chat_id="chat_sched",
                channel_name="telegram",
                heartbeat_source_id="hb_source_sched",
            ),
        )
        self.task_manager = _FakeTaskManager(
            db_path,
            SimpleNamespace(
                header=header,
                meta=meta,
                task=Task(
                    task_id="task_current",
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Set a reminder",
                ),
            ),
        )
        if canonical_user_id and meta.gateway_context and meta.gateway_context.task_context is not None:
            from storage.change_ledger import ChangeRequestStore

            ChangeRequestStore(self.task_manager.storage_settings).open(
                team_id="team_1",
                request_id=meta.gateway_context.task_context.bound_to.request_id,
                person_id=canonical_user_id,
                now=datetime.now(timezone.utc),
                root_task_id="task_current",
            )
        from custom_agents.agent_runtime_state import (
            AgentPendingWorkState,
            AgentProtocol1Collaborators,
            AgentRuntimeHousekeepingState,
            AgentStoreRegistry,
            AgentTurnExecutionState,
            AgentWorkerPoolState,
        )

        # The tool calls below are the person's request's own turn.
        self.test_task_id = "task_current"
        self.stores = AgentStoreRegistry(
            schedule_store=ScheduleStore(db_path=db_path),
            conversation_store=ConversationStore(
                db_path=db_path, artifacts_dir=Path(db_path).parent / "conversation_artifacts"
            ),
        )
        self.pending_work = AgentPendingWorkState(scheduler_wake=_FakeWake())
        self.turn_execution = AgentTurnExecutionState()
        self.protocol1 = AgentProtocol1Collaborators()
        self.worker_pool_state = AgentWorkerPoolState()
        self.runtime_housekeeping = AgentRuntimeHousekeepingState()
        self.id = "manager_id"
        self.name = "manager"
        self.team_id = "team_1"
        self.named_agent_type = "SchedulerAgent"
        self.is_team_lead = False
        self.named_agent_type_queue_map = {"TeamArchitect": "team_1_TeamArchitect"}
        self.team_comms = SimpleNamespace(send_message=AsyncMock())
        # The per-call access hook is not part of these tests; the tools'
        # own owner checks are.
        self.authorization_config = {"enabled": False}
        self.logger = logging.getLogger("test.schedule_tools")


def test_agent_send_message_tool_is_deleted() -> None:
    """Raw send_message tool is deleted in Phase 4 Step 2 (A4) so models cannot forge runtime control/schedules."""

    assert not hasattr(communication_provider, "send_message")
    assert all(
        getattr(t, "__name__", "") != "send_message"
        for t in communication_provider.PROVIDER.tools
    )


class _LoopTaskManager:
    def __init__(self, *, can_start: bool):
        from custom_agents.task_operation_runtime import TaskOperationRuntime

        self.operations_runtime = TaskOperationRuntime()
        self._can_start = can_start

    def can_start_new_task(self):
        return self._can_start


class _LoopScheduleStore:
    def __init__(self, scheduled_message: ScheduledMessage | None = None):
        self.scheduled_message = scheduled_message
        self.claim_calls = 0
        self.updated_with = None
        self.released_with = None
        self.worker_records = SimpleNamespace(get_binding=lambda *args, **kwargs: None)

    def claim_next_due(self, **kwargs):
        self.claim_calls += 1
        self.claim_kwargs = kwargs
        if self.scheduled_message is None:
            return None
        return {
            "schedule_id": self.scheduled_message.schedule_id,
            "claim_token": "claim_token_1",
            "next_fire_at": self.scheduled_message.next_fire_at,
        }

    def get_all_enabled(self):
        return []

    def get_scheduled_message(self, schedule_id: str):
        if self.scheduled_message and self.scheduled_message.schedule_id == schedule_id:
            return self.scheduled_message
        return None

    def update_after_fire(self, schedule_id: str, **kwargs):
        self.updated_with = {"schedule_id": schedule_id, **kwargs}
        return AdvanceOutcome.ADVANCED

    def release_claim(self, schedule_id: str, **kwargs):
        self.released_with = {"schedule_id": schedule_id, **kwargs}
        return True

    def get_earliest_fire_time(self, **kwargs):
        self.earliest_kwargs = kwargs
        return None


class _LoopAgent:
    def __init__(
        self, *, can_start: bool, scheduled_message: ScheduledMessage | None = None
    ):
        import logging

        from custom_agents.task_queue_notifications import QueuePressureNotifications

        self.id = "manager_id"
        self.name = "manager"
        self.team_id = "team_1"
        self.named_agent_type = "SchedulerAgent"
        self.is_team_lead = True
        self.schedule_workers = {}
        self.is_executing = not can_start
        self.main_lane_busy = not can_start
        self.paused = False
        self.subtask_watchdog_interval_seconds = 1
        from custom_agents.agent_runtime_state import (
            AgentPendingWorkState,
            AgentProtocol1Collaborators,
            AgentRuntimeHousekeepingState,
            AgentStoreRegistry,
            AgentTurnExecutionState,
            AgentWorkerPoolState,
        )

        self.logger = logging.getLogger("test_scheduler_loop")
        self.should_exit = asyncio.Event()
        self.pending_work = AgentPendingWorkState(scheduler_wake=asyncio.Event())
        self.turn_execution = AgentTurnExecutionState()
        self.task_manager = _LoopTaskManager(can_start=can_start)
        self.stores = AgentStoreRegistry(schedule_store=_LoopScheduleStore(scheduled_message))
        # Mirrors UniversalAgent's private state; scheduler_loop runs the
        # lead's queue-pressure check on every pass before claiming work.
        self.protocol1 = AgentProtocol1Collaborators(
            queue_pressure_notifications=QueuePressureNotifications(),
        )
        self.worker_pool_state = AgentWorkerPoolState()
        self.runtime_housekeeping = AgentRuntimeHousekeepingState()
        self.enqueued = []

    def ensure_schedule_store(self):
        return self.stores.schedule_store

    def ensure_nats_transport_adapter(self):
        return SimpleNamespace(connected=False)

    async def refresh_self_agent_state(self):
        return None


def _patch_loop_agent_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _noop_watchdog(_agent):
        return None

    async def _record_enqueued(agent, schedule_id, scheduled_message, **_fire_details):
        agent.enqueued.append((schedule_id, scheduled_message.schedule_id))
        agent.should_exit.set()
        return True

    monkeypatch.setattr("custom_agents.subtask_watchdog_runtime._recover_stalled_subtasks", _noop_watchdog)
    monkeypatch.setattr("custom_agents.scheduled_runtime.enqueue_fired_scheduled_task", _record_enqueued)


def test_schedule_tools_create_pause_resume_disable_and_remove(tmp_path: Path):
    db_path = str(tmp_path / "task_history.db")
    agent = _FakeAgent(db_path)
    set_agent_ref(agent)

    created = tool_json(
        create_scheduled_job(
            instruction="Reply with the exact phrase scheduled tool ok.",
            schedule_name="tool schedule",
            interval_seconds=60,
        )
    )
    schedule_id = created["schedule_id"]
    assert created["schedule_name"] == "tool schedule"
    assert agent.pending_work.scheduler_wake.was_set is True

    listing = tool_json(list_scheduled_jobs())
    assert listing["returned"] == 1
    assert listing["schedules"][0]["schedule_id"] == schedule_id
    assert listing["schedules"][0]["schedule_name"] == "tool schedule"
    assert listing["schedules"][0]["notify_policy"] == "on_change"
    assert "schedule_memory" not in listing["schedules"][0]
    detail = tool_json(list_scheduled_jobs(schedule_id=schedule_id))["schedules"][0]["detail"]
    assert "usr_sched_a" in detail["text"]
    assert "tool schedule" in detail["text"]
    stored = agent.stores.schedule_store.get_scheduled_message(schedule_id)
    assert stored is not None
    assert stored.schedule_memory is not None
    assert stored.schedule_memory.policy.notify == "on_change"
    assert stored.schedule_memory.ledger.total_runs == 0
    assert stored.claim_team_id == "team_1"
    assert stored.claim_named_agent_type == "SchedulerAgent"
    assert stored.payload_meta is not None
    assert stored.payload_meta.conversation_id != "conversation_id_sched"
    assert stored.payload_meta.followup_to_task_id.startswith("sched_conv_seed_")
    seed_turn = agent.stores.conversation_store.get_turn_by_task_id(
        stored.payload_meta.followup_to_task_id
    )
    assert seed_turn is not None
    assert seed_turn["conversation_id"] == stored.payload_meta.conversation_id
    assert "Set a reminder" in seed_turn["problem_text"]
    assert agent.task_manager.history_entries[-1][0] == "task_current"
    assert "Created dedicated conversation" in agent.task_manager.history_entries[-1][1]

    # Each change sends the version it read and returns the next one.
    assert listing["schedules"][0]["record_digest"] == created["record_digest"]
    paused = tool_json(
        call_tool_on_agent_loop(agent, pause_scheduled_job, schedule_id, created["record_digest"], duration_minutes=30)
    )
    assert paused["schedule_id"] == schedule_id
    assert paused["paused"] is True

    resumed = tool_json(call_tool_on_agent_loop(agent, resume_scheduled_job, schedule_id, paused["record_digest"]))
    assert resumed["resumed"] is True

    disabled = tool_json(call_tool_on_agent_loop(agent, disable_scheduled_job, schedule_id, resumed["record_digest"]))
    assert disabled["disabled"] is True

    removed = tool_json(call_tool_on_agent_loop(agent, remove_scheduled_job, schedule_id, disabled["record_digest"]))
    assert removed["removed"] is True


def test_schedule_tools_hide_jobs_owned_by_another_canonical_user(tmp_path: Path):
    db_path = str(tmp_path / "task_history.db")
    owner_agent = _FakeAgent(db_path, canonical_user_id="usr_sched_a")
    set_agent_ref(owner_agent)

    created = tool_json(
        create_scheduled_job(
            instruction="Private schedule.",
            schedule_name="private schedule",
            interval_seconds=60,
        )
    )
    schedule_id = created["schedule_id"]

    other_agent = _FakeAgent(db_path, canonical_user_id="usr_sched_b")
    set_agent_ref(other_agent)

    listed = tool_json(list_scheduled_jobs())
    # Even with the owner's version, another person's schedule is not found.
    disabled = tool_json(disable_scheduled_job(schedule_id, created["record_digest"]))

    assert listed == {"total": 0, "returned": 0, "offset": 0, "next_offset": None, "schedules": []}
    assert disabled == {
        "schedule_id": schedule_id,
        "disabled": False,
        "error": "schedule not found",
    }
    assert (
        owner_agent.stores.schedule_store.get_scheduled_message(schedule_id).enabled is True
    )


def test_update_scheduled_job_mutates_fields_and_reports_to_manager(tmp_path: Path):
    db_path = str(tmp_path / "task_history.db")
    agent = _FakeAgent(db_path)
    set_agent_ref(agent)
    created = tool_json(
        create_scheduled_job(
            instruction="Original scheduled instruction.",
            schedule_name="original schedule",
            interval_seconds=60,
        )
    )
    schedule_id = created["schedule_id"]
    expires_at = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()

    updated = tool_json(
        call_tool_on_agent_loop(
            agent,
            update_scheduled_job,
            schedule_id,
            created["record_digest"],
            schedule_name="updated schedule",
            instruction="Updated scheduled instruction.",
            interval_seconds=120,
            repeat_count=3,
            expires_at_utc=expires_at,
            enabled="false",
        )
    )

    assert updated["updated"] is True
    assert updated["changes"]["interval_seconds"] == 120
    assert updated["changes"]["repeat_count"] == 3
    assert updated["changes"]["enabled"] is False
    assert updated["changes"]["expires_at_utc"] == expires_at
    assert updated["manager_report"]["reported"] is True
    stored = agent.stores.schedule_store.get_scheduled_message(schedule_id)
    assert stored is not None
    assert stored.schedule_name == "updated schedule"
    assert stored.payload.problem_statement == "Updated scheduled instruction."
    assert stored.interval_ms == 120000
    assert stored.cron_expression is None
    assert stored.repeat_count == 3
    assert stored.enabled is False
    assert stored.expires_at_utc == expires_at
    assert stored.schedule_memory is not None
    assert stored.schedule_memory.policy.notify == "on_change"

    agent.team_comms.send_message.assert_awaited()
    envelope = agent.team_comms.send_message.await_args.kwargs["message"]
    assert envelope.msg_meta.manager_escalation is not None
    assert envelope.msg_meta.manager_escalation.escalation_type == "manager_review"
    assert envelope.msg_meta.manager_escalation.source_schedule_id == schedule_id
    assert (
        agent.team_comms.send_message.await_args.kwargs["routing_key"]
        == "team_1_TeamArchitect"
    )


def test_record_scheduled_run_updates_bounded_memory_and_notification_decision(
    tmp_path: Path,
):
    db_path = str(tmp_path / "task_history.db")
    agent = _FakeAgent(db_path)
    set_agent_ref(agent)
    created = tool_json(
        create_scheduled_job(
            instruction="Check match state.",
            schedule_name="match monitor",
            interval_seconds=60,
            schedule_kind="live_sports_monitor",
            notify="on_change",
        )
    )
    schedule_id = created["schedule_id"]
    task_info = agent.task_manager._task_info
    task_info.meta.requester_type = RequesterType.TIMER_REQUESTER
    task_info.meta.gateway_context.scheduled_job_id = schedule_id

    no_change = tool_json(
        record_scheduled_run(
            outcome="no_change",
            state_summary="Score unchanged at 2-0.",
            domain_state_json='{"score":"2-0","period":"1H"}',
        )
    )
    assert no_change["recorded"] is True
    assert no_change["should_notify"] is False

    changed = tool_json(
        record_scheduled_run(
            outcome="changed",
            state_summary="Netherlands extended lead to 3-0.",
            domain_state_json='{"score":"3-0","period":"2H","last_event_id":"goal:gakpo:47"}',
            evidence_json='{"source":"official","observed_clock":"47"}',
        )
    )
    assert changed["should_notify"] is True
    stored = agent.stores.schedule_store.get_scheduled_message(schedule_id)
    assert stored is not None
    assert stored.schedule_memory is not None
    memory = stored.schedule_memory
    assert memory.ledger.total_runs == 2
    assert memory.ledger.consecutive_failures == 0
    assert len(memory.ledger.recent_runs) == 2
    assert memory.state.summary == "Netherlands extended lead to 3-0."
    assert memory.state.domain["score"] == "3-0"
    assert memory.state.domain["last_event_id"] == "goal:gakpo:47"


def test_scheduler_loop_updates_schedule_with_claim_token_after_acceptance(monkeypatch):
    _patch_loop_agent_runtime(monkeypatch)
    scheduled_message = ScheduledMessage(
        schedule_id="sched_loop",
        next_fire_at=(datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat(),
        payload=Task(
            task_id="task_loop",
            task_type=MessageMetaType.REQUEST,
            problem_statement="run",
        ),
        interval_ms=1000,
    )
    agent = _LoopAgent(can_start=True, scheduled_message=scheduled_message)

    asyncio.run(scheduler_loop(agent))

    assert agent.stores.schedule_store.claim_calls == 1
    assert agent.enqueued == [("sched_loop", "sched_loop")]
    assert agent.stores.schedule_store.updated_with == {
        "schedule_id": "sched_loop",
        "claim_token": "claim_token_1",
        "claimer_agent_id": "manager_id",
        "due_at": scheduled_message.next_fire_at,
    }


def test_the_lead_claims_parallel_schedules_while_ordinary_work_holds_the_main_lane(monkeypatch):
    """Owner, 2026-10-29: a schedule set up in a parallel thread runs independently of other work.

    Before, no schedule was claimed while the main lane was busy, so its runs
    started late. A worker has no parallel lanes and still waits.
    """
    _patch_loop_agent_runtime(monkeypatch)

    scheduled_message = ScheduledMessage(
        schedule_id="sched_parallel",
        next_fire_at=(datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat(),
        payload=Task(task_id="task_parallel", task_type=MessageMetaType.REQUEST, problem_statement="run"),
        interval_ms=1000,
    )
    lead = _LoopAgent(can_start=False, scheduled_message=scheduled_message)
    lead.task_manager.parallel_lanes_enabled = True

    # Bounded: without the claim the loop would sleep and never fire.
    asyncio.run(asyncio.wait_for(scheduler_loop(lead), timeout=10))

    assert lead.stores.schedule_store.claim_kwargs["parallel_thread"] is True
    assert lead.enqueued == [("sched_parallel", "sched_parallel")]
    assert asyncio.run(_schedule_claim_scope(_LoopAgent(can_start=False))) == (False, False), "a busy worker"
    assert asyncio.run(_schedule_claim_scope(_LoopAgent(can_start=True))) == (True, False)
    asyncio.run(_idle_sleep_seconds(lead, True, parallel_only=True))
    assert lead.stores.schedule_store.earliest_kwargs == {"parallel_thread": True}, (
        "an ordinary schedule already due must not wake the loop every second"
    )


def _setup_permitted_schedule(
    monkeypatch: pytest.MonkeyPatch,
    task_manager: TaskManager,
    schedule: ScheduledMessage,
    *,
    owner_id: str | None = None,
) -> tuple[ScheduleStore, str | None]:
    """Store ``schedule``, bind the test protocol 1 scheduler, and issue its permit or claim it."""

    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
    from storage.access_repository import AccessRepository
    from tests.broker_access_support import broker_person_ref
    from tests.scheduled_run_support import bind_test_scheduler

    store = ScheduleStore(storage_settings=task_manager.storage_settings, default_cron_timezone="UTC")
    if owner_id is not None:
        AccessRepository(task_manager.storage_settings).record_person(
            TeamPersonV1(
                person_ref=broker_person_ref(owner_id),
                team_id="team_1",
                person_id=owner_id,
                standing=PersonStanding.ACTIVE,
                roles=("admin",),
                changed_at_utc=datetime.now(timezone.utc),
            )
        )
    store.add(
        schedule,
        claim_team_id="team_1",
        claim_named_agent_type="TeamArchitect",
        owner_vouched=owner_id is not None,
    )
    sched = bind_test_scheduler(
        monkeypatch, store=store, team_id="team_1", storage_settings=task_manager.storage_settings
    )
    sched.scheduler.renew_permits()
    claim_token = None
    if store.run_permit(schedule.schedule_id) is None:
        claimed = store.claim_next_due(
            claimer_agent_id="manager_id", claimer_named_agent_type="TeamArchitect", claimer_team_id="team_1"
        )
        assert claimed is not None
        claim_token = claimed["claim_token"]
    return store, claim_token


def test_notify_user_records_run_notes_only_on_a_schedule_the_task_may_record(tmp_path: Path):
    """notify_user wrote notes on whatever schedule the task's metadata named, unlike record_scheduled_run."""
    from custom_tools.providers.communication import (
        _record_schedule_notification_if_active,
    )

    db_path = str(tmp_path / "task_history.db")
    owner = _FakeAgent(db_path)
    set_agent_ref(owner)
    schedule_id = tool_json(
        create_scheduled_job(instruction="Check match state.", schedule_name="match monitor", interval_seconds=60)
    )["schedule_id"]
    someone_else = _FakeAgent(db_path, canonical_user_id="usr_sched_b")
    someone_else.task_manager._task_info.meta.gateway_context.scheduled_job_id = schedule_id
    set_agent_ref(someone_else)

    refused = _record_schedule_notification_if_active(someone_else, message="Hello", notification_id="note_1", reason="")

    assert refused == {"recorded": False, "reason": "schedule_not_recordable", "schedule_id": schedule_id}
    assert someone_else.stores.schedule_store.get_scheduled_message(schedule_id).schedule_memory.ledger.total_notifications == 0

    owner.task_manager._task_info.meta.gateway_context.scheduled_job_id = schedule_id
    set_agent_ref(owner)
    recorded = _record_schedule_notification_if_active(owner, message="Hello", notification_id="note_2", reason="")

    assert recorded == {"recorded": True, "schedule_id": schedule_id}
    memory = owner.stores.schedule_store.get_scheduled_message(schedule_id).schedule_memory
    assert memory.ledger.total_notifications == 1


def test_permit_backed_scheduled_run_creates_unvouched_schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """C28 + C29: a permit-backed scheduled run can call create_scheduled_job and installs an unvouched schedule."""
    from custom_messages.contracts.access_v2 import (
        PersonStanding,
        ScheduleRunIdentityV1,
        TeamPersonV1,
    )
    from custom_transport.protocol1.authority_tokens import schedule_permit_token
    from storage.access_repository import AccessRepository
    from tests.broker_access_support import broker_person_ref, broker_scheduler_identity
    from tests.scheduled_run_support import bind_test_scheduler

    db_path = str(tmp_path / "permit_create.db")
    agent = _FakeAgent(db_path)
    set_agent_ref(agent)
    now = datetime.now(timezone.utc)
    AccessRepository(agent.task_manager.storage_settings).replace_people(
        "team_1",
        [
            TeamPersonV1(
                person_ref=broker_person_ref("usr_sched_a"),
                team_id="team_1",
                person_id="usr_sched_a",
                standing=PersonStanding.ACTIVE,
                roles=("owner",),
                changed_at_utc=now,
            )
        ],
        at=now,
    )
    bound = bind_test_scheduler(
        monkeypatch,
        store=agent.stores.schedule_store,
        team_id="team_1",
        storage_settings=agent.task_manager.storage_settings,
    )
    src_id = tool_json(create_scheduled_job(instruction="Daily check", interval_seconds=3600))["schedule_id"]
    assert agent.stores.schedule_store.is_owner_vouched(src_id) is True

    # Simulate a permit-backed run of src_id: task_context=None, schedule_run.permit carries the standing permit.
    gc = agent.task_manager._task_info.meta.gateway_context
    permit = schedule_permit_token(
        broker_scheduler_identity("team_1"),
        team="team_1",
        schedule_id=src_id,
        person_ref=broker_person_ref("usr_sched_a"),
        issued=now,
    )
    gc.task_context = None
    gc.schedule_run = ScheduleRunIdentityV1(
        permit=permit,
        context_id="schedule_run_c28",
        conversation_id="conversation_id_sched",
        started_at_utc=now,
    )
    from tests.scheduled_run_support import seed_test_permit_run

    seed_test_permit_run(
        agent.stores.schedule_store,
        team_id="team_1",
        schedule_id=src_id,
        task_id="task_run_c28",
        request_id="schedule_run_c28",
        agent_id=agent.id,
        person_id="usr_sched_a",
        now=now,
    )

    child = tool_json(create_scheduled_job(instruction="Follow up next week", delay_seconds=600))
    assert "schedule_id" in child
    assert child["owner_vouched"] is False
    assert "not vouched" in child["notice"]
    child_id = child["schedule_id"]
    assert agent.stores.schedule_store.is_owner_vouched(child_id) is False
    from access_control.authority_verifier import AuthorityTokenVerifier
    from access_control.task_identity import ScheduleRunLookup, resolve_task_identity
    from custom_messages.wire.authority_bindings import SCHEDULE_UNVOUCHED_PERMIT_PREFIX
    from tests.broker_access_support import broker_trust_store

    child_permit = agent.stores.schedule_store.run_permit(child_id)
    assert child_permit is not None
    assert child_permit.bound_to.id == f"{SCHEDULE_UNVOUCHED_PERMIT_PREFIX}{child_id}"
    resolved_child = resolve_task_identity(
        verifier=AuthorityTokenVerifier(broker_trust_store(), people=AccessRepository(agent.task_manager.storage_settings)),
        team_id="team_1",
        task_context=None,
        schedule_run=ScheduleRunIdentityV1(
            permit=child_permit,
            context_id="schedule_run_c49_child",
            conversation_id="conversation_id_sched",
            started_at_utc=now,
        ),
        schedule_runs=ScheduleRunLookup.from_storage(agent.task_manager.storage_settings),
        now=now,
    )
    assert resolved_child.person_id == "usr_sched_a"
    assert resolved_child.person_roles == ()
    assert bound.scheduler.issue_permit_for_schedule(child_id) is True
    assert agent.stores.schedule_store.run_permit(child_id).bound_to.id == f"{SCHEDULE_UNVOUCHED_PERMIT_PREFIX}{child_id}"


@pytest.mark.asyncio
async def test_turn_action_install_refusal_logs_actual_outcome(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    """C30 + F5 (FA-3): non-id_in_use refusals raise a terminal TurnActionRefused and log their outcome."""
    from custom_agents.schedule_installation import (
        ScheduleActionInstallRefused,
        create_schedule_from_turn_action,
    )
    from custom_agents.turn_action_refusal import TurnActionRefused

    db_path = str(tmp_path / "turn_action_refusal.db")
    agent = _FakeAgent(db_path)
    agent.logger = logging.getLogger("test.turn_action_refusal")
    set_agent_ref(agent)
    source_meta = agent.task_manager._task_info.meta
    source_header = agent.task_manager._task_info.header

    bad_cron = ScheduledMessage(
        schedule_id="sched_bad_cron",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Bad cron reminder."),
        cron_expression="not a valid cron",
        cron_timezone="UTC",
        next_fire_at="2030-01-01T00:00:00+00:00",
    )
    with caplog.at_level(logging.WARNING, logger="test.turn_action_refusal"):
        with pytest.raises(ScheduleActionInstallRefused) as exc_info:
            await create_schedule_from_turn_action(
                agent,
                bad_cron,
                msg_header=source_header,
                msg_meta=source_meta,
            )
    assert isinstance(exc_info.value, TurnActionRefused)
    assert exc_info.value.outcome == "invalid_request"
    assert exc_info.value.schedule_id == "sched_bad_cron"
    assert agent.stores.schedule_store.get_scheduled_message("sched_bad_cron") is None
    assert "event=schedule_action_install_refused" in caplog.text
    assert "outcome=invalid_request" in caplog.text
    assert "belongs to someone else" not in caplog.text

    # Contrast: an id_in_use collision with another person's schedule still returns cleanly and logs id_in_use.
    other_agent = _FakeAgent(db_path, canonical_user_id="usr_sched_b")
    set_agent_ref(other_agent)
    other_sched = ScheduledMessage(
        schedule_id="sched_taken_by_b",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Owner B's reminder."),
        interval_ms=60_000,
    )
    await create_schedule_from_turn_action(
        other_agent,
        other_sched,
        msg_header=other_agent.task_manager._task_info.header,
        msg_meta=other_agent.task_manager._task_info.meta,
    )
    assert other_agent.stores.schedule_store.get_scheduled_message("sched_taken_by_b") is not None

    caplog.clear()
    set_agent_ref(agent)
    collision = ScheduledMessage(
        schedule_id="sched_taken_by_b",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Owner A colliding."),
        interval_ms=60_000,
    )
    with caplog.at_level(logging.WARNING, logger="test.turn_action_refusal"):
        await create_schedule_from_turn_action(
            agent,
            collision,
            msg_header=source_header,
            msg_meta=source_meta,
        )
    assert "event=schedule_action_id_in_use" in caplog.text
    assert "belongs to someone else" in caplog.text


@pytest.mark.asyncio
async def test_turn_action_outbox_marks_schedule_install_refusal_failed_terminal_f5(tmp_path: Path):
    """F5 (FA-3): ScheduleActionInstallRefused drives the outbox straight to failed_terminal and notifies the task."""
    from types import SimpleNamespace
    from typing import Any

    from custom_agents.schedule_installation import ScheduleActionInstallRefused
    from custom_agents.turn_action_outbox_runtime import _schedule_turn_action_recovery

    marked_records: list[tuple[str, dict[str, Any]]] = []
    marked_batches: list[tuple[str, str]] = []
    history_entries: list[tuple[str, str, dict[str, Any]]] = []

    class _Ops:
        async def run(self, fn, *args, **kwargs):
            return fn(*args, **kwargs)

    record = SimpleNamespace(
        action_id="act_sched_1",
        batch_id="batch_sched_1",
        source_task_id="task_sched_1",
        action_index=0,
        action_type="schedule_message",
        phase="local_commit",
        attempt_count=1,
        recoverability="automatic_retry",
        target_route=None,
        message_id=None,
        side_effects={},
    )
    task_manager = SimpleNamespace(operations_runtime=_Ops(), append_history_entry=lambda tid, summary, **kw: history_entries.append((tid, summary, kw)), runtime_operations_coordinator=SimpleNamespace(get_turn_action_record=lambda aid: record if aid == "act_sched_1" else None, block_turn_actions_after=lambda batch_id, idx, reason="": None, mark_turn_action_record=lambda aid, **kw: marked_records.append((aid, kw)), mark_turn_action_batch_status=lambda bid, status, **kw: marked_batches.append((bid, status))))
    fake_self = SimpleNamespace(
        id="lead_1",
        name="TeamLead",
        task_manager=task_manager,
        logger=logging.getLogger("test.outbox_refusal"),
        _turn_action_outbox_int=lambda _k, default: default,
    )
    refusal = ScheduleActionInstallRefused("invalid_request", "sched_bad", "Invalid cron expression.")
    with pytest.raises(ScheduleActionInstallRefused):
        await _schedule_turn_action_recovery(
            fake_self,
            batch_id="batch_sched_1",
            action_id="act_sched_1",
            exc=refusal,
        )
    assert any(kw.get("status") == "failed_terminal" and kw.get("recoverability") == "terminal" for _, kw in marked_records)
    assert ("batch_sched_1", "failed") in marked_batches
    assert any(tid == "task_sched_1" and "refused for good" in summary for tid, summary, _ in history_entries)


@pytest.mark.asyncio
async def test_schedule_install_client_resends_same_request_id_and_rereads_store_f5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F5 (FA-4/CR-3): stable request_id, single resend on timeout/unavailable, store confirmation, and sync deadline."""
    import asyncio
    import threading
    from datetime import timedelta

    import custom_agents.schedule_install_client as install_client
    from assistant_gateway.application.team_commands import TeamServicesUnavailable
    from custom_agents.schedule_install_client import (
        extract_task_authority_token,
        install_schedule_via_team_services,
        install_schedule_via_team_services_sync,
    )
    from custom_transport.protocol1.live import NO_ANSWER_IN_TIME, ServiceUnavailable

    db_path = str(tmp_path / "install_retry.db")
    agent = _FakeAgent(db_path)
    token = extract_task_authority_token(agent.task_manager._task_info.meta)
    sched = ScheduledMessage(
        schedule_id="sched_retry_1",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Check status daily."),
        payload_meta=agent.task_manager._task_info.meta.model_copy(deep=True),
        interval_ms=3_600_000,
        claim_team_id="team_1",
    )

    # 1. First attempt times out -> resends once with the exact same request_id and succeeds.
    seen_request_ids: list[str] = []

    async def _flaky_ask(_agent, kind, body, *, authority=None, timeout=None):
        assert kind == "schedules.install"
        seen_request_ids.append(body["request_id"])
        if len(seen_request_ids) == 1:
            raise ServiceUnavailable(kind, "svc.team", NO_ANSWER_IN_TIME)
        return {
            "outcome": "ok",
            "state": "installed",
            "schedule_id": body["schedule_id"],
            "version": {"seen_version": "v1", "timing_revision": 0},
        }

    monkeypatch.setattr(install_client, "ask_team", _flaky_ask)
    reply = await install_schedule_via_team_services(
        agent, sched, mode="create", authority_token=token, timeout=2.0
    )
    assert reply["outcome"] == "ok"
    assert len(seen_request_ids) == 2
    assert seen_request_ids[0] == seen_request_ids[1]
    assert seen_request_ids[0].startswith("sched_install_")

    # 2. Both attempts fail with TeamServicesUnavailable AFTER commit -> re-reads store and confirms.
    committed_sched = sched.model_copy(deep=True)
    committed_sched.schedule_id = "sched_committed_lost_reply"
    committed_sched.next_fire_at = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    seen_lost: list[str] = []

    async def _lost_reply_after_commit(_agent, kind, body, *, authority=None, timeout=None):
        seen_lost.append(body["request_id"])
        if len(seen_lost) == 1:
            agent.stores.schedule_store.add(committed_sched, claim_team_id="team_1", owner_vouched=True)
        raise TeamServicesUnavailable("Reply lost after commit.")

    monkeypatch.setattr(install_client, "ask_team", _lost_reply_after_commit)
    confirmed = await install_schedule_via_team_services(
        agent, committed_sched, mode="create", authority_token=token, timeout=2.0
    )
    assert confirmed["outcome"] == "ok"
    assert confirmed["schedule_id"] == "sched_committed_lost_reply"
    assert confirmed["owner_vouched"] is True
    assert len(seen_lost) == 2 and seen_lost[0] == seen_lost[1]

    # 3. Both attempts fail and nothing was committed -> raises the error.
    absent_sched = sched.model_copy(deep=True)
    absent_sched.schedule_id = "sched_never_saved"

    async def _always_unavailable(_agent, kind, body, *, authority=None, timeout=None):
        raise ServiceUnavailable(kind, "svc.team", NO_ANSWER_IN_TIME)

    monkeypatch.setattr(install_client, "ask_team", _always_unavailable)
    with pytest.raises(ServiceUnavailable):
        await install_schedule_via_team_services(
            agent, absent_sched, mode="create", authority_token=token, timeout=1.0
        )

    # 4. Sync wrapper enforces one overall deadline and cancels the submitted coroutine on timeout (CR-3).
    cancelled_event = threading.Event()
    bg_loop = asyncio.new_event_loop()
    bg_thread = threading.Thread(target=bg_loop.run_forever, daemon=True)
    bg_thread.start()
    try:
        async def _hang_forever(_agent, kind, body, *, authority=None, timeout=None):
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancelled_event.set()
                raise

        monkeypatch.setattr(install_client, "ask_team", _hang_forever)
        agent.turn_execution.runtime_loop = bg_loop
        slow_sched = sched.model_copy(deep=True)
        slow_sched.schedule_id = "sched_sync_timeout"
        started = asyncio.get_running_loop().time()
        with pytest.raises(TimeoutError):
            await asyncio.to_thread(
                install_schedule_via_team_services_sync,
                agent,
                slow_sched,
                mode="create",
                authority_token=token,
                timeout=0.25,
            )
        elapsed = asyncio.get_running_loop().time() - started
        assert elapsed < 1.5, f"expected single overall deadline ~0.25s, took {elapsed:.2f}s"
        assert cancelled_event.wait(timeout=1.0), "timed-out install coroutine must be cancelled"
    finally:
        agent.turn_execution.runtime_loop = None
        bg_loop.call_soon_threadsafe(bg_loop.stop)
        bg_thread.join(timeout=2.0)
        bg_loop.close()


@pytest.mark.asyncio
async def test_schedule_install_client_separate_installs_get_distinct_request_ids_c51(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """C51: separate installs with the same schedule_id get fresh request_ids while outbox retries keep theirs."""
    import custom_agents.schedule_install_client as install_client
    from access_control.people_directory import PeopleDirectory
    from custom_agents.schedule_install_client import (
        extract_task_authority_token,
        install_schedule_via_team_services,
    )
    from custom_agents.schedule_installation import (
        create_schedule_from_turn_action,
        turn_action_install_request_id,
    )
    from custom_agents.schedule_store import schedule_record_digest
    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
    from team_services.schedules import ScheduleOperations
    from tests.people_directory_support import access_store_at
    from tests.team_services_support import checked_reply, stand_in_frame

    db_path = str(tmp_path / "c51_installs.db")
    agent = _FakeAgent(db_path)
    token = extract_task_authority_token(agent.task_manager._task_info.meta)
    person_ref = str(token["person"])
    now = datetime.now(timezone.utc)

    access = access_store_at(tmp_path / "access")
    access.record_person(
        TeamPersonV1(
            team_id="team_1",
            person_id="alice",
            person_ref=person_ref,
            standing=PersonStanding.ACTIVE,
            roles=("member",),
            changed_at_utc=now,
        )
    )
    from tests.scheduled_run_support import seed_test_task_custody

    operations = ScheduleOperations(
        agent.stores.schedule_store,
        PeopleDirectory(access, "team_1"),
        None,
        lambda _person: True,
        lambda: datetime.now(timezone.utc),
        logging.getLogger("test.c51_installs"),
    )
    assert operations._custody_repository is not None
    seed_test_task_custody(
        operations._custody_repository,
        team_id="team_1",
        task_id=str(token["bound_to"]["id"]),
        holder_agent_id="lead_1",
        person_ref=person_ref,
        request_id=str(token["bound_to"]["id"]),
    )

    sent_request_ids: list[str] = []

    async def _real_team_services(_agent, kind, body, *, authority=None, timeout=None):
        assert kind == "schedules.install"
        sent_request_ids.append(body["request_id"])
        frame = stand_in_frame(
            "team_1",
            kind,
            body,
            person_ref=person_ref,
            request_id=str(token["bound_to"]["id"]),
            sender_roles=frozenset({"lead_host"}),
            binding="root_task",
        )
        frame.frame.issuer.agent = "lead_1"
        frame.authority.token.schedule_id = None
        return checked_reply(kind, operations.answer(frame))

    monkeypatch.setattr(install_client, "ask_team", _real_team_services)

    def _build_sched(schedule_id: str, instruction: str) -> ScheduledMessage:
        return ScheduledMessage(
            schedule_id=schedule_id,
            management_class=ScheduleManagementClass.USER,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement=instruction),
            payload_meta=agent.task_manager._task_info.meta.model_copy(deep=True),
            interval_ms=3_600_000,
            claim_team_id="team_1",
        )

    # 1. Delete + re-create with the exact same schedule_id and definition within the 7-day retention window.
    sched_recreate = _build_sched("objwork_sched_1", "Run objective work session A.")
    first = await install_schedule_via_team_services(agent, sched_recreate, mode="create", authority_token=token)
    assert first["state"] == "installed"
    assert agent.stores.schedule_store.get_scheduled_message("objwork_sched_1") is not None

    assert agent.stores.schedule_store.remove("objwork_sched_1") is True
    assert agent.stores.schedule_store.get_scheduled_message("objwork_sched_1") is None

    second = await install_schedule_via_team_services(agent, sched_recreate, mode="create", authority_token=token)
    assert second["state"] == "installed"
    assert sent_request_ids[0] != sent_request_ids[1]
    recreated = agent.stores.schedule_store.get_scheduled_message("objwork_sched_1")
    assert recreated is not None
    assert recreated.payload.problem_statement == "Run objective work session A."

    # 2. Replace A -> B -> A -> B inside the 7-day retention window must actually write B on the third replace.
    sched_b = _build_sched("objwork_sched_1", "Run objective work session B.")
    sched_a = _build_sched("objwork_sched_1", "Run objective work session A.")

    saved_1 = agent.stores.schedule_store.get_scheduled_message("objwork_sched_1")
    assert saved_1 is not None
    r1 = await install_schedule_via_team_services(
        agent, sched_b, mode="replace", authority_token=token, seen_version=schedule_record_digest(saved_1)
    )
    assert r1["state"] == "replaced"

    saved_2 = agent.stores.schedule_store.get_scheduled_message("objwork_sched_1")
    assert saved_2 is not None and saved_2.payload.problem_statement == "Run objective work session B."
    r2 = await install_schedule_via_team_services(
        agent, sched_a, mode="replace", authority_token=token, seen_version=schedule_record_digest(saved_2)
    )
    assert r2["state"] == "replaced"

    saved_3 = agent.stores.schedule_store.get_scheduled_message("objwork_sched_1")
    assert saved_3 is not None and saved_3.payload.problem_statement == "Run objective work session A."
    r3 = await install_schedule_via_team_services(
        agent, sched_b, mode="replace", authority_token=token, seen_version=schedule_record_digest(saved_3)
    )
    assert r3["state"] == "replaced"
    saved_4 = agent.stores.schedule_store.get_scheduled_message("objwork_sched_1")
    assert saved_4 is not None
    assert saved_4.payload.problem_statement == "Run objective work session B."
    assert len(set(sent_request_ids)) == len(sent_request_ids)

    # 3. A refusal stored in protocol1_operation_outcomes does not poison a later create after the owner is active.
    access.record_person(
        TeamPersonV1(
            team_id="team_1",
            person_id="alice",
            person_ref=person_ref,
            standing=PersonStanding.DISABLED,
            roles=(),
            changed_at_utc=datetime.now(timezone.utc),
        )
    )
    sched_after_refusal = _build_sched("sched_retry_after_refusal", "Check after reactivation.")
    with pytest.raises(PermissionError):
        await install_schedule_via_team_services(agent, sched_after_refusal, mode="create", authority_token=token)
    assert agent.stores.schedule_store.get_scheduled_message("sched_retry_after_refusal") is None

    access.record_person(
        TeamPersonV1(
            team_id="team_1",
            person_id="alice",
            person_ref=person_ref,
            standing=PersonStanding.ACTIVE,
            roles=("member",),
            changed_at_utc=datetime.now(timezone.utc),
        )
    )
    recovered = await install_schedule_via_team_services(
        agent, sched_after_refusal, mode="create", authority_token=token
    )
    assert recovered["state"] == "installed"
    assert agent.stores.schedule_store.get_scheduled_message("sched_retry_after_refusal") is not None

    # 4. Turn-action outbox passes a request_id tied to its durable action_id so retries share one id across restarts.
    outbox_req_1 = turn_action_install_request_id("turn_batch_abc123def456_action_0")
    outbox_req_2 = turn_action_install_request_id("turn_batch_999888777666_action_0")
    assert outbox_req_1 == turn_action_install_request_id("turn_batch_abc123def456_action_0")
    assert outbox_req_1 != outbox_req_2

    sched_outbox = _build_sched("sched_outbox_1", "Remind me at 5pm.")
    before_count = len(sent_request_ids)
    await create_schedule_from_turn_action(
        agent,
        sched_outbox,
        msg_meta=agent.task_manager._task_info.meta,
        request_id=outbox_req_1,
    )
    await create_schedule_from_turn_action(
        agent,
        sched_outbox,
        msg_meta=agent.task_manager._task_info.meta,
        request_id=outbox_req_1,
    )
    assert sent_request_ids[before_count:] == [outbox_req_1, outbox_req_1]
    assert agent.stores.schedule_store.get_scheduled_message("sched_outbox_1") is not None
