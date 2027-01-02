"""A worker that loses its launch lease hands work back to the lead and exits."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import custom_agents.lease_loss_wind_down as wind_down
from custom_agents import paused_wait_resume
from runtime_settings import timed_wait_rules as timed_waits_rules
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStrandsRuntimeState,
    AgentWorkerPoolState,
)
from custom_agents.control_runtime import (
    handle_interrupted_turn,
)
from custom_agents.protocol1_delegation import DecodedTaskHandback
from custom_agents.task_human_interaction_blockers import (
    get_human_interaction_blocker,
    mark_answer_held,
    record_human_interaction_blocker,
)
from runtime_settings.task_blocker_rules import answer_held, is_timed_wait_blocker
from custom_agents.task_manager import TaskManager
from runtime_settings.timed_wait_rules import WAIT_TOOL_NAME, timed_wait_record
from custom_agents.worker_handback_runtime import handle_protocol1_task_handback
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.runtime_snapshot_v3 import TurnActionOutboxRecord
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handback_v1 import (
    WorkerLeaseLossEvidenceV1,
    handback_identity,
    parse_handback_wire_reason,
)
from custom_messages.enums import MessageMetaType, ProgressState
from storage.protocol1_durable_types import DeliveryRefused
from storage.config import resolve_storage_settings
from storage.worker_handback_repository import WorkerHandbackRepository
from tests.task_work_support import TurnHost, register_turn, set_agent_ref

NOW = lambda: datetime.now(timezone.utc).isoformat()  # noqa: E731


class _HandbackBridge:
    """In-memory protocol 1 bridge recording signed ``task.handback`` sends (Step 7b, A3)."""

    def __init__(self, failures: int = 0) -> None:
        self.sent: list[dict[str, object]] = []
        self.failures = failures
        self.pool_stops = 0

    async def send_task_handback(self, **kwargs):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("nats unavailable")
        self.sent.append(dict(kwargs))
        return SimpleNamespace(published=True, status="published")

    async def stop_pool_receiver(self) -> bool:
        self.pool_stops += 1
        return True

    def handbacks(self) -> list[dict[str, object]]:
        return list(self.sent)


class _Comms:
    def __init__(self) -> None:
        self.sent: list[tuple[str, MessageEnvelope]] = []

    async def send_message(self, *, message, routing_key):
        self.sent.append((routing_key, message))


class _Adapter:
    def __init__(self) -> None:
        self.roles: list[str] = []

    async def unsubscribe_consumer_role(self, role: str) -> int:
        self.roles.append(role)
        return 1


@pytest.fixture
def manager(tmp_path):
    manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    manager.set_owner_identity("worker_1", "Worker", "team", "WebResearchAgent")
    return manager


@pytest.fixture(autouse=True)
def fast_wind_down(monkeypatch):
    monkeypatch.setattr(wind_down, "WIND_DOWN_POLL_SECONDS", 0.01)
    monkeypatch.setattr(wind_down, "HANDBACK_PUBLISH_RETRY_SECONDS", 0.01)


def _worker(manager, *, inbox=None, wait_seconds=1800.0, monkeypatch=None):
    bridge = _HandbackBridge()
    agent = TurnHost(
        id="worker_1",
        name="Worker",
        team_id="team",
        named_agent_type="WebResearchAgent",
        named_agent_type_queue_map={"TeamArchitect": "team_TeamArchitect"},
        known_agents=SimpleNamespace(
            agent_map={"lead": SimpleNamespace(
                is_team_lead=True,
                named_agent_type="TeamArchitect",
                protocol1=AgentProtocol1Collaborators(),
                worker_pool_state=AgentWorkerPoolState(),
                runtime_housekeeping=AgentRuntimeHousekeepingState(),
            )}
        ),
        task_manager=manager,
        team_comms=_Comms(),
        protocol1=AgentProtocol1Collaborators(
            work_bridge=bridge,
            lease_loss_wind_down=None,
            worker_launch=SimpleNamespace(
            launch_id="launch_1",
            lease_expires_at_utc=datetime.now(timezone.utc) - timedelta(seconds=5),
        ),
        ),
        deferred_inbox=inbox,
        logger=logging.getLogger("test.wind_down"),
        runtime_housekeeping=AgentRuntimeHousekeepingState(
            stop_reasons_by_task_id={},
            stop_reply_owner_counts={},
        ),
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(owned_tasks=set()),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=None),
        send_task_error_response=AsyncMock(),
        exited=False,
    )
    adapter = _Adapter()
    agent.adapter = adapter
    agent.ensure_nats_transport_adapter = lambda: adapter

    async def exit_agent():
        agent.exited = True
        agent.should_exit.set()

    agent.exit_agent = exit_agent
    if monkeypatch is not None:
        monkeypatch.setattr(
            wind_down,
            "_worker_limits",
            lambda _agent: SimpleNamespace(lease_loss_wait_timeout_seconds=wait_seconds),
        )
    return agent


def _add(manager, task_id, state=None):
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=f"Do {task_id}",
    )
    manager.add_task(
        task,
        MessageHeader(from_agent_id="lead", response_routing_key="lead"),
        MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="alice",
                session_key="session_alice",
                scheduled_job_id="sched_1" if task_id == "running" else None,
            )
        ),
        owner_person_id="alice",
        protocol1_custody=True,
    )
    info = manager.get_task_info(task_id)
    if info is not None and state is not None:
        info.custody_token = 1
    if state is not None:
        manager.update_main_task_state(task_id, state, NOW())
    return task


def _request_envelope(task_id: str) -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="new work",
        ),
        msg_header=MessageHeader(from_agent_id="someone", to_routing_path="worker_1"),
        msg_meta=MessageMeta(),
    )


def _wind_down_state(**fields) -> wind_down.LeaseLossWindDown:
    return wind_down.LeaseLossWindDown(
        evidence=WorkerLeaseLossEvidenceV1(
            lease_lost_at_utc=datetime.now(timezone.utc), reason="stale_launch_lease"
        ),
        deadline=datetime.now(timezone.utc) + timedelta(minutes=30),
        **fields,
    )


async def _wait_for_exit(agent):
    # Only a wind-down that hangs reaches this limit: its own waits are 30 minutes or 0.05 seconds.
    # A few seconds were too short on a CI host that was building an image at the same time.
    await asyncio.wait_for(agent.protocol1.lease_loss_wind_down.task, timeout=60.0)


# --- contract ---------------------------------------------------------------


# --- worker wind-down -------------------------------------------------------


@pytest.mark.asyncio
async def test_wind_down_hands_back_running_and_unstarted_work_then_exits(
    manager, monkeypatch
):
    _add(manager, "running", ProgressState.IN_PROGRESS)
    _add(manager, "queued")
    manager.execution_state.turn_action_outbox["act_1"] = TurnActionOutboxRecord(
        action_id="act_1",
        batch_id="batch_1",
        source_task_id="running",
        action_index=0,
        action_type="notify_user",
        payload_json={"message": "Sent the weekly summary."},
        status="dispatched",
    )
    cancel_spy = AsyncMock()
    monkeypatch.setattr("custom_agents.control_runtime.cancel_task_tree_locally", cancel_spy)
    agent = _worker(manager, monkeypatch=monkeypatch)
    turn_cancelled = asyncio.Event()

    async def running_turn():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await handle_interrupted_turn(
                agent, task_id="running", task_info=manager.get_task_info("running")
            )
            turn_cancelled.set()
            raise

    register_turn(agent, "running", asyncio.create_task(running_turn()))
    await asyncio.sleep(0)

    wind_down.start_lease_loss_wind_down(
        agent, reason="stale_launch_lease", recent_scheduler_errors=["db locked"]
    )
    await _wait_for_exit(agent)

    assert agent.protocol1.work_bridge.pool_stops == 1
    assert turn_cancelled.is_set()
    cancel_spy.assert_not_awaited()
    assert agent.team_comms.sent == []
    handbacks = {item["task_id"]: item for item in agent.protocol1.work_bridge.handbacks()}
    assert set(handbacks) == {"running", "queued"}
    running = handbacks["running"]
    assert running["disposition"] == "interrupted"
    assert running["custody_token"] == 1
    assert [note.summary for note in running["actions"]] == ["Sent the weekly summary."]
    assert handbacks["queued"]["disposition"] == "not_started"
    assert tuple(handbacks["queued"]["scheduler_errors"]) == ("db locked",)
    assert {item["reply_target"] for item in handbacks.values()} == {"agent"}
    assert {item["reply_id"] for item in handbacks.values()} == {"lead"}
    # Handed-back tasks leave local custody without a cancellation record.
    assert manager.get_task_info("running") is None
    assert manager.get_task_info("queued") is None
    assert not manager.is_execution_cancelled("running")
    assert agent.exited


def test_only_a_sent_final_answer_counts_as_answered(manager):
    """Regression (2026-10-17 review): a held-back task_response was recorded
    completed; now it is held_back, and only a task in FINALIZING_PLAN, or an
    answer that reached the post-publish phase, has really been answered."""
    _add(manager, "t1", ProgressState.IN_PROGRESS)
    outbox = manager.execution_state.turn_action_outbox
    record = TurnActionOutboxRecord(
        action_id="a", batch_id="b", source_task_id="t1", action_index=0,
        action_type="task_response", payload_json={}, status="held_back", phase="complete",
    )
    outbox["a"] = record  # held back (final review, pending work, escalation): not sent
    assert not wind_down._final_answer_sent(manager, "t1")
    manager.update_main_task_state("t1", ProgressState.FINALIZING_PLAN, NOW())
    assert not wind_down._final_answer_sent(manager, "t1")
    outbox["a"] = record.model_copy(update={"status": "dispatching", "phase": "publish"})
    assert not wind_down._final_answer_sent(manager, "t1")  # publish outcome unknown
    # Sent; its after-action report is going out, so the phase is still publish.
    outbox["a"] = record.model_copy(update={"status": "dispatched", "phase": "publish"})
    assert wind_down._final_answer_sent(manager, "t1")
    outbox["a"] = record.model_copy(update={"status": "dispatched", "action_type": "notify_user"})
    assert not wind_down._final_answer_sent(manager, "t1")
    # Finishing up failed after the answer went out and waits for its retry.
    manager.update_main_task_state("t1", ProgressState.RETRYING, NOW())
    outbox["a"] = record.model_copy(update={"status": "retry_scheduled", "phase": "post_publish_finalize"})
    assert wind_down._final_answer_sent(manager, "t1")


# --- lead receipt -----------------------------------------------------------


def _decoded_handback(worker="worker_1", launch="launch_1") -> DecodedTaskHandback:
    return DecodedTaskHandback(
        handback_id=handback_identity(worker_agent_id=worker, launch_id=launch, task_id="t1"),
        task_id="t1",
        disposition="interrupted",
        custody_token=1,
        launch_id=launch,
        reason="stale_launch_lease",
        interrupted_at=datetime.now(timezone.utc),
        scheduler_errors=(),
        actions=(),
        sender_agent_id=worker,
        sender_runtime_id="worker-host-1",
        sender_agent_type="WebResearchAgent",
    )


@pytest.fixture
def lead(tmp_path, monkeypatch):
    manager = TaskManager(db_path=str(tmp_path / "lead.db"))
    manager.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
    launches = SimpleNamespace(
        get=lambda launch_id, team_id: (
            SimpleNamespace(agent_id="worker_1") if launch_id == "launch_1" else None
        )
    )
    monkeypatch.setattr(
        "custom_agents.worker_handback_runtime.AgentLaunchRepository",
        lambda _settings: launches,
    )
    return SimpleNamespace(
        id="lead",
        team_id="team",
        is_team_lead=True,
        task_manager=manager,
        logger=logging.getLogger("test.lead"),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )


@pytest.mark.asyncio
async def test_lead_rejects_handbacks_it_cannot_attribute(lead):
    # (1) Launch owned by another worker -> DeliveryRefused("not_holder").
    with pytest.raises(DeliveryRefused) as exc_info:
        await handle_protocol1_task_handback(
            lead,
            decoded=_decoded_handback(worker="impostor", launch="launch_1"),
        )
    assert exc_info.value.reason == "not_holder"

    # (2) Non-lead agent that is not the task's requester and cannot close custody -> DeliveryRefused("not_holder") (C27).
    lead.is_team_lead = False
    with pytest.raises(DeliveryRefused) as exc_info_misrouted:
        await handle_protocol1_task_handback(
            lead,
            decoded=_decoded_handback(worker="worker_1", launch="launch_1"),
        )
    assert exc_info_misrouted.value.reason == "not_holder"
    hb_repo = WorkerHandbackRepository(lead.task_manager.storage_settings)
    assert hb_repo.list_for_task("team", "t1") == ()


# --- access requests of failed waiting tasks ---------------------------------


@pytest.fixture
def access_storage(tmp_path, monkeypatch):
    """The manager database the access store shares, as in test_access_request_tools."""

    from tests.broker_access_support import (
        forget_task_context_keys,
        use_broker_authority_verifier,
    )

    forget_task_context_keys()
    use_broker_authority_verifier()
    yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    forget_task_context_keys()
    set_agent_ref(None)


def test_winding_down_tells_the_agents_record_at_once() -> None:
    """Its signed record says it takes no more work before any later state refresh (custom_agents.agent_host)."""

    from custom_agents.agent_host import agent_record_state

    reported: list[tuple[str, bool]] = []
    agent = SimpleNamespace(
        id="worker_1",
        paused=False,
        is_executing=True,
        protocol1=AgentProtocol1Collaborators(worker_launch=None, worker_ready=True),
        logger=logging.getLogger("test.wind_down"),
        schedule_workers={},
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    agent.report_record_state = lambda: reported.append(agent_record_state(agent))
    from custom_agents import pending_work_runtime

    original = pending_work_runtime.start_owned_task
    pending_work_runtime.start_owned_task = lambda *args, **kwargs: None
    try:
        wind_down.start_lease_loss_wind_down(agent, reason="stale_launch_lease")
    finally:
        pending_work_runtime.start_owned_task = original
    assert reported == [("busy", False)]


@pytest.mark.asyncio
async def test_a_wind_down_for_another_contract_names_that_reason_not_a_lost_lease(manager, monkeypatch, caplog):
    """A pool worker whose process runs another message contract winds down this way (custom_agents.contract_drain).

    It lost no lease, so its log lines, the failure its requester is told for a task still waiting at the deadline,
    and the evidence its handbacks carry name the actual reason.
    """

    from custom_messages.contracts.worker_handback_v1 import WIND_DOWN_OTHER_CONTRACT

    _add(manager, "queued")
    _add(manager, "waiting", ProgressState.WAITING)
    agent = _worker(manager, wait_seconds=0.05, monkeypatch=monkeypatch)

    with caplog.at_level(logging.INFO, logger="test.wind_down"):
        wind_down.start_lease_loss_wind_down(
            agent, reason="Its process runs another message contract than its installation.",
            cause=WIND_DOWN_OTHER_CONTRACT)
        await _wait_for_exit(agent)

    handbacks = agent.protocol1.work_bridge.handbacks()
    assert [item["task_id"] for item in handbacks] == ["queued"]
    cause, _detail = parse_handback_wire_reason(str(handbacks[0]["reason"]))
    assert cause == WIND_DOWN_OTHER_CONTRACT
    failure = agent.send_task_error_response.await_args.args[3]
    assert "another message contract" in failure and "lease" not in failure
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "event=worker_wind_down_started" in logged and "cause=other_message_contract" in logged
    assert "another message contract" in logged and "lease" not in logged.lower()


@pytest.mark.asyncio
async def test_wind_down_fails_hopeless_timed_wait_immediately_on_wind_down_start(
    manager, monkeypatch, caplog
):
    """#210 / P1 / C05: a WAITING timed wait whose resume_at outlasts the 30-minute deadline fails immediately."""
    from custom_agents.timed_wait_runtime import resume_due_timed_waits

    start = datetime.now(timezone.utc)
    now_box = [start]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])

    _add(manager, "waiting", ProgressState.IN_PROGRESS)
    manager.update_main_task_state("waiting", ProgressState.WAITING, start.isoformat())
    resume_at = (start + timedelta(hours=2)).isoformat()
    record_human_interaction_blocker(
        manager,
        "waiting",
        timed_wait_record(
            interrupt_id="int-late",
            call_id="call-late",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-late",
            minutes=120,
            reason="long redeploy",
            requested_at=start.isoformat(),
            resume_at=resume_at,
        ),
    )
    # Full 30-minute wind-down deadline: waiting for it would time out the test.
    agent = _worker(manager, wait_seconds=1800.0, monkeypatch=monkeypatch)
    fake_strands = SimpleNamespace(replace_before_next_turn=False)
    agent.turn_execution.interrupted_turn_sessions = {
        "waiting": SimpleNamespace(
            task_id="waiting",
            interrupts=[SimpleNamespace(interrupt_id="int-late")],
            strands=fake_strands,
        )
    }
    agent.turn_execution.pending_interrupt_responses = {}

    with caplog.at_level(logging.WARNING):
        wind_down.start_lease_loss_wind_down(agent, reason="stale_launch_lease")
        await _wait_for_exit(agent)

    assert agent.exited
    assert agent.protocol1.work_bridge.handbacks() == []
    agent.send_task_error_response.assert_awaited_once()
    sent_message = agent.send_task_error_response.await_args.args[3]
    assert sent_message == (
        "This task paused for 120 minutes, but its worker is shutting down before the wait ends, "
        "so the task was stopped. Ask again to rerun it."
    )
    assert "within 30 minutes" not in sent_message
    assert "event=worker_wind_down_timed_wait_outlasts_deadline" in caplog.text
    assert "agent_id=worker_1" in caplog.text
    assert "task_id=waiting" in caplog.text
    assert "cause=launch_lease_lost" in caplog.text
    assert f"resume_at={resume_at}" in caplog.text
    assert get_human_interaction_blocker(manager, "waiting") is None
    assert "waiting" not in agent.turn_execution.interrupted_turn_sessions
    assert fake_strands.replace_before_next_turn is True
    archived = manager.get_task_from_db("waiting")
    assert archived is not None and archived["status"] == ProgressState.FAILED.value

    # Moving past the original resume_at does not resume anything.
    now_box[0] = start + timedelta(hours=3)
    assert await resume_due_timed_waits(agent) == 0


@pytest.mark.asyncio
async def test_wind_down_does_not_early_fail_held_answer_or_person_waits(manager, monkeypatch):
    """#210 / P1: a held timed-wait answer is not failed early, and person/setup waits keep their normal timeout."""
    start = datetime.now(timezone.utc)
    _add(manager, "held_wait", ProgressState.IN_PROGRESS)
    manager.update_main_task_state("held_wait", ProgressState.WAITING, start.isoformat())
    record_human_interaction_blocker(
        manager,
        "held_wait",
        timed_wait_record(
            interrupt_id="int-held",
            call_id="call-held",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-held",
            minutes=120,
            reason="already answered",
            requested_at=start.isoformat(),
            resume_at=(start + timedelta(hours=2)).isoformat(),
        ),
    )
    mark_answer_held(
        manager,
        "held_wait",
        "timed_wait",
        "int-held",
        holder_id="worker_1",
        at=start.isoformat(),
    )

    _add(manager, "person_wait", ProgressState.IN_PROGRESS)
    manager.update_main_task_state("person_wait", ProgressState.WAITING, start.isoformat())
    record_human_interaction_blocker(
        manager,
        "person_wait",
        {"kind": "access_request", "access_request_id": "req-keep"},
    )

    _add(manager, "setup_wait", ProgressState.IN_PROGRESS)
    manager.update_main_task_state("setup_wait", ProgressState.WAITING, start.isoformat())
    record_human_interaction_blocker(
        manager,
        "setup_wait",
        {"kind": "tool_setup_run", "run_id": "run-keep", "interrupt_id": "int-setup"},
    )

    agent = _worker(manager, wait_seconds=1800.0, monkeypatch=monkeypatch)
    agent.turn_execution.interrupted_turn_sessions = {}
    agent.turn_execution.pending_interrupt_responses = {}

    state = wind_down.start_lease_loss_wind_down(agent, reason="stale_launch_lease")
    await asyncio.sleep(0.04)

    # None of the three tasks were failed early.
    assert state.resumable_task_ids == {"held_wait", "person_wait", "setup_wait"}
    assert answer_held(get_human_interaction_blocker(manager, "held_wait"), "worker_1")
    agent.send_task_error_response.assert_not_awaited()
    assert not agent.exited

    # All three finish normally before the 30-minute deadline; worker exits cleanly.
    for task_id in ("held_wait", "person_wait", "setup_wait"):
        manager.complete_task(task_id, start.isoformat())
    await _wait_for_exit(agent)

    assert agent.exited
    agent.send_task_error_response.assert_not_awaited()


@pytest.mark.asyncio
async def test_wind_down_for_another_contract_fails_hopeless_timed_wait_immediately(
    manager, monkeypatch, caplog
):
    """P1 on release/0.10: a hopeless timed wait during contract-drain wind-down fails at once with cause logged."""
    from custom_messages.contracts.worker_handback_v1 import WIND_DOWN_OTHER_CONTRACT

    start = datetime.now(timezone.utc)
    _add(manager, "waiting", ProgressState.IN_PROGRESS)
    subtask = Task(
        task_id="child-drain",
        parent_task_id="waiting",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Child work",
    )
    manager.add_subtask(
        "waiting",
        subtask,
        MessageHeader(from_agent_id="worker_1", to_routing_path="specialist_1"),
        MessageMeta(),
    )
    manager.update_main_task_state("waiting", ProgressState.WAITING, start.isoformat())
    resume_at = (start + timedelta(hours=2)).isoformat()
    record_human_interaction_blocker(
        manager,
        "waiting",
        timed_wait_record(
            interrupt_id="int-contract-early",
            call_id="call-contract-early",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-contract-early",
            minutes=120,
            reason="long redeploy",
            requested_at=start.isoformat(),
            resume_at=resume_at,
        ),
    )
    stop_requests: list[tuple[str, str, str]] = []

    async def record_stop(_agent, *, parent_task_id, subtask_info, reason):
        stop_requests.append((parent_task_id, subtask_info.task.task_id, reason))

    monkeypatch.setattr(wind_down, "request_subtask_stop", record_stop)
    agent = _worker(manager, wait_seconds=1800.0, monkeypatch=monkeypatch)
    agent.turn_execution.interrupted_turn_sessions = {}
    agent.turn_execution.pending_interrupt_responses = {}

    with caplog.at_level(logging.WARNING, logger="test.wind_down"):
        wind_down.start_lease_loss_wind_down(
            agent,
            reason="Its process runs another message contract than its installation.",
            cause=WIND_DOWN_OTHER_CONTRACT,
        )
        await _wait_for_exit(agent)

    assert agent.exited
    agent.send_task_error_response.assert_awaited_once()
    sent_message = agent.send_task_error_response.await_args.args[3]
    expected_message = (
        "This task paused for 120 minutes, but its worker is shutting down before the wait ends, "
        "so the task was stopped. Ask again to rerun it."
    )
    assert sent_message == expected_message
    assert "lease" not in sent_message.lower()
    assert stop_requests == [("waiting", "child-drain", expected_message)]
    assert get_human_interaction_blocker(manager, "waiting") is None
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "event=worker_wind_down_timed_wait_outlasts_deadline" in logged
    assert "cause=other_message_contract" in logged
    assert f"resume_at={resume_at}" in logged
    assert "lease" not in logged.lower()
    archived = manager.get_task_from_db("waiting")
    assert archived is not None and archived["status"] == ProgressState.FAILED.value


@pytest.mark.asyncio
async def test_wind_down_for_another_contract_fails_late_timed_wait_naming_that_cause(
    manager, monkeypatch, caplog
):
    """On release/0.10, a held timed wait that expires at the contract-drain deadline names that cause, not a lost lease."""
    from custom_messages.contracts.worker_handback_v1 import WIND_DOWN_OTHER_CONTRACT

    start = datetime.now(timezone.utc)
    _add(manager, "waiting", ProgressState.IN_PROGRESS)
    manager.update_main_task_state("waiting", ProgressState.WAITING, start.isoformat())
    record_human_interaction_blocker(
        manager,
        "waiting",
        timed_wait_record(
            interrupt_id="int-contract",
            call_id="call-contract",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-contract",
            minutes=5,
            reason="short redeploy",
            requested_at=start.isoformat(),
            resume_at=(start + timedelta(minutes=5)).isoformat(),
        ),
    )
    mark_answer_held(
        manager,
        "waiting",
        "timed_wait",
        "int-contract",
        holder_id="worker_1",
        at=start.isoformat(),
    )
    agent = _worker(manager, wait_seconds=0.05, monkeypatch=monkeypatch)
    agent.turn_execution.interrupted_turn_sessions = {}
    agent.turn_execution.pending_interrupt_responses = {}

    with caplog.at_level(logging.WARNING, logger="test.wind_down"):
        wind_down.start_lease_loss_wind_down(
            agent,
            reason="Its process runs another message contract than its installation.",
            cause=WIND_DOWN_OTHER_CONTRACT,
        )
        await _wait_for_exit(agent)

    assert agent.exited
    agent.send_task_error_response.assert_awaited_once()
    sent_message = agent.send_task_error_response.await_args.args[3]
    assert "timed wait" in sent_message
    assert "another message contract" in sent_message and "lease" not in sent_message.lower()
    assert "event=worker_wind_down_wait_expired" in caplog.text
    assert "event=worker_wind_down_timed_wait_outlasts_deadline" not in caplog.text
    archived = manager.get_task_from_db("waiting")
    assert archived is not None and archived["status"] == ProgressState.FAILED.value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cause",
    ["launch_lease_lost", "other_message_contract"],
    ids=["lease_loss", "contract_drain"],
)
async def test_c06_discard_steering_failure_after_saved_fail_still_notifies_requester_and_stops_subtasks(
    manager, monkeypatch, caplog, cause
):
    """C06: raising discard_task_steering_state after fail_task saved still finishes subtask stop, requester response, and remaining deadline tasks for both causes."""
    start = datetime.now(timezone.utc)
    # Part 1: early hopeless-wait path.
    _add(manager, "early_parent", ProgressState.IN_PROGRESS)
    subtask = Task(
        task_id="early_child",
        parent_task_id="early_parent",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Child work",
    )
    manager.add_subtask(
        "early_parent",
        subtask,
        MessageHeader(from_agent_id="worker_1", to_routing_path="specialist_1"),
        MessageMeta(),
    )
    manager.update_main_task_state("early_parent", ProgressState.WAITING, start.isoformat())
    record_human_interaction_blocker(
        manager,
        "early_parent",
        timed_wait_record(
            interrupt_id="int-c06-early",
            call_id="call-c06-early",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-c06-early",
            minutes=120,
            reason="long",
            requested_at=start.isoformat(),
            resume_at=(start + timedelta(hours=2)).isoformat(),
        ),
    )
    stop_requests: list[tuple[str, str]] = []

    async def record_stop(_agent, *, parent_task_id, subtask_info, reason):
        stop_requests.append((parent_task_id, subtask_info.task.task_id))

    async def broken_discard(*_args, **_kwargs):
        raise RuntimeError("sqlite busy during steering discard")

    monkeypatch.setattr(wind_down, "request_subtask_stop", record_stop)
    monkeypatch.setattr(wind_down, "discard_task_steering_state", broken_discard)

    agent = _worker(manager, wait_seconds=1800.0, monkeypatch=monkeypatch)
    agent.turn_execution.interrupted_turn_sessions = {}
    agent.turn_execution.pending_interrupt_responses = {}

    with caplog.at_level(logging.WARNING):
        wind_down.start_lease_loss_wind_down(agent, reason="wind_down_reason", cause=cause)
        await _wait_for_exit(agent)

    assert agent.exited
    assert stop_requests == [("early_parent", "early_child")]
    agent.send_task_error_response.assert_awaited_once()
    assert "event=timed_wait_wind_down_discard_steering_failed" in caplog.text
    assert "event=worker_wind_down_timed_wait_outlasts_deadline" in caplog.text
    assert "event=worker_wind_down_timed_wait_fail_error" not in caplog.text

    # Part 2: deadline path with TWO waiting tasks — steering discard failure on the first must still
    # notify its requester AND proceed to fail and notify the second task.
    caplog.clear()
    for tid in ("dl_one", "dl_two"):
        _add(manager, tid, ProgressState.IN_PROGRESS)
        manager.update_main_task_state(tid, ProgressState.WAITING, start.isoformat())
        record_human_interaction_blocker(
            manager,
            tid,
            {"kind": "access_request", "access_request_id": f"req-{tid}"},
        )
    agent2 = _worker(manager, wait_seconds=0.05, monkeypatch=monkeypatch)
    agent2.turn_execution.interrupted_turn_sessions = {}
    agent2.turn_execution.pending_interrupt_responses = {}

    with caplog.at_level(logging.WARNING):
        wind_down.start_lease_loss_wind_down(agent2, reason="wind_down_reason", cause=cause)
        await _wait_for_exit(agent2)

    assert agent2.exited
    notified_ids = {call.args[0].task_id for call in agent2.send_task_error_response.await_args_list}
    assert notified_ids == {"dl_one", "dl_two"}
    assert "event=worker_wind_down_wait_expired_discard_steering_failed" in caplog.text
    assert caplog.text.count("event=worker_wind_down_wait_expired ") == 2
    for tid in ("dl_one", "dl_two"):
        archived = manager.get_task_from_db(tid)
        assert archived is not None and archived["status"] == ProgressState.FAILED.value


@pytest.mark.asyncio
async def test_wind_down_leaves_a_taken_over_timed_wait_alone_without_answering_or_stopping_subtasks(
    manager, tmp_path, monkeypatch, caplog
):
    """C23: another agent of the type adopted the worker's saved work; the wind-down must not fail, answer or stop it."""
    start = datetime.now(timezone.utc)
    _add(manager, "parent", ProgressState.IN_PROGRESS)
    manager.add_subtask(
        "parent",
        Task(task_id="child", parent_task_id="parent", task_type=MessageMetaType.REQUEST, problem_statement="Fetch"),
        MessageHeader(from_agent_id="worker_1", to_routing_path="team_Other"),
        MessageMeta(to_named_agent_type="Other"),
    )
    manager.update_main_task_state("parent", ProgressState.WAITING, start.isoformat())
    record_human_interaction_blocker(
        manager,
        "parent",
        timed_wait_record(
            interrupt_id="int-parent",
            call_id="call-parent",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-parent",
            minutes=120,
            reason="long",
            requested_at=start.isoformat(),
            resume_at=(start + timedelta(hours=2)).isoformat(),
        ),
    )
    # The real custody transfer: a second agent of the same type adopts the saved row.
    new_owner = TaskManager(db_path=str(tmp_path / "tasks.db"))
    new_owner.set_owner_identity("worker_2", "Worker", "team", "WebResearchAgent")
    assert new_owner.runtime_snapshot_coordinator.restore_runtime_state_for_owner_ids(["worker_1"])
    stop_requests: list[str] = []

    async def record_stop(_agent, *, parent_task_id, subtask_info, reason):
        stop_requests.append(subtask_info.task.task_id)

    monkeypatch.setattr(wind_down, "request_subtask_stop", record_stop)
    agent = _worker(manager, wait_seconds=1800.0, monkeypatch=monkeypatch)
    agent.turn_execution.interrupted_turn_sessions = {}
    agent.turn_execution.pending_interrupt_responses = {}

    with caplog.at_level(logging.WARNING):
        wind_down.start_lease_loss_wind_down(agent, reason="stale_launch_lease")
        await _wait_for_exit(agent)

    assert agent.exited
    agent.send_task_error_response.assert_not_awaited()
    assert stop_requests == []
    assert "event=timed_wait_wind_down_custody_moved" in caplog.text
    assert "event=timed_wait_wind_down_fail_post_write_error" not in caplog.text
    assert "event=worker_wind_down_timed_wait_outlasts_deadline" not in caplog.text
    assert new_owner.get_task_info("parent").state == ProgressState.WAITING
    assert is_timed_wait_blocker(get_human_interaction_blocker(new_owner, "parent"))
    assert new_owner.get_task_from_db("parent") is None


@pytest.mark.asyncio
async def test_contract_drain_deadline_poll_fails_a_due_wait_with_its_message_despite_a_scheduler_pass(
    manager, monkeypatch
):
    """Review F2: during a contract drain the scheduler pass still runs; at the deadline poll it resumes nothing.

    The pass runs right between the poll's snapshot and the step that fails what
    remains (the interleaving the review forced), so the due timed wait is failed
    with the timed-wait message instead of being resumed and then failed as a
    person's wait.
    """
    from custom_agents import scheduled_runtime

    cause = "other_message_contract"
    start = datetime.now(timezone.utc)
    _add(manager, "due", ProgressState.IN_PROGRESS)
    manager.update_main_task_state("due", ProgressState.WAITING, start.isoformat())
    record_human_interaction_blocker(
        manager,
        "due",
        timed_wait_record(
            interrupt_id="int-due",
            call_id="call-due",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-due",
            minutes=1,
            reason="already due",
            requested_at=(start - timedelta(minutes=2)).isoformat(),
            resume_at=(start - timedelta(seconds=1)).isoformat(),
        ),
    )
    agent = _worker(manager, wait_seconds=0.0, monkeypatch=monkeypatch)
    agent.turn_execution.interrupted_turn_sessions = {}
    agent.turn_execution.pending_interrupt_responses = {}
    woken: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    end_at_deadline = wind_down._end_at_deadline

    async def scheduler_pass_step_then_end(agent_, state_, remaining):
        await scheduled_runtime._resume_due_timed_waits_step(agent_)
        await end_at_deadline(agent_, state_, remaining)

    monkeypatch.setattr(wind_down, "_end_at_deadline", scheduler_pass_step_then_end)
    state = wind_down.start_lease_loss_wind_down(agent, reason="wind_down_reason", cause=cause)
    state.deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
    await asyncio.wait_for(state.task, timeout=2.0)

    assert woken == []
    assert agent.exited
    archived = manager.get_task_from_db("due")
    assert archived is not None and archived["status"] == ProgressState.FAILED.value
    agent.send_task_error_response.assert_awaited_once()
    assert agent.send_task_error_response.await_args.args[3].startswith(
        f"This task was paused on a timed wait when its worker {wind_down._WHAT_HAPPENED[cause]}."
    )
