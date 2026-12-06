"""A worker that loses its launch lease hands work back to the lead and exits."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import custom_agents.lease_loss_wind_down as wind_down
from tests.task_work_support import TurnHost, register_turn
from custom_agents import access_runtime
from custom_agents import timed_waits as timed_waits_rules
from custom_agents.control_runtime import (
    handle_interrupted_turn,
)
from custom_agents.task_human_interaction_blockers import (
    get_human_interaction_blocker,
    is_timed_wait_blocker,
    record_human_interaction_blocker,
)
from custom_agents.task_manager import TaskManager
from custom_agents.timed_waits import WAIT_TOOL_NAME, timed_wait_record
from custom_agents.worker_handback_runtime import handle_worker_task_handback
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import TurnActionOutboxRecord
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handback_v1 import (
    HandedBackTaskV1,
    WorkerLeaseLossEvidenceV1,
    WorkerTaskHandbackV1,
    handback_identity,
)
from custom_messages.enums import MessageMetaType, ProgressState
from tests.task_work_support import set_agent_ref
from storage.config import resolve_storage_settings
from tests.broker_access_support import context_verify_keys
from storage.worker_handback_repository import WorkerHandbackRepository

NOW = lambda: datetime.now(timezone.utc).isoformat()  # noqa: E731


class _Comms:
    def __init__(self, failures: int = 0) -> None:
        self.sent: list[tuple[str, MessageEnvelope]] = []
        self.failures = failures

    async def send_message(self, *, message, routing_key):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("nats unavailable")
        self.sent.append((routing_key, message))

    def handbacks(self) -> list[WorkerTaskHandbackV1]:
        return [envelope.msg_content for _key, envelope in self.sent]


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
    agent = TurnHost(
        id="worker_1",
        name="Worker",
        team_id="team",
        named_agent_type="WebResearchAgent",
        named_agent_type_queue_map={"TeamArchitect": "team_TeamArchitect"},
        task_manager=manager,
        team_comms=_Comms(),
        deferred_inbox=inbox,
        _logger=logging.getLogger("test.wind_down"),
        _stop_reasons_by_task_id={},
        _lease_loss_wind_down=None,
        _should_exit=asyncio.Event(),
        _owned_tasks=set(),
        _strands_agent=None,
        _worker_launch=SimpleNamespace(
            launch_id="launch_1",
            lease_expires_at_utc=datetime.now(timezone.utc) - timedelta(seconds=5),
        ),
        _send_task_error_response=AsyncMock(),
        _cancel_task_tree_locally=AsyncMock(),
        exited=False,
    )
    adapter = _Adapter()
    agent.adapter = adapter
    agent._ensure_nats_transport_adapter = lambda: adapter
    agent._consume_stop_reason = lambda task_id: agent._stop_reasons_by_task_id.pop(task_id, None)

    async def exit_agent():
        agent.exited = True
        agent._should_exit.set()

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
    )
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


async def _wait_for_exit(agent, timeout=5.0):
    await asyncio.wait_for(agent._lease_loss_wind_down.task, timeout=timeout)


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

    assert agent.adapter.roles == ["named_worker"]
    assert turn_cancelled.is_set()
    agent._cancel_task_tree_locally.assert_not_awaited()
    handbacks = {item.handed_back.task_id: item for item in agent.team_comms.handbacks()}
    assert set(handbacks) == {"running", "queued"}
    running = handbacks["running"].handed_back
    assert running.disposition == "interrupted"
    assert running.schedule_id == "sched_1"
    assert [note.summary for note in running.dispatched_actions] == ["Sent the weekly summary."]
    assert running.task.task_state == []
    assert handbacks["queued"].handed_back.disposition == "not_started"
    assert handbacks["queued"].evidence.recent_scheduler_errors == ("db locked",)
    assert {key for key, _ in agent.team_comms.sent} == {"team_TeamArchitect"}
    for _key, envelope in agent.team_comms.sent:
        assert envelope.msg_header.idempotency_key == envelope.msg_content.handback_id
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


def _handback(worker="worker_1", launch="launch_1", team="team") -> WorkerTaskHandbackV1:
    return WorkerTaskHandbackV1(
        handback_id=handback_identity(worker_agent_id=worker, launch_id=launch, task_id="t1"),
        team_id=team,
        worker_agent_id=worker,
        worker_named_agent_type="WebResearchAgent",
        evidence=WorkerLeaseLossEvidenceV1(
            launch_id=launch,
            lease_lost_at_utc=datetime.now(timezone.utc),
            reason="stale_launch_lease",
        ),
        handed_back=HandedBackTaskV1(
            task_id="t1",
            disposition="interrupted",
            prior_state="in_progress",
            task=Task(task_id="t1", task_type=MessageMetaType.REQUEST),
            header=MessageHeader(),
            meta=MessageMeta(),
        ),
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
        _logger=logging.getLogger("test.lead"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handback", "sender", "is_lead"),
    [
        (_handback(team="other"), "worker_1", True),
        (_handback(), "impostor", True),
        (_handback(launch="launch_unknown"), "worker_1", True),
        (_handback(), "worker_1", False),
    ],
    ids=["other_team", "sender_mismatch", "unowned_launch", "not_lead"],
)
async def test_lead_rejects_handbacks_it_cannot_attribute(lead, handback, sender, is_lead):
    lead.is_team_lead = is_lead
    saved = await handle_worker_task_handback(
        lead,
        handback=handback,
        msg_header=MessageHeader(from_agent_id=sender),
        msg_meta=MessageMeta(),
    )
    assert saved is False
    assert WorkerHandbackRepository(lead.task_manager.storage_settings).list_for_task(
        handback.team_id, "t1"
    ) == ()


# --- access requests of failed waiting tasks ---------------------------------


@pytest.fixture
def access_storage(tmp_path, monkeypatch):
    """The manager database the access store shares, as in test_access_request_tools."""

    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    access_runtime._runtime_access.cache_clear()
    yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    access_runtime._runtime_access.cache_clear()
    set_agent_ref(None)


@pytest.mark.asyncio
async def test_wind_down_fails_hopeless_timed_wait_immediately_on_wind_down_start(
    manager, monkeypatch, caplog
):
    """#210 / B1 / C05: a WAITING timed wait whose resume_at outlasts the 30-minute deadline fails immediately."""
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
            wait_id="wait-late",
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

    with caplog.at_level(logging.WARNING):
        wind_down.start_lease_loss_wind_down(agent, reason="stale_launch_lease")
        await _wait_for_exit(agent, timeout=2.0)

    assert agent.exited
    assert agent.team_comms.handbacks() == []
    agent._send_task_error_response.assert_awaited_once()
    sent_message = agent._send_task_error_response.await_args.args[3]
    assert sent_message == (
        "This task paused for 120 minutes, but its worker is shutting down before the wait ends, "
        "so the task was stopped. Ask again to rerun it."
    )
    assert "within 30 minutes" not in sent_message
    assert "event=worker_wind_down_timed_wait_outlasts_deadline" in caplog.text
    assert "agent_id=worker_1" in caplog.text
    assert "task_id=waiting" in caplog.text
    assert f"resume_at={resume_at}" in caplog.text
    assert get_human_interaction_blocker(manager, "waiting") is None
    archived = manager.get_task_from_db("waiting")
    assert archived is not None and archived["status"] == ProgressState.FAILED.value

    # Moving past the original resume_at does not resume anything.
    now_box[0] = start + timedelta(hours=3)
    assert await resume_due_timed_waits(agent) == 0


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
            wait_id="wait-parent-takeover",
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
    assert new_owner.restore_runtime_state_for_owner_ids(["worker_1"])
    stop_requests: list[str] = []

    async def record_stop(_agent, *, parent_task_id, subtask_info, reason):
        stop_requests.append(subtask_info.task.task_id)

    monkeypatch.setattr(wind_down, "request_subtask_stop", record_stop)
    agent = _worker(manager, wait_seconds=1800.0, monkeypatch=monkeypatch)

    with caplog.at_level(logging.WARNING):
        wind_down.start_lease_loss_wind_down(agent, reason="stale_launch_lease")
        await _wait_for_exit(agent, timeout=5.0)

    assert agent.exited
    agent._send_task_error_response.assert_not_awaited()
    assert stop_requests == []
    assert "event=timed_wait_wind_down_custody_moved" in caplog.text
    assert "event=timed_wait_wind_down_fail_post_write_error" not in caplog.text
    assert "event=worker_wind_down_timed_wait_outlasts_deadline" not in caplog.text
    assert new_owner.get_task_info("parent").state == ProgressState.WAITING
    assert is_timed_wait_blocker(get_human_interaction_blocker(new_owner, "parent"))
    assert new_owner.get_task_from_db("parent") is None
