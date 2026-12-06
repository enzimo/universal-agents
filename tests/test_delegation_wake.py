"""When a waiting requester wakes for its delegated work, and the progress notes meanwhile.

Real TaskManager and SQLite delegated-task records; the model turn
(``resume_task_with_directive``) and the transport are captured.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.task_work_support import TurnHost
from custom_agents import delegation_wake, subtask_watchdog_runtime
from custom_agents.task_resume_runtime import resume_task_with_directive as real_resume_task_with_directive
from custom_agents.delegated_work_runtime import delegated_tasks, record_publication
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.delegated_work_v1 import TaskFailureCategory, TaskFailureV1
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from runtime_hosting.agent_execution import MAIN_LANE, AgentExecutionLanes
from runtime_settings.worker_pools import WorkerPoolsConfig

NOW = datetime(2026, 10, 4, 12, 0, tzinfo=timezone.utc)


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _ExecutionGate:
    """The agent's real execution lanes (``runtime_hosting.agent_execution``).

    It records when a holder starts waiting for a busy lane. A stand-in that
    ignored the lane once hid a wake-up that asked for the main lane while
    its turn needed the request's parallel lane.
    """

    def __init__(self) -> None:
        self.lanes = AgentExecutionLanes()
        self.waiting = asyncio.Event()

    @contextlib.asynccontextmanager
    async def scope(self, lane: str = MAIN_LANE):
        if self.lanes.lane_busy(lane) and not self.lanes.owned_by_current_task(lane):
            self.waiting.set()
        async with self.lanes.hold(lane):
            yield


def _lead(tmp_path, monkeypatch, *, children: int, interactive: bool = True, parallel: bool = False):
    manager = TaskManager(db_path=str(tmp_path / "lead.db"))
    manager.set_owner_identity("lead", "lead", "team", "TeamArchitect")
    # Only the team lead opens parallel lanes (custom_agents.execution_lanes).
    manager.parallel_lanes_enabled = parallel
    context = GatewayContext(
        canonical_user_id="jordan",
        session_key="s",
        delivery_mode="interactive" if interactive else "background",
        parallel_thread=parallel,
    )
    manager.add_task(
        Task(task_id="root", task_type=MessageMetaType.REQUEST, problem_statement="Research"),
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway_reply"),
        MessageMeta(gateway_context=context, requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="jordan",
    )
    manager.update_main_task_state("root", ProgressState.IN_PROGRESS, _iso())
    agent = TurnHost(
        id="lead",
        name="lead",
        team_id="team",
        task_manager=manager,
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _logger=logging.getLogger("delegation-wake-test"),
    )
    agent._execution_gate = _ExecutionGate()
    agent._execution_lanes = agent._execution_gate.lanes
    agent._execution_scope = agent._execution_gate.scope
    for index in range(children):
        child_id = f"child_{index}"
        manager.add_subtask(
            "root",
            Task(task_id=child_id, parent_task_id="root", task_type=MessageMetaType.REQUEST, problem_statement="Fetch"),
            MessageHeader(from_agent_id="lead", to_routing_path="team_WebResearchAgent"),
            MessageMeta(to_named_agent_type="WebResearchAgent", gateway_context=context),
        )
        record_publication(
            agent,
            subtask_id=child_id,
            parent_task_id="root",
            named_agent_type="WebResearchAgent",
            target_agent_name=None,
            publish_sequence=index + 1,
        )
    manager.update_main_task_state("root", ProgressState.WAITING, _iso())
    monkeypatch.setattr(
        "custom_agents.worker_pool_settings.current_worker_pool_settings",
        lambda _agent: WorkerPoolsConfig(progress_notices={"min_tasks": 3, "interval_minutes": 5}),
    )
    resume = AsyncMock()
    monkeypatch.setattr("custom_agents.task_resume_runtime.resume_task_with_directive", resume)
    return agent, resume


def _notes(agent) -> list[str]:
    return [
        call.kwargs["message"].msg_content.text
        for call in agent.team_comms.send_message.await_args_list
        if isinstance(call.kwargs["message"].msg_content, UserNotification)
    ]


@pytest.mark.asyncio
async def test_a_check_back_time_wakes_the_waiting_request_once(tmp_path, monkeypatch):
    agent, resume = _lead(tmp_path, monkeypatch, children=3)
    repository = delegated_tasks(agent)
    repository.set_check_back(team_id="team", parent_task_id="root", requester_agent_id="lead", at=NOW + timedelta(minutes=10))
    assert await delegation_wake.wake_due_check_backs(agent, now=NOW) == 0
    resume.assert_not_awaited()

    assert await delegation_wake.wake_due_check_backs(agent, now=NOW + timedelta(minutes=11)) == 1
    directive = resume.await_args.args[2]
    assert "check-back time" in directive
    assert "0 of 3 done, 3 waiting for a free worker" in directive
    assert repository.get_wait("team", "root").check_back_at_utc is None
    assert await delegation_wake.wake_due_check_backs(agent, now=NOW + timedelta(minutes=20)) == 0


@pytest.mark.asyncio
async def test_a_typed_failure_wakes_the_request_while_other_work_runs(tmp_path, monkeypatch):
    agent, resume = _lead(tmp_path, monkeypatch, children=3)
    manager = agent.task_manager
    failed = manager.get_task_info("child_0")
    failed.task.failure = TaskFailureV1(category=TaskFailureCategory.PROVIDER_LIMITED, attempts=3)

    assert await delegation_wake.wake_for_failed_delegation(agent, parent_task_id="root", subtask_info=failed)
    directive = resume.await_args.args[2]
    assert "child_0 failed because the model provider kept refusing calls" in directive
    assert "cancel_delegated_task" in directive


@pytest.mark.asyncio
async def test_a_wake_skips_a_parent_another_path_resumed_while_it_waited(tmp_path, monkeypatch):
    """Regression (2026-10-17): the check-back wake read the parent before taking the
    execution slot; the last child's result, holding the slot, resumed and completed
    the parent, and the wake then ran a second model turn for a finished task. The
    check-back pass now skips a busy lane, so the claim handler's path (a worker lost
    too often) shows the race."""

    agent, _ = _lead(tmp_path, monkeypatch, children=1)
    monkeypatch.setattr(
        "custom_agents.task_resume_runtime.resume_task_with_directive", real_resume_task_with_directive
    )
    manager = agent.task_manager
    gate = agent._execution_gate
    turns: list[tuple[str, str]] = []

    async def process_llm_interaction(msg_content, msg_header, msg_meta):
        async with agent._execution_scope():
            info = manager.get_task_info(msg_content.task_id)
            turns.append((asyncio.current_task().get_name(), info.state.value if info else "gone"))
            return Task(task_id=msg_content.task_id, task_type=MessageMetaType.RESPONSE, answer="done")

    async def complete(task_id, timestamp):
        await manager.operations_runtime.run(manager.complete_task, task_id, timestamp)

    agent.process_llm_interaction = process_llm_interaction
    agent._complete_task_and_schedule_aar_review = complete
    agent._refresh_self_agent_state = AsyncMock()
    agent._notify_context_after_turn = AsyncMock()
    agent._conversation_store = agent._conversation_compactor = None
    agent._conversation_artifact_offloader = agent._conversation_summary_generator = None
    agent._strands_agent = SimpleNamespace(messages=[])
    agent.named_agent_type = "TeamArchitect"
    delegated_tasks(agent).set_check_back(
        team_id="team", parent_task_id="root", requester_agent_id="lead", at=NOW
    )

    async def result_delivery():
        # A TaskResponse delivery holds the execution slot while it is handled.
        async with agent._execution_scope():
            gate.waiting.clear()
            await gate.waiting.wait()  # the wake is now waiting for the slot
            manager.try_transition_task_state(
                "child_0", allowed_from={ProgressState.ACCEPTED, ProgressState.IN_PROGRESS},
                to_state=ProgressState.COMPLETED, timestamp=_iso(), reason="result", source="test",
            )
            await subtask_watchdog_runtime._resume_parent_task_if_ready(agent, "root")

    delivery = asyncio.create_task(result_delivery(), name="result_delivery")
    await asyncio.sleep(0)
    woken = await asyncio.create_task(
        delegation_wake.wake_parent_for_decision(
            agent, parent_task_id="root", directive="decide", reason="delegated task failed (worker_lost)"
        ),
        name="claim_handler",
    )
    await delivery
    assert woken is False
    assert turns == [("result_delivery", "in_progress")]
    assert manager.get_task_info("root") is None


def _capture_lanes(agent, monkeypatch) -> list[list[str]]:
    seen: list[list[str]] = []

    async def turn(*_args, **_kwargs):
        seen.append(agent._execution_lanes.held_lanes())

    monkeypatch.setattr("custom_agents.task_resume_runtime.resume_task_with_directive", turn)
    return seen


@pytest.mark.asyncio
async def test_a_parallel_requests_wake_from_the_scheduler_runs_in_its_own_lane(tmp_path, monkeypatch):
    """Regression (PR #57 review): the wake held the main lane, and the turn then asked for the
    request's parallel lane, which raised and failed the whole request."""

    agent, _ = _lead(tmp_path, monkeypatch, children=2, parallel=True)
    seen = _capture_lanes(agent, monkeypatch)
    delegated_tasks(agent).set_check_back(team_id="team", parent_task_id="root", requester_agent_id="lead", at=NOW)

    assert await delegation_wake.wake_due_check_backs(agent, now=NOW + timedelta(minutes=1)) == 1
    assert seen == [["parallel:root"]]
