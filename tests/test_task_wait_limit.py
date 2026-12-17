"""A task that keeps waiting is stopped at MAX_WAITS_PER_TASK (custom_agents.task_wait_limit).

Real TaskManager notes; the turn executor's check and the failed-turn path are
exercised directly, with the transport captured.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
)
from custom_agents.sdk.strands.turn import LLMTurnExecutor, _TurnState
from custom_agents.sdk.strands.turn_ports import TurnRuntimeEffects, TurnTaskOperations
from custom_agents.structured_llm_messages import (
    DelegateTaskAction,
    StructuredAgentTurnDecision,
    StructuredTaskPayload,
    TaskResponseAction,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.task_wait_limit import (
    TaskWaitLimitReached,
)
from custom_agents.turn_work_notes import ENDED_BY_OPEN, ENDED_BY_WAIT, note_details
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType

LIMIT = 5


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _manager(tmp_path, *, parent_task_id: str | None = None, timer: bool = True) -> TaskManager:
    manager = TaskManager(db_path=str(tmp_path / "worker.db"))
    manager.set_owner_identity("worker_1", "worker", "team", "KnowledgeCurator")
    manager.add_task(
        Task(task_id="run_1", parent_task_id=parent_task_id, task_type=MessageMetaType.REQUEST, problem_statement="Audit."),
        MessageHeader(from_agent_id="scheduler", response_routing_key="gateway_route"),
        MessageMeta(
            requester_type=RequesterType.TIMER_REQUESTER if timer else RequesterType.AGENT_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="person_1", scheduled_job_id="schedule_audit"),
        ),
        owner_person_id="person_1",
    )
    manager.update_main_task_state("run_1", ProgressState.IN_PROGRESS, _now())
    return manager


def _record_waits(manager: TaskManager, count: int, *, started_wait: bool = True) -> None:
    for _ in range(count):
        manager.record_turn_work(
            "run_1",
            note_details(
                tool_calls=[{"tool": "knowledge_write", "input": "", "status": "success"}],
                sent=["manager escalation (needs_user_input) to TeamArchitect: confirm IDs"],
                started_wait=started_wait,
                ended_by=ENDED_BY_WAIT if started_wait else ENDED_BY_OPEN,
            ),
        )


def _executor(manager: TaskManager, limit: int | None) -> LLMTurnExecutor:
    def unexpected(name):
        def fail(*args, **kwargs):
            raise AssertionError(f"Undeclared test interaction: {name}")

        return fail

    tasks = {item.name: unexpected(item.name) for item in fields(TurnTaskOperations)}
    tasks.update(runtime=TaskOperationRuntime(), objective_work_coordinator=None, count_started_waits=manager.count_started_waits)
    effects = {item.name: unexpected(item.name) for item in fields(TurnRuntimeEffects)}
    return LLMTurnExecutor(
        settings=lambda: SimpleNamespace(id="worker_1", name="worker", max_waits_per_task=limit),
        model=lambda: SimpleNamespace(messages=[]),
        context=lambda: None,
        debug_dump=lambda: None,
        logger=logging.getLogger("task-wait-limit-test"),
        tasks=TurnTaskOperations(**tasks),
        effects=TurnRuntimeEffects(**effects),
    )


def _turn(manager: TaskManager) -> _TurnState:
    info = manager.get_task_info("run_1")
    turn = _TurnState(msg_content=info.task, msg_header=info.header, msg_meta=info.meta)
    turn.active_task_id = "run_1"
    return turn


ESCALATE = StructuredAgentTurnDecision(
    actions=[
        DelegateTaskAction(
            task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement="Confirm two IDs."),
            manager_escalation=ManagerEscalationContext(escalation_type="needs_user_input"),
        )
    ]
)
REPORT_AND_FINISH = StructuredAgentTurnDecision(
    actions=[
        DelegateTaskAction(
            task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement="Changed two pages."),
            manager_escalation=ManagerEscalationContext(escalation_type="worker_result"),
        ),
        TaskResponseAction(task=StructuredTaskPayload(task_type=MessageMetaType.RESPONSE, answer="done")),
    ]
)


def test_the_sixth_wait_is_refused_before_anything_is_sent(tmp_path, caplog):
    manager = _manager(tmp_path)
    _record_waits(manager, LIMIT)

    with caplog.at_level(logging.WARNING, logger="task-wait-limit-test"):
        with pytest.raises(TaskWaitLimitReached) as stopped:
            asyncio.run(_executor(manager, LIMIT)._stop_at_wait_limit(_turn(manager), ESCALATE))

    assert (stopped.value.task_id, stopped.value.waits, stopped.value.limit) == ("run_1", LIMIT, LIMIT)
    assert "event=task_wait_limit_reached" in caplog.text


def _failing_agent(manager: TaskManager) -> SimpleNamespace:
    return SimpleNamespace(
        id="worker_1",
        name="worker",
        team_id="team",
        named_agent_type="KnowledgeCurator",
        task_manager=manager,
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        send_task_error_response=AsyncMock(),
        notify_context_after_turn=AsyncMock(),
        logger=logging.getLogger("task-wait-limit-test"),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=None),
        protocol1=AgentProtocol1Collaborators(custody_release=None),
        stores=AgentStoreRegistry(
            conversation_store=None,
            conversation_compactor=None,
            conversation_artifact_offloader=None,
            conversation_summary_generator=None,
        ),
    )
