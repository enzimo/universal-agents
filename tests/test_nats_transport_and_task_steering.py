from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_agents import control_runtime, task_message_runtime
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.task_manager import TaskInfo
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.task_runtime_state import TaskRuntimeState
from custom_agents.task_steering_runtime import (
    StrandsInterruptedTurnSession,
    _build_interrupt_response_blocks,
    ensure_fresh_strands_agent_for_new_turn,
    send_interrupt_request_for_result,
)
from custom_agents.turn_failure_runtime import UnroutableTaskInterruptError
from custom_messages.contracts.routing_v1 import (
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import (
    Task,
    TaskSteering,
    TaskSteeringInterruptRecord,
)
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    TaskSteeringStatus,
    TaskSteeringType,
)
from custom_tools.runtime_context import task_work
from tests.task_work_support import bind_turn, strands_parts


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_route", ["gateway", "agent_requester", None])
async def test_upstream_input_interrupt_is_refused_without_mutating_state(reply_route) -> None:
    """Any upstream (non-local-wait) Strands interrupt is refused before mutating task state."""

    task = Task(
        task_id="task_input_interrupt",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Ask which account to use.",
    )
    task_manager = SimpleNamespace(operations_runtime=TaskOperationRuntime(), append_history_entry=MagicMock(), update_main_task_state=MagicMock(), task_state=TaskRuntimeState(
            tasks={task.task_id: object()}, human_interaction_blockers={}
        ), runtime_snapshot_coordinator=SimpleNamespace(_persist_runtime_state=lambda: None))
    agent = SimpleNamespace(
        id="agent_requester",
        name="Requester",
        named_agent_type="TeamArchitect",
        team_id="team_1",
        task_manager=task_manager,
        turn_execution=AgentTurnExecutionState(interrupted_turn_sessions={}),
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
        named_agent_type_queue_map={},
        logger=MagicMock(),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
    )
    result = SimpleNamespace(
        interrupts=[
            SimpleNamespace(id="interrupt_input", name="ask_person", reason={"kind": "question"})
        ]
    )

    bind_turn(task.task_id)
    with pytest.raises(UnroutableTaskInterruptError, match="Upstream Strands interrupt requests are not supported"):
        await send_interrupt_request_for_result(
            agent,
            result=result,
            task=task,
            msg_header=MessageHeader(
                from_agent_id=reply_route,
                response_routing_key=reply_route,
            ),
            msg_meta=MessageMeta(
                msg_correlation_id="corr_input",
                conversation_id="conversation_input",
            ),
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            full_prompt="prompt",
        )
    assert not agent.turn_execution.interrupted_turn_sessions
    assert not task_manager.task_state.human_interaction_blockers
    task_manager.append_history_entry.assert_not_called()
    task_manager.update_main_task_state.assert_not_called()
    agent.team_comms.send_message.assert_not_awaited()


def test_new_turn_rotates_away_from_live_interrupted_strands_agent() -> None:
    interrupted = strands_parts(object())
    replacement = strands_parts(object())
    interrupted.replace_before_next_turn = True  # a session holds it
    session = StrandsInterruptedTurnSession(
        task_id="task_waiting",
        strands=interrupted,
        invoke_kwargs={},
        callback_handler=lambda **_: None,
        full_prompt="prompt",
        msg_content=Task(
            task_type=MessageMetaType.REQUEST,
            problem_statement="wait for permission",
        ),
        msg_header=MessageHeader(from_agent_id="gateway"),
        msg_meta=MessageMeta(msg_correlation_id="corr_waiting"),
        created_at="2026-08-19T00:00:00+00:00",
        interrupts=[TaskSteeringInterruptRecord(interrupt_id="interrupt_waiting")],
    )
    agent = SimpleNamespace(
        id="manager",
        strands_runtime=AgentStrandsRuntimeState(
            strands_parts=interrupted,
            strands_agent=interrupted.agent,
        ),
        turn_execution=AgentTurnExecutionState(interrupted_turn_sessions={"task_waiting": session}),
        logger=MagicMock(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    def create_replacement() -> None:
        agent.strands_runtime.strands_parts, agent.strands_runtime.strands_agent = replacement, replacement.agent

    agent.create_strands_agent = create_replacement

    with task_work("task_new") as work:
        assert ensure_fresh_strands_agent_for_new_turn(agent, task_id="task_new")
    # The new turn calls the new agent; the paused turn keeps its own.
    assert work.strands is replacement
    assert agent.strands_runtime.strands_agent is replacement.agent
    assert agent.turn_execution.interrupted_turn_sessions["task_waiting"].strands is interrupted


@pytest.mark.asyncio
async def test_stop_cancellation_discards_live_interrupt_session(monkeypatch) -> None:
    task_id = "task_stopped"
    task_info = TaskInfo(
        Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="stop this task",
        ),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(msg_correlation_id="corr_stopped"),
        owner_person_id=None,
    )
    task_info.update_state(ProgressState.WAITING, "2026-08-19T00:00:00+00:00")
    interrupted = strands_parts(object())
    session = StrandsInterruptedTurnSession(
        task_id=task_id,
        strands=interrupted,
        invoke_kwargs={},
        callback_handler=lambda **_: None,
        full_prompt="prompt",
        msg_content=task_info.task,
        msg_header=task_info.header,
        msg_meta=task_info.meta,
        created_at="2026-08-19T00:00:00+00:00",
        interrupts=[TaskSteeringInterruptRecord(interrupt_id="interrupt_stopped")],
    )
    task_manager = SimpleNamespace(operations_runtime=TaskOperationRuntime(), get_execution_graph_task_infos=lambda candidate: (
            [task_info] if candidate == task_id else []
        ), get_parent_task_id=lambda _task_id: None, is_terminal_state=lambda state: (
            state
            in {ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED}
        ), get_pending_subtasks=lambda _task_id: [], get_subtasks=lambda _task_id: [], get_task_info=lambda candidate: task_info if candidate == task_id else None, append_history_entry=MagicMock(), cancel_task=MagicMock(), task_state=TaskRuntimeState(human_interaction_blockers={}), runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda candidate: candidate), runtime_snapshot_coordinator=SimpleNamespace(_persist_runtime_state=lambda: None))
    agent = SimpleNamespace(
        id="manager",
        task_manager=task_manager,
        strands_runtime=AgentStrandsRuntimeState(strands_agent=interrupted.agent),
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={task_id: session},
            pending_interrupt_responses={},
            pending_proactive_task_steering={},
        ),
        finalize_conversation_turn=AsyncMock(),
        logger=MagicMock(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    send_cancel = AsyncMock()
    monkeypatch.setattr(control_runtime, "send_task_cancel_response", send_cancel)

    result = await control_runtime.cancel_task_tree_locally(
        agent,
        task_info=task_info,
        reason="Stop requested by user.",
        signal_pending_subtasks=True,
    )

    assert result["cancelled_task_count"] == 1
    assert agent.turn_execution.interrupted_turn_sessions == {}
    # Its agent still holds the interrupt, so no later turn may reuse it.
    assert interrupted.replace_before_next_turn is True
    task_manager.cancel_task.assert_called_once()
    assert task_manager.cancel_task.call_args.args[:2] == (
        task_id,
        "Stop requested by user.",
    )
    datetime.fromisoformat(task_manager.cancel_task.call_args.args[2])
    send_cancel.assert_awaited_once()


def test_interrupt_response_blocks_fill_missing_interrupt_ids_from_live_session() -> (
    None
):
    interrupt = TaskSteeringInterruptRecord(interrupt_id="intr_1", name="approval")
    session = StrandsInterruptedTurnSession(
        task_id="task_123",
        strands=strands_parts(object()),
        invoke_kwargs={},
        callback_handler=lambda **_: None,
        full_prompt="prompt",
        msg_content=Task(
            task_type=MessageMetaType.REQUEST, problem_statement="do work"
        ),
        msg_header=MessageHeader(from_agent_id="agent_1", to_routing_path="agent_2"),
        msg_meta=MessageMeta(msg_correlation_id="corr_123"),
        created_at="2026-05-28T00:00:00+00:00",
        interrupts=[interrupt],
    )
    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id="task_123",
        guidance_text="approved",
        interrupt_responses=[{"response": "approved"}],
    )

    blocks = _build_interrupt_response_blocks(session, steering)

    assert blocks == [
        {"interruptResponse": {"response": "approved", "interruptId": "intr_1"}}
    ]


@pytest.mark.asyncio
async def test_terminal_task_response_is_deferred_when_pending_guidance_exists() -> (
    None
):
    task_id = "task_steer_late"
    task_manager = MagicMock()
    task_manager.operations_runtime = TaskOperationRuntime()
    task_manager.append_history_entry.return_value = True
    task_manager.append_runtime_resume_directive.return_value = None
    task_manager.update_main_task_state.return_value = None
    task_manager.enqueue_task.return_value = None
    task_manager.get_task_info.return_value = SimpleNamespace(task=Task(task_id=task_id, task_type=MessageMetaType.REQUEST))
    agent = SimpleNamespace(
        turn_execution=AgentTurnExecutionState(
            pending_proactive_task_steering={
            task_id: [
                TaskSteering(
                    steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
                    target_task_id=task_id,
                    guidance_text="Use shrimp instead of crawfish.",
                    status=TaskSteeringStatus.ACCEPTED,
                )
            ]
        },
        ),
        task_manager=task_manager,
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    task_result = Task(
        task_type=MessageMetaType.RESPONSE, problem_statement="draft answer"
    )

    await task_message_runtime.apply_task_processing_result(
        agent,
        task_id,
        SimpleNamespace(
            task=Task(task_type=MessageMetaType.REQUEST, problem_statement="recipes")
        ),
        task_result,
    )

    task_manager.append_runtime_resume_directive.assert_called_once()
    directive = task_manager.append_runtime_resume_directive.call_args.args[1]
    assert "Use shrimp instead of crawfish." in directive
    task_manager.update_main_task_state.assert_called_once()
    assert (
        task_manager.update_main_task_state.call_args.args[1] == ProgressState.ACCEPTED
    )
    task_manager.enqueue_task.assert_called_once_with(task_id, front=True)
    assert agent.turn_execution.pending_proactive_task_steering == {}
