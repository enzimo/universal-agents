"""Execution readiness must survive an access-request resume and final review."""

import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.task_human_interaction_blockers import (
    record_human_interaction_blocker,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_steering_runtime import (
    StrandsInterruptedTurnSession,
    resume_interrupted_task_turn,
)
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import (
    Task,
    TaskSteering,
    TaskSteeringInterruptRecord,
)
from custom_messages.enums import (
    ExecutionPlanItemStatus,
    MessageMetaType,
    ProgressState,
    TaskSteeringType,
)
from tests.task_work_support import strands_parts


@pytest.fixture
def manager(tmp_path):
    manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    manager.set_owner_identity("manager", "Manager", "team", "TeamArchitect")
    return manager


def add_task(manager, task_id="audit"):
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Audit schedules",
    )
    manager.add_task(
        task,
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
        MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="alice", delivery_ref="dr_" + "A" * 43
            )
        ),
        owner_person_id="alice",
    )
    return task


@pytest.mark.parametrize(
    "state",
    [
        ProgressState.WAITING,
        ProgressState.PAUSED,
        ProgressState.COMPLETED,
        ProgressState.FAILED,
        ProgressState.CANCELLED,
    ],
)
def test_nonrunnable_transition_removes_queue_entry_and_enqueue_refuses_it(
    manager, state
):
    task = add_task(manager)
    manager.update_main_task_state(
        task.task_id, state, datetime.now(timezone.utc).isoformat()
    )
    assert task.task_id not in manager.task_state.task_queue
    assert not manager.enqueue_task(task.task_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt_again", [False, True])
async def test_access_resume_clears_old_blocker_before_final_review(
    manager, monkeypatch, interrupt_again
):
    task = add_task(manager)
    manager.get_next_task_to_process()
    now = datetime.now(timezone.utc).isoformat()
    manager.update_main_task_state(task.task_id, ProgressState.WAITING, now)
    manager.upsert_execution_plan_item(
        task.task_id,
        title="Review remaining anomaly",
        rationale="Need truthful caveats",
        status=ExecutionPlanItemStatus.PLANNED,
    )
    record_human_interaction_blocker(
        manager,
        task.task_id,
        {
            "kind": "access_request",
            "access_request_id": "areq_old",
            "interrupt_id": "interrupt_old",
        },
    )

    async def invoke(*args, **kwargs):
        assert task.task_id not in manager.task_state.human_interaction_blockers
        return SimpleNamespace(
            stop_reason="interrupt" if interrupt_again else "end_turn"
        )

    async def next_interrupt(*args, **kwargs):
        record_human_interaction_blocker(
            manager,
            task.task_id,
            {
                "kind": "access_request",
                "access_request_id": "areq_new",
                "interrupt_id": "interrupt_new",
            },
        )
        manager.update_main_task_state(task.task_id, ProgressState.WAITING, now)

    monkeypatch.setattr(
        "custom_agents.task_steering_runtime.send_interrupt_request_for_result",
        next_interrupt,
    )

    sdk = SimpleNamespace(invoke_async=invoke)
    session = StrandsInterruptedTurnSession(
        task.task_id,
        strands_parts(sdk),
        {},
        lambda **_: None,
        "prompt",
        task,
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        now,
        [
            TaskSteeringInterruptRecord(
                interrupt_id="interrupt_old",
                reason={"access_request_id": "areq_old"},
            )
        ],
    )
    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=task.task_id,
        interrupt_responses=[
            {
                "interrupt_id": "interrupt_old",
                "response": {
                    "access_request_id": "areq_old",
                    "status": "granted",
                },
            }
        ],
    )

    async def dispatch(_agent, **kwargs):
        assert manager.plan_coordinator.begin_final_review_if_needed(
            task.task_id, attempted_answer="Audit complete with caveats"
        )
        manager.runtime_operations_coordinator.project_task_state_after_batch(
            task.task_id, batch_id="batch_review", reason="Resumed output committed"
        )
        return Task(
            task_id=task.task_id,
            task_type=MessageMetaType.RESPONSE,
            answer="Audit complete with caveats",
        )

    agent = SimpleNamespace(
        id="manager",
        name="Manager",
        task_manager=manager,
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={task.task_id: session},
            pending_interrupt_responses={task.task_id: steering},
            pending_proactive_task_steering={},
            running_turns={},
        ),
        # A resumed turn checks for unread guidance after its call (task_steering_runtime).
        strands_runtime=AgentStrandsRuntimeState(strands_agent=sdk),
        _strands_agent_replacement_required=True,
        is_executing=False,
        schedule_workers={},
        logger=logging.getLogger(__name__),
        refresh_self_agent_state=AsyncMock(),
        apply_task_processing_result=AsyncMock(),
        turn_executor=SimpleNamespace(
            _apply_agent_result_transformer=lambda _, result: result,
            yield_for_missing_work_skills=AsyncMock(return_value=None),  # no work session
            prepare_turn_decision=AsyncMock(),
            # Saves a note when the outbox held the turn's answer back.
            record_held_answer_work=AsyncMock(),
            decode_result=lambda **_: SimpleNamespace(
                decision=None, structured_output_details=None
            ),
        ),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    from unittest.mock import patch

    with patch("custom_agents.turn_action_outbox_runtime._execute_turn_decision_outbox", new=dispatch):
        await resume_interrupted_task_turn(agent, task.task_id)
    if interrupt_again:
        agent.turn_executor.prepare_turn_decision.assert_not_awaited()
        assert (
            manager.task_state.human_interaction_blockers[task.task_id][
                "access_request_id"
            ]
            == "areq_new"
        )
        assert manager.get_next_task_to_process() is None
        return
    agent.turn_executor.prepare_turn_decision.assert_awaited_once_with(
        msg_content=task,
        msg_header=session.msg_header,
        msg_meta=session.msg_meta,
        task_id=task.task_id,
        decision=None,
        strands_agent=sdk,
        decision_tool_name="",
    )
    agent.turn_executor.record_held_answer_work.assert_awaited_once()
    assert manager.get_task_info(task.task_id).state == ProgressState.PARTIAL
    assert manager.get_next_task_to_process() == task.task_id
    manager.update_main_task_state(task.task_id, ProgressState.IN_PROGRESS, now)
    assert manager.plan_coordinator.begin_final_review_if_needed(task.task_id) is None


def test_failed_dequeue_persistence_keeps_ready_task(manager, monkeypatch):
    task = add_task(manager)

    def unavailable():
        raise OSError("Database temporarily unavailable")

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", unavailable)
    with pytest.raises(OSError):
        manager.get_next_task_to_process()
    assert list(manager.task_state.task_queue) == [task.task_id]


def notification_agent(manager):
    from custom_agents.task_queue_notifications import QueuePressureNotifications

    return SimpleNamespace(
        task_manager=manager,
        id="manager",
        name="Manager",
        is_team_lead=True,
        protocol1=AgentProtocol1Collaborators(queue_pressure_notifications=QueuePressureNotifications()),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        logger=logging.getLogger(__name__),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )


def test_bubbled_subtask_entries_do_not_trigger_parent_safety_notices_or_suppress_final_review(
    manager,
) -> None:
    """PR #256: bubbled worker safety/final-review history entries never count as the parent's own."""

    from custom_agents.task_queue_safety import (
        FINAL_REVIEW_STALLED_EVENT,
        QUEUE_REPAIR_EVENT,
        _inspect_final_review,
        pending_safety_notices,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
    from custom_messages.enums import (
        MessageMetaType,
        TaskHistoryImportance,
        TaskHistoryType,
    )
    from custom_messages.records.task_results import TaskResultUpdate

    parent = add_task(manager)
    assert manager.add_subtask(
        parent.task_id,
        Task(
            task_id="sub_safety_1",
            parent_task_id=parent.task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="worker step",
        ),
        MessageHeader(from_agent_id="manager", to_routing_path="team_Worker"),
        MessageMeta(msg_correlation_id="corr_sub", conversation_id="conv-1", to_named_agent_type="Worker"),
    )
    worker_entries = [
        TaskHistoryEntry(
            summary="worker queue repair",
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={"event": QUEUE_REPAIR_EVENT},
        ),
        TaskHistoryEntry(
            summary="worker final review stalled",
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={"event": FINAL_REVIEW_STALLED_EVENT},
        ),
    ]
    assert manager.update_task_result("sub_safety_1", TaskResultUpdate(execution_history=worker_entries)) is not None
    manager.bubble_subtask_result(parent.task_id, "sub_safety_1")
    manager.update_main_task_state(
        "sub_safety_1", ProgressState.COMPLETED, datetime.now(timezone.utc).isoformat()
    )

    notices = pending_safety_notices(manager)
    assert notices == []

    manager.plan_state.final_review_pending_task_ids.add(parent.task_id)
    manager.update_main_task_state(
        parent.task_id, ProgressState.WAITING, datetime.now(timezone.utc).isoformat()
    )
    parent_info = manager.get_task_info(parent.task_id)
    assert parent_info is not None
    _inspect_final_review(manager, parent_info)
    updated_parent = manager.get_task_info(parent.task_id)
    assert updated_parent is not None
    assert updated_parent.state == ProgressState.PAUSED
    own_stalled = [
        entry
        for entry in updated_parent.task.execution_history
        if entry.entry_type != TaskHistoryType.SUBTASK_EVENT
        and (entry.details or {}).get("event") == FINAL_REVIEW_STALLED_EVENT
    ]
    assert len(own_stalled) == 1
