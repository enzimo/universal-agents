"""Execution readiness must survive an access-request resume and final review."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
import asyncio
import logging

import pytest

from custom_agents.task_human_interaction_blockers import record_human_interaction_blocker
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
)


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
                canonical_user_id="alice", session_key="session_alice"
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


def test_preempted_task_stays_paused_outside_ready_queue(manager):
    first = add_task(manager)
    second = add_task(manager, "second")
    now = datetime.now(timezone.utc).isoformat()
    manager.update_main_task_state(first.task_id, ProgressState.IN_PROGRESS, now)
    manager.update_main_task_state(second.task_id, ProgressState.IN_PROGRESS, now)
    assert manager.get_task_info(first.task_id).state == ProgressState.PAUSED
    assert first.task_id not in manager.task_state.task_queue
    manager.update_main_task_state(second.task_id, ProgressState.COMPLETED, now)
    assert manager.get_next_task_to_process() is None


def test_failed_dequeue_persistence_keeps_ready_task(manager, monkeypatch):
    task = add_task(manager)

    def unavailable():
        raise OSError("Database temporarily unavailable")

    monkeypatch.setattr(manager, "_persist_runtime_state", unavailable)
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
        _queue_pressure_notifications=QueuePressureNotifications(),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _logger=logging.getLogger(__name__),
    )


@pytest.mark.live
@pytest.mark.integration
@pytest.mark.nats
@pytest.mark.asyncio
async def test_queue_safety_notice_reaches_requester_through_jetstream(manager):
    from custom_agents.task_queue_notifications import check_queue_pressure
    from custom_tools.comms_tools import TeamComms
    from test_live_nats_replacement_semantics import _adapter, _subscribe_queue, _team

    team = _team("queue_safety")
    adapter = _adapter(team)
    route = f"{team}_gateway_response"
    try:
        await adapter.connect(reconcile_topology=True)
        responses = await _subscribe_queue(
            adapter,
            name="responses",
            routing_key=route,
            durable_name=adapter.mapper.durable_name("responses"),
        )
        task = add_task(manager)
        info = manager.get_task_info(task.task_id)
        info.header.response_routing_key = route
        manager.update_main_task_state(
            task.task_id, ProgressState.WAITING, datetime.now(timezone.utc).isoformat()
        )
        blocker = {"kind": "access_request", "access_request_id": "pending"}
        record_human_interaction_blocker(manager, task.task_id, blocker)
        manager.task_state.task_queue.appendleft(task.task_id)
        agent = notification_agent(manager)
        agent.team_comms = TeamComms(team_id=team, nats_adapter=adapter)
        await check_queue_pressure(agent)
        delivered = await asyncio.wait_for(responses.get(), timeout=3)
        envelope = delivered.envelope
        assert envelope.msg_content.reason == "task_queue_safety"
        assert envelope.msg_content.source_task_id == task.task_id
        assert envelope.msg_meta.gateway_context.canonical_user_id == "alice"
        assert envelope.msg_meta.msg_correlation_id != info.meta.msg_correlation_id
        await delivered.ack()
        assert manager.task_state.human_interaction_blockers[task.task_id] == blocker
        assert not manager.task_state.task_queue
    finally:
        await adapter.close()


def test_bubbled_subtask_entries_do_not_trigger_parent_safety_notices_or_suppress_final_review(
    manager,
) -> None:
    """F8: bubbled worker safety/final-review history entries never count as the parent's own."""
    from custom_agents.task_queue_safety import (
        FINAL_REVIEW_STALLED_EVENT,
        QUEUE_REPAIR_EVENT,
        _inspect_final_review,
        pending_safety_notices,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
    from custom_messages.enums import MessageMetaType, TaskHistoryImportance, TaskHistoryType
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

    # Bubbled worker entries do not produce safety notices under the parent task.
    notices = pending_safety_notices(manager)
    assert notices == []

    # Nor does a bubbled worker final_review_stalled entry suppress the parent's own check.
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
