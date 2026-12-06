"""Execution readiness must survive an access-request resume and final review."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
import logging

import pytest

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
