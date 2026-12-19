"""Maintain a runnable queue independently of model execution budgets."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Any, Protocol

from runtime_hosting.execution_lanes import lane_for_task
from custom_messages.contracts.task_v1 import entry_written_by_this_task
from custom_messages.enums import ProgressState, TaskHistoryImportance, TaskHistoryType
from runtime_hosting.agent_execution import MAIN_LANE
from ua_kernel.agent_roles import (
    TaskCommands,
    TaskLookup,
    TaskPlanLinks,
    TaskQueueStats,
    TaskStatePredicates,
)


class _ReadyTaskHost(TaskLookup, TaskStatePredicates, Protocol):
    pass


class _QueueSafetyHost(TaskLookup, TaskQueueStats, TaskStatePredicates, TaskCommands, TaskPlanLinks, Protocol):
    @property
    def runtime_snapshot_coordinator(self) -> Any: ...
    @property
    def runtime_operations_coordinator(self) -> Any: ...
    def can_start_new_task(self) -> bool: ...

QUEUE_REPAIR_EVENT = "task_queue_nonrunnable_removed"
QUEUE_NOTICE_EVENT = "task_queue_safety_notice_sent"
FINAL_REVIEW_WAIT_EVENT = "final_review_wait_detected"
FINAL_REVIEW_STALLED_EVENT = "final_review_stalled"
SAFETY_EVENTS = frozenset(
    {QUEUE_REPAIR_EVENT, FINAL_REVIEW_WAIT_EVENT, FINAL_REVIEW_STALLED_EVENT}
)


def is_awaiting_custody(manager: TaskLookup, task_id: str) -> bool:
    """Whether ``task_id`` was admitted locally on protocol 1 and still waits for ``custody.confirmed``."""

    info = manager.get_task_info(task_id)
    return bool(info is not None and getattr(info, "awaiting_custody", False))


def is_steering_held(manager: Any, task_id: str) -> bool:
    """Whether ``task_id`` is on an active worker steering hold (Phase 4 Step 5)."""

    checker = getattr(manager, "_is_task_actively_steering_held", None)
    return bool(callable(checker) and checker(task_id))


def is_ready(manager: _ReadyTaskHost, task_id: str) -> bool:
    info = manager.get_task_info(task_id)
    return bool(
        info is not None
        and manager.is_locally_executable_task(task_id)
        and manager.is_runnable_state(info.state)
        and task_id not in manager.task_state.human_interaction_blockers
        and manager.get_pending_recoverable_pause(task_id) is None
    )


def remove_queue_entry(manager: TaskStatePredicates, task_id: str) -> None:
    """Called within the state transition's persistence boundary."""
    manager.task_state.task_queue = deque(
        item for item in manager.task_state.task_queue if item != task_id
    )


def enqueue_priority_task(manager: _QueueSafetyHost, task_id: str) -> bool:
    """Place ``task_id`` at the front of ``task_queue`` without duplicating it (Phase 4 Step 5, C39).

    Delegates to ``manager.enqueue_task(task_id, front=True)`` whenever ``manager`` provides
    it (including real ``TaskManager`` instances), keeping a single queue-mutation and
    persistence path. For minimal test doubles without ``enqueue_task``, promotes directly
    on ``task_state.task_queue`` with rollback on persistence failure.
    """

    enqueue_fn = getattr(manager, "enqueue_task", None)
    if callable(enqueue_fn):
        return bool(enqueue_fn(task_id, front=True))
    if not is_ready(manager, task_id):
        return False
    queue = manager.task_state.task_queue
    previous = deque(queue)
    filtered = deque(item for item in queue if item != task_id)
    filtered.appendleft(task_id)
    manager.task_state.task_queue = filtered
    try:
        manager.runtime_snapshot_coordinator._persist_runtime_state(task_id=task_id)
    except Exception:
        manager.task_state.task_queue = previous
        raise
    return True


def reconcile_queue(manager: _QueueSafetyHost) -> None:
    """Remove invalid entries once instead of polling them forever.

    Retain task and blocker records. Only their authoritative resolution path
    may make the task runnable again. This also handles old persisted queues.
    """
    for task_id in tuple(dict.fromkeys(manager.task_state.task_queue)):
        if is_ready(manager, task_id):
            continue
        info = manager.get_task_info(task_id)
        remove_queue_entry(manager, task_id)
        manager.logger.warning(
            "Removed non-runnable task from execution queue. event=%s task_id=%s state=%s",
            QUEUE_REPAIR_EVENT,
            task_id,
            info.state.value if info else "missing",
        )
        if info is not None and not manager.is_terminal_state(info.state):
            manager.append_history_entry(
                task_id,
                "Removed a stale execution-queue entry. The task remains tracked and cannot block other ready work.",
                entry_type=TaskHistoryType.ERROR_EVENT,
                importance=TaskHistoryImportance.HIGH,
                details={"event": QUEUE_REPAIR_EVENT, "state": info.state.value},
            )
        manager.runtime_snapshot_coordinator._persist_runtime_state()


def next_ready_task(manager: _QueueSafetyHost, lane: str = MAIN_LANE) -> str | None:
    """Take the first ready task of ``lane`` off the queue (``runtime_hosting.execution_lanes``).

    The main lane takes one only while the main slot is free; a parallel
    lane's own holder asks only when its lane is free. Tasks of other lanes
    keep their places.
    """

    if lane == MAIN_LANE and not manager.can_start_new_task():
        return None
    reconcile_queue(manager)
    queue = manager.task_state.task_queue
    position = next(
        (
            index
            for index, task_id in enumerate(queue)
            if lane_for_task(manager, task_id) == lane
            and not is_awaiting_custody(manager, task_id)
            and not is_steering_held(manager, task_id)
        ),
        None,
    )
    if position is None:
        return None
    previous = deque(queue)
    task_id = queue[position]
    del queue[position]
    try:
        manager.runtime_snapshot_coordinator._persist_runtime_state()
    except Exception:
        manager.task_state.task_queue = previous
        raise
    manager.logger.info("Next task to process: %s lane=%s", task_id, lane)
    manager.check_queue_backlog_warning()
    return str(task_id)


def queued_parallel_lanes(manager: _QueueSafetyHost) -> list[str]:
    """The parallel lanes with a ready task waiting in the queue, in queue order."""

    reconcile_queue(manager)
    lanes: list[str] = []
    for task_id in manager.task_state.task_queue:
        if is_awaiting_custody(manager, task_id) or is_steering_held(manager, task_id):
            continue
        lane = lane_for_task(manager, task_id)
        if lane != MAIN_LANE and lane not in lanes:
            lanes.append(lane)
    return lanes


def _inspect_final_review(manager: _QueueSafetyHost, info: Any) -> None:
    task_id = info.task.task_id
    if (
        not manager.plan_coordinator.is_final_review_pending(task_id)
        or info.state != ProgressState.WAITING
    ):
        return
    if manager.runtime_operations_coordinator.get_active_runtime_lease(task_id):
        return
    waiting = bool(
        task_id in manager.task_state.human_interaction_blockers
        or manager.is_waiting_on_task_query(task_id)
        or manager.has_pending_subtasks(task_id)
        or manager.plan_coordinator.is_plan_execution_root_active(task_id)
        or manager.get_pending_recoverable_pause(task_id)
    )
    event = FINAL_REVIEW_WAIT_EVENT if waiting else FINAL_REVIEW_STALLED_EVENT
    if any(
        entry_written_by_this_task(entry, events=event)
        for entry in info.task.execution_history
    ):
        return
    if not waiting:
        manager.update_main_task_state(
            task_id, ProgressState.PAUSED, datetime.now(timezone.utc).isoformat()
        )
    summary = (
        "The final response is held for review while this task waits for a decision or unfinished work."
        if waiting
        else "The final review stopped without a recorded reason to wait. The runtime paused the task instead of retrying it."
    )
    manager.logger.warning("event=%s task_id=%s", event, task_id)
    manager.append_history_entry(
        task_id,
        summary,
        entry_type=TaskHistoryType.ERROR_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={"event": event},
    )


def pending_safety_notices(manager: _QueueSafetyHost) -> list[tuple[Any, Any]]:
    """Run on the scheduler's existing tick, even when no model turn can run."""
    reconcile_queue(manager)
    notices: list[tuple[Any, Any]] = []
    for info in manager.get_locally_executable_task_infos():
        if manager.is_terminal_state(info.state):
            continue
        _inspect_final_review(manager, info)
        history = info.task.execution_history
        delivered = {
            (entry.details or {}).get("source_entry_id")
            for entry in history
            if entry_written_by_this_task(entry, events=QUEUE_NOTICE_EVENT)
        }
        notices.extend(
            (info, entry)
            for entry in history
            if entry_written_by_this_task(entry, events=SAFETY_EVENTS)
            and entry.entry_id not in delivered
        )
    return notices
