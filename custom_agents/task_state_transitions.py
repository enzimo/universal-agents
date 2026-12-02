"""Shared task history and atomic state-transition helpers outside the TaskManager facade.

Extracted so single-write persistence paths (atomic wait staging and atomic
note-based wait resume) share the exact same task-link resolution and in-memory
state-transition rules as ``TaskManager`` without growing the facade class.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any, Dict, Optional

from custom_agents.execution_lanes import lane_for_task
from custom_agents.task_human_interaction_blockers import is_wait_blocker
from custom_agents.task_queue_safety import is_ready
from custom_agents.task_runtime_state import (
    TurnStartNotes,
    add_runtime_resume_directive,
    release_turn_start_notes,
    restore_turn_start_notes,
    snapshot_turn_start_notes,
)
from custom_messages.contracts.task_v1 import TaskHistoryEntry
from custom_messages.enums import (
    ProgressState,
    TaskHistoryImportance,
    TaskHistorySource,
    TaskHistoryType,
)
from runtime_hosting.agent_execution import MAIN_LANE

logger = logging.getLogger(__name__)


def build_task_history_entry(
    manager: Any,
    task_id: str,
    summary: str,
    *,
    source: TaskHistorySource = TaskHistorySource.SYSTEM,
    entry_type: TaskHistoryType = TaskHistoryType.TASK_EVENT,
    importance: TaskHistoryImportance = TaskHistoryImportance.NORMAL,
    timestamp: Optional[str] = None,
    agent_name: Optional[str] = None,
    agent_id: Optional[str] = None,
    related_task_id: Optional[str] = None,
    plan_step_id: Optional[str] = None,
    tracks_to_plan: Optional[bool] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Optional[TaskHistoryEntry]:
    """Build a task-linked history entry without mutating or persisting state."""

    task_info = manager.get_task_info(task_id)
    if not task_info:
        return None
    plan_id = manager._ensure_task_plan_link(task_info, create=False)
    objective_id = manager._get_task_objective_id_from_context(task_id)
    if objective_id is None and plan_id:
        objective = manager._get_objective_for_plan_id(plan_id)
        objective_id = objective.objective_id if objective else None
    entry: TaskHistoryEntry = manager._build_history_entry(
        summary,
        source=source,
        entry_type=entry_type,
        importance=importance,
        timestamp=timestamp,
        agent_name=agent_name,
        agent_id=agent_id,
        related_task_id=related_task_id,
        plan_step_id=plan_step_id,
        tracks_to_plan=tracks_to_plan,
        details=details,
    )
    entry.objective_id = objective_id
    entry.plan_id = plan_id
    return entry


def apply_task_state_tracking(
    manager: Any, task_info: Any, new_state: ProgressState, timestamp: str
) -> None:
    """Apply the local execution-slot and waiting-set updates for a state transition.

    Shared by ``TaskManager.update_main_task_state`` and atomic transitions in
    this module so queue/slot/waiting tracking cannot drift apart.
    """

    task_id = task_info.task.task_id
    is_top_level = task_info.task.parent_task_id is None
    is_locally_executable = manager.is_locally_executable_task(task_id)
    is_blocked = manager.is_blocked_state(new_state)
    if not is_locally_executable:
        if is_top_level and not is_blocked:
            manager.task_state.waiting_top_level_task_ids.discard(task_id)
        return
    if manager.is_executing_state(new_state):
        if new_state == ProgressState.IN_PROGRESS:
            manager.plan_state.final_review_pending_task_ids.discard(task_id)
        # A parallel request runs in its own lane beside the main slot
        # (custom_agents.execution_lanes): it neither takes nor preempts it.
        if lane_for_task(manager, task_id) == MAIN_LANE:
            manager._take_main_slot(task_id, timestamp)
        if is_top_level:
            manager.task_state.waiting_top_level_task_ids.discard(task_id)
        return
    if is_blocked:
        if is_top_level:
            manager.task_state.waiting_top_level_task_ids.add(task_id)
        if task_id == manager.task_state.current_in_progress_task_id:
            manager.task_state.current_in_progress_task_id = None
            manager._logger.info(
                f"Task {task_id} is {new_state.value.upper()}. Execution slot released."
            )
        return
    if task_id == manager.task_state.current_in_progress_task_id:
        manager.task_state.current_in_progress_task_id = None
        manager._logger.info(
            f"Task {task_id} finished processing. No task is currently IN_PROGRESS."
        )
        manager.task_state.waiting_top_level_task_ids.discard(task_id)
    elif is_top_level:
        manager.task_state.waiting_top_level_task_ids.discard(task_id)


def record_blocker_with_history(
    host: Any,
    task_id: str,
    blocker: dict[str, Any],
    *,
    history_summary: str,
    history_details: dict[str, Any],
    entry_type: TaskHistoryType = TaskHistoryType.QUERY_EVENT,
    importance: TaskHistoryImportance = TaskHistoryImportance.HIGH,
    release_notes: TurnStartNotes | None = None,
) -> bool:
    """Persist a task history entry, blocker record, and optional start-note release in one write.

    Rolls back every in-memory mutation if persistence raises (while this agent
    still holds the same ``TaskInfo``), and returns ``False`` if custody of this
    task was released during the write (``TaskCustodyTakenOver``).
    """

    task_info = host.get_task_info(task_id)
    if task_info is None:
        raise KeyError(f"Task {task_id} is not tracked")
    entry = build_task_history_entry(
        host,
        task_id,
        history_summary,
        entry_type=entry_type,
        importance=importance,
        details=history_details,
    )
    if entry is None:
        raise KeyError(f"Task {task_id} is not tracked")

    had_blocker = task_id in host.task_state.human_interaction_blockers
    previous_blocker = host.task_state.human_interaction_blockers.get(task_id)
    notes_task_id = release_notes.task_id if release_notes is not None else task_id
    previous_notes = (
        snapshot_turn_start_notes(host.task_state, notes_task_id)
        if release_notes is not None
        else None
    )
    task_info.task.execution_history.append(entry)
    host.task_state.human_interaction_blockers[task_id] = dict(blocker)
    if release_notes is not None:
        release_turn_start_notes(host.task_state, release_notes, host._logger)
    try:
        host._persist_runtime_state()
    except Exception:
        if host.get_task_info(task_id) is task_info:
            if entry in task_info.task.execution_history:
                task_info.task.execution_history.remove(entry)
            if had_blocker and previous_blocker is not None:
                host.task_state.human_interaction_blockers[task_id] = previous_blocker
            else:
                host.task_state.human_interaction_blockers.pop(task_id, None)
            if previous_notes is not None:
                restore_turn_start_notes(host.task_state, notes_task_id, previous_notes)
        raise
    return bool(host.get_task_info(task_id) is task_info)


def transition_task_to_waiting(
    manager: Any,
    task_id: str,
    timestamp: str,
    *,
    release_notes: TurnStartNotes | None = None,
) -> bool:
    """Atomically transition ``task_id`` to ``WAITING`` and release ``release_notes`` in one write.

    Used when a turn gives way to an existing wait record (so no new blocker is
    written, but the turn's start notes must still be released atomically with
    the state change and rolled back if persistence fails).
    """

    task_info = manager.get_task_info(task_id)
    if task_info is None:
        return False
    if not manager.can_transition_task_state(task_id, ProgressState.WAITING):
        return False
    previous_state = task_info.state
    state_entry = build_task_history_entry(
        manager,
        task_id,
        f"State changed from {previous_state.value} to {ProgressState.WAITING.value}.",
        entry_type=TaskHistoryType.STATE_CHANGE,
        importance=TaskHistoryImportance.NORMAL,
        timestamp=timestamp,
        details={"from_state": previous_state.value, "to_state": ProgressState.WAITING.value},
    )
    if state_entry is None:
        return False

    notes_task_id = release_notes.task_id if release_notes is not None else task_id
    previous_notes = (
        snapshot_turn_start_notes(manager.task_state, notes_task_id)
        if release_notes is not None
        else None
    )
    previous_states_count = len(task_info.task.task_state)
    previous_history_count = len(task_info.task.execution_history)
    previous_queue = deque(manager.task_state.task_queue)
    previous_waiting = set(manager.task_state.waiting_top_level_task_ids)
    previous_current = manager.task_state.current_in_progress_task_id
    previous_final_review = set(manager.plan_state.final_review_pending_task_ids)

    try:
        if release_notes is not None:
            release_turn_start_notes(manager.task_state, release_notes, manager._logger)
        task_info.update_state(ProgressState.WAITING, timestamp)
        task_info.task.execution_history.append(state_entry)
        apply_task_state_tracking(manager, task_info, ProgressState.WAITING, timestamp)
        manager._persist_runtime_state()
    except Exception:
        if manager.get_task_info(task_id) is task_info:
            if previous_notes is not None:
                restore_turn_start_notes(manager.task_state, notes_task_id, previous_notes)
            task_info.state = previous_state
            del task_info.task.task_state[previous_states_count:]
            del task_info.task.execution_history[previous_history_count:]
            manager.task_state.task_queue = previous_queue
            manager.task_state.waiting_top_level_task_ids = previous_waiting
            manager.task_state.current_in_progress_task_id = previous_current
            manager.plan_state.final_review_pending_task_ids = previous_final_review
        raise
    if manager.get_task_info(task_id) is not task_info:
        return False
    try:
        manager._sync_plan_from_task(task_id, create=False)
    except Exception:
        logger.warning(
            "Task moved to WAITING, but plan sync failed. event=wait_transition_plan_sync_failed task_id=%s",
            task_id,
            exc_info=True,
        )
    return True


def _commit_note_accept_and_enqueue(
    manager: Any,
    task_id: str,
    *,
    note: str,
    history: str,
    history_details: dict[str, Any],
    timestamp: str,
    front: bool = True,
    entry_type: TaskHistoryType = TaskHistoryType.QUERY_EVENT,
    wait_kind: str | None = None,
    wait_id: str | None = None,
    release_notes: TurnStartNotes | None = None,
) -> bool:
    """Single-write atomic transition: optional blocker clear + directive + history + ACCEPTED + enqueue.

    When ``wait_kind`` and ``wait_id`` are given, verifies that the task holds
    that exact wait blocker and is neither executing nor terminal before
    removing it. Refusing while executing protects against an early decision
    or timer firing before the pausing turn commits ``WAITING`` (the turn's
    post-``WAITING`` check picks it up right after flush), while accepting
    ``WAITING`` and runnable states (such as ``ACCEPTED`` after a wake-up
    turn's answer was held back by a workflow or late guidance) ensures a
    re-queued task that still holds its wait record resumes cleanly when the
    wait ends. Otherwise requires a non-terminal tracked task. Commits every
    mutation in one ``_persist_runtime_state()`` write and rolls back all state
    cleanly on readiness failure, storage error, or custody loss.
    """

    task_info = manager.get_task_info(task_id)
    if task_info is None:
        return False
    previous_blocker: dict[str, Any] | None = None
    if wait_kind is not None:
        if wait_id is None:
            return False
        blocker = manager.task_state.human_interaction_blockers.get(task_id)
        if blocker is None or not is_wait_blocker(blocker, wait_kind, wait_id):
            return False
        if manager.is_terminal_state(task_info.state):
            return False
        if manager.is_executing_state(task_info.state):
            logger.info(
                "Skipped wait resume while task is executing (will be picked up once WAITING is durable). "
                "event=wait_resume_not_waiting task_id=%s kind=%s wait_id=%s state=%s",
                task_id,
                wait_kind,
                wait_id,
                task_info.state.value,
            )
            return False
        previous_blocker = dict(blocker)
    elif manager.is_terminal_state(task_info.state):
        return False

    if not manager.can_transition_task_state(task_id, ProgressState.ACCEPTED):
        return False

    previous_state = task_info.state
    note_entry = build_task_history_entry(
        manager,
        task_id,
        history,
        entry_type=entry_type,
        importance=TaskHistoryImportance.HIGH,
        timestamp=timestamp,
        details=history_details,
    )
    state_entry = build_task_history_entry(
        manager,
        task_id,
        f"State changed from {previous_state.value} to {ProgressState.ACCEPTED.value}.",
        entry_type=TaskHistoryType.STATE_CHANGE,
        importance=TaskHistoryImportance.NORMAL,
        timestamp=timestamp,
        details={"from_state": previous_state.value, "to_state": ProgressState.ACCEPTED.value},
    )
    if note_entry is None or state_entry is None:
        return False

    previous_notes = snapshot_turn_start_notes(manager.task_state, task_id)
    extra_notes_task_id = (
        release_notes.task_id
        if release_notes is not None and release_notes.task_id != task_id
        else None
    )
    previous_extra_notes = (
        snapshot_turn_start_notes(manager.task_state, extra_notes_task_id)
        if extra_notes_task_id is not None
        else None
    )
    previous_states_count = len(task_info.task.task_state)
    previous_history_count = len(task_info.task.execution_history)
    previous_queue = deque(manager.task_state.task_queue)
    previous_waiting = set(manager.task_state.waiting_top_level_task_ids)
    previous_current = manager.task_state.current_in_progress_task_id
    previous_final_review = set(manager.plan_state.final_review_pending_task_ids)

    def _rollback() -> None:
        if manager.get_task_info(task_id) is not task_info:
            return
        if previous_blocker is not None:
            manager.task_state.human_interaction_blockers[task_id] = previous_blocker
        restore_turn_start_notes(manager.task_state, task_id, previous_notes)
        if extra_notes_task_id is not None and previous_extra_notes is not None:
            restore_turn_start_notes(manager.task_state, extra_notes_task_id, previous_extra_notes)
        task_info.state = previous_state
        del task_info.task.task_state[previous_states_count:]
        del task_info.task.execution_history[previous_history_count:]
        manager.task_state.task_queue = previous_queue
        manager.task_state.waiting_top_level_task_ids = previous_waiting
        manager.task_state.current_in_progress_task_id = previous_current
        manager.plan_state.final_review_pending_task_ids = previous_final_review

    try:
        if previous_blocker is not None:
            manager.task_state.human_interaction_blockers.pop(task_id, None)
        if release_notes is not None:
            release_turn_start_notes(manager.task_state, release_notes, manager._logger)
        add_runtime_resume_directive(manager.task_state, task_id, note)
        task_info.task.execution_history.append(note_entry)
        task_info.update_state(ProgressState.ACCEPTED, timestamp)
        task_info.task.execution_history.append(state_entry)
        apply_task_state_tracking(manager, task_info, ProgressState.ACCEPTED, timestamp)
        if not is_ready(manager, task_id):
            _rollback()
            if wait_kind is not None:
                logger.warning(
                    "Could not queue task after wait ended because another hold blocks readiness; "
                    "rolled back resume. event=wait_resume_not_ready task_id=%s kind=%s wait_id=%s state=%s",
                    task_id,
                    wait_kind,
                    wait_id,
                    previous_state.value,
                )
            else:
                logger.warning(
                    "Could not re-queue task with note because another hold blocks readiness; "
                    "rolled back. event=requeue_with_note_not_ready task_id=%s state=%s",
                    task_id,
                    previous_state.value,
                )
            return False
        if task_id not in manager.task_state.task_queue:
            if front:
                manager.task_state.task_queue.appendleft(task_id)
            else:
                manager.task_state.task_queue.append(task_id)
        manager._persist_runtime_state()
    except Exception:
        _rollback()
        raise
    if manager.get_task_info(task_id) is not task_info:
        return False
    try:
        manager._sync_plan_from_task(task_id, create=False)
    except Exception:
        if wait_kind is not None:
            logger.warning(
                "Task was resumed and queued, but plan sync failed. "
                "event=wait_resume_plan_sync_failed task_id=%s kind=%s wait_id=%s",
                task_id,
                wait_kind,
                wait_id,
                exc_info=True,
            )
        else:
            logger.warning(
                "Task was re-queued with note, but plan sync failed. "
                "event=requeue_with_note_plan_sync_failed task_id=%s",
                task_id,
                exc_info=True,
            )
    return True


def resume_wait_from_note(
    manager: Any,
    task_id: str,
    *,
    kind: str,
    wait_id: str,
    note: str,
    history: str,
    history_details: dict[str, Any],
    timestamp: str,
    front: bool = True,
    entry_type: TaskHistoryType = TaskHistoryType.QUERY_EVENT,
) -> bool:
    """Atomically clear a wait record, save its note and history, move to ACCEPTED, and enqueue."""

    return _commit_note_accept_and_enqueue(
        manager,
        task_id,
        note=note,
        history=history,
        history_details=history_details,
        timestamp=timestamp,
        front=front,
        entry_type=entry_type,
        wait_kind=kind,
        wait_id=wait_id,
    )


def requeue_task_with_note(
    manager: Any,
    task_id: str,
    *,
    note: str,
    history: str,
    history_details: dict[str, Any],
    timestamp: str,
    front: bool = True,
    entry_type: TaskHistoryType = TaskHistoryType.QUERY_EVENT,
    release_notes: TurnStartNotes | None = None,
) -> bool:
    """Atomically save a directive and history entry, release start notes, move to ACCEPTED, and enqueue."""

    return _commit_note_accept_and_enqueue(
        manager,
        task_id,
        note=note,
        history=history,
        history_details=history_details,
        timestamp=timestamp,
        front=front,
        entry_type=entry_type,
        release_notes=release_notes,
    )


__all__ = [
    "apply_task_state_tracking",
    "build_task_history_entry",
    "record_blocker_with_history",
    "requeue_task_with_note",
    "resume_wait_from_note",
    "transition_task_to_waiting",
]
