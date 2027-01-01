"""Shared task history and atomic state-transition helpers outside the TaskManager facade.

Extracted so single-write persistence paths (atomic timed-wait staging, atomic
note-based wait resume, and atomic live-turn timed-wait blocker clearing) share
the exact same task-link resolution and in-memory state-transition rules as
``TaskManager`` without growing the facade class.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Protocol

from runtime_settings import timed_wait_rules as timed_waits_rules
from runtime_hosting.execution_lanes import lane_for_task
from custom_agents.task_human_interaction_blockers import (
    clear_human_interaction_blocker,
    should_clear_answered_blocker,
    unmark_wait_record,
)
from runtime_settings.task_blocker_rules import (
    ACCESS_REQUEST_BLOCKER,
    CHANGE_REVIEW_BLOCKER,
    blocker_change_review_request_id,
    blocker_request_ids,
    is_shared_work_wait_blocker,
    is_timed_wait_blocker,
    is_wait_blocker,
)
from custom_agents.task_queue_safety import is_ready
from storage.task_runtime_state import (
    add_runtime_resume_directive,
    drop_resume_directive_blocks,
    restore_runtime_resume_directive,
    snapshot_runtime_resume_directive,
)
from custom_messages.contracts.runtime_snapshot_v3 import TerminalEffect
from custom_messages.contracts.task_v1 import (
    TaskHistoryEntry,
    entry_written_by_this_task as entry_written_by_this_task,
)
from custom_messages.enums import (
    ProgressState,
    TaskHistoryImportance,
    TaskHistorySource,
    TaskHistoryType,
)
from runtime_hosting.agent_execution import MAIN_LANE
from ua_kernel.agent_roles import TaskCommands, TaskLookup, TaskPlanLinks, TaskStatePredicates

logger = logging.getLogger(__name__)


def bubble_partial_subtask_history(
    manager: Any, parent_task_id: str, updated_subtask_info: Any
) -> None:
    """Record a delegated subtask's partial finish and any missing items on its parent."""

    missing_items = [
        str(item).strip()
        for item in (updated_subtask_info.task.errors or [])
        if str(item).strip()
    ]
    from custom_agents.completion_checks_runtime import (
        FAILED_CHECKS_MISSING_PREFIX,
        completion_checks_text,
    )
    from custom_messages.contracts.completion_checks_v1 import OUTCOME_FAILED

    checks_suffix = completion_checks_text(
        updated_subtask_info.task, prefix=" Completion checks: ", failed_first=True
    )
    has_failed_outcome = any(
        o.outcome == OUTCOME_FAILED
        for o in (updated_subtask_info.task.completion_check_outcomes or ())
    )
    shown = (
        [m for m in missing_items if not m.startswith(FAILED_CHECKS_MISSING_PREFIX)]
        if has_failed_outcome
        else missing_items
    )
    missing_suffix = f" Missing: {'; '.join(shown)}" if shown else ""
    manager.append_history_entry(
        parent_task_id,
        f"Subtask {updated_subtask_info.task.task_id} finished partially.{missing_suffix}{checks_suffix}",
        entry_type=TaskHistoryType.SUBTASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        related_task_id=updated_subtask_info.task.task_id,
        agent_name=updated_subtask_info.meta.to_agent_name,
        details=(
            {"outcome": "partial", "missing": missing_items}
            if missing_items
            else {"outcome": "partial"}
        ),
    )


class _HistoryEntryHost(TaskLookup, TaskCommands, TaskPlanLinks, Protocol):
    pass


class _StateTrackingHost(TaskStatePredicates, TaskCommands, TaskPlanLinks, Protocol):
    @staticmethod
    def is_blocked_state(state: Any) -> bool: ...


def build_task_history_entry(
    manager: _HistoryEntryHost,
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
    plan_id = manager.plan_coordinator._ensure_task_plan_link(task_info, create=False)
    objective_id = manager.objective_coordinator._get_task_objective_id_from_context(task_id)
    if objective_id is None and plan_id:
        objective = manager.objective_coordinator._get_objective_for_plan_id(plan_id)
        objective_id = objective.objective_id if objective else None
    entry: TaskHistoryEntry = manager.build_history_entry(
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
    manager: _StateTrackingHost, task_info: Any, new_state: ProgressState, timestamp: str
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
        # (runtime_hosting.execution_lanes): it neither takes nor preempts it.
        if lane_for_task(manager, task_id) == MAIN_LANE:
            manager.take_main_slot(task_id, timestamp)
        if is_top_level:
            manager.task_state.waiting_top_level_task_ids.discard(task_id)
        return
    if is_blocked:
        if is_top_level:
            manager.task_state.waiting_top_level_task_ids.add(task_id)
        if task_id == manager.task_state.current_in_progress_task_id:
            manager.task_state.current_in_progress_task_id = None
            manager.logger.info(
                f"Task {task_id} is {new_state.value.upper()}. Execution slot released."
            )
        return
    if task_id == manager.task_state.current_in_progress_task_id:
        manager.task_state.current_in_progress_task_id = None
        manager.logger.info(
            f"Task {task_id} finished processing. No task is currently IN_PROGRESS."
        )
        manager.task_state.waiting_top_level_task_ids.discard(task_id)
    elif is_top_level:
        manager.task_state.waiting_top_level_task_ids.discard(task_id)


def mark_terminal_tracking_effect(
    manager: TaskStatePredicates, task_id: str, new_state: ProgressState
) -> None:
    """Record ``TRACKING_AND_CALLBACKS`` when a matching terminalization record exists."""
    record = manager.execution_state.terminalization_records.get(task_id)
    if (
        record is not None
        and record.terminal_state == new_state
        and TerminalEffect.TRACKING_AND_CALLBACKS not in record.completed_effects
    ):
        record.completed_effects.append(TerminalEffect.TRACKING_AND_CALLBACKS)


def record_blocker_with_history(
    host: Any,
    task_id: str,
    blocker: dict[str, Any],
    *,
    history_summary: str,
    history_details: dict[str, Any],
    entry_type: TaskHistoryType = TaskHistoryType.QUERY_EVENT,
    importance: TaskHistoryImportance = TaskHistoryImportance.HIGH,
) -> bool:
    """Persist a task history entry and blocker record together in one runtime-state write.

    Rolls back both in-memory mutations if persistence raises (while this agent
    still holds the same ``TaskInfo``), and returns ``False`` if custody of this
    task was released during the write.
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
    task_info.task.execution_history.append(entry)
    host.task_state.human_interaction_blockers[task_id] = dict(blocker)
    try:
        host.runtime_snapshot_coordinator._persist_runtime_state()
    except Exception:
        if host.get_task_info(task_id) is task_info:
            if entry in task_info.task.execution_history:
                task_info.task.execution_history.remove(entry)
            if had_blocker and previous_blocker is not None:
                host.task_state.human_interaction_blockers[task_id] = previous_blocker
            else:
                host.task_state.human_interaction_blockers.pop(task_id, None)
        raise
    return bool(host.get_task_info(task_id) is task_info)


def _commit_wait_resume(
    manager: Any,
    task_info: Any,
    *,
    task_id: str,
    blocker: Mapping[str, Any],
    directive: str | None,
    resume_entry: TaskHistoryEntry,
    state_entry: TaskHistoryEntry,
    timestamp: str,
    front: bool,
    kind: str,
    wait_id: str,
) -> bool:
    """Atomically clear a wait blocker, append directive/history, move to ACCEPTED, and enqueue."""

    previous_state = task_info.state
    previous_blocker = dict(blocker)
    previous_directive = snapshot_runtime_resume_directive(manager.task_state, task_id)
    previous_states_count = len(task_info.task.task_state)
    previous_history_count = len(task_info.task.execution_history)
    previous_queue = deque(manager.task_state.task_queue)
    previous_waiting = set(manager.task_state.waiting_top_level_task_ids)
    previous_current = manager.task_state.current_in_progress_task_id
    previous_final_review = set(manager.plan_state.final_review_pending_task_ids)

    def _rollback() -> None:
        if manager.get_task_info(task_id) is not task_info:
            return
        manager.task_state.human_interaction_blockers[task_id] = previous_blocker
        restore_runtime_resume_directive(manager.task_state, task_id, previous_directive)
        task_info.state = previous_state
        del task_info.task.task_state[previous_states_count:]
        del task_info.task.execution_history[previous_history_count:]
        manager.task_state.task_queue = previous_queue
        manager.task_state.waiting_top_level_task_ids = previous_waiting
        manager.task_state.current_in_progress_task_id = previous_current
        manager.plan_state.final_review_pending_task_ids = previous_final_review

    try:
        manager.task_state.human_interaction_blockers.pop(task_id, None)
        if directive is not None:
            add_runtime_resume_directive(manager.task_state, task_id, directive)
        task_info.task.execution_history.append(resume_entry)
        task_info.update_state(ProgressState.ACCEPTED, timestamp)
        task_info.task.execution_history.append(state_entry)
        apply_task_state_tracking(manager, task_info, ProgressState.ACCEPTED, timestamp)
        if not is_ready(manager, task_id):
            _rollback()
            logger.warning(
                "Could not queue task after wait ended because another hold blocks readiness; "
                "rolled back resume. event=wait_resume_not_ready task_id=%s kind=%s wait_id=%s state=%s",
                task_id,
                kind,
                wait_id,
                previous_state.value,
            )
            return False
        if task_id not in manager.task_state.task_queue:
            if front:
                manager.task_state.task_queue.appendleft(task_id)
            else:
                manager.task_state.task_queue.append(task_id)
        manager.runtime_snapshot_coordinator._persist_runtime_state()
    except BaseException:
        _rollback()
        raise
    if manager.get_task_info(task_id) is not task_info:
        return False
    try:
        manager.plan_coordinator._sync_plan_from_task(task_id, create=False)
    except Exception:
        logger.warning(
            "Task was resumed and queued, but plan sync failed. "
            "event=wait_resume_plan_sync_failed task_id=%s kind=%s wait_id=%s",
            task_id,
            kind,
            wait_id,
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
) -> bool:
    """Atomically clear a wait record, save its note and history, move to ACCEPTED, and enqueue.

    Commits every mutation in a single ``_persist_runtime_state()`` write so a
    crash or transient DB failure leaves no partial state (no saved note with a
    still-present blocker, no removed blocker with an unqueued WAITING task, and
    no duplicate notes on retry). If the task is not ready to queue after
    removing the wait (for example, a pending recoverable pause), rolls back
    every mutation, logs, and returns ``False``. Also guards rollback and return
    value against ``RuntimeCustodyLost`` and released tasks.
    """

    task_info = manager.get_task_info(task_id)
    if task_info is None:
        return False
    blocker = manager.task_state.human_interaction_blockers.get(task_id)
    if blocker is None or not is_wait_blocker(blocker, kind, wait_id):
        return False
    if not manager.can_transition_task_state(task_id, ProgressState.ACCEPTED):
        return False

    previous_state = task_info.state
    wait_entry = build_task_history_entry(
        manager,
        task_id,
        history,
        entry_type=TaskHistoryType.QUERY_EVENT,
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
    if wait_entry is None or state_entry is None:
        return False

    return _commit_wait_resume(
        manager,
        task_info,
        task_id=task_id,
        blocker=blocker,
        directive=note,
        resume_entry=wait_entry,
        state_entry=state_entry,
        timestamp=timestamp,
        front=front,
        kind=kind,
        wait_id=wait_id,
    )


def _resume_blocker_wait_from_directive(
    manager: Any,
    task_id: str,
    *,
    blocker: dict[str, Any],
    kind: str,
    wait_id: str,
    directive: str | None,
    history: str,
    history_details: dict[str, Any],
    timestamp: str,
    front: bool = True,
) -> str:
    task_info = manager.get_task_info(task_id)
    if task_info is None or manager.is_terminal_state(task_info.state):
        clear_human_interaction_blocker(manager, task_id)
        return "task_terminal"

    if not manager.can_transition_task_state(task_id, ProgressState.ACCEPTED):
        return "no_waiting_task"

    previous_state = task_info.state
    resume_entry = build_task_history_entry(
        manager,
        task_id,
        history,
        entry_type=TaskHistoryType.TASK_EVENT,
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
    if resume_entry is None or state_entry is None:
        return "no_waiting_task"

    resumed = _commit_wait_resume(
        manager,
        task_info,
        task_id=task_id,
        blocker=blocker,
        directive=directive,
        resume_entry=resume_entry,
        state_entry=state_entry,
        timestamp=timestamp,
        front=front,
        kind=kind,
        wait_id=wait_id,
    )
    return "resumed_from_directive" if resumed else "no_waiting_task"


def resume_access_wait_from_directive(
    manager: Any,
    task_id: str,
    *,
    request_id: str,
    directive: str | None,
    history: str,
    history_details: dict[str, Any],
    timestamp: str,
    front: bool = True,
) -> str:
    """Atomically clear an ``access_request`` blocker, save directive/history, move to ACCEPTED, and enqueue (C10)."""

    blocker = manager.task_state.human_interaction_blockers.get(task_id)
    waited = blocker_request_ids(blocker) if isinstance(blocker, dict) else []
    if not blocker or blocker.get("kind") != ACCESS_REQUEST_BLOCKER or request_id not in waited:
        return "no_waiting_task"
    return _resume_blocker_wait_from_directive(
        manager,
        task_id,
        blocker=blocker,
        kind=ACCESS_REQUEST_BLOCKER,
        wait_id=request_id,
        directive=directive,
        history=history,
        history_details=history_details,
        timestamp=timestamp,
        front=front,
    )


def resume_change_review_wait_from_directive(
    manager: Any,
    task_id: str,
    *,
    request_id: str,
    directive: str | None,
    history: str,
    history_details: dict[str, Any],
    timestamp: str,
    front: bool = True,
) -> str:
    """Atomically clear a ``change_review`` blocker, save directive/history, move to ACCEPTED, and enqueue."""

    blocker = manager.task_state.human_interaction_blockers.get(task_id)
    if not isinstance(blocker, dict) or blocker_change_review_request_id(blocker) != request_id:
        return "no_waiting_task"
    return _resume_blocker_wait_from_directive(
        manager,
        task_id,
        blocker=blocker,
        kind=CHANGE_REVIEW_BLOCKER,
        wait_id=request_id,
        directive=directive,
        history=history,
        history_details=history_details,
        timestamp=timestamp,
        front=front,
    )


def clear_answered_blocker_with_resume_note(
    manager: Any,
    task_id: str,
    answers: Iterable[tuple[str, Mapping[str, Any]]],
    *,
    resumed_interrupt_ids: Iterable[str] = (),
    answered_interrupt_ids: Iterable[str] = (),
    replace_directives: tuple[str, ...] = (),
    now: datetime | None = None,
) -> tuple[bool, Optional[str]]:
    """Consume an answered wait blocker; for a timed wait, save its resume note in the same write.

    For a live paused turn resuming after a timed wait, clearing the blocker and
    persisting ``resume_note(blocker, now=...)`` atomically closes both crash
    windows (between blocker clear and ``IN_PROGRESS``, and during the resumed
    turn before a decision batch is recorded): if the worker crashes before the
    resumed turn records a decision, restart recovery delivers the note so the
    next turn knows the wait already finished; when the live turn records its
    decision normally, ``TurnStartNotes`` releases that note cleanly.

    Any prior live-wait directives named in ``replace_directives`` are removed
    in the same write so repeated waits inside one turn keep only the latest
    wait note. If persistence raises, the directive slot is rolled back and the
    blocker is restored *unmarked* (matching ``mark_answer_held`` /
    ``remove_answer_mark``) because the caller already popped the pending
    answer from memory: leaving a held-answer mark without an answer would hide
    the task from both the next timed-wait pass and the stuck-task check.

    Returns ``(cleared, added_timed_wait_note)``.
    """

    blocker = manager.task_state.human_interaction_blockers.get(task_id)
    if not should_clear_answered_blocker(
        blocker,
        answers,
        resumed_interrupt_ids=resumed_interrupt_ids,
        answered_interrupt_ids=answered_interrupt_ids,
    ):
        return False, None
    assert blocker is not None
    is_shared_work = is_shared_work_wait_blocker(blocker)
    if not is_timed_wait_blocker(blocker) and not is_shared_work:
        return clear_human_interaction_blocker(manager, task_id), None

    task_info = manager.get_task_info(task_id)
    moment = (now or timed_waits_rules.utc_now()).astimezone(timezone.utc)
    now_iso = moment.isoformat()
    if is_shared_work:
        from custom_agents.shared_work_runtime import (
            format_wait_ended_resume_note,
            is_claim_already_expired,
        )
        from ua_kernel.shared_work_text import SHARED_WORK_WAIT_ENDED_EVENT

        answer_map: Mapping[str, Any] = {}
        for _iid, resp in answers:
            if isinstance(resp, Mapping) and resp.get("wait_id") == blocker.get("wait_id"):
                answer_map = resp
                break
        ended_raw = answer_map.get("ended")
        ended: Mapping[str, Any] = ended_raw if isinstance(ended_raw, Mapping) else {"why": "ended_early"}
        why = str(ended.get("why") or "ended_early")
        claim_obj = ended.get("claim") if isinstance(ended.get("claim"), Mapping) else None
        claim_id = str(claim_obj.get("claim_id") or "") if claim_obj is not None else ""
        fallback = bool(answer_map.get("fallback"))
        expired = bool(answer_map.get("claim_already_expired")) or is_claim_already_expired(ended, now=moment)
        note = format_wait_ended_resume_note(blocker, ended, now=moment, fallback=fallback)
        history_text = f"Shared-work wait {blocker.get('wait_id')} ended ({why}); resuming paused turn."
        history_details: Dict[str, Any] = {
            "event": SHARED_WORK_WAIT_ENDED_EVENT,
            "wait_id": blocker.get("wait_id"),
            "interrupt_id": blocker.get("interrupt_id"),
            "call_id": blocker.get("call_id"),
            "on": dict(blocker["on"]) if isinstance(blocker.get("on"), Mapping) else None,
            "why": why,
            "claim_id": claim_id or None,
            "claim_ends_at": str(claim_obj.get("ends_at") or "") or None if claim_obj is not None else None,
            "claim_already_expired": expired,
            "fallback": fallback,
            "resumed_at": now_iso,
            "how": "live_turn",
        }
    else:
        note = timed_waits_rules.resume_note(blocker, now=moment)
        raw_minutes = blocker.get("minutes")
        fallback_minutes = raw_minutes if isinstance(raw_minutes, int) and not isinstance(raw_minutes, bool) else 0
        elapsed = timed_waits_rules.waited_minutes(blocker.get("requested_at"), moment, fallback_minutes)
        history_text = f"Timed wait ended after {elapsed} minutes; resuming paused turn."
        history_details = {
            "event": timed_waits_rules.TIMED_WAIT_ENDED_EVENT,
            "interrupt_id": blocker.get("interrupt_id"),
            "call_id": blocker.get("call_id"),
            "tool": blocker.get("tool"),
            "tool_use_id": blocker.get("tool_use_id"),
            "minutes": blocker.get("minutes"),
            "waited_minutes": elapsed,
            "resumed_at": now_iso,
            "how": "live_turn",
        }
    ended_entry = (
        build_task_history_entry(
            manager,
            task_id,
            history_text,
            entry_type=TaskHistoryType.QUERY_EVENT,
            importance=TaskHistoryImportance.HIGH,
            timestamp=now_iso,
            details=history_details,
        )
        if task_info is not None
        else None
    )
    unmarked_blocker = unmark_wait_record(blocker)
    previous_directive = snapshot_runtime_resume_directive(manager.task_state, task_id)
    previous_history_count = len(task_info.task.execution_history) if task_info is not None else 0
    manager.task_state.human_interaction_blockers.pop(task_id, None)
    if replace_directives:
        drop_resume_directive_blocks(manager.task_state, task_id, replace_directives)
    added = add_runtime_resume_directive(manager.task_state, task_id, note)
    if task_info is not None and ended_entry is not None:
        task_info.task.execution_history.append(ended_entry)
    try:
        manager.runtime_snapshot_coordinator._persist_runtime_state()
    except Exception:
        if task_info is None or manager.get_task_info(task_id) is task_info:
            manager.task_state.human_interaction_blockers[task_id] = unmarked_blocker
            restore_runtime_resume_directive(manager.task_state, task_id, previous_directive)
            if task_info is not None:
                del task_info.task.execution_history[previous_history_count:]
        raise
    if task_info is not None and manager.get_task_info(task_id) is not task_info:
        return False, None
    return True, (note if added else None)


__all__ = [
    "apply_task_state_tracking",
    "build_task_history_entry",
    "clear_answered_blocker_with_resume_note",
    "record_blocker_with_history",
    "resume_access_wait_from_directive",
    "resume_change_review_wait_from_directive",
    "resume_wait_from_note",
]
