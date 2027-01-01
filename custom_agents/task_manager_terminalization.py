"""Unified compare-and-set terminalization engine shared by TaskManager."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from typing import TYPE_CHECKING, Any, Callable, Collection, List, Optional, Sequence

if TYPE_CHECKING:
    from custom_agents.task_manager_after_action_reports import AfterActionReportCoordinator
    from custom_agents.task_manager_objectives import ObjectiveCoordinator
    from custom_agents.task_manager_plans import PlanCoordinator
    from custom_agents.task_manager_runtime_operations import RuntimeOperationsCoordinator
    from custom_agents.task_manager_runtime_snapshots import RuntimeSnapshotCoordinator
    from storage.task_runtime_state import ArchivedLineageCache, TaskLifecycleCallbackRegistry

from storage.task_manager_ports import run_task_archive_callbacks
from storage.task_records import TaskInfo, TerminalizationOutcome
from storage.task_runtime_state import is_task_finished_for_manager
from custom_agents.task_state_transitions import entry_written_by_this_task
from custom_messages.contracts.runtime_snapshot_v3 import (
    TERMINALIZED_TASK_STATES,
    TaskTerminalizationRecord,
    TerminalEffect,
)
from custom_messages.enums import (
    ExecutionPlanItemStatus,
    PlanActionStatus,
    PlanActionType,
    ProgressState,
    TaskActivityStage,
    TaskActivityType,
    TaskHistoryImportance,
    TaskHistorySource,
    TaskHistoryType,
)
from custom_messages.records.reviews import AfterActionReportReviewBatchRecord
from storage.runtime_custody import RuntimeCustodyLost

# Bounded spaced-retry policy: immediate Pass 1 and caller Pass 2 never
# increment failed_attempts or force-archive. Only spaced scheduler passes
# (spaced_pass=True) count toward archival, at most once per 30 s, and archive
# is forced only after both 5 spaced passes and 5 minutes since first failure.
MIN_SPACED_RETRY_INTERVAL_SECONDS = 30.0
MAX_SPACED_TERMINALIZATION_ATTEMPTS = 5
MIN_FORCE_ARCHIVE_AGE_SECONDS = 300.0
_MAX_TIMED_OUT_AWAITING_ARCHIVES = 256

_TERMINAL_ALLOWED_FROM = frozenset(
    {
        ProgressState.ACCEPTED,
        ProgressState.IN_PROGRESS,
        ProgressState.WAITING,
        ProgressState.PAUSED,
        ProgressState.PREPARING,
        ProgressState.NOT_STARTED,
        ProgressState.PARTIAL,
        ProgressState.RETRYING,
        ProgressState.UNDEFINED,
        ProgressState.FINALIZING_PLAN,
    }
)


_module_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AwaitingCustodyArchiveMeta:
    """Reply context captured when an awaiting-custody terminal task is force-archived (F5, C17, C18)."""

    task_id: str
    task: Any
    header: Any
    meta: Any
    reason: str
    terminal_state: ProgressState
    sequence: Optional[int] = None
    custody_token: int = 0


@dataclass(frozen=True)
class TerminalizationResult:
    """Outcome of running or finishing a task's terminalization chain."""

    task_id: str
    terminal_state: ProgressState
    archived: bool
    aar_batches: tuple[AfterActionReportReviewBatchRecord, ...] = ()
    failed_effects: tuple[TerminalEffect, ...] = ()
    awaiting_custody_timed_out: bool = False
    awaiting_custody_archive_meta: Optional[AwaitingCustodyArchiveMeta] = None


def _lineage_archive_id_for_task(manager: Any, task_id: str) -> Optional[str]:
    """Return the recorded ``archive_id`` for ``task_id``'s runtime lineage, if known."""
    execution_state = getattr(manager, "execution_state", None)
    records = getattr(execution_state, "terminalization_records", None)
    if isinstance(records, dict):
        record = records.get(task_id)
        archive_id = getattr(record, "archive_id", None) if record is not None else None
        if isinstance(archive_id, str) and archive_id:
            return archive_id
    archived_lineage = getattr(manager, "archived_lineage", None)
    if archived_lineage is not None:
        return archived_lineage.lookup(task_id)
    return None


def _archive_status_matches_terminal(archived_status: Any, state: ProgressState) -> bool:
    if archived_status == state:
        return True
    return state == ProgressState.COMPLETED and archived_status == ProgressState.PARTIAL


def saved_as_terminal(manager: Any, task_id: str, state: ProgressState) -> bool:
    """Whether this agent's own records (or adopted archive lineage) show ``task_id`` in ``state``."""
    task_info = manager.get_task_info(task_id)
    if task_info is not None:
        return bool(task_info.state == state)
    archived = manager.get_task_from_db(task_id)
    if archived is not None and _archive_status_matches_terminal(archived.get("status"), state):
        return True
    lineage_archive_id = _lineage_archive_id_for_task(manager, task_id)
    if lineage_archive_id:
        repo = getattr(manager, "task_archive_repository", None)
        get_by_archive_id = getattr(repo, "get_archived_task_by_archive_id", None)
        if callable(get_by_archive_id):
            lineage_row = get_by_archive_id(lineage_archive_id)
            if lineage_row is not None and _archive_status_matches_terminal(lineage_row.status, state):
                return True
    return False


def terminalized_despite_error_sync(
    manager_or_ops: Any,
    task_id: str,
    error: Exception,
    *,
    state: ProgressState,
    post_write_event: str,
    reason: str | None = None,
    timestamp: str | None = None,
    review_objective: bool = True,
) -> TerminalizationOutcome:
    """Synchronous post-error check and immediate Pass-2 retry for manager callers.

    Always re-raises ``RuntimeCustodyLost`` so custody loss is never masked.
    """
    if isinstance(error, RuntimeCustodyLost):
        raise error
    if not saved_as_terminal(manager_or_ops, task_id, state):
        raise error
    _module_logger.warning(
        "Task moved to %s, but a post-transition write failed; retrying remaining effects synchronously. "
        "event=%s task_id=%s error_type=%s",
        state.value,
        post_write_event,
        task_id,
        type(error).__name__,
        exc_info=True,
    )
    if manager_or_ops.get_task_info(task_id) is None:
        return TerminalizationOutcome(terminalized=True, archived=True)
    finish_fn = getattr(manager_or_ops, "finish_task_terminalization", None)
    if callable(finish_fn):
        try:
            result = finish_fn(
                task_id,
                reason=reason,
                timestamp=timestamp,
                review_objective=review_objective,
                spaced_pass=False,
            )
        except RuntimeCustodyLost:
            raise
        except Exception as retry_exc:  # noqa: BLE001 - task is already terminal; sweep will retry
            _module_logger.warning(
                "Synchronous retry of pending terminal effects failed; leaving task for sweep. "
                "event=terminal_finish_retry_failed task_id=%s terminal_state=%s error_type=%s",
                task_id,
                state.value,
                type(retry_exc).__name__,
            )
            return TerminalizationOutcome(terminalized=True, archived=False)
        if result is not None:
            return TerminalizationOutcome(
                terminalized=True,
                archived=bool(result.archived),
                aar_batches=tuple(result.aar_batches),
            )
    return TerminalizationOutcome(terminalized=True, archived=False)


def run_fail_task_sync(
    manager_or_ops: Any,
    task_id: str,
    reason: str,
    timestamp: str,
    *,
    post_write_event: str,
) -> TerminalizationOutcome:
    """Synchronous ``fail_task`` with post-save Pass-2 retry."""
    try:
        failed = bool(manager_or_ops.fail_task(task_id, reason, timestamp))
        archived = failed and manager_or_ops.get_task_info(task_id) is None
        return TerminalizationOutcome(terminalized=failed, archived=archived)
    except Exception as exc:
        return terminalized_despite_error_sync(
            manager_or_ops,
            task_id,
            exc,
            state=ProgressState.FAILED,
            post_write_event=post_write_event,
            reason=reason,
            timestamp=timestamp,
        )


def _parse_utc_timestamp(raw: Optional[str]) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _elapsed_seconds(start_ts: Optional[str], end_ts: str) -> float:
    start_dt = _parse_utc_timestamp(start_ts)
    end_dt = _parse_utc_timestamp(end_ts)
    if start_dt is None or end_dt is None:
        return 0.0
    return max(0.0, (end_dt - start_dt).total_seconds())


class TaskManagerTerminalizationMixin:
    """Apply terminal side effects idempotently after a durable CAS state transition."""

    logger: logging.Logger
    lifecycle_callbacks: TaskLifecycleCallbackRegistry
    archived_lineage: ArchivedLineageCache
    identity: Any
    task_state: Any
    execution_state: Any
    plan_state: Any
    objective_state: Any
    task_archive_repository: Any
    _owner_agent_id: Optional[str]
    _owner_agent_name: Optional[str]
    objective_work_coordinator: Any
    plan_coordinator: PlanCoordinator
    objective_coordinator: ObjectiveCoordinator
    runtime_operations_coordinator: RuntimeOperationsCoordinator
    runtime_snapshot_coordinator: RuntimeSnapshotCoordinator
    after_action_report_coordinator: AfterActionReportCoordinator
    get_task_info: Callable[[str], Optional[TaskInfo]]
    is_waiting_on_task_query: Callable[[str], bool]
    is_locally_executable_task: Callable[[str], bool]
    has_pending_subtasks: Callable[[str], bool]
    enqueue_task: Callable[..., bool]
    update_main_task_state: Callable[[str, Any, str], bool]
    append_history_entry: Callable[..., Any]
    record_execution_graph_cancelled: Callable[..., None]
    build_history_entry: Callable[..., Any]
    take_main_slot: Callable[[str, str], None]
    _emit_activity: Callable[..., Any]
    if TYPE_CHECKING:
        @staticmethod
        def is_executing_state(state: Any) -> bool: ...
        @staticmethod
        def is_runnable_state(state: Any) -> bool: ...
        @staticmethod
        def is_terminal_state(state: Any) -> bool: ...
        @staticmethod
        def is_blocked_state(state: Any) -> bool: ...

    def _remember_archived_lineage(self, task_id: str, archive_id: str) -> None:
        """Remember the archive row id of a task whose archive insert was skipped as already present."""
        self.archived_lineage.remember(task_id, archive_id)

    def _record_timed_out_awaiting_custody_archive(
        self, meta: AwaitingCustodyArchiveMeta
    ) -> None:
        """Retain reply metadata for an awaiting-custody terminal task force-archived on timeout (C17)."""
        pending = getattr(self, "_timed_out_awaiting_custody_archives", None)
        if not isinstance(pending, OrderedDict):
            pending = OrderedDict()
            self._timed_out_awaiting_custody_archives = pending
        pending[meta.task_id] = meta
        pending.move_to_end(meta.task_id)
        while len(pending) > _MAX_TIMED_OUT_AWAITING_ARCHIVES:
            pending.popitem(last=False)

    def drain_timed_out_awaiting_custody_archives(self) -> list[AwaitingCustodyArchiveMeta]:
        """Return and clear all pending awaiting-custody force-archive metadata entries (C17)."""
        pending = getattr(self, "_timed_out_awaiting_custody_archives", None)
        if not isinstance(pending, OrderedDict) or not pending:
            return []
        drained = list(pending.values())
        pending.clear()
        return drained

    def pop_timed_out_awaiting_custody_archive(
        self, task_id: str
    ) -> Optional[AwaitingCustodyArchiveMeta]:
        """Pop one awaiting-custody force-archive metadata entry by ``task_id``, if present (C17)."""
        pending = getattr(self, "_timed_out_awaiting_custody_archives", None)
        if not isinstance(pending, OrderedDict):
            return None
        return pending.pop(task_id, None)

    def _pending_terminal_descendants(self, parent_task_id: str) -> list[str]:
        """Collect descendant subtask ids that currently hold a matching pending terminalization record (C18)."""
        subtask_map = getattr(getattr(self, "task_state", None), "subtask_to_parent_map", None)
        records = getattr(getattr(self, "execution_state", None), "terminalization_records", None)
        if not isinstance(subtask_map, dict) or not isinstance(records, dict) or not records:
            return []
        descendants: list[str] = []
        queue = [parent_task_id]
        visited = {parent_task_id}
        while queue:
            current = queue.pop(0)
            for sub_id, p_id in list(subtask_map.items()):
                if p_id == current and sub_id not in visited:
                    visited.add(sub_id)
                    queue.append(sub_id)
                    sub_rec = records.get(sub_id)
                    sub_info = self.get_task_info(sub_id)
                    if (
                        sub_rec is not None
                        and sub_info is not None
                        and sub_info.state == sub_rec.terminal_state
                    ):
                        descendants.append(sub_id)
        return descendants

    def _finish_pending_child_terminalizations(self, parent_task_id: str) -> None:
        """Finish pending terminalization records of delegated subtasks before archiving their parent (F10)."""
        records = getattr(getattr(self, "execution_state", None), "terminalization_records", None)
        if not isinstance(records, dict) or not records:
            return
        # Finish bottom-up so deepest child records archive first.
        for sub_id in reversed(self._pending_terminal_descendants(parent_task_id)):
            sub_rec = records.get(sub_id)
            sub_info = self.get_task_info(sub_id)
            if sub_rec is None or sub_info is None or sub_info.state != sub_rec.terminal_state:
                continue
            try:
                self.finish_task_terminalization(
                    sub_id,
                    spaced_pass=False,
                    defer_archive_until_notified=False,
                )
            except RuntimeCustodyLost:
                raise
            except Exception as exc:
                self.logger.warning(
                    "Could not finish pending subtask terminalization before archiving parent; "
                    "keeping subtask record for later sweep. "
                    "event=pending_child_terminalization_before_parent_archive_failed "
                    "parent_task_id=%s subtask_id=%s error_type=%s",
                    parent_task_id,
                    sub_id,
                    type(exc).__name__,
                )

    def _detach_pending_terminal_subtasks(self, parent_task_id: str) -> list[str]:
        """Detach descendant subtasks that still hold a pending ``TaskTerminalizationRecord`` (F10)."""
        task_state = getattr(self, "task_state", None)
        subtask_map = getattr(task_state, "subtask_to_parent_map", None)
        subtask_lists = getattr(task_state, "task_to_subtask_list", None)
        if not isinstance(subtask_map, dict):
            return []
        detached: list[str] = []
        for sub_id in self._pending_terminal_descendants(parent_task_id):
            direct_parent = subtask_map.pop(sub_id, None)
            if direct_parent is not None and isinstance(subtask_lists, dict):
                remaining = [
                    ti
                    for ti in subtask_lists.get(direct_parent, [])
                    if ti.task.task_id != sub_id
                ]
                if remaining:
                    subtask_lists[direct_parent] = remaining
                else:
                    subtask_lists.pop(direct_parent, None)
            detached.append(sub_id)
            self.logger.warning(
                "Detaching subtask with pending terminalization record while archiving parent "
                "so a later sweep still archives it. "
                "event=detached_pending_terminal_subtask_on_parent_forget "
                "parent_task_id=%s subtask_id=%s",
                parent_task_id,
                sub_id,
            )
        return detached

    def _save_completed_task(self, task_id: str, status: ProgressState | str) -> None:
        """Archive a task to durable storage and remove it from active memory."""
        task_info = self.get_task_info(task_id)
        if not task_info:
            return
        self._finish_pending_child_terminalizations(task_id)
        record = self.execution_state.terminalization_records.get(task_id)
        archive_status: ProgressState | str = (
            ProgressState.PARTIAL
            if (record is not None and record.partial and status == ProgressState.COMPLETED)
            else status
        )
        status_label = archive_status.value if isinstance(archive_status, ProgressState) else archive_status
        try:
            self.plan_coordinator._sync_plan_from_task(task_id, create=False)
        except Exception:
            self.logger.warning(
                "Plan sync failed before task archive; continuing archive. "
                "event=plan_sync_before_archive_failed task_id=%s status=%s",
                task_id,
                status_label,
                exc_info=True,
            )
        own_archive_id = self._build_archive_id(task_id)
        lineage_archive_id = record.archive_id if record is not None else None
        archive_task = task_info.task
        if archive_status == ProgressState.PARTIAL:
            archive_task = task_info.task.model_copy(deep=True)
            states = list(archive_task.task_state or [])
            if states and states[-1][0] == ProgressState.COMPLETED:
                states[-1] = (ProgressState.PARTIAL, states[-1][1])
            elif not states or states[-1][0] != ProgressState.PARTIAL:
                states.append((ProgressState.PARTIAL, datetime.now(timezone.utc).isoformat()))
            archive_task.task_state = states
        try:
            existing_lineage_row = (
                self.task_archive_repository.get_archived_task_by_archive_id(lineage_archive_id)
                if lineage_archive_id
                else None
            )
            if existing_lineage_row is not None and lineage_archive_id:
                self._remember_archived_lineage(task_id, lineage_archive_id)
                self.logger.info(
                    "Task %s already has its lineage completed_tasks row %s; skipping duplicate archive insert. "
                    "event=task_archive_already_present task_id=%s archive_id=%s status=%s",
                    task_id,
                    lineage_archive_id,
                    task_id,
                    lineage_archive_id,
                    status_label,
                )
            else:
                if record is not None and record.archive_id != own_archive_id:
                    # Persist the exact archive_id this pass will insert before writing to
                    # completed_tasks so a crash before remove_task lets the next owner find it.
                    previous_archive_id = record.archive_id
                    record.archive_id = own_archive_id
                    try:
                        self.runtime_snapshot_coordinator._persist_runtime_state(task_id=task_id, single_task=True)
                    except Exception:
                        record.archive_id = previous_archive_id
                        raise
                self.task_archive_repository.save_completed_task(
                    archive_id=own_archive_id,
                    task_id=task_id,
                    owner_agent_id=self.identity.owner_agent_id,
                    owner_agent_name=self.identity.owner_agent_name,
                    team_id=self.identity.team_id,
                    # The person recorded at admission (TaskInfo.owner_person_id).
                    owner_canonical_user_id=task_info.owner_person_id,
                    task_json=json.dumps(archive_task.model_dump()),
                    status=archive_status,
                )
                self.logger.info(
                    "Task %s gracefully archived to database with status %s.", task_id, archive_status
                )
        except RuntimeCustodyLost:
            raise
        except Exception:
            self.logger.error(
                "Failed to save task %s to archive repository. "
                "event=task_archive_save_failed task_id=%s status=%s",
                task_id,
                task_id,
                status_label,
                exc_info=True,
            )
            raise
        run_task_archive_callbacks(self, task_id, status_label)
        detached_children = self._detach_pending_terminal_subtasks(task_id)
        try:
            self.remove_task(task_id)
            if detached_children:
                self.runtime_snapshot_coordinator._persist_runtime_state()
        except RuntimeCustodyLost:
            raise
        except Exception:
            # Already archived in task_archive_repository and removed from memory by _forget_task.
            self.logger.warning(
                "Post-archive snapshot persist failed after task was archived and removed from memory. "
                "event=post_archive_snapshot_persist_failed task_id=%s status=%s",
                task_id,
                status_label,
                exc_info=True,
            )

    def _restore_or_drop_terminalization_record(
        self, task_id: str, previous_record: Optional[TaskTerminalizationRecord]
    ) -> None:
        if previous_record is not None:
            self.execution_state.terminalization_records[task_id] = previous_record
        else:
            self.execution_state.terminalization_records.pop(task_id, None)

    def _persist_terminalization_record(
        self,
        record: TaskTerminalizationRecord,
        *,
        context: str,
        single_task: bool = True,
    ) -> None:
        try:
            self.runtime_snapshot_coordinator._persist_runtime_state(task_id=record.task_id, single_task=single_task)
        except RuntimeCustodyLost:
            raise
        except Exception:
            self.logger.warning(
                "Failed to persist terminalization progress record. "
                "event=terminalization_record_persist_failed task_id=%s terminal_state=%s context=%s",
                record.task_id,
                record.terminal_state.value,
                context,
                exc_info=True,
            )

    def _non_archive_effects_for_record(
        self, record: TaskTerminalizationRecord
    ) -> tuple[TerminalEffect, ...]:
        effects: list[TerminalEffect] = [TerminalEffect.TRACKING_AND_CALLBACKS]
        if record.terminal_state in {ProgressState.FAILED, ProgressState.CANCELLED}:
            effects.append(TerminalEffect.ERRORS)
        effects.extend((TerminalEffect.HISTORY, TerminalEffect.ACTIVITY))
        if record.terminal_state in {ProgressState.FAILED, ProgressState.COMPLETED}:
            effects.extend((TerminalEffect.RECOVERY_MERGE, TerminalEffect.PLAN_STEP_MERGE))
        effects.append(TerminalEffect.OBJECTIVE_FINISH)
        if record.review_objective:
            effects.append(TerminalEffect.OBJECTIVE_REVIEW)
        return tuple(effects)

    def _run_tracking_and_callbacks_effect(
        self, task_info: TaskInfo, record: TaskTerminalizationRecord
    ) -> None:
        from custom_agents.task_queue_safety import remove_queue_entry
        from custom_agents.task_state_transitions import apply_task_state_tracking

        task_id = record.task_id
        remove_queue_entry(self, task_id)
        apply_task_state_tracking(self, task_info, record.terminal_state, record.timestamp)
        self.lifecycle_callbacks.run_terminal_callbacks(
            task_id, record.terminal_state, record.timestamp, logger=self.logger
        )
        self.runtime_snapshot_coordinator._persist_runtime_state()

    def _run_errors_effect(
        self, task_info: TaskInfo, record: TaskTerminalizationRecord
    ) -> None:
        reason = record.reason or ""
        task_info.task.errors = list(task_info.task.errors or [])
        if reason and not any(reason in existing for existing in task_info.task.errors):
            task_info.task.errors.append(f"{record.timestamp}: {reason}")

    def _run_history_effect(
        self, task_info: TaskInfo, record: TaskTerminalizationRecord
    ) -> None:
        reason = record.reason or ""
        if record.terminal_state == ProgressState.FAILED:
            summary = f"Task failed: {reason}"
            entry_type = TaskHistoryType.ERROR_EVENT
            importance = TaskHistoryImportance.CRITICAL
            details: Optional[dict[str, Any]] = {"error": reason}
        elif record.terminal_state == ProgressState.CANCELLED:
            summary = f"Task cancelled: {reason}"
            entry_type = TaskHistoryType.TASK_EVENT
            importance = TaskHistoryImportance.HIGH
            details = {"reason": reason}
        elif record.partial:
            summary = "Task finished partially."
            entry_type = TaskHistoryType.TASK_EVENT
            importance = TaskHistoryImportance.HIGH
            details = {"outcome": "partial"}
        else:
            summary = "Task completed successfully."
            entry_type = TaskHistoryType.TASK_EVENT
            importance = TaskHistoryImportance.HIGH
            details = None

        history = list(getattr(task_info.task, "execution_history", None) or [])
        already_recorded = any(
            entry_written_by_this_task(entry)
            and getattr(entry, "entry_type", None) == entry_type
            and getattr(entry, "summary", None) == summary
            for entry in history
        )
        if not already_recorded:
            self.append_history_entry(
                record.task_id,
                summary,
                entry_type=entry_type,
                importance=importance,
                timestamp=record.timestamp,
                details=details,
            )

    def _run_activity_effect(self, record: TaskTerminalizationRecord) -> None:
        reason = record.reason or ""
        lineage = record.archive_id or self._build_archive_id(record.task_id)
        stable_event_id = f"activity_terminal_{lineage}_{record.terminal_state.value}"
        if record.terminal_state == ProgressState.FAILED:
            self._emit_activity(
                activity_type=TaskActivityType.FAILED,
                stage=TaskActivityStage.FAILED,
                task_id=record.task_id,
                summary="Task failed.",
                detail=reason,
                details={"error": reason},
                created_at=record.timestamp,
                activity_event_id=stable_event_id,
            )
        elif record.terminal_state == ProgressState.CANCELLED:
            self._emit_activity(
                activity_type=TaskActivityType.CANCELLED,
                stage=TaskActivityStage.CANCELLED,
                task_id=record.task_id,
                summary="Task cancelled.",
                detail=reason,
                details={"reason": reason},
                created_at=record.timestamp,
                activity_event_id=stable_event_id,
            )
        elif record.partial:
            self._emit_activity(
                activity_type=TaskActivityType.COMPLETED,
                stage=TaskActivityStage.COMPLETED,
                task_id=record.task_id,
                summary="Task finished partially.",
                detail="Task execution finished partially.",
                created_at=record.timestamp,
                activity_event_id=stable_event_id,
            )
        else:
            self._emit_activity(
                activity_type=TaskActivityType.COMPLETED,
                stage=TaskActivityStage.COMPLETED,
                task_id=record.task_id,
                summary="Task completed.",
                detail="Task execution finished successfully.",
                created_at=record.timestamp,
                activity_event_id=stable_event_id,
            )

    def _run_objective_review_effect(self, record: TaskTerminalizationRecord) -> None:
        task_id = record.task_id
        objective_id = record.objective_id or self.objective_coordinator.objective_id_for_task_end(task_id)
        if objective_id and record.objective_id is None:
            record.objective_id = objective_id
        try:
            self.plan_coordinator._sync_plan_from_task(task_id, create=False)
        except Exception:
            self.logger.warning(
                "Plan sync failed before objective review; continuing review. "
                "event=plan_sync_before_objective_review_failed task_id=%s status=%s",
                task_id,
                record.terminal_state.value,
                exc_info=True,
            )
        review_summary = (
            "Linked task finished partially."
            if record.partial
            else (
                "Linked task completed successfully."
                if record.terminal_state == ProgressState.COMPLETED
                else (record.reason or "")
            )
        )
        self.objective_coordinator.review_objective_after_task_terminal(
            task_id,
            record.terminal_state,
            objective_id=objective_id,
            timestamp=record.timestamp,
            summary=review_summary,
        )

    def _run_terminal_effect(
        self,
        effect: TerminalEffect,
        task_info: TaskInfo,
        record: TaskTerminalizationRecord,
    ) -> None:
        if effect == TerminalEffect.TRACKING_AND_CALLBACKS:
            self._run_tracking_and_callbacks_effect(task_info, record)
        elif effect == TerminalEffect.ERRORS:
            self._run_errors_effect(task_info, record)
        elif effect == TerminalEffect.HISTORY:
            self._run_history_effect(task_info, record)
        elif effect == TerminalEffect.ACTIVITY:
            self._run_activity_effect(record)
        elif effect == TerminalEffect.RECOVERY_MERGE:
            self.plan_coordinator.merge_recovery_result_and_resume_original(
                record.task_id,
                record.terminal_state,
                record.timestamp,
                agent_name=self.identity.owner_agent_name,
                agent_id=self.identity.owner_agent_id,
            )
        elif effect == TerminalEffect.PLAN_STEP_MERGE:
            self.plan_coordinator.merge_plan_step_result_and_continue(
                record.task_id,
                record.terminal_state,
                record.timestamp,
                agent_name=self.identity.owner_agent_name,
                agent_id=self.identity.owner_agent_id,
            )
        elif effect == TerminalEffect.OBJECTIVE_FINISH:
            self.objective_work_coordinator.finish_for_task(
                record.task_id,
                record.terminal_state,
                timestamp=record.timestamp,
            )
        elif effect == TerminalEffect.OBJECTIVE_REVIEW:
            self._run_objective_review_effect(record)

    def _parent_already_resumed_for_child(
        self,
        parent_info: TaskInfo,
        *,
        child_task_id: str,
        plan_id: Optional[str] = None,
    ) -> bool:
        for entry in list(getattr(parent_info.task, "execution_history", None) or []):
            if not entry_written_by_this_task(entry):
                continue
            entry_details = entry.details or {}
            if (
                entry_details.get("event") == "forced_archive_resumed_waiting_parent"
                and entry_details.get("child_task_id") == child_task_id
            ):
                return True
        if not plan_id:
            return False
        try:
            plan = self.plan_coordinator.get_plan(plan_id)
        except Exception:
            plan = None
        if plan is None:
            return False
        return any(
            action.action_type == PlanActionType.RESUME_TASK
            and action.status == PlanActionStatus.COMPLETED
            and (
                action.related_task_id == child_task_id
                or action.recovery_task_id == child_task_id
            )
            for action in list(getattr(plan, "plan_actions", None) or [])
        )

    def _parent_has_other_wait_or_already_resumed(
        self,
        parent_info: TaskInfo,
        *,
        parent_task_id: str,
        child_task_id: str,
        plan_id: Optional[str] = None,
    ) -> bool:
        """True when ``parent_task_id`` is waiting on something else or already resumed for ``child_task_id``."""
        if (
            self.is_waiting_on_task_query(parent_task_id)
            or self.task_state.human_interaction_blockers.get(parent_task_id)
            or self.has_pending_subtasks(parent_task_id)
        ):
            return True
        has_other_step = any(
            other_step.root_task_id == parent_task_id
            and other_step.step_task_id != child_task_id
            and other_step.completed_at is None
            and other_step.step_task_id in self.task_state.tasks
            for other_step in self.plan_state.plan_step_task_links.values()
        )
        has_other_recovery = any(
            other_recovery.original_task_id == parent_task_id
            and other_recovery.recovery_task_id != child_task_id
            and other_recovery.merged_at is None
            and other_recovery.recovery_task_id in self.task_state.tasks
            for other_recovery in self.plan_state.recovery_links.values()
        )
        return (
            has_other_step
            or has_other_recovery
            or self._parent_already_resumed_for_child(
                parent_info, child_task_id=child_task_id, plan_id=plan_id
            )
        )

    @staticmethod
    def _clear_matching_step_for_forced_archive(
        plan: Any,
        *,
        link: Any,
        terminal_state: ProgressState,
        now_ts: str,
    ) -> bool:
        for step in plan.plan_steps:
            if step.step_id != link.step_id:
                continue
            if step.current_step_task_id != link.step_task_id:
                return False
            if step.status in {
                ExecutionPlanItemStatus.PLANNED,
                ExecutionPlanItemStatus.IN_PROGRESS,
            }:
                step.status = ExecutionPlanItemStatus.BLOCKED
                step.failure_type = "forced_archive_after_merge_failures"
                step.failure_summary = (
                    f"Plan step task {link.step_task_id} was force-archived after "
                    f"repeated merge failures ({terminal_state.value})."
                )
                step.status_detail = step.failure_summary
            step.current_step_task_id = None
            step.updated_at = now_ts
            return True
        return False

    def _clear_plan_step_before_forced_archive(
        self,
        *,
        link: Any,
        terminal_state: ProgressState,
        now_ts: str,
    ) -> None:
        """Best-effort mark a force-archived plan step blocked and clear active execution so its root stays unstuck."""
        try:
            plan = self.plan_coordinator.get_plan(link.plan_id)
            if plan is None:
                return
            changed = self._clear_matching_step_for_forced_archive(
                plan,
                link=link,
                terminal_state=terminal_state,
                now_ts=now_ts,
            )
            has_other_active_step = any(
                other.root_task_id == link.root_task_id
                and other.step_task_id != link.step_task_id
                and other.completed_at is None
                and other.step_task_id in self.task_state.tasks
                for other in self.plan_state.plan_step_task_links.values()
            )
            if plan.active_execution_task_id == link.root_task_id and not has_other_active_step:
                plan.active_execution_task_id = None
                changed = True
            if changed:
                plan.updated_at = now_ts
                self.plan_coordinator._save_plan(plan)
        except RuntimeCustodyLost:
            raise
        except Exception:
            self.logger.warning(
                "Failed to clear plan step state before forced archive. "
                "event=forced_archive_clear_plan_step_failed task_id=%s plan_id=%s step_id=%s",
                link.step_task_id,
                link.plan_id,
                link.step_id,
                exc_info=True,
            )

    def _unstick_waiting_parent(
        self,
        *,
        child_task_id: str,
        parent_task_id: str,
        link_kind: str,
        terminal_state: ProgressState,
        now_ts: str,
        plan_id: Optional[str] = None,
    ) -> None:
        parent_info = self.get_task_info(parent_task_id)
        if parent_info is None or parent_info.state != ProgressState.WAITING:
            return
        if self._parent_has_other_wait_or_already_resumed(
            parent_info,
            parent_task_id=parent_task_id,
            child_task_id=child_task_id,
            plan_id=plan_id,
        ):
            return
        try:
            self.update_main_task_state(parent_task_id, ProgressState.PARTIAL, now_ts)
            self.append_history_entry(
                parent_task_id,
                (
                    f"Child {link_kind} task {child_task_id} ended ({terminal_state.value}), "
                    "but its merge effect could not be saved after repeated retries; "
                    "resuming this task so it does not remain stranded."
                ),
                source=TaskHistorySource.SYSTEM,
                entry_type=TaskHistoryType.PLAN_EVENT,
                importance=TaskHistoryImportance.HIGH,
                timestamp=now_ts,
                related_task_id=child_task_id,
                details={
                    "event": "forced_archive_resumed_waiting_parent",
                    "link_kind": link_kind,
                    "child_task_id": child_task_id,
                    "terminal_state": terminal_state.value,
                },
            )
            self.enqueue_task(parent_task_id, front=True)
            self.logger.warning(
                "Resumed waiting parent task before forced archive of terminal child. "
                "event=forced_archive_resumed_waiting_parent task_id=%s parent_task_id=%s "
                "link_kind=%s terminal_state=%s",
                child_task_id,
                parent_task_id,
                link_kind,
                terminal_state.value,
            )
        except RuntimeCustodyLost:
            raise
        except Exception:
            self.logger.warning(
                "Failed to resume waiting parent task before forced archive. "
                "event=forced_archive_resume_parent_failed task_id=%s parent_task_id=%s "
                "link_kind=%s terminal_state=%s",
                child_task_id,
                parent_task_id,
                link_kind,
                terminal_state.value,
                exc_info=True,
            )

    def _unstick_waiting_parents_before_forced_archive(
        self,
        task_id: str,
        terminal_state: ProgressState,
        failed_effects: Sequence[TerminalEffect],
        now_ts: str,
    ) -> None:
        if TerminalEffect.PLAN_STEP_MERGE in failed_effects:
            link = self.plan_state.plan_step_task_links.get(task_id)
            if link is not None:
                self._clear_plan_step_before_forced_archive(
                    link=link,
                    terminal_state=terminal_state,
                    now_ts=now_ts,
                )
                self._unstick_waiting_parent(
                    child_task_id=task_id,
                    parent_task_id=link.root_task_id,
                    link_kind="plan_step",
                    terminal_state=terminal_state,
                    now_ts=now_ts,
                    plan_id=link.plan_id,
                )
        if TerminalEffect.RECOVERY_MERGE in failed_effects:
            rlink = self.plan_state.recovery_links.get(task_id)
            if rlink is not None:
                self._unstick_waiting_parent(
                    child_task_id=task_id,
                    parent_task_id=rlink.original_task_id,
                    link_kind="recovery",
                    terminal_state=terminal_state,
                    now_ts=now_ts,
                    plan_id=rlink.original_plan_id,
                )

    @staticmethod
    def _needs_requester_notification(
        task_info: TaskInfo, record: TaskTerminalizationRecord
    ) -> bool:
        if record.requester_notified:
            return False
        if not bool(getattr(task_info.meta, "is_response_requested", False)):
            return False
        if record.terminal_state == ProgressState.FAILED:
            return True
        if record.terminal_state == ProgressState.CANCELLED:
            return bool(getattr(task_info, "protocol1_custody", False))
        return False

    @staticmethod
    def _record_retry_attempt_and_check_force_bound(
        record: TaskTerminalizationRecord,
        *,
        now_ts: str,
        spaced_pass: bool,
    ) -> bool:
        record.first_failed_at = record.first_failed_at or now_ts
        if spaced_pass:
            record.failed_attempts += 1
            record.last_spaced_attempt_at = now_ts
        return (
            spaced_pass
            and record.failed_attempts >= MAX_SPACED_TERMINALIZATION_ATTEMPTS
            and _elapsed_seconds(record.first_failed_at, now_ts)
            >= MIN_FORCE_ARCHIVE_AGE_SECONDS
        )

    def _run_aar_completion_window_effect(
        self,
        record: TaskTerminalizationRecord,
        *,
        attempt_number: int,
    ) -> tuple[tuple[AfterActionReportReviewBatchRecord, ...], Optional[Exception]]:
        """Recompute unscheduled AAR batches for a COMPLETED task in isolation.

        ``begin_after_action_report_completion_window`` is idempotent for a fixed
        ``record.timestamp`` and skips already-scheduled batches, so whichever pass
        finally archives returns the unscheduled batches cleanly.
        """
        try:
            batches = tuple(
                self.after_action_report_coordinator.begin_after_action_report_completion_window(
                    record.task_id, timestamp=record.timestamp
                )
            )
            return batches, None
        except RuntimeCustodyLost:
            raise
        except Exception as exc:
            self.logger.error(
                "Terminal effect failed; continuing remaining effects. "
                "event=terminal_effect_failed effect=aar_window task_id=%s "
                "terminal_state=%s error_type=%s attempt=%d",
                record.task_id,
                record.terminal_state.value,
                type(exc).__name__,
                attempt_number,
                exc_info=True,
            )
            return (), exc

    def _run_pending_non_archive_effects(
        self,
        task_info: TaskInfo,
        record: TaskTerminalizationRecord,
        *,
        attempt_number: int,
    ) -> tuple[bool, list[TerminalEffect], Optional[Exception], tuple[AfterActionReportReviewBatchRecord, ...], bool]:
        """Run pending non-archive effects and COMPLETED AAR window in isolation.

        Returns ``(still_held, failed_effects, first_error, aar_batches, aar_failed)``.
        """
        task_id = record.task_id
        terminal_state = record.terminal_state
        failed_effects: list[TerminalEffect] = []
        first_error: Optional[Exception] = None

        for effect in self._non_archive_effects_for_record(record):
            if effect in record.completed_effects:
                continue
            if self.get_task_info(task_id) is not task_info:
                return False, failed_effects, first_error, (), False
            error = self._run_single_isolated_effect(
                effect, task_info, record, attempt_number=attempt_number
            )
            if error is not None:
                failed_effects.append(effect)
                first_error = first_error or error
                continue
            if self.get_task_info(task_id) is not task_info:
                return False, failed_effects, first_error, (), False
            if effect not in record.completed_effects:
                record.completed_effects.append(effect)
            if effect == TerminalEffect.ACTIVITY or (
                effect == TerminalEffect.OBJECTIVE_REVIEW and record.objective_id is not None
            ):
                self._persist_terminalization_record(
                    record, context=f"{effect.value}_completed"
                )

        aar_batches: tuple[AfterActionReportReviewBatchRecord, ...] = ()
        aar_failed = False
        if terminal_state == ProgressState.COMPLETED and self.get_task_info(task_id) is task_info:
            aar_batches, aar_error = self._run_aar_completion_window_effect(
                record, attempt_number=attempt_number
            )
            if aar_error is not None:
                aar_failed = True
                first_error = first_error or aar_error

        still_held = self.get_task_info(task_id) is task_info
        return still_held, failed_effects, first_error, aar_batches, aar_failed

    def _run_single_isolated_effect(
        self,
        effect: TerminalEffect,
        task_info: TaskInfo,
        record: TaskTerminalizationRecord,
        *,
        attempt_number: int,
    ) -> Optional[Exception]:
        try:
            self._run_terminal_effect(effect, task_info, record)
            return None
        except RuntimeCustodyLost:
            raise
        except Exception as exc:
            self.logger.error(
                "Terminal effect failed; continuing remaining effects. "
                "event=terminal_effect_failed effect=%s task_id=%s "
                "terminal_state=%s error_type=%s attempt=%d",
                effect.value,
                record.task_id,
                record.terminal_state.value,
                type(exc).__name__,
                attempt_number,
                exc_info=True,
            )
            return exc

    def _can_archive_while_awaiting_custody(
        self,
        task_info: TaskInfo,
        record: TaskTerminalizationRecord,
        *,
        now_ts: str,
        spaced_pass: bool,
    ) -> bool:
        """Bound ``awaiting_custody`` deferral strictly from ``awaiting_custody_since`` with its own counter (C02, F5).

        Does not clear ``awaiting_custody`` or mark ``requester_notified`` here: the
        timeout is committed only when ``_save_completed_task`` archives the task, so
        a failed effect or archive error still lets an interim ``custody.confirmed``
        confirm and deliver the closing reply, and whichever pass later archives the
        task still records the timeout watermark and reply metadata (C17).
        """
        if not getattr(task_info, "awaiting_custody", False):
            return True
        awaiting_since = getattr(task_info, "awaiting_custody_since", None)
        if not isinstance(awaiting_since, str) or not awaiting_since.strip():
            awaiting_since = now_ts
            task_info.awaiting_custody_since = awaiting_since
        elapsed = _elapsed_seconds(awaiting_since, now_ts)
        if (
            record.awaiting_custody_attempts >= MAX_SPACED_TERMINALIZATION_ATTEMPTS
            and elapsed >= MIN_FORCE_ARCHIVE_AGE_SECONDS
        ):
            return True
        if not spaced_pass:
            self._persist_terminalization_record(record, context="awaiting_custody")
            return False
        if (
            record.last_awaiting_custody_attempt_at is not None
            and _elapsed_seconds(record.last_awaiting_custody_attempt_at, now_ts)
            < MIN_SPACED_RETRY_INTERVAL_SECONDS
        ):
            return False
        record.awaiting_custody_attempts += 1
        record.last_awaiting_custody_attempt_at = now_ts
        if not (
            record.awaiting_custody_attempts >= MAX_SPACED_TERMINALIZATION_ATTEMPTS
            and elapsed >= MIN_FORCE_ARCHIVE_AGE_SECONDS
        ):
            self._persist_terminalization_record(record, context="awaiting_custody")
            return False
        return True

    def _can_proceed_to_archive(
        self,
        task_info: TaskInfo,
        record: TaskTerminalizationRecord,
        *,
        failed_effects: Sequence[TerminalEffect],
        aar_failed: bool,
        first_error: Optional[Exception],
        now_ts: str,
        spaced_pass: bool,
        raise_on_failure: bool,
        defer_archive_until_notified: bool,
    ) -> bool:
        """Decide whether to proceed to archive or stop and retry later."""
        awaiting_timed_out = False
        if getattr(task_info, "awaiting_custody", False):
            if failed_effects or aar_failed:
                if first_error is not None:
                    record.last_error = f"{type(first_error).__name__}: {first_error}"
                if raise_on_failure and first_error is not None:
                    self._persist_terminalization_record(record, context="awaiting_custody")
                    raise first_error
            if not self._can_archive_while_awaiting_custody(
                task_info, record, now_ts=now_ts, spaced_pass=spaced_pass
            ):
                return False
            awaiting_timed_out = True

        if failed_effects or aar_failed:
            if first_error is not None:
                record.last_error = f"{type(first_error).__name__}: {first_error}"
            if not self._record_retry_attempt_and_check_force_bound(
                record, now_ts=now_ts, spaced_pass=spaced_pass
            ):
                self._persist_terminalization_record(record, context="effects_partial_failure")
                if raise_on_failure and first_error is not None:
                    raise first_error
                return False
            self.logger.warning(
                "Forcing task archive after repeated terminal effect failures. "
                "event=terminal_archive_forced_after_effect_failures task_id=%s "
                "terminal_state=%s failed_effects=%s failed_attempts=%d first_failed_at=%s",
                record.task_id,
                record.terminal_state.value,
                ",".join(
                    [
                        *(effect.value for effect in failed_effects),
                        *(["aar_window"] if aar_failed else []),
                    ]
                ),
                record.failed_attempts,
                record.first_failed_at,
            )
            self._unstick_waiting_parents_before_forced_archive(
                record.task_id, record.terminal_state, failed_effects, now_ts
            )
            return True

        should_defer_for_notification = (
            defer_archive_until_notified or record.terminal_state == ProgressState.CANCELLED
        )
        if (
            not awaiting_timed_out
            and should_defer_for_notification
            and self._needs_requester_notification(task_info, record)
        ):
            if not self._record_retry_attempt_and_check_force_bound(
                record, now_ts=now_ts, spaced_pass=spaced_pass
            ):
                self._persist_terminalization_record(
                    record, context="awaiting_requester_notification"
                )
                return False
            self.logger.warning(
                "Forcing task archive after repeated requester notification failures. "
                "event=terminal_archive_forced_after_requester_notify_failures task_id=%s "
                "terminal_state=%s failed_attempts=%d first_failed_at=%s",
                record.task_id,
                record.terminal_state.value,
                record.failed_attempts,
                record.first_failed_at,
            )
        return True

    def _finish_terminal_effects(
        self,
        record: TaskTerminalizationRecord,
        *,
        now_ts: str,
        spaced_pass: bool,
        raise_on_failure: bool,
        defer_archive_until_notified: bool = False,
    ) -> TerminalizationResult:
        task_id = record.task_id
        terminal_state = record.terminal_state
        task_info = self.get_task_info(task_id)
        if task_info is None:
            return TerminalizationResult(
                task_id=task_id,
                terminal_state=terminal_state,
                archived=False,
            )

        attempt_number = record.failed_attempts + (1 if spaced_pass else 0)
        still_held, failed_effects, first_error, aar_batches, aar_failed = (
            self._run_pending_non_archive_effects(
                task_info,
                record,
                attempt_number=attempt_number,
            )
        )
        if not still_held:
            return TerminalizationResult(
                task_id=task_id,
                terminal_state=terminal_state,
                archived=False,
            )

        has_non_archive_failure = bool(failed_effects) or aar_failed
        if not self._can_proceed_to_archive(
            task_info,
            record,
            failed_effects=failed_effects,
            aar_failed=aar_failed,
            first_error=first_error,
            now_ts=now_ts,
            spaced_pass=spaced_pass,
            raise_on_failure=raise_on_failure,
            defer_archive_until_notified=defer_archive_until_notified,
        ):
            return TerminalizationResult(
                task_id=task_id,
                terminal_state=terminal_state,
                archived=False,
                aar_batches=(),
                failed_effects=tuple(failed_effects),
            )
        awaiting_timed_out = bool(getattr(task_info, "awaiting_custody", False))
        archive_meta: Optional[AwaitingCustodyArchiveMeta] = None
        awaiting_since = getattr(task_info, "awaiting_custody_since", None)
        if awaiting_timed_out:
            raw_seq = int(getattr(task_info, "custody_sequence", 0) or 0)
            archive_meta = AwaitingCustodyArchiveMeta(
                task_id=task_id,
                task=task_info.task,
                header=task_info.header,
                meta=task_info.meta,
                reason=record.reason or "Task failed before custody confirmation arrived.",
                terminal_state=terminal_state,
                sequence=raw_seq if raw_seq > 0 else None,
                custody_token=int(getattr(task_info, "custody_token", 0) or 0),
            )

        try:
            self._save_completed_task(task_id, terminal_state)
        except RuntimeCustodyLost:
            raise
        except Exception as exc:
            self.logger.error(
                "Terminal effect failed; task remains unarchived in memory for retry. "
                "event=terminal_effect_failed effect=%s task_id=%s "
                "terminal_state=%s error_type=%s attempt=%d",
                TerminalEffect.ARCHIVE.value,
                task_id,
                terminal_state.value,
                type(exc).__name__,
                attempt_number,
                exc_info=True,
            )
            failed_effects.append(TerminalEffect.ARCHIVE)
            if not has_non_archive_failure:
                self._record_retry_attempt_and_check_force_bound(
                    record, now_ts=now_ts, spaced_pass=spaced_pass
                )
            record.last_error = f"{type(exc).__name__}: {exc}"
            self._persist_terminalization_record(record, context="archive_failed")
            if raise_on_failure:
                raise
            return TerminalizationResult(
                task_id=task_id,
                terminal_state=terminal_state,
                archived=False,
                aar_batches=(),
                failed_effects=tuple(failed_effects),
            )

        if awaiting_timed_out and archive_meta is not None:
            self.logger.warning(
                "Forcing task archive after awaiting_custody confirmation never arrived; "
                "archiving without sending a reply. "
                "event=protocol1_terminal_custody_outcome task_id=%s terminal_state=%s "
                "outcome=awaiting_custody_timeout awaiting_custody_attempts=%d awaiting_custody_since=%s",
                record.task_id,
                record.terminal_state.value,
                record.awaiting_custody_attempts,
                awaiting_since or "-",
            )
            self._record_timed_out_awaiting_custody_archive(archive_meta)

        return TerminalizationResult(
            task_id=task_id,
            terminal_state=terminal_state,
            archived=True,
            aar_batches=aar_batches,
            failed_effects=tuple(failed_effects),
            awaiting_custody_timed_out=awaiting_timed_out,
            awaiting_custody_archive_meta=archive_meta,
        )

    def _transition_and_terminalize(
        self,
        task_id: str,
        *,
        to_state: ProgressState,
        reason: str,
        timestamp: str,
        review_objective: bool = True,
        defer_archive_until_notified: bool = False,
        requester_notified: bool = False,
        turn_finalized: bool = False,
        partial: bool = False,
    ) -> Optional[TerminalizationResult]:
        task_info = self.get_task_info(task_id)
        if not task_info:
            self.logger.warning("Tried to mark non-existent task %s as %s", task_id, to_state.value)
            return None
        if is_task_finished_for_manager(self, task_id, task_info.state):
            self.logger.warning(
                "Ignoring %s transition for terminal task %s in state %s.",
                to_state.value,
                task_id,
                task_info.state.value,
            )
            return None

        objective_id = self.objective_coordinator.objective_id_for_task_end(task_id) if review_objective else None
        record = TaskTerminalizationRecord(
            task_id=task_id,
            terminal_state=to_state,
            partial=bool(partial and to_state == ProgressState.COMPLETED),
            reason=reason,
            timestamp=timestamp,
            review_objective=review_objective,
            objective_id=objective_id,
            archive_id=self._build_archive_id(task_id),
            turn_finalized=bool(turn_finalized),
            requester_notified=bool(requester_notified),
        )
        previous_record = self.execution_state.terminalization_records.get(task_id)
        # Insert before try_transition_task_state so the very first durable
        # write saves both the terminal state and this record atomically.
        self.execution_state.terminalization_records[task_id] = record
        allowed_from = set(_TERMINAL_ALLOWED_FROM)
        if task_id in self.task_state.subtask_to_parent_map:
            allowed_from.discard(ProgressState.PARTIAL)
        try:
            transitioned = self.runtime_operations_coordinator.try_transition_task_state(
                task_id,
                allowed_from=allowed_from,
                to_state=to_state,
                timestamp=timestamp,
                reason=reason,
                source="terminal",
            )
        except Exception as exc:
            current_info = self.get_task_info(task_id)
            if current_info is None or current_info.state != to_state:
                self._restore_or_drop_terminalization_record(task_id, previous_record)
            else:
                record.first_failed_at = record.first_failed_at or timestamp
                record.last_error = f"{type(exc).__name__}: {exc}"
            raise

        if not transitioned or self.get_task_info(task_id) is not task_info:
            self._restore_or_drop_terminalization_record(task_id, previous_record)
            self.logger.warning(
                "Task %s could not transition to %s; terminal side effects were skipped.",
                task_id,
                to_state.value,
            )
            return None

        self._close_peer_exchange_ledger_if_root_terminal(task_id, task_info)
        return self._finish_terminal_effects(
            record,
            now_ts=timestamp,
            spaced_pass=False,
            raise_on_failure=True,
            defer_archive_until_notified=defer_archive_until_notified,
        )

    def list_tasks_for_root(
        self,
        root_task_id: str,
        *,
        active_only: bool = False,
        exclude_task_id: Optional[str] = None,
    ) -> list[TaskInfo]:
        """Return all locally held tasks belonging to ``root_task_id``."""

        clean_root = str(root_task_id or "").strip()
        if not clean_root:
            return []
        excluded = str(exclude_task_id or "").strip()
        ops = getattr(self, "runtime_operations_coordinator", None)
        resolve_root = getattr(ops, "resolve_root_task_id", None) if ops is not None else None
        matched: list[TaskInfo] = []
        for tid, info in list(self.task_state.tasks.items()):
            if excluded and tid == excluded:
                continue
            if active_only and is_task_finished_for_manager(self, tid, getattr(info, "state", None)):
                continue
            task_obj = getattr(info, "task", None)
            pkt = getattr(task_obj, "worker_handoff_packet", None)
            candidates: set[str] = {str(tid).strip()}
            p1_root = str(getattr(info, "protocol1_root_task_id", "") or "").strip()
            if p1_root:
                candidates.add(p1_root)
            pkt_root = str(getattr(pkt, "root_task_id", "") or "").strip() if pkt is not None else ""
            if pkt_root:
                candidates.add(pkt_root)
            parent_id = str(getattr(task_obj, "parent_task_id", "") or "").strip()
            if parent_id:
                candidates.add(parent_id)
            if callable(resolve_root):
                try:
                    resolved = str(resolve_root(tid) or "").strip()
                    if resolved:
                        candidates.add(resolved)
                except Exception as exc:  # noqa: BLE001
                    self.logger.debug(
                        "Ignoring root_task_id resolution failure in list_tasks_for_root for %s: %s",
                        tid,
                        exc,
                    )
            if clean_root in candidates:
                matched.append(info)
        return matched

    def _close_peer_exchange_ledger_if_root_terminal(self, task_id: str, task_info: Any) -> None:
        """Discard root-scoped peer exchange ledger entries once a root task or its last local task ends."""

        ledger = getattr(self, "peer_exchange_ledger", None)
        if ledger is None or not callable(getattr(ledger, "close_root_task", None)):
            return
        candidate_roots: set[str] = {task_id}
        pkt = getattr(getattr(task_info, "task", None), "worker_handoff_packet", None)
        if pkt is not None and getattr(pkt, "root_task_id", None):
            candidate_roots.add(str(pkt.root_task_id).strip())
        ops = getattr(self, "runtime_operations_coordinator", None)
        if ops is not None and callable(getattr(ops, "resolve_root_task_id", None)):
            try:
                resolved = ops.resolve_root_task_id(task_id)
                if isinstance(resolved, str) and resolved.strip():
                    candidate_roots.add(resolved.strip())
            except Exception as exc:  # noqa: BLE001
                self.logger.debug("Ignoring root_task_id lookup during peer ledger close for %s: %s", task_id, exc)
        for root_id in candidate_roots:
            if not root_id:
                continue
            if root_id == task_id:
                ledger.close_root_task(root_id)
                continue
            other_open = self.list_tasks_for_root(
                root_id,
                active_only=True,
                exclude_task_id=task_id,
            )
            if not other_open:
                ledger.close_root_task(root_id)

    def fail_task(
        self,
        task_id: str,
        error_msg: str,
        timestamp: str,
        *,
        defer_archive_until_notified: bool = False,
        requester_notified: bool = False,
        turn_finalized: bool = False,
    ) -> bool:
        """Mark a task failed and emit terminal effects after a successful CAS."""
        result = self._transition_and_terminalize(
            task_id,
            to_state=ProgressState.FAILED,
            reason=error_msg,
            timestamp=timestamp,
            review_objective=True,
            defer_archive_until_notified=defer_archive_until_notified,
            requester_notified=requester_notified,
            turn_finalized=turn_finalized,
        )
        return result is not None

    def cancel_task(
        self,
        task_id: str,
        reason: str,
        timestamp: str,
        *,
        review_objective: bool = True,
        requester_notified: Optional[bool] = None,
    ) -> bool:
        """Mark a task cancelled and emit terminal effects after a successful CAS.

        When ``requester_notified`` is omitted, confirmed tasks default to ``True``
        so direct callers preserve immediate archival while ``awaiting_custody``
        tasks stay unnotified until confirmation. Callers that send the closing
        reply after cancellation (``control_runtime.cancel_task_tree_locally``)
        pass ``requester_notified=False`` so confirmed Protocol 1 tasks remain
        unarchived until the reply succeeds and ``mark_terminal_requester_notified``
        runs (C31/C32).
        """
        task_info = self.get_task_info(task_id)
        awaiting_custody = (
            bool(getattr(task_info, "awaiting_custody", False))
            if task_info is not None
            else False
        )
        notified = (not awaiting_custody) if requester_notified is None else bool(requester_notified)
        result = self._transition_and_terminalize(
            task_id,
            to_state=ProgressState.CANCELLED,
            reason=reason,
            timestamp=timestamp,
            review_objective=review_objective,
            requester_notified=notified,
        )
        return result is not None

    def complete_task(
        self, task_id: str, timestamp: str, *, partial: bool = False
    ) -> List[AfterActionReportReviewBatchRecord]:
        """Mark a task completed (or finished partially), run terminal effects, and archive it to DB.

        Returns the task's after-action report batches whose review should now
        be scheduled (normally at most one: a task works for one person).
        """
        result = self._transition_and_terminalize(
            task_id,
            to_state=ProgressState.COMPLETED,
            reason="Task finished partially." if partial else "Task completed successfully.",
            timestamp=timestamp,
            review_objective=True,
            partial=partial,
        )
        if result is None:
            return []
        return list(result.aar_batches)

    def finish_task_terminalization(
        self,
        task_id: str,
        *,
        reason: Optional[str] = None,
        timestamp: Optional[str] = None,
        review_objective: bool = True,
        spaced_pass: bool = False,
        defer_archive_until_notified: bool = False,
    ) -> Optional[TerminalizationResult]:
        """Finish pending terminal effects and archive for an already-terminal task.

        Explicit single-task calls synthesize a ``TaskTerminalizationRecord`` if
        none exists yet (e.g. a crash right after a raw state write outside the
        normal entry points).
        """
        task_info = self.get_task_info(task_id)
        if task_info is None or task_info.state not in TERMINALIZED_TASK_STATES:
            return None
        now_ts = timestamp or datetime.now(timezone.utc).isoformat()
        record = self.execution_state.terminalization_records.get(task_id)
        if record is not None and record.terminal_state != task_info.state:
            self.logger.warning(
                "Dropping terminalization record whose terminal state disagrees with the task's current state. "
                "event=terminalization_record_state_mismatch task_id=%s record_state=%s task_state=%s",
                task_id,
                record.terminal_state.value,
                task_info.state.value,
            )
            self.execution_state.terminalization_records.pop(task_id, None)
            record = None
        if record is None:
            objective_id = self.objective_coordinator.objective_id_for_task_end(task_id) if review_objective else None
            record = TaskTerminalizationRecord(
                task_id=task_id,
                terminal_state=task_info.state,
                reason=reason,
                timestamp=now_ts,
                review_objective=review_objective,
                objective_id=objective_id,
                archive_id=self._build_archive_id(task_id),
            )
            self.execution_state.terminalization_records[task_id] = record
        elif reason and not record.reason:
            record.reason = reason

        return self._finish_terminal_effects(
            record,
            now_ts=now_ts,
            spaced_pass=spaced_pass,
            raise_on_failure=False,
            defer_archive_until_notified=defer_archive_until_notified,
        )

    def finish_failed_task_terminalization(
        self,
        task_id: str,
        error_msg: str,
        timestamp: str,
        *,
        defer_archive_until_notified: bool = False,
    ) -> bool:
        """Complete terminalization for an unarchived task whose ``FAILED`` state was already persisted."""
        task_info = self.get_task_info(task_id)
        if not task_info or task_info.state != ProgressState.FAILED:
            return False
        result = self.finish_task_terminalization(
            task_id,
            reason=error_msg,
            timestamp=timestamp,
            review_objective=True,
            spaced_pass=False,
            defer_archive_until_notified=defer_archive_until_notified,
        )
        return result is not None

    def finish_pending_terminalizations(
        self,
        *,
        now_ts: Optional[str] = None,
        spaced_pass: bool = False,
        defer_archive_until_notified: bool = False,
        exclude_task_ids: Collection[str] = (),
    ) -> List[TerminalizationResult]:
        """Advance all tasks with a persisted ``TaskTerminalizationRecord``.

        Uses ``execution_state.terminalization_records`` as its sole trigger so
        terminal delegated subtasks held in memory by a live parent are never
        touched. Drops records whose ``terminal_state`` disagrees with the task's
        current state.
        """
        ts = now_ts or datetime.now(timezone.utc).isoformat()
        excluded = set(exclude_task_ids)
        results: List[TerminalizationResult] = []
        for task_id, record in list(self.execution_state.terminalization_records.items()):
            if task_id in excluded:
                continue
            task_info = self.get_task_info(task_id)
            if task_info is None:
                self.execution_state.terminalization_records.pop(task_id, None)
                self._persist_terminalization_record(
                    record, context="drop_orphan_record", single_task=False
                )
                continue
            if task_info.state != record.terminal_state:
                self.logger.warning(
                    "Dropping terminalization record whose terminal state disagrees with the task's current state. "
                    "event=terminalization_record_state_mismatch task_id=%s record_state=%s task_state=%s",
                    task_id,
                    record.terminal_state.value,
                    task_info.state.value,
                )
                self.execution_state.terminalization_records.pop(task_id, None)
                self._persist_terminalization_record(
                    record, context="drop_mismatched_record", single_task=False
                )
                continue
            if spaced_pass:
                anchor = spaced_retry_anchor(task_info, record, ts)
                if (
                    anchor is not None
                    and _elapsed_seconds(anchor, ts) < MIN_SPACED_RETRY_INTERVAL_SECONDS
                ):
                    continue
            results.append(
                self._finish_terminal_effects(
                    record,
                    now_ts=ts,
                    spaced_pass=spaced_pass,
                    raise_on_failure=False,
                    defer_archive_until_notified=defer_archive_until_notified,
                )
            )
        return results

    def mark_terminal_turn_finalized(self, task_id: str) -> None:
        """Record that conversation/context turn finalization ran for an unarchived terminal task.

        No-op on the happy path where the task and its record are already
        archived and removed from memory.
        """
        record = self.execution_state.terminalization_records.get(task_id)
        if record is None or record.turn_finalized:
            return
        record.turn_finalized = True
        self._persist_terminalization_record(record, context="turn_finalized")

    def mark_terminal_requester_notified(
        self,
        task_id: str,
        *,
        clear_awaiting_custody: bool = False,
    ) -> None:
        """Record that the requester was notified for an unarchived terminal task.

        No-op on the happy path where the task and its record are already
        archived and removed from memory.
        """
        record = self.execution_state.terminalization_records.get(task_id)
        if record is None:
            return
        cleared_awaiting = False
        if clear_awaiting_custody:
            task_info = self.get_task_info(task_id)
            if task_info is not None and getattr(task_info, "awaiting_custody", False):
                task_info.awaiting_custody = False
                task_info.awaiting_custody_since = None
                task_info.takeover_from_agent_id = None
                cleared_awaiting = True
        if record.requester_notified and not cleared_awaiting:
            return
        record.requester_notified = True
        self._persist_terminalization_record(record, context="requester_notified")


def spaced_retry_anchor(
    task_info: Any,
    record: TaskTerminalizationRecord,
    now_ts: str,
) -> Optional[str]:
    """Return the spacing anchor timestamp for a pending terminalization record (F5, C17)."""
    if task_info is not None and getattr(task_info, "awaiting_custody", False):
        awaiting_since = getattr(task_info, "awaiting_custody_since", None)
        already_timed_out = (
            isinstance(awaiting_since, str)
            and bool(awaiting_since.strip())
            and record.awaiting_custody_attempts >= MAX_SPACED_TERMINALIZATION_ATTEMPTS
            and _elapsed_seconds(awaiting_since, now_ts) >= MIN_FORCE_ARCHIVE_AGE_SECONDS
        )
        if already_timed_out:
            return record.last_spaced_attempt_at or record.last_awaiting_custody_attempt_at
        return record.last_awaiting_custody_attempt_at or awaiting_since
    return record.last_spaced_attempt_at or record.first_failed_at


__all__ = [
    "AwaitingCustodyArchiveMeta",
    "MAX_SPACED_TERMINALIZATION_ATTEMPTS",
    "MIN_FORCE_ARCHIVE_AGE_SECONDS",
    "MIN_SPACED_RETRY_INTERVAL_SECONDS",
    "TaskManagerTerminalizationMixin",
    "TerminalizationResult",
    "run_fail_task_sync",
    "saved_as_terminal",
    "spaced_retry_anchor",
    "terminalized_despite_error_sync",
]
