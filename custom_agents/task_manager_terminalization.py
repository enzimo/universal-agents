"""Compare-and-set terminal Task operations shared by TaskManager."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Optional

from custom_agents.task_records import TaskInfo
from custom_messages.enums import (
    ProgressState,
    TaskActivityStage,
    TaskActivityType,
    TaskHistoryImportance,
    TaskHistoryType,
)
from storage.runtime_custody import RuntimeCustodyLost


class TaskManagerTerminalizationMixin:
    """Apply terminal side effects only after the state transition succeeds."""

    _logger: logging.Logger
    _owner_agent_id: Optional[str]
    _owner_agent_name: Optional[str]
    objective_work_coordinator: Any
    get_task_info: Callable[[str], Optional[TaskInfo]]
    is_terminal_state: Callable[[ProgressState], bool]
    try_transition_task_state: Callable[..., bool]
    append_history_entry: Callable[..., Any]
    _emit_activity: Callable[..., Any]
    merge_recovery_result_and_resume_original: Callable[..., Any]
    merge_plan_step_result_and_continue: Callable[..., Any]
    review_objective_after_task_terminal: Callable[..., Any]
    objective_id_for_task_end: Callable[[str], Optional[str]]

    def _save_completed_task(self, task_id: str, status: ProgressState | str) -> None:
        """Archive a task to durable storage and remove it from active memory."""
        task_info = self.get_task_info(task_id)
        if not task_info:
            return
        status_label = status.value if isinstance(status, ProgressState) else status
        try:
            self._sync_plan_from_task(task_id, create=False)
        except Exception:
            self._logger.warning(
                "Plan sync failed before task archive; continuing archive. "
                "event=plan_sync_before_archive_failed task_id=%s status=%s",
                task_id,
                status_label,
                exc_info=True,
            )
        try:
            self.task_archive_repository.save_completed_task(
                archive_id=self._build_archive_id(task_id),
                task_id=task_id,
                owner_agent_id=self.identity.owner_agent_id,
                owner_agent_name=self.identity.owner_agent_name,
                team_id=self.identity.team_id,
                # The person recorded at admission (TaskInfo.owner_person_id).
                owner_canonical_user_id=task_info.owner_person_id,
                task_json=json.dumps(task_info.task.model_dump()),
                status=status,
            )
        except Exception:
            self._logger.error(
                "Failed to save task %s to archive repository. "
                "event=task_archive_save_failed task_id=%s status=%s",
                task_id,
                task_id,
                status_label,
                exc_info=True,
            )
            raise
        self._logger.info(
            "Task %s gracefully archived to database with status %s.", task_id, status
        )
        try:
            self.remove_task(task_id)
        except RuntimeCustodyLost:
            raise
        except Exception:
            # Already archived in task_archive_repository and removed from memory by _forget_task.
            self._logger.warning(
                "Post-archive snapshot persist failed after task was archived and removed from memory. "
                "event=post_archive_snapshot_persist_failed task_id=%s status=%s",
                task_id,
                status_label,
                exc_info=True,
            )

    def fail_task(self, task_id: str, error_msg: str, timestamp: str) -> bool:
        """Mark a task failed and emit terminal effects after a successful CAS."""

        task_info = self.get_task_info(task_id)
        if not task_info:
            self._logger.warning("Tried to fail non-existent task %s", task_id)
            return False
        if self.is_terminal_state(task_info.state):
            self._logger.warning(
                "Ignoring fail_task for terminal task %s in state %s.",
                task_id,
                task_info.state.value,
            )
            return False

        transitioned = self.try_transition_task_state(
            task_id,
            allowed_from={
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
            },
            to_state=ProgressState.FAILED,
            timestamp=timestamp,
            reason=error_msg,
            source="terminal",
        )
        if not transitioned:
            self._logger.warning(
                "Task %s could not transition to failed; terminal side effects were skipped.",
                task_id,
            )
            return False

        self._finish_failed_task_effects(task_info, task_id, error_msg, timestamp)
        return True

    def finish_failed_task_terminalization(
        self,
        task_id: str,
        error_msg: str,
        timestamp: str,
    ) -> bool:
        """Complete terminalization for an unarchived task whose ``FAILED`` state was already persisted."""

        from custom_agents.task_queue_safety import remove_queue_entry
        from custom_agents.task_state_transitions import apply_task_state_tracking

        task_info = self.get_task_info(task_id)
        if not task_info or task_info.state != ProgressState.FAILED:
            return False
        remove_queue_entry(self, task_id)
        apply_task_state_tracking(self, task_info, ProgressState.FAILED, timestamp)
        self._finish_failed_task_effects(task_info, task_id, error_msg, timestamp)
        return True

    def _finish_failed_task_effects(
        self, task_info: TaskInfo, task_id: str, error_msg: str, timestamp: str
    ) -> None:
        task_info.task.errors = list(task_info.task.errors or [])
        if not any(error_msg in existing for existing in task_info.task.errors):
            task_info.task.errors.append(f"{timestamp}: {error_msg}")
        failure_summary = f"Task failed: {error_msg}"
        history = list(getattr(task_info.task, "execution_history", None) or [])
        already_recorded = any(
            getattr(entry, "entry_type", None) == TaskHistoryType.ERROR_EVENT
            and getattr(entry, "summary", None) == failure_summary
            for entry in history
        )
        if not already_recorded:
            self.append_history_entry(
                task_id,
                failure_summary,
                entry_type=TaskHistoryType.ERROR_EVENT,
                importance=TaskHistoryImportance.CRITICAL,
                timestamp=timestamp,
                details={"error": error_msg},
            )
            self._emit_activity(
                activity_type=TaskActivityType.FAILED,
                stage=TaskActivityStage.FAILED,
                task_id=task_id,
                summary="Task failed.",
                detail=error_msg,
                details={"error": error_msg},
                created_at=timestamp,
            )
        self.merge_recovery_result_and_resume_original(
            task_id,
            ProgressState.FAILED,
            timestamp,
            agent_name=self.identity.owner_agent_name,
            agent_id=self.identity.owner_agent_id,
        )
        self.merge_plan_step_result_and_continue(
            task_id,
            ProgressState.FAILED,
            timestamp,
            agent_name=self.identity.owner_agent_name,
            agent_id=self.identity.owner_agent_id,
        )
        self.objective_work_coordinator.finish_for_task(
            task_id,
            ProgressState.FAILED,
            timestamp=timestamp,
        )
        objective_id = self.objective_id_for_task_end(task_id)
        self._save_completed_task(task_id, ProgressState.FAILED)
        self.review_objective_after_task_terminal(
            task_id,
            ProgressState.FAILED,
            objective_id=objective_id,
            timestamp=timestamp,
            summary=error_msg,
        )

    def cancel_task(
        self,
        task_id: str,
        reason: str,
        timestamp: str,
        *,
        review_objective: bool = True,
    ) -> bool:
        """Mark a task cancelled and emit terminal effects after a successful CAS."""

        task_info = self.get_task_info(task_id)
        if not task_info:
            self._logger.warning("Tried to cancel non-existent task %s", task_id)
            return False
        if self.is_terminal_state(task_info.state):
            self._logger.warning(
                "Ignoring cancel_task for terminal task %s in state %s.",
                task_id,
                task_info.state.value,
            )
            return False

        transitioned = self.try_transition_task_state(
            task_id,
            allowed_from={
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
            },
            to_state=ProgressState.CANCELLED,
            timestamp=timestamp,
            reason=reason,
            source="terminal",
        )
        if not transitioned:
            self._logger.warning(
                "Task %s could not transition to cancelled; terminal side effects were skipped.",
                task_id,
            )
            return False

        task_info.task.errors = list(task_info.task.errors or [])
        task_info.task.errors.append(f"{timestamp}: {reason}")
        self.append_history_entry(
            task_id,
            f"Task cancelled: {reason}",
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            timestamp=timestamp,
            details={"reason": reason},
        )
        self._emit_activity(
            activity_type=TaskActivityType.CANCELLED,
            stage=TaskActivityStage.CANCELLED,
            task_id=task_id,
            summary="Task cancelled.",
            detail=reason,
            details={"reason": reason},
            created_at=timestamp,
        )
        self.objective_work_coordinator.finish_for_task(
            task_id,
            ProgressState.CANCELLED,
            timestamp=timestamp,
        )
        objective_id = self.objective_id_for_task_end(task_id) if review_objective else None
        self._save_completed_task(task_id, ProgressState.CANCELLED)
        if review_objective:
            self.review_objective_after_task_terminal(
                task_id,
                ProgressState.CANCELLED,
                objective_id=objective_id,
                timestamp=timestamp,
                summary=reason,
            )
        return True


__all__ = ["TaskManagerTerminalizationMixin"]
