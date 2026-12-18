"""Pure task-lifecycle, task-control, and schedule-write exception types (DK)."""

from __future__ import annotations


class AgentStopping(RuntimeError):
    """Work was refused because the agent is stopping."""


class RuntimeBatchInterrupted(RuntimeError):
    """Raised when a preemptive runtime event interrupts an ordered action batch."""


class TaskRemovalNotAllowed(PermissionError):
    """Raised when ``_authorize_removal`` refuses task removal for ownership/permission reasons."""

    def __init__(
        self,
        message: str = "Task removal requires its owner's authorization.",
        *,
        reason: str = "",
    ) -> None:
        super().__init__(message)
        self.reason = reason


class ScheduleWriteConflict(RuntimeError):
    """A schedule write was refused: the schedule is gone, or changed since the caller read it."""

    def __init__(self, reason_code: str, schedule_id: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.schedule_id = schedule_id


class ScheduleNotFound(LookupError):
    """No such schedule, or it belongs to someone else (the same answer for both)."""


class NoScheduleChange(ValueError):
    """The update names nothing to change."""


__all__ = [
    "AgentStopping",
    "NoScheduleChange",
    "RuntimeBatchInterrupted",
    "ScheduleNotFound",
    "ScheduleWriteConflict",
    "TaskRemovalNotAllowed",
]
