"""Shared task-activity DTOs and custody-state projection helpers (DS layer)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Protocol

from storage.team_custody_fsm import (
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_COMPLETED,
    STATE_EXPIRED_UNSENT,
    STATE_FAILED,
    STATE_HANDED_BACK,
    STATE_PARTIAL,
    STATE_QUEUED,
    STATE_REJECTED,
    STATE_WITHDRAWN,
)
from storage.team_custody_repository import TeamTaskCustodyRecord

VALID_PROGRESS_STATES = frozenset(
    {
        "abandoned",
        "accepted",
        "cancelled",
        "completed",
        "finalizing_plan",
        "failed",
        "in_progress",
        "not_started",
        "partial",
        "paused",
        "preparing",
        "retrying",
        "undefined",
        "waiting",
    }
)

_FALLBACK_PROGRESS_STATE: Mapping[str, str] = {
    STATE_QUEUED: "not_started",
    STATE_CLAIMED: "in_progress",
    STATE_HANDED_BACK: "retrying",
    STATE_COMPLETED: "completed",
    STATE_PARTIAL: "partial",
    STATE_FAILED: "failed",
    STATE_CANCELLED: "cancelled",
    STATE_REJECTED: "abandoned",
    STATE_EXPIRED_UNSENT: "abandoned",
    STATE_WITHDRAWN: "cancelled",
}


def custody_progress_state(record: TeamTaskCustodyRecord) -> str:
    """The wire ``progress_state`` custody alone gives for a row."""

    if record.progress_state in VALID_PROGRESS_STATES:
        return record.progress_state
    return _FALLBACK_PROGRESS_STATE.get(record.state, "undefined")


@dataclass(frozen=True)
class RootActivity:
    """The facts shown for one request's root task."""

    root_task_id: str
    state: str
    latest_activity_at: datetime
    latest_activity: str
    blocker: Optional[str] = None
    objective_work_session_id: Optional[str] = None
    # The holder's saved record of the task says it waits for its requester's answer.
    waits_on_requester: bool = False
    # Whether the holder's saved records of the root were found.
    held_records_found: bool = False


@dataclass(frozen=True)
class RootTree:
    """One request: its root row (or the newest row when the root row is not readable) and its tasks."""

    root_task_id: str
    root_row: TeamTaskCustodyRecord
    rows: Sequence[TeamTaskCustodyRecord]


class TaskActivityReaderHandle(Protocol):
    """Handle over ``team_services.task_activity.TaskActivityReader``."""

    def read_roots(
        self,
        trees: Sequence[RootTree],
        *,
        activity_max_len: Optional[int] = None,
    ) -> dict[str, RootActivity]: ...

    def read_root(
        self,
        tree: RootTree,
        *,
        activity_max_len: Optional[int] = None,
    ) -> RootActivity: ...


__all__ = [
    "RootActivity",
    "RootTree",
    "TaskActivityReaderHandle",
    "VALID_PROGRESS_STATES",
    "custody_progress_state",
]
