"""Read-only task custody types, exceptions, and finished-task archive lookup.

Host-side custody tables (``runtime_task_custody``) were retired and dropped in Step 7b (A4);
authoritative task custody lives exclusively in ``team_services_task_custody`` managed by
``team_services``. This module retains only the shared read-only row/takeover dataclasses,
conflict exception types, ``executed_task_ids`` snapshot helper, and transactional
``finished_by_team`` archive check.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Iterable, Optional

from storage.sql_dialect import POSTGRES, SqlDialect

_LOGGER = logging.getLogger(__name__)


class TaskCustodyConflict(RuntimeError):
    """Another agent holds this task; the save that would claim it was refused."""

    def __init__(self, task_id: str, holder_agent_id: str, message: Optional[str] = None) -> None:
        super().__init__(message or f"Task {task_id} is held by agent {holder_agent_id}.")
        self.task_id = task_id
        self.holder_agent_id = holder_agent_id


class TaskCustodyReleased(TaskCustodyConflict):
    """The holder a takeover named released or finished the task before the takeover's save."""

    def __init__(self, task_id: str, holder_agent_id: str) -> None:
        super().__init__(
            task_id, holder_agent_id, f"Task {task_id} was released by agent {holder_agent_id} before the takeover."
        )


class TaskCustodyFinished(TaskCustodyConflict):
    """The task is in the team's finished-task archive, so no agent may hold it again."""

    def __init__(self, task_id: str, finished_by: str) -> None:
        super().__init__(task_id, finished_by, f"Task {task_id} was already finished by agent {finished_by}.")
        self.finished_by = finished_by


class TaskCustodyTakenOver(RuntimeError):
    """Tasks of this owner's saved work that it no longer holds."""

    def __init__(
        self, owner_agent_id: str, holders: dict[str, str], released: Optional[dict[str, Optional[str]]] = None,
    ) -> None:
        released = dict(released or {})
        super().__init__(
            f"Tasks {sorted(holders) + sorted(released)} of {owner_agent_id} are no longer held by it."
        )
        self.owner_agent_id = owner_agent_id
        self.holders = dict(holders)
        self.released = released


@dataclass(frozen=True)
class TaskCustodyRow:
    team_id: str
    task_id: str
    holder_agent_id: str
    holder_named_agent_type: Optional[str]
    claimed_at: str


@dataclass(frozen=True)
class TaskCustodyTakeover:
    """Metadata naming the prior holder an admission replaces."""

    task_id: str
    from_holder_agent_id: str


def executed_task_ids(records: Iterable[tuple[str, str]]) -> set[str]:
    """Tasks a snapshot executes: its tasks minus the ones it delegated out."""

    keys = list(records)
    tasks = {key for section, key in keys if section == "tasks"}
    delegated = {key for section, key in keys if section == "subtask_to_parent_map"}
    return tasks - delegated


# The finished-task archive (``storage.task_archive_repository``) lives in the
# same database as the snapshots: both repositories are built from the same
# storage settings.
ARCHIVE_TABLE = "completed_tasks"
# Who finished a task whose archive row names no agent.
UNKNOWN_FINISHER = "unknown"
_MISSING_ARCHIVE_LOGGED = False


def finished_by_team(conn: Any, dialect: SqlDialect, *, team_id: str, task_id: str) -> Optional[str]:
    """The agent of the team that archived the task, or None; read in the caller's transaction."""

    bind = dialect.bind
    if dialect == POSTGRES:
        exists = conn.execute("SELECT to_regclass(%s)", (ARCHIVE_TABLE,)).fetchone()[0] is not None
    else:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (ARCHIVE_TABLE,)
        ).fetchone() is not None
    if not exists:
        global _MISSING_ARCHIVE_LOGGED
        if not _MISSING_ARCHIVE_LOGGED:
            _MISSING_ARCHIVE_LOGGED = True
            _LOGGER.warning(
                "The finished-task archive table is missing from the runtime database, so a takeover "
                "cannot see tasks finished after the admission's own archive read. "
                "event=task_custody_archive_missing table=%s team_id=%s task_id=%s",
                ARCHIVE_TABLE,
                team_id,
                task_id,
            )
        return None
    row = conn.execute(
        f"SELECT owner_agent_id FROM {ARCHIVE_TABLE} WHERE task_id = {bind} AND team_id = {bind} LIMIT 1",
        (task_id, team_id),
    ).fetchone()
    if row is None:
        return None
    return row[0] or UNKNOWN_FINISHER


__all__ = [
    "ARCHIVE_TABLE",
    "TaskCustodyConflict",
    "TaskCustodyFinished",
    "TaskCustodyReleased",
    "TaskCustodyRow",
    "TaskCustodyTakenOver",
    "TaskCustodyTakeover",
    "UNKNOWN_FINISHER",
    "executed_task_ids",
    "finished_by_team",
]
