"""Read-only task custody row type, finished-task archive guard, and snapshot task helper.

Host-side custody tables (``runtime_task_custody``) were retired and dropped in Step 7b (A4);
authoritative task custody lives exclusively in ``team_services_task_custody`` managed by
``team_services``. This module retains only the read-only ``TaskCustodyRow`` view, the
``TaskCustodyFinished`` archive-guard exception, ``executed_task_ids``, and the transactional
``finished_by_team`` archive check.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Iterable, Optional

from storage.sql_dialect import POSTGRES, SqlDialect

_LOGGER = logging.getLogger(__name__)


class TaskCustodyFinished(RuntimeError):
    """The task is in the team's finished-task archive, so no agent may admit it again."""

    def __init__(self, task_id: str, finished_by: str) -> None:
        super().__init__(f"Task {task_id} was already finished by agent {finished_by}.")
        self.task_id = task_id
        self.holder_agent_id = finished_by
        self.finished_by = finished_by


@dataclass(frozen=True)
class TaskCustodyRow:
    team_id: str
    task_id: str
    holder_agent_id: str
    holder_named_agent_type: Optional[str]
    claimed_at: str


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
    "TaskCustodyFinished",
    "TaskCustodyRow",
    "UNKNOWN_FINISHER",
    "executed_task_ids",
    "finished_by_team",
]
