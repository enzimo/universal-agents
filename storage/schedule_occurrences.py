"""Shared occurrence-table setup and facts, independent of worker policy services."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from ua_kernel.identity_defaults import DEFAULT_CONTEXT_LIFETIME
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import SqlDialect
from storage.table_columns import ensure_column

logger = logging.getLogger(__name__)

# Receipt states whose run may still be working (a merged fire follows its run).
UNFINISHED_RUN_STATES = frozenset({"admitted", "coalesced"})

_OCCURRENCE_INDEXED_COLUMNS = ("state", "due_at", "admitted_at", "finished_at")


def canonical_utc_iso(value: datetime | str | None) -> str | None:
    """Format a timestamp as fixed-width UTC ISO-8601 so SQL text order matches time order.

    ``due_at`` strings from callers or earlier releases can omit microseconds or carry
    non-UTC offsets or a trailing ``Z``. Fixed-width microsecond UTC strings
    (``YYYY-MM-DDTHH:MM:SS.ffffff+00:00``) compare identically as text on both SQLite
    and PostgreSQL.
    """

    if value is None:
        return None
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        parsed = value
    utc = (
        parsed.replace(tzinfo=timezone.utc)
        if parsed.tzinfo is None
        else parsed.astimezone(timezone.utc)
    )
    return utc.isoformat(timespec="microseconds")


def occurrence_index_columns(
    record: ScheduleOccurrenceV1,
) -> tuple[str, str, str, str | None]:
    """Derive ``(state, due_at, admitted_at, finished_at)`` from a validated receipt."""

    due_iso = canonical_utc_iso(record.due_at)
    admitted_iso = canonical_utc_iso(record.admitted_at_utc or record.created_at_utc)
    assert due_iso is not None and admitted_iso is not None
    return (
        record.state,
        due_iso,
        admitted_iso,
        canonical_utc_iso(record.finished_at_utc),
    )


def ensure_occurrence_schema(conn: Any) -> None:
    begin_schema_setup(conn, __name__)
    conn.execute("""CREATE TABLE IF NOT EXISTS schedule_occurrences (
        occurrence_id TEXT PRIMARY KEY, schedule_id TEXT NOT NULL,
        task_id TEXT NOT NULL UNIQUE, team_id TEXT NOT NULL,
        owner_id TEXT NOT NULL, agent_id TEXT NOT NULL,
        state TEXT, due_at TEXT, admitted_at TEXT, finished_at TEXT,
        payload_json TEXT NOT NULL
    )""")
    for column_name in _OCCURRENCE_INDEXED_COLUMNS:
        ensure_column(
            conn,
            "schedule_occurrences",
            column_name,
            "TEXT",
            logger=logger,
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS schedule_occurrence_schedule ON schedule_occurrences(schedule_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_schedule_occurrences_agent_unfinished "
        "ON schedule_occurrences(agent_id, team_id) WHERE finished_at IS NULL"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_schedule_occurrences_schedule_unfinished "
        "ON schedule_occurrences(schedule_id, finished_at, team_id) WHERE finished_at IS NULL"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_schedule_occurrences_team_unfinished_admitted "
        "ON schedule_occurrences(team_id, admitted_at) WHERE finished_at IS NULL"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_schedule_occurrences_unbackfilled "
        "ON schedule_occurrences(occurrence_id) WHERE state IS NULL"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_schedule_occurrences_team_schedule_due "
        "ON schedule_occurrences(team_id, schedule_id, due_at)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_schedule_occurrences_team_schedule_admitted "
        "ON schedule_occurrences(team_id, schedule_id, admitted_at)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_schedule_occurrences_team_finished "
        "ON schedule_occurrences(team_id, finished_at, occurrence_id, schedule_id) "
        "WHERE finished_at IS NOT NULL"
    )


def ensure_execution_record_schema(conn: Any) -> None:
    """Create the execution-identity review-evidence table shared by schedule stores."""
    begin_schema_setup(conn, __name__)
    conn.execute("""CREATE TABLE IF NOT EXISTS schedule_worker_execution_records (
        schedule_id TEXT PRIMARY KEY, team_id TEXT NOT NULL,
        payload_json TEXT NOT NULL
    )""")


def has_unfinished_runs(
    conn: Any, dialect: SqlDialect, schedule_id: str, *, now: datetime, logger: logging.Logger,
) -> bool:
    """Whether an admitted run of the schedule may still need its identity and access.

    Read inside the schedule's write transaction when deciding to remove it.
    Admission locks the same schedule row, so a final advance cannot miss a
    concurrently admitted run. Two kinds of receipt never keep a schedule,
    and each is logged with its ids:

    - one admitted longer ago than a run's identity lasts
      (``DEFAULT_CONTEXT_LIFETIME``, checked by ``access_control.task_identity``):
      its run can no longer act, so a receipt nothing closed (a lost worker,
      a merged fire whose run ended elsewhere) cannot keep the schedule and
      its access forever;
    - one that cannot be read, so one damaged record cannot stop the cleanup.
    """

    rows = conn.execute(
        f"SELECT occurrence_id, payload_json FROM schedule_occurrences "
        f"WHERE schedule_id={dialect.bind} AND finished_at IS NULL",
        (schedule_id,),
    ).fetchall()
    oldest = now - DEFAULT_CONTEXT_LIFETIME
    for row in rows:
        try:
            record = ScheduleOccurrenceV1.model_validate_json(row[1])
        except ValidationError:
            logger.warning(
                "A run receipt cannot be read, so it does not keep its schedule. "
                "event=schedule_receipt_unreadable schedule_id=%s occurrence_id=%s",
                schedule_id, row[0],
            )
            continue
        if record.finished_at_utc is not None or record.state not in UNFINISHED_RUN_STATES:
            continue
        admitted = record.admitted_at_utc or record.created_at_utc
        if admitted < oldest:
            logger.warning(
                "A run receipt was never closed and its run's identity has expired, so it no longer "
                "keeps its schedule. event=schedule_receipt_expired schedule_id=%s task_id=%s "
                "agent_id=%s state=%s admitted_at=%s",
                schedule_id, record.task_id, record.agent_id, record.state, admitted.isoformat(),
            )
            continue
        return True
    return False
