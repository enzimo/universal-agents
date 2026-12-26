"""Single-writer persistence helpers for ``schedule_worker_execution_records``.

Owned by this module so schema creation, upserts, schedule-deletion cleanup,
and orphan pruning share one authoritative table writer across both
``ScheduleRepository`` and ``ScheduleWorkerRepository`` without circular
imports.
"""

from __future__ import annotations

from typing import Any

from custom_messages.contracts.schedule_worker_v1 import ScheduleExecutionRecordV1
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import SqlDialect


def ensure_execution_record_schema(conn: Any) -> None:
    """Create the execution-identity review-evidence table."""
    begin_schema_setup(conn, __name__)
    conn.execute("""CREATE TABLE IF NOT EXISTS schedule_worker_execution_records (
        schedule_id TEXT PRIMARY KEY, team_id TEXT NOT NULL,
        payload_json TEXT NOT NULL
    )""")


def write_execution_record_in_tx(
    conn: Any, dialect: SqlDialect, record: ScheduleExecutionRecordV1
) -> None:
    """Upsert an execution-identity snapshot inside the caller's write transaction."""
    p = dialect.bind
    conn.execute(
        f"INSERT INTO schedule_worker_execution_records(schedule_id,team_id,payload_json) "
        f"VALUES ({p},{p},{p}) "
        f"ON CONFLICT(schedule_id) DO UPDATE SET team_id=excluded.team_id,payload_json=excluded.payload_json",
        (record.schedule_id, record.team_id, record.model_dump_json()),
    )


def delete_execution_record_in_tx(
    conn: Any, dialect: SqlDialect, schedule_id: str
) -> None:
    """Delete persisted task-text execution evidence inside the schedule's deletion transaction."""
    p = dialect.bind
    conn.execute(
        f"DELETE FROM schedule_worker_execution_records WHERE schedule_id = {p}",
        (schedule_id,),
    )


def prune_orphaned_execution_records_in_tx(
    conn: Any, dialect: SqlDialect, team_id: str
) -> None:
    """Delete execution snapshots whose schedule or worker binding no longer exists."""
    p = dialect.bind
    conn.execute(
        f"DELETE FROM schedule_worker_execution_records "
        f"WHERE team_id={p} "
        f"AND ("
        f"  NOT EXISTS (SELECT 1 FROM scheduled_messages s WHERE s.schedule_id = schedule_worker_execution_records.schedule_id)"
        f"  OR NOT EXISTS (SELECT 1 FROM schedule_worker_bindings b WHERE b.schedule_id = schedule_worker_execution_records.schedule_id)"
        f")",
        (team_id,),
    )
