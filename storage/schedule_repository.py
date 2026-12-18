"""Backend-neutral repository boundary for scheduled-message persistence."""

from __future__ import annotations

from storage.read_only import repositories_are_read_only
from storage.schedule_occurrences import ensure_occurrence_schema, has_unfinished_runs

from storage.sql_dialect import SQLITE, POSTGRES, SqlDialect

import logging
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from contextlib import contextmanager
from typing import Any, Callable, Iterator, List, Literal, Mapping, NamedTuple, Optional, Protocol

from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from .change_ledger import ChangeRefused, check_change, ensure_ledger_tables, record_change, save_review
from .coordination_repository import on_record_removed
from .schedule_changes import ScheduleWriter, planned_schedule_write

from .config import StorageSettings
from .postgres_connection import (
    PostgresConnection,
    connect_postgres,
    ensure_storage_parent_dir,
    redact_postgres_dsn,
    validate_postgres_connection,
)
from .runtime import describe_storage_capabilities, require_repository_backend
from .deferred_messages_sql import check_deferred_message
from .runtime_custody import DeferredMessageClaim
from .operation_outcomes import (
    CommandOutcome, StoredOutcome, ensure_outcome_table, purge_expired, save_refusal, stored_outcome,
)
from .schema_setup import begin_schema_setup
from .sqlite_connection import connect_sqlite
from .table_columns import ensure_column


# Every column of a schedule row; a locked write (``write_locked``) names only these.
SCHEDULE_COLUMNS: tuple[str, ...] = (
    "schedule_id",
    "payload_json",
    "schedule_json",
    "schedule_name",
    "objective_id",
    "interval_ms",
    "cron_expression",
    "repeat_count",
    "remaining_count",
    "next_fire_at",
    "paused_until",
    "expires_at_utc",
    "created_at",
    "enabled",
    "claim_team_id",
    "claim_named_agent_type",
    "claim_agent_id",
    "owner_canonical_user_id",
    "claimed_by_agent_id",
    "claim_token",
    "claim_expires_at",
    "claimed_at",
    "run_permit_json",
    "run_permit_owner",
    "run_permit_recheck_at",
    "run_permit_refusal",
    "parallel_thread",
    "owner_vouched",
    "owner_permit_json",
    "delivery_ref",
    "action_type",
)


# The columns ``get_schedule_row`` returns, in this order (callers index the tuple).
SCHEDULE_ROW_FIELDS: tuple[str, ...] = (
    "schedule_json",
    "payload_json",
    "schedule_name",
    "interval_ms",
    "cron_expression",
    "repeat_count",
    "next_fire_at",
    "paused_until",
    "created_at",
    "enabled",
    "remaining_count",
    "objective_id",
    "claim_team_id",
    "claim_named_agent_type",
    "claim_agent_id",
    "claimed_by_agent_id",
    "claim_token",
    "claim_expires_at",
    "claimed_at",
    "expires_at_utc",
    "owner_canonical_user_id",
    "run_permit_json",
    "owner_vouched",
    "owner_permit_json",
    "run_permit_refusal",
    "delivery_ref",
    "action_type",
)


@dataclass(frozen=True)
class RowWrite:
    """What a decision made while the row is locked writes (``write_locked``).

    ``columns`` are set on the existing row, or form the new row when
    ``insert``; ``delete`` removes the row; with neither nothing is written.
    ``result`` is handed back to the caller unchanged. ``listed_digest`` is the
    schedule's listing digest after the write, for a person's command whose
    reply names the version it saved (``storage.operation_outcomes``).
    """

    columns: Mapping[str, Any] = field(default_factory=dict)
    insert: bool = False
    delete: bool = False
    result: Any = None
    listed_digest: Optional[str] = None


RowDecision = Callable[[Optional[dict[str, Any]]], RowWrite]

# The row key ``write_locked(runs_at=...)`` adds: a function that reads, under
# the row's lock, whether an admitted run still needs the schedule.
UNFINISHED_RUNS = "has_unfinished_runs"


SCHEDULE_KIND_DEFAULTS_TABLE = "schedule_kind_defaults"
SCHEDULE_KIND_MAX_CHARS = 120


def normalize_schedule_kind(value: str) -> str:
    """Canonical key for a schedule kind (collapsed whitespace, lowercase, max 120 chars)."""

    cleaned = " ".join(str(value or "").split()).strip().lower()
    if len(cleaned) > SCHEDULE_KIND_MAX_CHARS:
        raise ValueError(f"schedule_kind must be at most {SCHEDULE_KIND_MAX_CHARS} characters.")
    return cleaned


@dataclass(frozen=True)
class ScheduleKindDefaultRecord:
    """Team-wide default worker/agent type for one free-text schedule kind (Phase S, §10)."""

    team_id: str
    schedule_kind: str
    target_agent_type: str
    set_by: str
    set_at_utc: str


def ensure_kind_defaults_schema(conn: Any) -> None:
    """Create the ``schedule_kind_defaults`` table in place on SQLite and PostgreSQL."""

    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {SCHEDULE_KIND_DEFAULTS_TABLE} (
            team_id TEXT NOT NULL,
            schedule_kind TEXT NOT NULL,
            target_agent_type TEXT NOT NULL,
            set_by TEXT NOT NULL,
            set_at_utc TEXT NOT NULL,
            PRIMARY KEY (team_id, schedule_kind)
        )
        """
    )


class RemovedSchedule(NamedTuple):
    """A schedule ``prune_expired`` removed, and why (its owner's log line differs)."""

    schedule_id: str
    reason: Literal["finished", "expired"]


def _prune_decision(now_iso: str, row: Optional[dict[str, Any]]) -> RowWrite:
    """``prune_expired``'s decision on the locked row; the result is why it was removed, or None."""

    if row is None:
        return RowWrite(result=None)
    expired = bool(row.get("expires_at_utc") and row["expires_at_utc"] <= now_iso)
    if not (expired or row.get("remaining_count") == 0) or row[UNFINISHED_RUNS]():
        return RowWrite(result=None)
    return RowWrite(delete=True, result="expired" if expired else "finished")


class ScheduleRepository(Protocol):
    def write_locked(
        self, schedule_id: str, decide: RowDecision,
        *, deferred_message: DeferredMessageClaim | None = None, runs_at: datetime | None = None,
        command_outcome: CommandOutcome | None = None,
        change_writer: ScheduleWriter | None = None,
    ) -> RowWrite: ...

    def add_schedule_row_if_absent(
        self,
        *,
        schedule_id: str,
        payload_json: str,
        schedule_json: Optional[str],
        schedule_name: Optional[str],
        objective_id: Optional[str],
        interval_ms: Optional[int],
        cron_expression: Optional[str],
        repeat_count: Optional[int],
        remaining_count: Optional[int],
        next_fire_at: str,
        paused_until: Optional[str],
        expires_at_utc: Optional[str] = None,
        created_at: str,
        enabled: bool,
        claim_team_id: Optional[str] = None,
        claim_named_agent_type: Optional[str] = None,
        claim_agent_id: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        parallel_thread: bool = False,
        owner_vouched: bool = False,
    ) -> bool: ...

    def get_schedule_row(self, schedule_id: str) -> Optional[tuple]: ...

    def get_all_enabled(self) -> List[dict]: ...

    def get_all(self) -> List[dict]: ...

    def get_next_due(self, *, now_iso: str) -> Optional[dict]: ...

    def claim_next_due(
        self,
        *,
        now_iso: str,
        claim_expires_at: str,
        claimer_agent_id: str,
        claimer_named_agent_type: Optional[str],
        claimer_team_id: Optional[str],
        claim_token: str,
        allow_unscoped: bool = False,
        exclude_schedule_ids: tuple[str, ...] = (),
        parallel_thread: Optional[bool] = None,
    ) -> Optional[dict]: ...

    def claim_next_due_fixed_message(
        self,
        *,
        now_iso: str,
        claim_expires_at: str,
        claimer_id: str,
        claim_token: str,
        team_id: Optional[str] = None,
        exclude_schedule_ids: tuple[str, ...] = (),
    ) -> Optional[dict[str, Any]]: ...

    def release_claim(
        self,
        *,
        schedule_id: str,
        claim_token: str,
        claimer_agent_id: str,
    ) -> bool: ...

    def prune_expired(self, *, now: datetime) -> list[RemovedSchedule]: ...

    def get_next_wake_time(self, *, parallel_thread: Optional[bool] = None) -> Optional[str]: ...

    def list_schedule_kind_defaults(self, team_id: str) -> List[ScheduleKindDefaultRecord]: ...

    def get_schedule_kind_default(
        self, team_id: str, schedule_kind: str
    ) -> Optional[ScheduleKindDefaultRecord]: ...

    def set_schedule_kind_default(
        self,
        *,
        team_id: str,
        schedule_kind: str,
        target_agent_type: str,
        set_by: str,
        set_at_utc: Optional[str] = None,
    ) -> ScheduleKindDefaultRecord: ...

    def remove_schedule_kind_default(self, team_id: str, schedule_kind: str) -> bool: ...

    def count_enabled(self) -> int: ...

    def rows_needing_run_permit(self, *, now_iso: str, limit: int) -> List[str]: ...

    def set_run_permit(
        self,
        schedule_id: str,
        *,
        permit_json: Optional[str],
        checked_owner: Optional[str],
        recheck_at: str,
        owner_permit_json: Optional[str] = None,
        refusal_reason: Optional[str] = None,
        require_owner_vouched: Optional[bool] = None,
    ) -> bool: ...


_SCHEDULE_COLUMN_MIGRATIONS: dict[str, str] = {
    "objective_id": "TEXT",
    "claim_team_id": "TEXT",
    "claim_named_agent_type": "TEXT",
    "claim_agent_id": "TEXT",
    "claimed_by_agent_id": "TEXT",
    "claim_token": "TEXT",
    "claim_expires_at": "TEXT",
    "claimed_at": "TEXT",
    "expires_at_utc": "TEXT",
    "owner_canonical_user_id": "TEXT",
    # The schedule's run permit (team_services.scheduler): runtime bookkeeping
    # like next_fire_at, never part of schedule_json or of the schedule's
    # control state. run_permit_owner is the row owner the scheduler last
    # checked for; run_permit_recheck_at is when it looks again;
    # run_permit_refusal records why no permit was issued (e.g. owner_not_vouched).
    "run_permit_json": "TEXT",
    "run_permit_owner": "TEXT",
    "run_permit_recheck_at": "TEXT",
    "run_permit_refusal": "TEXT",
    # Whether the schedule's runs are parallel requests, worked out from its
    # saved run metadata when the definition is written
    # (custom_agents.schedule_store._definition_columns). The scheduler claims
    # such a schedule while the main lane is busy (scheduled_runtime).
    "parallel_thread": "INTEGER NOT NULL DEFAULT 0",
    # Whether the schedule's stored owner was vouched for (installed by the
    # person, imported as vouched by an administrator, or converted from a
    # verified gateway context at upgrade).
    "owner_vouched": "INTEGER NOT NULL DEFAULT 0",
    # Standing scheduler-signed owner permit for system-work schedules that
    # also name a vouched administrator owner (used by system escalations and
    # worker pool reviews so the lead holds no signing key).
    "owner_permit_json": "TEXT",
    # Opaque protocol 1 delivery reference supplied by schedules.install
    # (used by schedules.list chat filtering alongside legacy session_key).
    "delivery_ref": "TEXT",
    # Schedule action kind: 'task' (model turn, default) or 'fixed_message' (0-turn team_services reminder, A5).
    "action_type": "TEXT NOT NULL DEFAULT 'task'",
}


class _RelationalScheduleRepository:
    """Shared record operations for scheduled-message persistence."""

    _dialect: SqlDialect
    _logger: logging.Logger

    def _connect(self) -> Any:
        raise NotImplementedError


    def _init_schema(self) -> None:
        if repositories_are_read_only():
            return
        backend_name = self._dialect.name
        storage_target = redact_postgres_dsn(self._dsn) if backend_name == "Postgres" else self._db_path
        try:
            if backend_name != "Postgres":
                ensure_storage_parent_dir(self._db_path)
            with self._connect() as conn:
                begin_schema_setup(conn, __name__)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS scheduled_messages (
                        schedule_id TEXT PRIMARY KEY,
                        payload_json TEXT NOT NULL,
                        schedule_json TEXT,
                        schedule_name TEXT,
                        objective_id TEXT,
                        interval_ms INTEGER,
                        cron_expression TEXT,
                        repeat_count INTEGER,
                        remaining_count INTEGER,
                        next_fire_at TEXT NOT NULL,
                        paused_until TEXT,
                        expires_at_utc TEXT,
                        created_at TEXT NOT NULL,
                        enabled INTEGER NOT NULL DEFAULT 1,
                        claim_team_id TEXT,
                        claim_named_agent_type TEXT,
                        claim_agent_id TEXT,
                        owner_canonical_user_id TEXT,
                        claimed_by_agent_id TEXT,
                        claim_token TEXT,
                        claim_expires_at TEXT,
                        claimed_at TEXT,
                        run_permit_json TEXT,
                        run_permit_owner TEXT,
                        run_permit_recheck_at TEXT,
                        run_permit_refusal TEXT,
                        parallel_thread INTEGER NOT NULL DEFAULT 0,
                        owner_vouched INTEGER NOT NULL DEFAULT 0,
                        owner_permit_json TEXT,
                        delivery_ref TEXT,
                        action_type TEXT NOT NULL DEFAULT 'task'
                    )
                    """
                )
                self._ensure_schedule_columns(conn)
                ensure_occurrence_schema(conn)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_scheduled_messages_objective_id ON scheduled_messages(objective_id)"
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_scheduled_messages_due_claim
                    ON scheduled_messages(
                        enabled,
                        next_fire_at,
                        claim_team_id,
                        claim_named_agent_type,
                        claim_agent_id,
                        claim_expires_at
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_scheduled_messages_claim_token ON scheduled_messages(claim_token)"
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_scheduled_messages_owner_user
                    ON scheduled_messages(owner_canonical_user_id, next_fire_at)
                    """
                )
                # People's schedule commands from the team services store their outcomes with the change.
                ensure_outcome_table(conn)
                ensure_ledger_tables(conn, self._dialect)
                ensure_kind_defaults_schema(conn)
                conn.commit()
            self._logger.info(f"{backend_name} schedule repository initialized at {storage_target}")
        except Exception as exc:
            self._logger.error(f"Failed to initialize {backend_name} schedule repository: {exc}")
            raise

    def _ensure_schedule_columns(self, conn: Any) -> None:
        for column_name, column_type in _SCHEDULE_COLUMN_MIGRATIONS.items():
            ensure_column(conn, "scheduled_messages", column_name, column_type, logger=self._logger)

    def _save_review(self, refused: ChangeRefused) -> None:
        if refused.review is None or repositories_are_read_only():
            return
        try:
            with self._write() as conn:
                save_review(conn, self._dialect, refused.review)
        except Exception:
            self._logger.exception(
                "Could not save what a refused schedule request was shown. "
                "event=schedule_ledger_review_failed request_id=%s case_id=%s",
                refused.review.request_id,
                refused.review.case_id,
            )

    def write_locked(
        self, schedule_id: str, decide: RowDecision,
        *, deferred_message: DeferredMessageClaim | None = None, runs_at: datetime | None = None,
        command_outcome: CommandOutcome | None = None,
        change_writer: ScheduleWriter | None = None,
    ) -> RowWrite:
        """Read one schedule row, decide what to write and write it, in one write transaction.

        Every change that depends on the row's current values goes through
        here, so nothing another process writes between a read and a write is
        overwritten (``custom_agents.schedule_store``). The row stays locked
        while ``decide`` runs (``_locked_row``). ``decide`` gets the row as a
        dict, or None when there is none, and must do no I/O of its own. With
        ``runs_at``, the row also holds ``UNFINISHED_RUNS``: a function that
        reads the schedule's run receipts under the same lock, judged at
        ``runs_at`` (``storage.schedule_occurrences.has_unfinished_runs``).
        Admission takes the same lock, so no run is admitted meanwhile.
        ``decide`` calls it only when it would remove the row, so an ordinary
        advance never reads the schedule's run history. An exception
        from it rolls the transaction back and propagates. A delayed retry
        checks and consumes its exact deferred reply in this same transaction,
        so a lost dispatch cannot install a retry and a failed write leaves
        the reply available. Lock the deferred row before the schedule, as task
        admission does, to keep concurrent PostgreSQL saves in the same order.
        """

        try:
            with self._connect() as conn:
                conn.begin_write()
                if command_outcome is not None:
                    self._lock_command(conn, command_outcome)
                    # A person's command answered before changes nothing (storage.operation_outcomes).
                    command_outcome.raise_if_stored(conn, self._dialect)
                if deferred_message is not None:
                    check_deferred_message(
                        conn, self._dialect, deferred_message, consume=True, logger=self._logger,
                    )
                stored = self._locked_row(conn, schedule_id)
                row = dict(stored) if stored is not None else None
                if row is not None and runs_at is not None:
                    row[UNFINISHED_RUNS] = partial(
                        has_unfinished_runs, conn, self._dialect, schedule_id, now=runs_at, logger=self._logger,
                    )
                write = decide(row)
                ledger_planned = None
                ledger_after_version = ""
                ledger_now: Optional[datetime] = None
                if (
                    change_writer is not None
                    and change_writer.team_id
                    and (write.delete or write.insert or write.columns)
                ):
                    ledger_now = datetime.now(timezone.utc)
                    ledger_planned, ledger_after_version, skip_conflict = planned_schedule_write(
                        schedule_id,
                        row,
                        columns=write.columns,
                        insert=write.insert,
                        delete=write.delete,
                    )
                    check_change(
                        conn,
                        self._dialect,
                        team_id=change_writer.team_id,
                        writer=change_writer.writer,
                        change=ledger_planned,
                        now=ledger_now,
                        skip_conflict=skip_conflict,
                    )
                self._apply_write(conn, schedule_id, write, existed=row is not None)
                if write.delete and row is not None:
                    del_team = (
                        (change_writer.team_id if change_writer is not None and change_writer.team_id else "")
                        or str(row.get("claim_team_id") or "")
                    )
                    on_record_removed(
                        conn,
                        self._dialect,
                        team_id=del_team,
                        resource_key=f"record:schedule:{schedule_id}",
                        person_scope="",
                        now=ledger_now or datetime.now(timezone.utc),
                    )
                if (
                    change_writer is not None
                    and change_writer.team_id
                    and ledger_planned is not None
                    and ledger_now is not None
                    and (write.delete or write.insert or ledger_planned.fields)
                ):
                    record_change(
                        conn,
                        self._dialect,
                        team_id=change_writer.team_id,
                        writer=change_writer.writer,
                        change=ledger_planned,
                        version=ledger_after_version,
                        now=ledger_now,
                    )
                if command_outcome is not None and write.result:
                    command_outcome.save(conn, self._dialect, write)
                conn.commit()
            return write
        except ChangeRefused as refused:
            self._save_review(refused)
            raise

    @contextmanager
    def _write(self) -> Iterator[Any]:
        """A write transaction of its own for stored refusals and retention."""

        with self._connect() as conn:
            conn.begin_write()
            yield conn
            conn.commit()

    def stored_command_outcome(self, outcome: CommandOutcome) -> Optional[StoredOutcome]:
        with self._connect() as conn:
            return stored_outcome(conn, self._dialect, outcome.team_id, outcome.retry_key)

    def save_command_refusal(self, outcome: CommandOutcome, reply: dict[str, Any]) -> Optional[StoredOutcome]:
        with self._write() as conn:
            self._lock_command(conn, outcome)
            return save_refusal(conn, self._dialect, outcome, reply)

    def purge_command_outcomes(self, now: datetime) -> int:
        with self._write() as conn:
            return purge_expired(conn, self._dialect, now)

    def _lock_command(self, conn: Any, outcome: CommandOutcome) -> None:
        """Serialize a retry key before reading its outcome, including commands naming different rows.

        SQLite already holds its write lock. PostgreSQL's per-schedule lock alone
        cannot protect the command key when a defective sender repeats it with another body.
        Take this lock before any schedule lock; refusal writes take it too.
        """
        if self._dialect == POSTGRES:
            key = json.dumps([outcome.team_id, outcome.retry_key], separators=(",", ":"))
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"schedule_command:{key}",))

    def _locked_row(self, conn: Any, schedule_id: str) -> Any:
        raise NotImplementedError

    def _apply_write(self, conn: Any, schedule_id: str, write: RowWrite, *, existed: bool) -> None:
        unknown = sorted(set(write.columns) - set(SCHEDULE_COLUMNS))
        if unknown:
            raise ValueError(f"Unknown schedule columns: {', '.join(unknown)}")
        bind = self._dialect.bind
        if write.delete:
            if existed:
                conn.execute(f"DELETE FROM scheduled_messages WHERE schedule_id = {bind}", (schedule_id,))
            return
        if write.insert:
            if existed:
                raise ValueError(f"Schedule {schedule_id} already exists; a new row cannot replace it.")
            row = {**write.columns, "schedule_id": schedule_id}
            conn.execute(
                f"INSERT INTO scheduled_messages ({', '.join(row)}) VALUES ({', '.join([bind] * len(row))})",
                tuple(row.values()),
            )
            return
        if not write.columns:
            return
        if not existed:
            raise ValueError(f"Schedule {schedule_id} does not exist; there is no row to change.")
        assignments = ", ".join(f"{name} = {bind}" for name in write.columns)
        conn.execute(
            f"UPDATE scheduled_messages SET {assignments} WHERE schedule_id = {bind}",
            (*write.columns.values(), schedule_id),
        )

    def get_schedule_row(self, schedule_id: str) -> Optional[tuple]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {", ".join(SCHEDULE_ROW_FIELDS)}
                FROM scheduled_messages WHERE schedule_id = {self._dialect.bind}
                """,
                (schedule_id,),
            ).fetchone()
        return tuple(row[index] for index in range(len(row))) if row else None

    def get_all_enabled(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM scheduled_messages
                 WHERE enabled = 1
                   AND (remaining_count IS NULL OR remaining_count > 0)
                 ORDER BY next_fire_at ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_all(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM scheduled_messages
                ORDER BY
                    CASE
                        WHEN paused_until IS NOT NULL AND paused_until > next_fire_at THEN paused_until
                        ELSE next_fire_at
                    END ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_next_due(self, *, now_iso: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT * FROM scheduled_messages
                 WHERE enabled = 1
                   AND (remaining_count IS NULL OR remaining_count > 0)
                   AND (paused_until IS NULL OR paused_until <= {self._dialect.bind})
                   AND next_fire_at <= {self._dialect.bind}
                   AND (expires_at_utc IS NULL OR expires_at_utc > {self._dialect.bind})
                   AND (
                       claimed_by_agent_id IS NULL
                       OR claim_expires_at IS NULL
                       OR claim_expires_at <= {self._dialect.bind}
                   )
                 ORDER BY next_fire_at ASC LIMIT 1
                """,
                (now_iso, now_iso, now_iso, now_iso),
            ).fetchone()
        return dict(row) if row else None

    def _excluded_claim_sql(self, schedule_ids: tuple[str, ...]) -> str:
        if not schedule_ids:
            return ""
        return f"AND schedule_id NOT IN ({','.join([self._dialect.bind] * len(schedule_ids))})"

    def _parallel_claim_sql(self, parallel_thread: Optional[bool]) -> tuple[str, tuple[Any, ...]]:
        """Limit a claim or wake-time query to parallel schedules (True), the others (False), or neither (None)."""

        if parallel_thread is None:
            return "", ()
        return f"AND parallel_thread = {self._dialect.bind}", (1 if parallel_thread else 0,)

    def _claim_eligibility_sql(self) -> str:
        return f"""
            enabled = 1
            AND COALESCE(action_type, 'task') = 'task'
            AND (remaining_count IS NULL OR remaining_count > 0)
            AND (paused_until IS NULL OR paused_until <= {self._dialect.bind})
            AND next_fire_at <= {self._dialect.bind}
            AND (expires_at_utc IS NULL OR expires_at_utc > {self._dialect.bind})
            AND (
                claimed_by_agent_id IS NULL
                OR claim_expires_at IS NULL
                OR claim_expires_at <= {self._dialect.bind}
            )
            AND (
                claim_agent_id = {self._dialect.bind}
                OR (
                    claim_agent_id IS NULL
                    AND claim_named_agent_type IS NOT NULL
                    AND claim_named_agent_type = {self._dialect.bind}
                    AND (claim_team_id IS NULL OR claim_team_id = {self._dialect.bind})
                )
                OR (
                    {self._dialect.bind} = 1
                    AND claim_agent_id IS NULL
                    AND claim_named_agent_type IS NULL
                    AND (claim_team_id IS NULL OR claim_team_id = {self._dialect.bind})
                )
            )
        """

    def _claim_eligibility_params(
        self,
        *,
        now_iso: str,
        claimer_agent_id: str,
        claimer_named_agent_type: Optional[str],
        claimer_team_id: Optional[str],
        allow_unscoped: bool,
    ) -> tuple[Any, ...]:
        return (
            now_iso,
            now_iso,
            now_iso,
            now_iso,
            claimer_agent_id,
            claimer_named_agent_type,
            claimer_team_id,
            1 if allow_unscoped else 0,
            claimer_team_id,
        )

    def _fixed_message_claim_eligibility_sql(self, *, filter_team: bool) -> str:
        team_clause = (
            f"AND (claim_team_id IS NULL OR claim_team_id = {self._dialect.bind})"
            if filter_team
            else ""
        )
        return f"""
            enabled = 1
            AND COALESCE(action_type, 'task') = 'fixed_message'
            AND (remaining_count IS NULL OR remaining_count > 0)
            AND (paused_until IS NULL OR paused_until <= {self._dialect.bind})
            AND next_fire_at <= {self._dialect.bind}
            AND (expires_at_utc IS NULL OR expires_at_utc > {self._dialect.bind})
            AND (
                claimed_by_agent_id IS NULL
                OR claim_expires_at IS NULL
                OR claim_expires_at <= {self._dialect.bind}
            )
            {team_clause}
        """

    def release_claim(
        self,
        *,
        schedule_id: str,
        claim_token: str,
        claimer_agent_id: str,
    ) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE scheduled_messages
                   SET claimed_by_agent_id = NULL,
                       claim_token = NULL,
                       claim_expires_at = NULL,
                       claimed_at = NULL
                 WHERE schedule_id = {self._dialect.bind}
                   AND claim_token = {self._dialect.bind}
                   AND claimed_by_agent_id = {self._dialect.bind}
                """,
                (schedule_id, claim_token, claimer_agent_id),
            )
            conn.commit()
            return bool(cursor.rowcount > 0)

    def prune_expired(self, *, now: datetime) -> list[RemovedSchedule]:
        """Remove finished or expired schedules once no admitted run still needs them.

        Zero remaining runs means the final run was admitted
        (``ScheduleStore.update_after_fire``); an end date in the past blocks
        claims by itself. While a run still needs the schedule's identity and
        access, the row is left exactly as it is, with no write, so an edit
        made meanwhile (a later end date) stands. Receipts are first read
        without a lock, since a run still going is the common case; only a
        removal takes the row's lock, as admission and edits do, and checks
        again. A row that cannot be checked is logged and the rest are still
        checked.
        """

        now_iso = now.isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT schedule_id FROM scheduled_messages
                 WHERE remaining_count = 0
                    OR (expires_at_utc IS NOT NULL AND expires_at_utc <= {self._dialect.bind})
                """,
                (now_iso,),
            ).fetchall()

        removed: list[RemovedSchedule] = []
        for schedule_id in (str(row[0]) for row in rows):
            try:
                reason = self._remove_if_done(schedule_id, now)
            except Exception:
                self._logger.exception(
                    "Could not check a finished or expired schedule for removal; the others are still "
                    "checked. event=schedule_prune_failed schedule_id=%s",
                    schedule_id,
                )
                continue
            if reason is not None:
                removed.append(RemovedSchedule(schedule_id, reason))
        return removed

    def _remove_if_done(self, schedule_id: str, now: datetime) -> Optional[str]:
        """Remove one finished or expired schedule no run still needs; why it was removed, or None."""

        with self._connect() as conn:
            if has_unfinished_runs(conn, self._dialect, schedule_id, now=now, logger=self._logger):
                return None
        return self.write_locked(schedule_id, partial(_prune_decision, now.isoformat()), runs_at=now).result

    def get_next_wake_time(self, *, parallel_thread: Optional[bool] = None) -> Optional[str]:
        parallel_sql, parallel_params = self._parallel_claim_sql(parallel_thread)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT
                    MIN(
                        CASE
                            WHEN expires_at_utc IS NOT NULL
                                 AND expires_at_utc < CASE
                                     WHEN paused_until IS NOT NULL AND paused_until > next_fire_at THEN paused_until
                                     ELSE next_fire_at
                                 END THEN expires_at_utc
                            WHEN paused_until IS NOT NULL AND paused_until > next_fire_at THEN paused_until
                            ELSE next_fire_at
                        END
                    )
                FROM scheduled_messages
                WHERE enabled = 1
                  AND (remaining_count IS NULL OR remaining_count > 0)
                {parallel_sql}
                """,
                parallel_params,
            ).fetchone()
        return row[0] if row else None

    def count_enabled(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM scheduled_messages WHERE enabled = 1 "
                "AND (remaining_count IS NULL OR remaining_count > 0)"
            ).fetchone()
        return row[0] if row else 0

    def rows_needing_run_permit(self, *, now_iso: str, limit: int) -> List[str]:
        """Enabled schedules whose run permit the manager should issue, renew or re-check.

        Never checked, due for a re-check (the permit expires within its
        renewal window, or a refusal's wait has passed), or owned by someone
        other than the owner last checked for. One query, oldest due first.
        """

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT schedule_id FROM scheduled_messages
                 WHERE enabled = 1
                   AND (run_permit_recheck_at IS NULL
                        OR run_permit_recheck_at <= {self._dialect.bind}
                        OR COALESCE(run_permit_owner, '') <> COALESCE(owner_canonical_user_id, ''))
                 ORDER BY run_permit_recheck_at ASC, schedule_id ASC
                 LIMIT {self._dialect.bind}
                """,
                (now_iso, int(limit)),
            ).fetchall()
        return [str(row[0]) for row in rows]

    def set_run_permit(
        self,
        schedule_id: str,
        *,
        permit_json: Optional[str],
        checked_owner: Optional[str],
        recheck_at: str,
        owner_permit_json: Optional[str] = None,
        refusal_reason: Optional[str] = None,
        require_owner_vouched: Optional[bool] = None,
    ) -> bool:
        """Record the scheduler's check of a schedule's run permit (None when it issued none).

        Applies only while the row's owner is still ``checked_owner`` (and, when
        ``require_owner_vouched`` is set, while ``owner_vouched`` still matches the
        checked state); if a concurrent install changed either, nothing is written
        and the next check sees the new state (F4).
        """

        bind = self._dialect.bind
        vouched_clause = f" AND owner_vouched = {bind}" if require_owner_vouched is not None else ""
        params: list[Any] = [
            permit_json,
            owner_permit_json,
            checked_owner,
            recheck_at,
            refusal_reason,
            schedule_id,
            checked_owner,
        ]
        if require_owner_vouched is not None:
            params.append(1 if require_owner_vouched else 0)
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE scheduled_messages
                   SET run_permit_json = {bind},
                       owner_permit_json = {bind},
                       run_permit_owner = {bind},
                       run_permit_recheck_at = {bind},
                       run_permit_refusal = {bind}
                 WHERE schedule_id = {bind}
                   AND COALESCE(owner_canonical_user_id, '') = COALESCE({bind}, '')
                   {vouched_clause}
                """,
                tuple(params),
            )
            conn.commit()
            return bool(cursor.rowcount > 0)

    def list_schedule_kind_defaults(self, team_id: str) -> List[ScheduleKindDefaultRecord]:
        tid = str(team_id or "").strip()
        if not tid:
            return []
        bind = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT team_id, schedule_kind, target_agent_type, set_by, set_at_utc
                  FROM {SCHEDULE_KIND_DEFAULTS_TABLE}
                 WHERE team_id = {bind}
                 ORDER BY schedule_kind ASC
                """,
                (tid,),
            ).fetchall()
        return [
            ScheduleKindDefaultRecord(
                team_id=str(row[0]),
                schedule_kind=str(row[1]),
                target_agent_type=str(row[2]),
                set_by=str(row[3]),
                set_at_utc=str(row[4]),
            )
            for row in rows
        ]

    def get_schedule_kind_default(
        self, team_id: str, schedule_kind: str
    ) -> Optional[ScheduleKindDefaultRecord]:
        tid = str(team_id or "").strip()
        kind = normalize_schedule_kind(schedule_kind)
        if not tid or not kind:
            return None
        bind = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT team_id, schedule_kind, target_agent_type, set_by, set_at_utc
                  FROM {SCHEDULE_KIND_DEFAULTS_TABLE}
                 WHERE team_id = {bind} AND schedule_kind = {bind}
                """,
                (tid, kind),
            ).fetchone()
        if row is None:
            return None
        return ScheduleKindDefaultRecord(
            team_id=str(row[0]),
            schedule_kind=str(row[1]),
            target_agent_type=str(row[2]),
            set_by=str(row[3]),
            set_at_utc=str(row[4]),
        )

    def set_schedule_kind_default(
        self,
        *,
        team_id: str,
        schedule_kind: str,
        target_agent_type: str,
        set_by: str,
        set_at_utc: Optional[str] = None,
    ) -> ScheduleKindDefaultRecord:
        tid = str(team_id or "").strip()
        kind = normalize_schedule_kind(schedule_kind)
        agent_type = str(target_agent_type or "").strip()
        actor = str(set_by or "").strip()
        if not tid:
            raise ValueError("team_id is required.")
        if not kind:
            raise ValueError("schedule_kind is required.")
        if not agent_type:
            raise ValueError("target_agent_type is required.")
        if not actor:
            raise ValueError("set_by is required.")
        timestamp = (
            str(set_at_utc).strip()
            if set_at_utc and str(set_at_utc).strip()
            else datetime.now(timezone.utc).isoformat()
        )
        bind = self._dialect.bind
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO {SCHEDULE_KIND_DEFAULTS_TABLE} (
                    team_id, schedule_kind, target_agent_type, set_by, set_at_utc
                ) VALUES ({bind}, {bind}, {bind}, {bind}, {bind})
                ON CONFLICT (team_id, schedule_kind) DO UPDATE SET
                    target_agent_type = excluded.target_agent_type,
                    set_by = excluded.set_by,
                    set_at_utc = excluded.set_at_utc
                """,
                (tid, kind, agent_type, actor, timestamp),
            )
            conn.commit()
        return ScheduleKindDefaultRecord(
            team_id=tid,
            schedule_kind=kind,
            target_agent_type=agent_type,
            set_by=actor,
            set_at_utc=timestamp,
        )

    def remove_schedule_kind_default(self, team_id: str, schedule_kind: str) -> bool:
        tid = str(team_id or "").strip()
        kind = normalize_schedule_kind(schedule_kind)
        if not tid or not kind:
            return False
        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                DELETE FROM {SCHEDULE_KIND_DEFAULTS_TABLE}
                 WHERE team_id = {bind} AND schedule_kind = {bind}
                """,
                (tid, kind),
            )
            conn.commit()
            return bool(cursor.rowcount > 0)


class SqliteScheduleRepository(_RelationalScheduleRepository):
    """SQLite lifecycle and database-specific operations."""

    _dialect = SQLITE

    def __init__(self, db_path: str, logger: Optional[logging.Logger] = None):
        self._db_path = db_path
        self._logger = logger or logging.getLogger(__name__)
        self._init_schema()


    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self._db_path, logger=self._logger, row_factory=sqlite3.Row)


    def _locked_row(self, conn: Any, schedule_id: str) -> Any:
        # The database write lock first, so no other writer changes the row
        # between this read and the write.
        return conn.execute(
            f"SELECT * FROM scheduled_messages WHERE schedule_id = {self._dialect.bind}",
            (schedule_id,),
        ).fetchone()

    def add_schedule_row_if_absent(
        self,
        *,
        schedule_id: str,
        payload_json: str,
        schedule_json: Optional[str],
        schedule_name: Optional[str],
        objective_id: Optional[str],
        interval_ms: Optional[int],
        cron_expression: Optional[str],
        repeat_count: Optional[int],
        remaining_count: Optional[int],
        next_fire_at: str,
        paused_until: Optional[str],
        expires_at_utc: Optional[str] = None,
        created_at: str,
        enabled: bool,
        claim_team_id: Optional[str] = None,
        claim_named_agent_type: Optional[str] = None,
        claim_agent_id: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        parallel_thread: bool = False,
        owner_vouched: bool = False,
    ) -> bool:
        """Atomically insert a schedule without mutating an existing row."""

        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                INSERT OR IGNORE INTO scheduled_messages
                   (schedule_id, payload_json, schedule_name, objective_id, interval_ms, cron_expression,
                    schedule_json, repeat_count, remaining_count, next_fire_at, paused_until, created_at, enabled,
                    expires_at_utc, claim_team_id, claim_named_agent_type, claim_agent_id, owner_canonical_user_id,
                    parallel_thread, owner_vouched, claimed_by_agent_id, claim_token, claim_expires_at, claimed_at)
                   VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, NULL, NULL, NULL, NULL)
                """,
                (
                    schedule_id,
                    payload_json,
                    schedule_name,
                    objective_id,
                    interval_ms,
                    cron_expression,
                    schedule_json,
                    repeat_count,
                    remaining_count,
                    next_fire_at,
                    paused_until,
                    created_at,
                    1 if enabled else 0,
                    expires_at_utc,
                    claim_team_id,
                    claim_named_agent_type,
                    claim_agent_id,
                    owner_canonical_user_id,
                    1 if parallel_thread else 0,
                    1 if owner_vouched else 0,
                ),
            )
            conn.commit()
            return bool(cursor.rowcount > 0)


    def claim_next_due(
        self,
        *,
        now_iso: str,
        claim_expires_at: str,
        claimer_agent_id: str,
        claimer_named_agent_type: Optional[str],
        claimer_team_id: Optional[str],
        claim_token: str,
        allow_unscoped: bool = False,
        exclude_schedule_ids: tuple[str, ...] = (),
        parallel_thread: Optional[bool] = None,
    ) -> Optional[dict]:
        parallel_sql, parallel_params = self._parallel_claim_sql(parallel_thread)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                f"""
                SELECT * FROM scheduled_messages
                 WHERE {self._claim_eligibility_sql()}
                   {self._excluded_claim_sql(exclude_schedule_ids)}
                   {parallel_sql}
                 ORDER BY next_fire_at ASC LIMIT 1
                """,
                self._claim_eligibility_params(
                    now_iso=now_iso,
                    claimer_agent_id=claimer_agent_id,
                    claimer_named_agent_type=claimer_named_agent_type,
                    claimer_team_id=claimer_team_id,
                    allow_unscoped=allow_unscoped,
                ) + exclude_schedule_ids + parallel_params,
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            schedule_id = str(row["schedule_id"])
            cursor = conn.execute(
                f"""
                UPDATE scheduled_messages
                   SET claimed_by_agent_id = {self._dialect.bind},
                       claim_token = {self._dialect.bind},
                       claim_expires_at = {self._dialect.bind},
                       claimed_at = {self._dialect.bind}
                 WHERE schedule_id = {self._dialect.bind}
                """,
                (
                    claimer_agent_id,
                    claim_token,
                    claim_expires_at,
                    now_iso,
                    schedule_id,
                ),
            )
            if cursor.rowcount <= 0:
                conn.rollback()
                return None
            claimed = conn.execute(
                f"SELECT * FROM scheduled_messages WHERE schedule_id = {self._dialect.bind}",
                (schedule_id,),
            ).fetchone()
            conn.commit()
        return dict(claimed) if claimed else None

    def claim_next_due_fixed_message(
        self,
        *,
        now_iso: str,
        claim_expires_at: str,
        claimer_id: str,
        claim_token: str,
        team_id: Optional[str] = None,
        exclude_schedule_ids: tuple[str, ...] = (),
    ) -> Optional[dict[str, Any]]:
        """Atomically claim the earliest due ``fixed_message`` schedule for 0-turn delivery in team_services (A5, C07)."""

        params: list[Any] = [now_iso, now_iso, now_iso, now_iso]
        where_sql = self._fixed_message_claim_eligibility_sql(filter_team=team_id is not None)
        if team_id is not None:
            params.append(team_id)
        if exclude_schedule_ids:
            placeholders = ", ".join(self._dialect.bind for _ in exclude_schedule_ids)
            where_sql = f"{where_sql} AND schedule_id NOT IN ({placeholders})"
            params.extend(exclude_schedule_ids)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                f"""
                SELECT * FROM scheduled_messages
                 WHERE {where_sql}
                 ORDER BY next_fire_at ASC LIMIT 1
                """,
                tuple(params),
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            schedule_id = str(row["schedule_id"])
            cursor = conn.execute(
                f"""
                UPDATE scheduled_messages
                   SET claimed_by_agent_id = {self._dialect.bind},
                       claim_token = {self._dialect.bind},
                       claim_expires_at = {self._dialect.bind},
                       claimed_at = {self._dialect.bind}
                 WHERE schedule_id = {self._dialect.bind}
                """,
                (claimer_id, claim_token, claim_expires_at, now_iso, schedule_id),
            )
            if cursor.rowcount <= 0:
                conn.rollback()
                return None
            claimed = conn.execute(
                f"SELECT * FROM scheduled_messages WHERE schedule_id = {self._dialect.bind}",
                (schedule_id,),
            ).fetchone()
            conn.commit()
        return dict(claimed) if claimed else None


class PostgresScheduleRepository(_RelationalScheduleRepository):
    """Postgres implementation for scheduled-message persistence."""

    _dialect = POSTGRES

    def __init__(self, dsn: str, logger: Optional[logging.Logger] = None):
        self._dsn = dsn
        self._db_path = ""
        self._logger = logger or logging.getLogger(__name__)
        validate_postgres_connection(self._dsn)
        self._init_schema()

    def _connect(self) -> PostgresConnection:
        return connect_postgres(self._dsn)

    def _locked_row(self, conn: Any, schedule_id: str) -> Any:
        # A transaction lock on the schedule id also covers a row that does not
        # exist yet, so two first saves of one id cannot both insert; the row
        # lock keeps claims and permit updates out until the write commits.
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (f"scheduled_messages:{schedule_id}",),
        )
        return conn.execute(
            "SELECT * FROM scheduled_messages WHERE schedule_id = %s FOR UPDATE",
            (schedule_id,),
        ).fetchone()

    def add_schedule_row_if_absent(
        self,
        *,
        schedule_id: str,
        payload_json: str,
        schedule_json: Optional[str],
        schedule_name: Optional[str],
        objective_id: Optional[str],
        interval_ms: Optional[int],
        cron_expression: Optional[str],
        repeat_count: Optional[int],
        remaining_count: Optional[int],
        next_fire_at: str,
        paused_until: Optional[str],
        expires_at_utc: Optional[str] = None,
        created_at: str,
        enabled: bool,
        claim_team_id: Optional[str] = None,
        claim_named_agent_type: Optional[str] = None,
        claim_agent_id: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        parallel_thread: bool = False,
        owner_vouched: bool = False,
    ) -> bool:
        """Atomically insert a schedule without mutating an existing row."""

        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                INSERT INTO scheduled_messages
                   (schedule_id, payload_json, schedule_name, objective_id, interval_ms, cron_expression,
                    schedule_json, repeat_count, remaining_count, next_fire_at, paused_until, created_at, enabled,
                    expires_at_utc, claim_team_id, claim_named_agent_type, claim_agent_id, owner_canonical_user_id,
                    parallel_thread, owner_vouched, claimed_by_agent_id, claim_token, claim_expires_at, claimed_at)
                   VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, NULL, NULL, NULL, NULL)
                ON CONFLICT(schedule_id) DO NOTHING
                """,
                (
                    schedule_id,
                    payload_json,
                    schedule_name,
                    objective_id,
                    interval_ms,
                    cron_expression,
                    schedule_json,
                    repeat_count,
                    remaining_count,
                    next_fire_at,
                    paused_until,
                    created_at,
                    1 if enabled else 0,
                    expires_at_utc,
                    claim_team_id,
                    claim_named_agent_type,
                    claim_agent_id,
                    owner_canonical_user_id,
                    1 if parallel_thread else 0,
                    1 if owner_vouched else 0,
                ),
            )
            conn.commit()
            return bool(cursor.rowcount > 0)

    def claim_next_due(
        self,
        *,
        now_iso: str,
        claim_expires_at: str,
        claimer_agent_id: str,
        claimer_named_agent_type: Optional[str],
        claimer_team_id: Optional[str],
        claim_token: str,
        allow_unscoped: bool = False,
        exclude_schedule_ids: tuple[str, ...] = (),
        parallel_thread: Optional[bool] = None,
    ) -> Optional[dict]:
        parallel_sql, parallel_params = self._parallel_claim_sql(parallel_thread)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT * FROM scheduled_messages
                 WHERE {self._claim_eligibility_sql()}
                   {self._excluded_claim_sql(exclude_schedule_ids)}
                   {parallel_sql}
                 ORDER BY next_fire_at ASC LIMIT 1
                 FOR UPDATE SKIP LOCKED
                """,
                self._claim_eligibility_params(
                    now_iso=now_iso,
                    claimer_agent_id=claimer_agent_id,
                    claimer_named_agent_type=claimer_named_agent_type,
                    claimer_team_id=claimer_team_id,
                    allow_unscoped=allow_unscoped,
                ) + exclude_schedule_ids + parallel_params,
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            schedule_id = str(row["schedule_id"])
            cursor = conn.execute(
                f"""
                UPDATE scheduled_messages
                   SET claimed_by_agent_id = {self._dialect.bind},
                       claim_token = {self._dialect.bind},
                       claim_expires_at = {self._dialect.bind},
                       claimed_at = {self._dialect.bind}
                 WHERE schedule_id = {self._dialect.bind}
                """,
                (
                    claimer_agent_id,
                    claim_token,
                    claim_expires_at,
                    now_iso,
                    schedule_id,
                ),
            )
            if cursor.rowcount <= 0:
                conn.rollback()
                return None
            claimed = conn.execute(
                f"SELECT * FROM scheduled_messages WHERE schedule_id = {self._dialect.bind}",
                (schedule_id,),
            ).fetchone()
            conn.commit()
        return dict(claimed) if claimed else None

    def claim_next_due_fixed_message(
        self,
        *,
        now_iso: str,
        claim_expires_at: str,
        claimer_id: str,
        claim_token: str,
        team_id: Optional[str] = None,
        exclude_schedule_ids: tuple[str, ...] = (),
    ) -> Optional[dict[str, Any]]:
        """Atomically claim the earliest due ``fixed_message`` schedule for 0-turn delivery in team_services (A5, C07)."""

        params: list[Any] = [now_iso, now_iso, now_iso, now_iso]
        where_sql = self._fixed_message_claim_eligibility_sql(filter_team=team_id is not None)
        if team_id is not None:
            params.append(team_id)
        if exclude_schedule_ids:
            placeholders = ", ".join(self._dialect.bind for _ in exclude_schedule_ids)
            where_sql = f"{where_sql} AND schedule_id NOT IN ({placeholders})"
            params.extend(exclude_schedule_ids)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT * FROM scheduled_messages
                 WHERE {where_sql}
                 ORDER BY next_fire_at ASC LIMIT 1
                 FOR UPDATE SKIP LOCKED
                """,
                tuple(params),
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            schedule_id = str(row["schedule_id"])
            cursor = conn.execute(
                f"""
                UPDATE scheduled_messages
                   SET claimed_by_agent_id = {self._dialect.bind},
                       claim_token = {self._dialect.bind},
                       claim_expires_at = {self._dialect.bind},
                       claimed_at = {self._dialect.bind}
                 WHERE schedule_id = {self._dialect.bind}
                """,
                (claimer_id, claim_token, claim_expires_at, now_iso, schedule_id),
            )
            if cursor.rowcount <= 0:
                conn.rollback()
                return None
            claimed = conn.execute(
                f"SELECT * FROM scheduled_messages WHERE schedule_id = {self._dialect.bind}",
                (schedule_id,),
            ).fetchone()
            conn.commit()
        return dict(claimed) if claimed else None


def create_schedule_repository(
    storage_settings: StorageSettings,
    *,
    logger: Optional[logging.Logger] = None,
) -> ScheduleRepository:
    capabilities = describe_storage_capabilities(storage_settings)
    require_repository_backend(
        storage_settings,
        repository_name="ScheduleRepository",
        capability_supported=capabilities.supports_runtime_repositories,
    )
    if storage_settings.backend == STORAGE_BACKEND_SQLITE and storage_settings.sqlite_path:
        return SqliteScheduleRepository(storage_settings.sqlite_path, logger=logger)
    if storage_settings.backend == STORAGE_BACKEND_POSTGRES and storage_settings.postgres_dsn:
        return PostgresScheduleRepository(storage_settings.postgres_dsn, logger=logger)
    raise NotImplementedError(
        f"ScheduleRepository has no implementation for backend {storage_settings.backend!r}."
    )


def transfer_task_timer_claims(
    conn: Any, dialect: SqlDialect, *, sources: tuple[str, ...], replacement_agent_id: str,
    team_id: str | None, task_ids: tuple[str, ...],
) -> None:
    """Move task-local timers with the same transaction that recovers their tasks."""
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.enums import SystemScheduleKind

    if not task_ids or not team_id:
        return
    table_query = (
        "SELECT name FROM sqlite_master WHERE type='table' AND name='scheduled_messages'"
        if dialect.name == "SQLite" else
        "SELECT table_name FROM information_schema.tables WHERE table_schema=current_schema() AND table_name='scheduled_messages'"
    )
    if conn.execute(table_query).fetchone() is None:
        return
    p = dialect.bind
    lock_clause = " FOR UPDATE" if dialect == POSTGRES else ""
    rows = conn.execute(
        f"SELECT schedule_id,schedule_json FROM scheduled_messages WHERE claim_team_id={p} AND claim_agent_id IN ({','.join([p] * len(sources))}) ORDER BY schedule_id{lock_clause}",
        (team_id, *sources),
    ).fetchall()
    for row in rows:
        schedule = ScheduledMessage.model_validate_json(row[1])
        if schedule.system_schedule_kind == SystemScheduleKind.PROVIDER_OVERLOAD_RETRY:
            task_id = schedule.payload.task_id
        elif schedule.system_schedule_kind == SystemScheduleKind.ISOLATED_RECOVERY_CHECKPOINT:
            task_id = getattr(schedule.payload_meta, "followup_to_task_id", None)
        else:
            continue
        if task_id not in task_ids:
            continue
        schedule.claim_agent_id = replacement_agent_id
        conn.execute(
            f"UPDATE scheduled_messages SET claim_agent_id={p},schedule_json={p},claimed_by_agent_id=NULL,claim_token=NULL,claim_expires_at=NULL,claimed_at=NULL WHERE schedule_id={p}",
            (replacement_agent_id, schedule.model_dump_json(), schedule.schedule_id),
        )


def apply_schedule_worker_target_in_tx(conn: Any, dialect: SqlDialect, schedule: Any) -> None:
    """Apply a schedule-worker binding's control-state target fields inside the caller's transaction.

    Preserves due time, active claims, run counts, and schedule memory; only the
    guarded control-state target columns are updated.
    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers must already hold ``FOR UPDATE`` on an existing
    ``scheduled_messages`` row. ``ScheduleRepository``'s
    ``scheduled_messages:<id>`` advisory lock (which guards against duplicate
    first-inserts of a missing row) is not needed because the target row already
    exists and is row-locked.
    """

    p = dialect.bind
    conn.execute(
        f"UPDATE scheduled_messages SET claim_named_agent_type={p},claim_agent_id={p},schedule_json={p},enabled={p} WHERE schedule_id={p}",
        (
            schedule.claim_named_agent_type,
            schedule.claim_agent_id,
            schedule.model_dump_json(),
            int(schedule.enabled),
            schedule.schedule_id,
        ),
    )
