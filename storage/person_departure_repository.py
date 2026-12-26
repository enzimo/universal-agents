"""Records a person leaves behind when they are disabled or removed, held or deleted.

A person's work and personal records live in the manager's database
(``task_history.db``, or the manager's Postgres database): task records,
objectives, memory-review jobs, their personal memory ("usermem"), their
conversations, and their own knowledge (personal pages, pending team
contributions, knowledge edit log). When an administrator removes a person (``/user remove``):

- their task records (with the after-action report reviews about their work),
  objectives, memory-review jobs and the stored replies of their commands are
  deleted at once (``delete_person_records``);
- their personal memory, conversations and own knowledge are held (``hold_person_records``):
  the rows move, in one transaction, into ``person_held_rows`` as JSON and
  leave the tables agents read, so no agent sees them. ``/user restore``
  within the retention time moves them back (``restore_person_records``); a
  maintenance run after it deletes them (``delete_held_rows``).

Why one generic holding table instead of a "held" flag on every table: every
reader of those tables would otherwise have to skip held rows, and one missed
reader would show a removed person's memory to an agent. Moving the rows is
one transaction each way, needs no change to the tables' owners, and the list
of what is held is in one place (``_held_record_sets``).

``person_departures`` records one hold per person: when they were removed,
until when their data is held (``gateway.users.removed_data_retention_days``,
chosen by the gateway), and whether it was restored or purged. The gateway
writes it before it tells the manager, the manager holds the rows, and either
purges. The table sits beside the access store, which both already open.

This module writes other repositories' tables directly, on purpose: holding
must move rows of several tables in one transaction, and the tables are all in
this database. Identifiers come only from the constants below.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from id_generation import new_id
from storage.db_locks import (
    DEFAULT_LOCK_POLL_SECONDS,
    PostgresAdvisoryLease,
    acquire_pg_advisory_lease,
    acquire_sqlite_lease,
    ensure_sqlite_lease_table,
    is_pg_advisory_lease_held,
    is_sqlite_lease_held,
    make_lock_key,
    reentrant_lock_guard,
    release_pg_advisory_lease,
    release_sqlite_lease,
    renew_sqlite_lease,
)
from storage.knowledge_repository import (
    KNOWLEDGE_EVENTS_PERSON_COLUMN,
    KNOWLEDGE_EVENTS_TABLE,
    KNOWLEDGE_OWNER_COLUMN,
    KNOWLEDGE_PERSONAL_TABLES,
    KNOWLEDGE_RECEIPTS_PERSON_COLUMN,
    KNOWLEDGE_RECEIPTS_TABLE,
)
from storage.artifact_repository import (
    REF_KIND_OBJECTIVE,
    REF_KIND_PLAN,
    hold_person_artifacts_in_tx,
    list_person_held_or_unremoved_artifact_paths_in_tx,
    mark_artifact_files_removed_in_tx,
    purge_held_person_artifacts_in_tx,
    release_artifact_references_for_targets_in_tx,
    restore_held_person_artifacts_in_tx,
)
from storage.conversation_repository import (
    clear_stored_layer2_snapshots_in_tx,
    delete_task_provenance_taint_for_tasks_in_tx,
    delete_working_briefs_for_owner_in_tx,
    ensure_conversation_epoch_columns,
    lock_conversation_threads_for_snapshot_clear_in_tx,
)
from storage.memory_review_repository import delete_memory_review_jobs_by_ids_in_tx
from storage.change_ledger_schema import (
    CHANGE_CASES_TABLE,
    CHANGE_LEDGER_TABLE,
    CHANGE_PERSON_COLUMN,
    CHANGE_REQUESTS_TABLE,
    CHANGE_REVIEWS_TABLE,
)
from storage.config import StorageSettings
from storage.coordination_repository import delete_person_coordination_records
from storage.operation_outcomes import OUTCOME_PERSON_COLUMN, OUTCOMES_TABLE
from storage.pinned_memory_repository import USERMEM_BANK
from storage.postgres_connection import (
    KNOWLEDGE_WRITE_LOCK_KEY,
    PINNED_MEMORY_WRITE_LOCK_KEY,
    connect_postgres,
)
from storage.repository_base import DualBackendStore
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SQLITE, table_exists
from storage.table_columns import table_column_names

logger = logging.getLogger(__name__)

_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")
# Exact set of tables whose rows ``hold_person_records`` moves into ``person_held_rows``.
# ``_restore_row`` refuses any ``source_table`` outside this set so the hold-restore
# INSERT can never write into unheld tables.
_HOLDABLE_TABLES: frozenset[str] = frozenset(
    {
        "pinned_memory_facts_active",
        "pinned_memory_fact_events",
        "conversation_task_links",
        "conversation_context_epochs",
        "conversation_thread_tags",
        "conversation_turn_tags",
        "conversation_artifacts",
        "conversation_threads",
        *KNOWLEDGE_PERSONAL_TABLES,
        KNOWLEDGE_EVENTS_TABLE,
    }
)
_BYTES_KEY = "$bytes"
_DEPARTURE_LOCK_POLL_SECONDS = DEFAULT_LOCK_POLL_SECONDS
_DEFAULT_DEPARTURE_LOCK_TIMEOUT_SECONDS = 15.0
_DEFAULT_DEPARTURE_LOCK_LEASE_SECONDS = 60.0
_DEPARTURE_LOCK_TABLE = "person_departure_locks"
_DEPARTURE_LOCK_NAMESPACE = "person_departure"


class PersonDepartureLockTimeout(TimeoutError):
    """Raised when a cross-process per-person departure lease cannot be acquired in time."""


@dataclass(frozen=True)
class PersonDepartureLease:
    """One active cross-process per-person departure lease held in the shared database."""

    lock_key: str
    owner_token: str
    expires_at: float
    _pg_lease: PostgresAdvisoryLease | None = None

    @property
    def is_advisory(self) -> bool:
        return self._pg_lease is not None


@dataclass(frozen=True)
class DepartureSweepRecord:
    """Latest departure sweep summary recorded by ``team_services`` for read-only consumers (C05)."""

    team_id: str
    last_swept_at: datetime
    people_count: int
    purged_count: int
    problems: tuple[str, ...] = ()
    skipped_reason: str | None = None


def _departure_lock_key(team_id: str, person_id: str) -> str:
    return make_lock_key(team_id, person_id)


@dataclass(frozen=True)
class PersonHold:
    """One person's held data: until when, and whether it was restored or purged."""

    team_id: str
    person_id: str
    removed_at: datetime
    hold_until: datetime
    restored_at: datetime | None = None
    purged_at: datetime | None = None

    def restorable(self, now: datetime) -> bool:
        """Still held and inside the retention time."""

        return self.restored_at is None and self.purged_at is None and now < self.hold_until


@dataclass(frozen=True)
class _RecordSet:
    """Rows of one table that belong to the person: ``column`` is one of ``values``."""

    table: str
    column: str
    values: tuple[str, ...]
    extra: tuple[tuple[str, str], ...] = ()

    def where(self, bind: str) -> tuple[str, tuple[str, ...]]:
        for name in (self.table, self.column, *(column for column, _ in self.extra)):
            if not _IDENTIFIER.fullmatch(name):
                raise ValueError(f"Unsafe identifier: {name!r}")
        clauses = [f"{self.column} IN ({', '.join(bind for _ in self.values)})"]
        clauses += [f"{column} = {bind}" for column, _ in self.extra]
        return " AND ".join(clauses), (*self.values, *(value for _, value in self.extra))


def _utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _parse(value: Any) -> datetime | None:
    return datetime.fromisoformat(str(value)) if value else None


def _encode(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {_BYTES_KEY: base64.b64encode(bytes(value)).decode("ascii")}
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, dict) and set(value) == {_BYTES_KEY}:
        return base64.b64decode(value[_BYTES_KEY])
    return value


class PersonDepartureRepository(DualBackendStore):
    """Holds, restores and deletes a departed person's records (module docstring)."""

    def __init__(self, settings: StorageSettings) -> None:
        self._init_storage(settings, missing_storage_message=None)
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            conn.execute("""CREATE TABLE IF NOT EXISTS person_departures (
                team_id TEXT NOT NULL, person_id TEXT NOT NULL,
                removed_at TEXT NOT NULL, hold_until TEXT NOT NULL,
                restored_at TEXT, purged_at TEXT,
                PRIMARY KEY (team_id, person_id)
            )""")
            conn.execute("""CREATE TABLE IF NOT EXISTS person_held_rows (
                held_row_id TEXT PRIMARY KEY, team_id TEXT NOT NULL, person_id TEXT NOT NULL,
                position INTEGER NOT NULL, source_table TEXT NOT NULL, row_json TEXT NOT NULL,
                held_at TEXT NOT NULL
            )""")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_person_held_rows_person ON person_held_rows(team_id, person_id, position)"
            )
            if self.dialect is SQLITE:
                ensure_sqlite_lease_table(conn, _DEPARTURE_LOCK_TABLE)
            conn.execute("""CREATE TABLE IF NOT EXISTS person_departure_sweeps (
                team_id TEXT PRIMARY KEY,
                last_swept_at TEXT NOT NULL,
                people_count INTEGER NOT NULL,
                purged_count INTEGER NOT NULL,
                problems_json TEXT NOT NULL,
                skipped_reason TEXT
            )""")
            conn.execute("""CREATE TABLE IF NOT EXISTS person_departure_snapshot_marks (
                team_id TEXT NOT NULL,
                person_id TEXT NOT NULL,
                standing TEXT NOT NULL,
                cleared_at TEXT NOT NULL,
                PRIMARY KEY (team_id, person_id)
            )""")
            ensure_conversation_epoch_columns(conn, self.dialect, logger=logger)
            conn.commit()

    # -- the hold record ---------------------------------------------------------------

    def record_hold(self, team_id: str, person_id: str, *, at: datetime, hold_until: datetime) -> PersonHold:
        """Start (or start again) holding the person's data until ``hold_until``."""

        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(f"DELETE FROM person_departures WHERE team_id={p} AND person_id={p}", (team_id, person_id))
            conn.execute(
                "INSERT INTO person_departures (team_id, person_id, removed_at, hold_until) "
                f"VALUES ({p}, {p}, {p}, {p})",
                (team_id, person_id, _utc(at), _utc(hold_until)),
            )
            conn.commit()
        return PersonHold(team_id, person_id, at, hold_until)

    def clear_purged_hold(self, team_id: str, person_id: str) -> bool:
        """Delete a stale ``purged_at`` departure row when a previously removed person is re-added (CON-1)."""

        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            cursor = conn.execute(
                f"DELETE FROM person_departures WHERE team_id={p} AND person_id={p} AND purged_at IS NOT NULL",
                (team_id, person_id),
            )
            conn.commit()
            return bool(cursor.rowcount)

    def hold_of(self, team_id: str, person_id: str) -> PersonHold | None:
        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT * FROM person_departures WHERE team_id={p} AND person_id={p}", (team_id, person_id)
            ).fetchone()
        return self._hold(row) if row else None

    @staticmethod
    def _hold(row: Any) -> PersonHold:
        return PersonHold(
            team_id=row["team_id"],
            person_id=row["person_id"],
            removed_at=_parse(row["removed_at"]),  # type: ignore[arg-type]
            hold_until=_parse(row["hold_until"]),  # type: ignore[arg-type]
            restored_at=_parse(row["restored_at"]),
            purged_at=_parse(row["purged_at"]),
        )

    def expired_holds(self, team_id: str, now: datetime) -> list[PersonHold]:
        """Holds past their time that were neither restored nor purged."""

        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM person_departures WHERE team_id={p} AND restored_at IS NULL AND purged_at IS NULL",
                (team_id,),
            ).fetchall()
        return [hold for hold in (self._hold(row) for row in rows) if hold.hold_until <= now]

    def mark_restored(self, team_id: str, person_id: str, *, at: datetime) -> None:
        self._mark(team_id, person_id, "restored_at", at)

    def mark_purged(self, team_id: str, person_id: str, *, at: datetime) -> None:
        self._mark(team_id, person_id, "purged_at", at)

    def _mark(self, team_id: str, person_id: str, column: str, at: datetime) -> None:
        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"UPDATE person_departures SET {column}={p} WHERE team_id={p} AND person_id={p}",
                (_utc(at), team_id, person_id),
            )
            conn.commit()

    # -- which rows belong to the person -------------------------------------------------

    def _table_exists(self, conn: Any, table: str) -> bool:
        return table_exists(conn, self.dialect, table)

    def _ids(self, conn: Any, table: str, id_column: str, owner_column: str, person_id: str) -> tuple[str, ...]:
        if not self._table_exists(conn, table):
            return ()
        p = self.dialect.bind
        rows = conn.execute(f"SELECT {id_column} FROM {table} WHERE {owner_column}={p}", (person_id,)).fetchall()
        return tuple(sorted({str(row[0]) for row in rows if row[0]}))

    def _held_record_sets(self, conn: Any, person_id: str) -> list[_RecordSet]:
        """Personal memory and conversations: held on removal, restorable."""

        conversations = self._ids(conn, "conversation_threads", "conversation_id", "owner_canonical_user_id", person_id)
        person = (person_id,)
        sets = [
            _RecordSet("pinned_memory_facts_active", "canonical_user_id", person, (("bank", USERMEM_BANK),)),
            _RecordSet("pinned_memory_fact_events", "canonical_user_id", person, (("bank", USERMEM_BANK),)),
            _RecordSet("conversation_task_links", "owner_canonical_user_id", person),
            _RecordSet("conversation_context_epochs", "owner_canonical_user_id", person),
            _RecordSet("conversation_thread_tags", "canonical_user_id", person),
            _RecordSet("conversation_turn_tags", "canonical_user_id", person),
        ]
        if conversations:
            sets += [
                _RecordSet("conversation_task_links", "conversation_id", conversations),
                _RecordSet("conversation_context_epochs", "conversation_id", conversations),
                _RecordSet("conversation_thread_tags", "conversation_id", conversations),
                _RecordSet("conversation_turn_tags", "conversation_id", conversations),
                _RecordSet("conversation_artifacts", "conversation_id", conversations),
            ]
        # The person's own knowledge (personal pages and everything under them,
        # and their pending team contributions) and their knowledge edit log.
        # Team pages stay: published knowledge belongs to the team.
        sets += [_RecordSet(table, KNOWLEDGE_OWNER_COLUMN, person) for table in KNOWLEDGE_PERSONAL_TABLES]
        sets.append(_RecordSet(KNOWLEDGE_EVENTS_TABLE, KNOWLEDGE_EVENTS_PERSON_COLUMN, person))
        # The threads last, so the conversation ids above are found first.
        sets.append(_RecordSet("conversation_threads", "owner_canonical_user_id", person))
        return sets

    def _deleted_record_sets(
        self,
        conn: Any,
        person_id: str,
        *,
        include_objectives: bool = True,
    ) -> list[_RecordSet]:
        """Task records and (optionally) objectives: deleted at once on removal."""

        objectives = (
            self._ids(conn, "objectives", "objective_id", "owner_canonical_user_id", person_id)
            if include_objectives
            else ()
        )
        person = (person_id,)
        sets = [
            _RecordSet("completed_tasks", "owner_canonical_user_id", person),
            # After-action reports about their work, recorded from verified
            # identity (storage.after_action_report_repository).
            _RecordSet("after_action_report_reviews", "person_id", person),
            # A lesson's receipt has the same lifetime as its review; the
            # saved page or proposal is held separately with the person's knowledge.
            _RecordSet(KNOWLEDGE_RECEIPTS_TABLE, KNOWLEDGE_RECEIPTS_PERSON_COLUMN, person),
            _RecordSet("after_action_report_review_batches", "person_id", person),
            _RecordSet("objective_work_profile_proposals", "owner_canonical_user_id", person),
            _RecordSet("objective_work_installed_profiles", "owner_canonical_user_id", person),
            # Which of their requests changed which record, and what those
            # requests were shown about other writers' changes
            # (storage.change_ledger): ids, positions and field names only, with
            # the same lifetime as their task records.
            _RecordSet(CHANGE_REQUESTS_TABLE, CHANGE_PERSON_COLUMN, person),
            _RecordSet(CHANGE_LEDGER_TABLE, CHANGE_PERSON_COLUMN, person),
            _RecordSet(CHANGE_REVIEWS_TABLE, CHANGE_PERSON_COLUMN, person),
            _RecordSet(CHANGE_CASES_TABLE, CHANGE_PERSON_COLUMN, person),
            # The stored replies of their commands (storage.operation_outcomes): kept only for
            # retries, and they can quote the person's memory, so they are not held.
            _RecordSet(OUTCOMES_TABLE, OUTCOME_PERSON_COLUMN, person),
        ]
        if include_objectives:
            if objectives:
                sets += [
                    _RecordSet("objective_work_checkpoints", "objective_id", objectives),
                    _RecordSet("objective_work_sessions", "objective_id", objectives),
                    _RecordSet("objective_work_policies", "objective_id", objectives),
                    _RecordSet("objective_control_operations", "objective_id", objectives),
                    _RecordSet("plans", "objective_id", objectives),
                ]
            sets.append(_RecordSet("objectives", "owner_canonical_user_id", person))
        return sets

    def _delete(self, conn: Any, record_set: _RecordSet) -> int:
        where, params = record_set.where(self.dialect.bind)
        return int(conn.execute(f"DELETE FROM {record_set.table} WHERE {where}", params).rowcount or 0)

    def _take(self, conn: Any, record_set: _RecordSet) -> list[dict[str, Any]]:
        """Delete the set's rows and return exactly the rows deleted (``DELETE ... RETURNING``).

        One statement, so every row that leaves the table is the row that is
        held: under PostgreSQL's READ COMMITTED isolation a SELECT and a later
        DELETE see different rows, and a row another process committed in
        between would be deleted without being held.
        """

        where, params = record_set.where(self.dialect.bind)
        rows = conn.execute(f"DELETE FROM {record_set.table} WHERE {where} RETURNING *", params).fetchall()
        return [dict(row) for row in rows]

    # -- deleting, holding, restoring ------------------------------------------------------

    def delete_objective_records(
        self,
        objective_id: str,
        *,
        owner_canonical_user_id: str | None = None,
    ) -> dict[str, int]:
        """Delete one Objective and its dependent work/plan rows in a single transaction (C23, SEC-2).

        Checks and deletes the ``objectives`` row (scoped by ``owner_canonical_user_id`` when given)
        FIRST inside the write transaction so dependent work/plan rows of another owner's Objective
        are never touched if ownership does not match.
        """

        obj_ids = (objective_id,)
        extra = (("owner_canonical_user_id", owner_canonical_user_id),) if owner_canonical_user_id else ()
        objective_set = _RecordSet("objectives", "objective_id", obj_ids, extra)
        dependent_sets = (
            _RecordSet("objective_work_checkpoints", "objective_id", obj_ids),
            _RecordSet("objective_work_sessions", "objective_id", obj_ids),
            _RecordSet("objective_work_policies", "objective_id", obj_ids),
            _RecordSet("objective_control_operations", "objective_id", obj_ids),
            _RecordSet("plans", "objective_id", obj_ids),
        )
        deleted: dict[str, int] = {}
        with self._connect() as conn:
            conn.begin_write()
            if not self._table_exists(conn, objective_set.table):
                conn.commit()
                return {}
            where_obj, params_obj = objective_set.where(self.dialect.bind)
            obj_rec_ids = [
                str(r[0])
                for r in conn.execute(
                    f"SELECT objective_record_id FROM objectives WHERE {where_obj}", params_obj
                ).fetchall()
                if r[0]
            ]
            plan_rec_ids: list[str] = []
            if obj_rec_ids and self._table_exists(conn, "plans"):
                plan_rec_ids = [
                    str(r[0])
                    for r in conn.execute(
                        f"SELECT plan_record_id FROM plans WHERE objective_id = {self.dialect.bind}",
                        (objective_id,),
                    ).fetchall()
                    if r[0]
                ]
            obj_deleted = self._delete(conn, objective_set)
            if obj_deleted <= 0:
                conn.commit()
                return {}
            deleted[objective_set.table] = obj_deleted
            for record_set in dependent_sets:
                if self._table_exists(conn, record_set.table):
                    deleted[record_set.table] = deleted.get(record_set.table, 0) + self._delete(conn, record_set)
            if obj_rec_ids:
                release_artifact_references_for_targets_in_tx(
                    conn, self.dialect, ref_kind=REF_KIND_OBJECTIVE, ref_ids=obj_rec_ids
                )
            if plan_rec_ids:
                release_artifact_references_for_targets_in_tx(
                    conn, self.dialect, ref_kind=REF_KIND_PLAN, ref_ids=plan_rec_ids
                )
            conn.commit()
        return deleted

    def delete_person_records(self, person_id: str, *, include_objectives: bool = True) -> dict[str, int]:
        """Delete the person's task records, coordination rows, and (optionally) objectives in one transaction."""

        deleted: dict[str, int] = {}
        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            departed_request_ids: list[tuple[str, str]] = []
            if self._table_exists(conn, CHANGE_REQUESTS_TABLE):
                req_rows = conn.execute(
                    f"SELECT team_id, request_id FROM {CHANGE_REQUESTS_TABLE} WHERE {CHANGE_PERSON_COLUMN} = {p}",
                    (person_id,),
                ).fetchall()
                departed_request_ids = [(str(r[0]), str(r[1])) for r in req_rows if r[0] and r[1]]
            departed_task_ids: set[str] = set()
            if self._table_exists(conn, "completed_tasks"):
                departed_task_ids.update(
                    self._ids(conn, "completed_tasks", "task_id", "owner_canonical_user_id", person_id)
                )
            if self._table_exists(conn, "conversation_task_links"):
                departed_task_ids.update(
                    self._ids(conn, "conversation_task_links", "task_id", "owner_canonical_user_id", person_id)
                )
            if self._table_exists(conn, "person_held_rows"):
                held_link_rows = conn.execute(
                    f"SELECT row_json FROM person_held_rows WHERE person_id = {p} "
                    f"AND source_table = 'conversation_task_links'",
                    (person_id,),
                ).fetchall()
                for held_row in held_link_rows:
                    try:
                        payload = json.loads(held_row[0] or "{}")
                    except (TypeError, ValueError):
                        payload = {}
                    tid = str(payload.get("task_id") or "").strip() if isinstance(payload, dict) else ""
                    if tid:
                        departed_task_ids.add(tid)
            obj_rec_ids: list[str] = []
            plan_rec_ids: list[str] = []
            if include_objectives and self._table_exists(conn, "objectives"):
                obj_rec_ids = list(
                    self._ids(conn, "objectives", "objective_record_id", "owner_canonical_user_id", person_id)
                )
                obj_ids_for_plans = self._ids(conn, "objectives", "objective_id", "owner_canonical_user_id", person_id)
                if obj_ids_for_plans and self._table_exists(conn, "plans"):
                    marks = ", ".join(p for _ in obj_ids_for_plans)
                    plan_rec_ids = [
                        str(r[0])
                        for r in conn.execute(
                            f"SELECT plan_record_id FROM plans WHERE objective_id IN ({marks})",
                            obj_ids_for_plans,
                        ).fetchall()
                        if r[0]
                    ]
            for record_set in self._deleted_record_sets(conn, person_id, include_objectives=include_objectives):
                if self._table_exists(conn, record_set.table):
                    deleted[record_set.table] = deleted.get(record_set.table, 0) + self._delete(conn, record_set)
            if obj_rec_ids:
                release_artifact_references_for_targets_in_tx(
                    conn, self.dialect, ref_kind=REF_KIND_OBJECTIVE, ref_ids=obj_rec_ids
                )
            if plan_rec_ids:
                release_artifact_references_for_targets_in_tx(
                    conn, self.dialect, ref_kind=REF_KIND_PLAN, ref_ids=plan_rec_ids
                )
            briefs_deleted = delete_working_briefs_for_owner_in_tx(
                conn,
                self.dialect,
                person_id=person_id,
            )
            if briefs_deleted > 0:
                deleted["task_working_briefs"] = deleted.get("task_working_briefs", 0) + briefs_deleted
            taint_deleted = delete_task_provenance_taint_for_tasks_in_tx(
                conn,
                self.dialect,
                task_ids=sorted(departed_task_ids),
            )
            if taint_deleted > 0:
                deleted["task_provenance_taint"] = deleted.get("task_provenance_taint", 0) + taint_deleted
            # Canonical lock order (C10): covered-store deletes first, coordination team lock last.
            for table, count in delete_person_coordination_records(
                conn,
                self.dialect,
                person_id=person_id,
                departed_request_ids=departed_request_ids,
            ).items():
                deleted[table] = deleted.get(table, 0) + count
            conn.commit()
        return deleted

    def delete_memory_review_jobs(self, person_id: str) -> int:
        """Delete memory-review jobs made for the person (``source_payload_json.canonical_user_id``)."""

        with self._connect() as conn:
            if not self._table_exists(conn, "memory_review_jobs"):
                return 0
            conn.begin_write()
            rows = conn.execute("SELECT review_job_id, source_payload_json FROM memory_review_jobs").fetchall()
            job_ids = [str(row[0]) for row in rows if _payload_person(row[1]) == person_id]
            delete_memory_review_jobs_by_ids_in_tx(conn, self.dialect, job_ids)
            conn.commit()
        return len(job_ids)

    def _needs_team_snapshot_clear_in_tx(
        self,
        conn: Any,
        team_id: str,
        person_id: str,
        *,
        standing: str,
    ) -> bool:
        if not team_id:
            return False
        p = self.dialect.bind
        resolved_standing = str(standing or "departed").strip() or "departed"
        existing = conn.execute(
            f"SELECT standing FROM person_departure_snapshot_marks WHERE team_id = {p} AND person_id = {p}",
            (team_id, person_id),
        ).fetchone()
        return existing is None or str(existing[0] or "") != resolved_standing

    def _record_team_snapshot_clear_mark_in_tx(
        self,
        conn: Any,
        team_id: str,
        person_id: str,
        *,
        standing: str,
        at: datetime,
    ) -> None:
        p = self.dialect.bind
        resolved_standing = str(standing or "departed").strip() or "departed"
        conn.execute(
            f"""
            INSERT INTO person_departure_snapshot_marks (team_id, person_id, standing, cleared_at)
            VALUES ({p}, {p}, {p}, {p})
            ON CONFLICT (team_id, person_id) DO UPDATE SET
                standing = EXCLUDED.standing,
                cleared_at = EXCLUDED.cleared_at
            """,
            (team_id, person_id, resolved_standing, _utc(at)),
        )

    def clear_departure_snapshot_mark(self, team_id: str, person_id: str) -> bool:
        """Remove a person's departure snapshot mark when they return to active standing."""

        if not team_id or not person_id:
            return False
        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            cur = conn.execute(
                f"DELETE FROM person_departure_snapshot_marks WHERE team_id = {p} AND person_id = {p}",
                (team_id, person_id),
            )
            conn.commit()
            return bool(cur.rowcount)

    def clear_departed_person_snapshots_and_briefs(
        self,
        team_id: str,
        person_id: str,
        *,
        standing: str = "departed",
        at: datetime | None = None,
    ) -> tuple[int, int]:
        """Wipe the departed person's own snapshots/briefs and clear team snapshots once per standing change."""

        moment = at or datetime.now(timezone.utc)
        with self._connect() as conn:
            conn.begin_write()
            if self.dialect is POSTGRES:
                # Serialize with pinned-memory writes (deletions, expiry pruning) before
                # locking conversation threads so departures and memory writes share one lock order.
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (PINNED_MEMORY_WRITE_LOCK_KEY,))
            clear_team = self._needs_team_snapshot_clear_in_tx(
                conn,
                team_id,
                person_id,
                standing=standing,
            )
            # Acquire all thread locks for both scopes in one ordered conversation_id ASC pass
            # so this transaction can never deadlock with concurrent team-wide memory deletions.
            lock_conversation_threads_for_snapshot_clear_in_tx(
                conn,
                self.dialect,
                team_id=team_id if clear_team else None,
                owner_canonical_user_id=person_id,
                match_any_scope=True,
            )
            cleared = clear_stored_layer2_snapshots_in_tx(
                conn,
                self.dialect,
                owner_canonical_user_id=person_id,
                reason="person_departure",
                threads_already_locked=True,
            )
            if clear_team:
                cleared += clear_stored_layer2_snapshots_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    reason="person_departure",
                    threads_already_locked=True,
                )
                self._record_team_snapshot_clear_mark_in_tx(
                    conn,
                    team_id,
                    person_id,
                    standing=standing,
                    at=moment,
                )
            briefs_deleted = delete_working_briefs_for_owner_in_tx(
                conn,
                self.dialect,
                person_id=person_id,
            )
            conn.commit()
        return cleared, briefs_deleted

    def hold_person_records(self, team_id: str, person_id: str, *, at: datetime) -> int:
        """Move the person's personal memory, own knowledge pages and conversations into the holding table; rows moved."""

        p = self.dialect.bind
        moved = 0
        with self._connect() as conn:
            conn.begin_write()
            if self.dialect is POSTGRES:
                # Global lock order: pinned_memory -> knowledge -> conversation_threads.
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (PINNED_MEMORY_WRITE_LOCK_KEY,))
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (KNOWLEDGE_WRITE_LOCK_KEY,))
            clear_team = self._needs_team_snapshot_clear_in_tx(
                conn,
                team_id,
                person_id,
                standing="removed",
            )
            # Lock all affected conversation threads in one ordered pass before running snapshot wipes.
            lock_conversation_threads_for_snapshot_clear_in_tx(
                conn,
                self.dialect,
                team_id=team_id if clear_team else None,
                owner_canonical_user_id=person_id,
                match_any_scope=True,
            )
            clear_stored_layer2_snapshots_in_tx(
                conn,
                self.dialect,
                owner_canonical_user_id=person_id,
                reason="person_departure_hold",
                threads_already_locked=True,
            )
            if clear_team:
                clear_stored_layer2_snapshots_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    reason="person_departure",
                    threads_already_locked=True,
                )
                self._record_team_snapshot_clear_mark_in_tx(
                    conn,
                    team_id,
                    person_id,
                    standing="removed",
                    at=at,
                )
            position = self._next_position(conn, team_id, person_id)
            for record_set in self._held_record_sets(conn, person_id):
                if not self._table_exists(conn, record_set.table):
                    continue
                taken = self._take(conn, record_set)
                for row in taken:
                    conn.execute(
                        "INSERT INTO person_held_rows (held_row_id, team_id, person_id, position, source_table, "
                        f"row_json, held_at) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p})",
                        (
                            new_id("held_row"),
                            team_id,
                            person_id,
                            position,
                            record_set.table,
                            json.dumps({key: _encode(value) for key, value in row.items()}, default=str),
                            _utc(at),
                        ),
                    )
                    position += 1
                moved += len(taken)
            moved += hold_person_artifacts_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                person_id=person_id,
                held_at=_utc(at),
            )
            conn.commit()
        return moved

    def _next_position(self, conn: Any, team_id: str, person_id: str) -> int:
        p = self.dialect.bind
        row = conn.execute(
            f"SELECT MAX(position) FROM person_held_rows WHERE team_id={p} AND person_id={p}", (team_id, person_id)
        ).fetchone()
        return int(row[0]) + 1 if row and row[0] is not None else 0

    def held_row_count(self, team_id: str, person_id: str) -> int:
        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT COUNT(*) FROM person_held_rows WHERE team_id={p} AND person_id={p}", (team_id, person_id)
            ).fetchone()
        return int(row[0]) if row else 0

    def restore_person_records(self, team_id: str, person_id: str) -> int:
        """Move the held rows back into their tables in one transaction; rows restored.

        A row whose key exists again is kept as it is now (logged), and a
        column the table no longer has is dropped (logged): the schema may
        have changed while the rows were held. A row whose ``source_table`` is
        not in ``_HOLDABLE_TABLES`` is refused and left in ``person_held_rows``
        so it is never silently discarded.
        """

        p = self.dialect.bind
        lock = " FOR UPDATE" if self.dialect is POSTGRES else ""
        restored = 0
        with self._connect() as conn:
            conn.begin_write()
            rows = conn.execute(
                f"SELECT held_row_id, position, source_table, row_json FROM person_held_rows "
                f"WHERE team_id={p} AND person_id={p} ORDER BY position{lock}",
                (team_id, person_id),
            ).fetchall()
            columns_by_table: dict[str, set[str]] = {}
            consumed_ids: list[str] = []
            # Index columns numerically (rows are ordered by SQL ORDER BY position; PostgreSQL rows iterate over column names).
            for row in rows:
                held_row_id = str(row[0])
                source_table = str(row[2])
                if source_table not in _HOLDABLE_TABLES:
                    logger.warning(
                        "A held row named a table that departure hold never writes; the row was kept held. "
                        "event=person_held_row_table_not_holdable person_id=%s table=%s",
                        person_id,
                        source_table,
                    )
                    continue
                try:
                    payload = json.loads(row[3])
                except (TypeError, ValueError):
                    logger.warning(
                        "A held row contained invalid JSON; the row was kept held. "
                        "event=person_held_row_unreadable person_id=%s table=%s held_row_id=%s",
                        person_id,
                        source_table,
                        held_row_id,
                    )
                    continue
                if not isinstance(payload, dict):
                    logger.warning(
                        "A held row was not a JSON object; the row was kept held. "
                        "event=person_held_row_unreadable person_id=%s table=%s held_row_id=%s",
                        person_id,
                        source_table,
                        held_row_id,
                    )
                    continue
                restored += self._restore_row(
                    conn, source_table, payload, columns_by_table, person_id
                )
                consumed_ids.append(held_row_id)
            for held_row_id in consumed_ids:
                conn.execute(
                    f"DELETE FROM person_held_rows WHERE held_row_id={p} AND team_id={p} AND person_id={p}",
                    (held_row_id, team_id, person_id),
                )
            conn.execute(
                f"DELETE FROM person_departure_snapshot_marks WHERE team_id = {p} AND person_id = {p}",
                (team_id, person_id),
            )
            restored += restore_held_person_artifacts_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                person_id=person_id,
            )
            conn.commit()
        return restored

    def _restore_row(
        self, conn: Any, table: str, row: dict[str, Any], columns_by_table: dict[str, set[str]], person_id: str
    ) -> int:
        if table not in _HOLDABLE_TABLES:
            logger.warning(
                "A held row named a table that departure hold never writes; the row was not restored. "
                "event=person_held_row_table_not_holdable person_id=%s table=%s",
                person_id,
                table,
            )
            return 0
        if not _IDENTIFIER.fullmatch(table) or not self._table_exists(conn, table):
            logger.warning(
                "A held row's table no longer exists, so the row was not restored. "
                "event=person_held_row_table_missing person_id=%s table=%s",
                person_id,
                table,
            )
            return 0
        known = columns_by_table.setdefault(table, table_column_names(conn, table))
        names = [name for name in row if name in known and _IDENTIFIER.fullmatch(name)]
        dropped = sorted(set(row) - set(names))
        if dropped:
            logger.warning(
                "A held row had columns its table no longer has; they were dropped. "
                "event=person_held_row_columns_dropped person_id=%s table=%s columns=%s",
                person_id,
                table,
                ",".join(dropped),
            )
        if not names:
            logger.warning(
                "A held row had no columns matching the current table schema; the row was not restored. "
                "event=person_held_row_no_known_columns person_id=%s table=%s",
                person_id,
                table,
            )
            return 0
        p = self.dialect.bind
        cursor = conn.execute(
            f"INSERT INTO {table} ({', '.join(names)}) VALUES ({', '.join(p for _ in names)}) ON CONFLICT DO NOTHING",
            tuple(_decode(row[name]) for name in names),
        )
        if not cursor.rowcount:
            logger.warning(
                "A held row was not restored because a row with the same key exists now. "
                "event=person_held_row_conflict person_id=%s table=%s",
                person_id,
                table,
            )
            return 0
        return 1

    def delete_held_rows(self, team_id: str, person_id: str) -> int:
        """Delete the person's held rows and purge their held artifacts for good; rows deleted."""

        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            deleted = conn.execute(
                f"DELETE FROM person_held_rows WHERE team_id={p} AND person_id={p}", (team_id, person_id)
            ).rowcount
            purged_artifacts = purge_held_person_artifacts_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                person_id=person_id,
            )
            removed_ids = [
                aid
                for aid, spath in purged_artifacts
                if not spath or not os.path.lexists(spath)
            ]
            if removed_ids:
                # Hold-expiry purge already cleared departed-person audit rows above,
                # so avoid appending new audit rows for those purged artifact IDs.
                mark_artifact_files_removed_in_tx(
                    conn,
                    self.dialect,
                    removed_ids,
                    record_audit=False,
                )
            conn.commit()
        return int(deleted or 0) + len(purged_artifacts)

    def held_artifact_paths(self, team_id: str, person_id: str) -> list[str]:
        """Files of the person's held conversation artifacts and tracked artifacts, deleted with the held rows."""

        p = self.dialect.bind
        paths: list[str] = []
        seen: set[str] = set()
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT row_json FROM person_held_rows WHERE team_id={p} AND person_id={p} AND source_table={p}",
                (team_id, person_id, "conversation_artifacts"),
            ).fetchall()
            for row in rows:
                try:
                    payload = json.loads(row[0])
                except (TypeError, ValueError):
                    logger.warning(
                        "A held conversation artifact row contained invalid JSON and was skipped. "
                        "event=person_held_artifact_row_unreadable team_id=%s person_id=%s",
                        team_id,
                        person_id,
                    )
                    continue
                if not isinstance(payload, dict):
                    logger.warning(
                        "A held conversation artifact row was not a JSON object and was skipped. "
                        "event=person_held_artifact_row_unreadable team_id=%s person_id=%s",
                        team_id,
                        person_id,
                    )
                    continue
                path = payload.get("storage_path")
                if path:
                    text = str(path)
                    if text not in seen:
                        seen.add(text)
                        paths.append(text)
            for path in list_person_held_or_unremoved_artifact_paths_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                person_id=person_id,
            ):
                if path not in seen:
                    seen.add(path)
                    paths.append(path)
        return paths

    def list_objective_ids_for_person(self, person_id: str) -> list[str]:
        """Sorted Objective IDs currently owned by ``person_id`` (for locking before removal deletion)."""

        with self._connect() as conn:
            return list(self._ids(conn, "objectives", "objective_id", "owner_canonical_user_id", person_id))

    # -- per-person lease & sweep status (C05) ------------------------------------------

    def _lock_scope_id(self) -> str:
        target = self.settings.postgres_dsn or str(self.settings.sqlite_path or "")
        return f"person_departure:{self.dialect.name}:{target}"

    def acquire_person_departure_lease(
        self,
        team_id: str,
        person_id: str,
        *,
        timeout_seconds: float = _DEFAULT_DEPARTURE_LOCK_TIMEOUT_SECONDS,
        lease_seconds: float = _DEFAULT_DEPARTURE_LOCK_LEASE_SECONDS,
    ) -> PersonDepartureLease:
        """Acquire a cross-process DB lock/lease for ``(team_id, person_id)`` so commands and sweeps never race."""

        lock_key = _departure_lock_key(team_id, person_id)
        if self.dialect is POSTGRES:
            # Session-level pg_try_advisory_lock must own a dedicated unpooled socket
            # so closing the lease connection ends the PostgreSQL session immediately (C59).
            pg_lease = acquire_pg_advisory_lease(
                lambda: connect_postgres(str(self.settings.postgres_dsn), pooled=False),
                namespace=_DEPARTURE_LOCK_NAMESPACE,
                lock_key=lock_key,
                owner_prefix="deplock",
                timeout_seconds=timeout_seconds,
                timeout_exc_cls=PersonDepartureLockTimeout,
                timeout_message=f"Timed out waiting for PostgreSQL person departure lock on {person_id}.",
                poll_seconds=_DEPARTURE_LOCK_POLL_SECONDS,
            )
            return PersonDepartureLease(
                lock_key=lock_key,
                owner_token=pg_lease.owner_token,
                expires_at=float("inf"),
                _pg_lease=pg_lease,
            )
        sqlite_lease = acquire_sqlite_lease(
            self._connect,
            table_name=_DEPARTURE_LOCK_TABLE,
            lock_key=lock_key,
            owner_prefix="deplock",
            timeout_seconds=timeout_seconds,
            lease_seconds=lease_seconds,
            timeout_exc_cls=PersonDepartureLockTimeout,
            timeout_message=f"Timed out waiting for person departure lease on {person_id}.",
            poll_seconds=_DEPARTURE_LOCK_POLL_SECONDS,
        )
        return PersonDepartureLease(
            lock_key=sqlite_lease.lock_key,
            owner_token=sqlite_lease.owner_token,
            expires_at=sqlite_lease.expires_at,
        )

    def renew_person_departure_lease(
        self,
        lease: PersonDepartureLease,
        *,
        lease_seconds: float = _DEFAULT_DEPARTURE_LOCK_LEASE_SECONDS,
    ) -> bool:
        """Extend an active per-person departure lease; returns False if the lease is no longer held."""

        if lease._pg_lease is not None:
            return is_pg_advisory_lease_held(lease._pg_lease)
        return (
            renew_sqlite_lease(
                self._connect,
                table_name=_DEPARTURE_LOCK_TABLE,
                lock_key=lease.lock_key,
                owner_token=lease.owner_token,
                lease_seconds=lease_seconds,
            )
            is not None
        )

    def is_person_departure_lease_held(self, lease: PersonDepartureLease) -> bool:
        """Return True iff ``lease`` is still owned and unexpired."""

        if lease._pg_lease is not None:
            return is_pg_advisory_lease_held(lease._pg_lease)
        return is_sqlite_lease_held(
            self._connect,
            table_name=_DEPARTURE_LOCK_TABLE,
            lock_key=lease.lock_key,
            owner_token=lease.owner_token,
        )

    def release_person_departure_lease(self, lease: PersonDepartureLease) -> None:
        """Release a previously acquired per-person departure lock/lease."""

        if lease._pg_lease is not None:
            release_pg_advisory_lease(
                lease._pg_lease,
                logger=logger,
                event_name="person_departure_lease_release_failed",
            )
            return
        release_sqlite_lease(
            self._connect,
            table_name=_DEPARTURE_LOCK_TABLE,
            lock_key=lease.lock_key,
            owner_token=lease.owner_token,
            logger=logger,
            event_name="person_departure_lease_release_failed",
        )

    @contextlib.contextmanager
    def person_departure_lock(
        self,
        team_id: str,
        person_id: str,
        *,
        timeout_seconds: float = _DEFAULT_DEPARTURE_LOCK_TIMEOUT_SECONDS,
        lease_seconds: float = _DEFAULT_DEPARTURE_LOCK_LEASE_SECONDS,
    ) -> Iterator[PersonDepartureLease]:
        """Acquire and release the cross-process DB lock/lease for ``(team_id, person_id)`` (re-entrant per thread)."""

        lock_key = _departure_lock_key(team_id, person_id)
        with reentrant_lock_guard(self._lock_scope_id(), lock_key) as (must_acquire, slot):
            if not must_acquire:
                yield slot.value
                return
            lease = self.acquire_person_departure_lease(
                team_id,
                person_id,
                timeout_seconds=timeout_seconds,
                lease_seconds=lease_seconds,
            )
            slot.value = lease
            try:
                yield lease
            finally:
                self.release_person_departure_lease(lease)

    def record_sweep(
        self,
        team_id: str,
        *,
        at: datetime,
        people_count: int,
        purged_count: int,
        problems: Sequence[str] = (),
        skipped_reason: str | None = None,
    ) -> DepartureSweepRecord:
        """Store the latest team departure sweep summary (single-owner ``team_services`` sweep, C05)."""

        p = self.dialect.bind
        cleaned_problems = tuple(str(item) for item in problems if str(item))
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                "INSERT INTO person_departure_sweeps "
                "(team_id, last_swept_at, people_count, purged_count, problems_json, skipped_reason) "
                f"VALUES ({p}, {p}, {p}, {p}, {p}, {p}) "
                "ON CONFLICT (team_id) DO UPDATE SET "
                "last_swept_at = EXCLUDED.last_swept_at, "
                "people_count = EXCLUDED.people_count, "
                "purged_count = EXCLUDED.purged_count, "
                "problems_json = EXCLUDED.problems_json, "
                "skipped_reason = EXCLUDED.skipped_reason",
                (
                    team_id,
                    _utc(at),
                    int(people_count),
                    int(purged_count),
                    json.dumps(list(cleaned_problems)),
                    skipped_reason,
                ),
            )
            conn.commit()
        return DepartureSweepRecord(
            team_id=team_id,
            last_swept_at=at.astimezone(timezone.utc),
            people_count=int(people_count),
            purged_count=int(purged_count),
            problems=cleaned_problems,
            skipped_reason=skipped_reason,
        )

    def latest_sweep(self, team_id: str) -> DepartureSweepRecord | None:
        """Read the latest recorded departure sweep summary for ``team_id`` (read-only)."""

        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                "SELECT team_id, last_swept_at, people_count, purged_count, problems_json, skipped_reason "
                f"FROM person_departure_sweeps WHERE team_id={p}",
                (team_id,),
            ).fetchone()
        if not row:
            return None
        try:
            raw_problems = json.loads(row["problems_json"] or "[]")
        except (TypeError, ValueError):
            raw_problems = []
        return DepartureSweepRecord(
            team_id=str(row["team_id"]),
            last_swept_at=_parse(row["last_swept_at"]) or datetime.now(timezone.utc),
            people_count=int(row["people_count"] or 0),
            purged_count=int(row["purged_count"] or 0),
            problems=tuple(str(item) for item in raw_problems if str(item)),
            skipped_reason=str(row["skipped_reason"]) if row["skipped_reason"] else None,
        )


def _payload_person(payload: Any) -> str | None:
    try:
        data = json.loads(payload or "{}")
    except (TypeError, ValueError):
        return None
    person = data.get("canonical_user_id") if isinstance(data, dict) else None
    return str(person) if person else None


__all__ = [
    "DepartureSweepRecord",
    "PersonDepartureLease",
    "PersonDepartureLockTimeout",
    "PersonDepartureRepository",
    "PersonHold",
]
