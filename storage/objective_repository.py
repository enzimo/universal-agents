"""Backend-neutral repository boundary for durable objective persistence.

How an Objective is written: ``insert_objective`` stores a new record and
refuses one that exists; ``change_objective`` changes a stored record inside
one write transaction (``BEGIN IMMEDIATE`` in SQLite, the row locked with
``FOR UPDATE`` in PostgreSQL): it reads the stored row, checks the version the
writer read when it names one, applies the change and writes the row back.

Why: this store used to replace the whole record with whatever copy a writer
held (an upsert). A copy read before another change and saved after it erased
that change, even in a field the writer never touched: an older copy with a
new desired outcome put back the old title, and a task link saved by one team
lead process erased the criterion another had just marked met. Now no write
starts from a copy older than the stored row. Trusted bookkeeping (task links,
reviews, events) merges its fields into the stored row and is never refused;
an agent's edit names the version it read (``objective_version``) and is
refused with ``changed_since_read`` when the fields it decided on changed.
"""

from __future__ import annotations

from storage.read_only import repositories_are_read_only

from storage.sql_dialect import SQLITE, POSTGRES, SqlDialect

import contextlib
import logging
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, List, Optional, Protocol

from storage.db_locks import (
    DEFAULT_LOCK_POLL_SECONDS,
    acquire_pg_advisory_lease,
    acquire_sqlite_lease,
    ensure_sqlite_lease_table,
    make_lock_key,
    reentrant_lock_guard,
    release_pg_advisory_lease,
    release_sqlite_lease,
)

from custom_messages.enums import ChangeRefusal, ObjectiveStatus
from custom_messages.records.objectives import ObjectiveRecord, objective_version
from custom_messages.records.plans import PlanRecord
from storage.change_ledger import (
    ChangeRefused,
    PlannedChange,
    check_change,
    record_change,
    save_review,
)
from storage.change_ledger_schema import ensure_ledger_tables
from storage.coordination_repository import on_record_removed
from storage.objective_changes import (
    ObjectiveWriter,
    is_objective_disable_only,
    objective_ledger_version,
    planned_objective_creation,
    planned_objective_update,
)
from storage.plan_repository import get_plan_in_tx, save_plan_in_tx

from .artifact_repository import (
    REF_KIND_OBJECTIVE,
    extract_artifact_paths_from_payload,
    objective_protected_task_ids,
    rebind_artifact_references_target_in_tx,
    release_artifact_references_for_targets_in_tx,
    sync_artifact_references_for_target_in_tx,
)
from .config import StorageSettings
from .postgres_connection import (
    connect_postgres,
    ensure_storage_parent_dir,
    redact_postgres_dsn,
)
from .repository_base import (
    PostgresRepositoryMixin,
    SqliteRepositoryMixin,
    create_backend_repository,
)
from .schema_setup import begin_schema_setup
from .table_columns import ensure_column


@dataclass(frozen=True)
class ObjectiveListRecord:
    objective_id: str
    owner_agent_id: Optional[str]
    owner_agent_name: Optional[str]
    team_id: Optional[str]
    owner_named_agent_type: Optional[str]
    owner_canonical_user_id: Optional[str]
    title: str
    status: str
    horizon: str
    priority: str
    current_plan_id: Optional[str]
    root_conversation_id: Optional[str]
    created_by_task_id: Optional[str]
    promoted_from_task_id: Optional[str]
    created_at: Optional[str]
    updated_at: Optional[str]
    # ``objective_version`` of the stored record; an agent names it to change the Objective.
    version: str


# Edits a stored Objective in place inside the write transaction; returns
# False when there is nothing to save. It must not write other stores.
ObjectiveChange = Callable[[ObjectiveRecord], bool]


@dataclass(frozen=True)
class ObjectiveView:
    """Which Objectives a listing may return for one task's work.

    The team's Objectives (no owner) and those of ``person_id``, the person
    the task verifiably works for (None: work for no person, which sees only
    the team's). This is the reading rule of
    ``access_control.ownership.objective_access``, applied in the query so
    that the limit counts only Objectives the task may see. A listing without
    a view returns every Objective of the scope and is for trusted runtime
    code only.
    """

    person_id: Optional[str]


@dataclass(frozen=True)
class ObjectiveControlOperation:
    """In-flight or last-applied gateway Objective control operation for idempotent retries (COR-1, CON-2)."""

    team_id: str
    objective_id: str
    action: str
    request_id: str
    person_id: str
    seen_version: str
    updated_at: str


class ObjectiveLifecycleLockTimeout(TimeoutError):
    """Raised when a cross-process Objective lifecycle lock cannot be acquired in time."""


_LIFECYCLE_LOCK_POLL_SECONDS = DEFAULT_LOCK_POLL_SECONDS
_DEFAULT_LIFECYCLE_LOCK_TIMEOUT_SECONDS = 15.0
_DEFAULT_LIFECYCLE_LOCK_LEASE_SECONDS = 30.0
_LIFECYCLE_LOCK_TABLE = "objective_lifecycle_locks"
_LIFECYCLE_LOCK_NAMESPACE = "objective_lifecycle"


def _lifecycle_lock_token(team_id: str, objective_id: str) -> str:
    return make_lock_key(team_id, objective_id)


class ObjectiveRepository(Protocol):
    def insert_objective(
        self, objective: ObjectiveRecord, *, writer: Optional[ObjectiveWriter] = None
    ) -> None: ...

    def change_objective(
        self,
        objective_id: str,
        *,
        owner_agent_id: str,
        change: ObjectiveChange,
        expected_version: Optional[str] = None,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[ObjectiveRecord]: ...

    def check_objective_change(
        self,
        objective_id: str,
        *,
        owner_agent_id: str,
        planned: Optional[PlannedChange] = None,
        expected_version: Optional[str] = None,
        writer: Optional[ObjectiveWriter] = None,
        now_ts: Optional[str] = None,
    ) -> Optional[ObjectiveRecord]: ...

    def change_objective_plan(
        self,
        objective_id: str,
        *,
        owner_agent_id: str,
        plan_id: Optional[str],
        change: Callable[
            [ObjectiveRecord, Optional[PlanRecord]],
            Optional[tuple[Optional[PlanRecord], PlannedChange, str]],
        ],
        expected_version: Optional[str] = None,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[tuple[ObjectiveRecord, PlanRecord]]: ...

    def get_objective(
        self,
        objective_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[ObjectiveRecord]: ...

    def get_objective_by_plan(
        self,
        plan_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[ObjectiveRecord]: ...

    def get_objective_by_task(
        self,
        task_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[ObjectiveRecord]: ...

    def list_objectives(
        self,
        *,
        limit: int,
        owner_agent_id: str,
        statuses: Optional[List[str]] = None,
        horizons: Optional[List[str]] = None,
        include_closed: bool = False,
        view: Optional[ObjectiveView] = None,
        offset: int = 0,
    ) -> List[ObjectiveListRecord]: ...

    def list_objectives_page(
        self,
        *,
        limit: int,
        offset: int = 0,
        owner_agent_id: str,
        statuses: Optional[List[str]] = None,
        horizons: Optional[List[str]] = None,
        include_closed: bool = False,
        view: Optional[ObjectiveView] = None,
    ) -> tuple[List[ObjectiveListRecord], int]: ...

    def get_objective_for_user(
        self,
        objective_id: str,
        *,
        owner_canonical_user_id: str,
        team_id: str,
    ) -> Optional[ObjectiveRecord]: ...

    def list_objectives_for_user(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: str,
        limit: int = 100,
        include_closed: bool = False,
        statuses: Optional[List[str]] = None,
        horizons: Optional[List[str]] = None,
        offset: int = 0,
    ) -> List[ObjectiveRecord]: ...

    def list_objectives_for_user_page(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: str,
        limit: int = 100,
        offset: int = 0,
        include_closed: bool = False,
        statuses: Optional[List[str]] = None,
        horizons: Optional[List[str]] = None,
    ) -> tuple[List[ObjectiveRecord], int]: ...

    def list_team_objectives(
        self,
        *,
        team_id: str,
        include_closed: bool = False,
    ) -> List[ObjectiveRecord]: ...

    def get_control_operation(
        self,
        team_id: str,
        objective_id: str,
    ) -> Optional[ObjectiveControlOperation]: ...

    def record_control_operation(
        self,
        team_id: str,
        objective_id: str,
        *,
        action: str,
        request_id: str,
        person_id: str,
        seen_version: str,
        updated_at: str,
    ) -> None: ...

    @contextlib.contextmanager
    def objective_lifecycle_lock(
        self,
        team_id: str,
        objective_id: str,
        *,
        timeout_seconds: float = _DEFAULT_LIFECYCLE_LOCK_TIMEOUT_SECONDS,
        lease_seconds: float = _DEFAULT_LIFECYCLE_LOCK_LEASE_SECONDS,
    ) -> Iterator[None]: ...


class _RelationalObjectiveRepository:
    """Shared record operations for durable objective persistence."""

    _dialect: SqlDialect
    _logger: logging.Logger
    _db_path: str
    _dsn: str

    _TERMINAL_STATUSES = {
        "satisfied",
        "failed",
        "cancelled",
        "abandoned",
        "deleted",
    }


    def _connect(self) -> Any:
        """A connection to this backend's database (each backend opens its own)."""
        raise NotImplementedError

    @staticmethod
    def _objective_record_id(objective: ObjectiveRecord) -> str:
        owner_scope = objective.owner_agent_id or "unknown_agent"
        return f"{owner_scope}::{objective.objective_id}"

    @staticmethod
    def _require_owner_agent_id(owner_agent_id: Optional[str]) -> str:
        if not owner_agent_id:
            raise ValueError("ObjectiveRepository access requires owner_agent_id.")
        return owner_agent_id

    def _init_schema(self) -> None:
        if repositories_are_read_only():
            return
        backend_name = self._dialect.name
        storage_target = redact_postgres_dsn(self._dsn) if backend_name == "Postgres" else self._db_path
        try:
            if backend_name != "Postgres":
                ensure_storage_parent_dir(self._db_path)
            with self._connect() as conn:
                self._create_schema(conn)
                conn.commit()
            self._logger.info(f"{backend_name} objective repository initialized at {storage_target}")
        except Exception as exc:
            self._logger.error(f"Failed to initialize {backend_name} objective repository: {exc}")
            raise

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        begin_schema_setup(conn, __name__)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS objectives (
                objective_record_id TEXT PRIMARY KEY,
                objective_id TEXT NOT NULL,
                owner_agent_id TEXT,
                owner_agent_name TEXT,
                team_id TEXT,
                owner_named_agent_type TEXT,
                owner_canonical_user_id TEXT,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                horizon TEXT NOT NULL,
                priority TEXT NOT NULL,
                current_plan_id TEXT,
                root_conversation_id TEXT,
                created_by_task_id TEXT,
                promoted_from_task_id TEXT,
                objective_data TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        ensure_column(
            conn,
            "objectives",
            "owner_canonical_user_id",
            "TEXT",
            logger=self._logger,
        )
        self._backfill_canonical_owners(conn)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_objectives_objective_id ON objectives(objective_id)")
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_objectives_owner_status
            ON objectives(owner_agent_id, status, updated_at DESC)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_objectives_canonical_owner
            ON objectives(owner_canonical_user_id, team_id, updated_at DESC)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_objectives_owner_updated
            ON objectives(owner_agent_id, updated_at DESC)
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_objectives_current_plan "
            "ON objectives(current_plan_id)"
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_objectives_root_conversation
            ON objectives(root_conversation_id)
            """
        )
        if self._dialect is SQLITE:
            ensure_sqlite_lease_table(conn, _LIFECYCLE_LOCK_TABLE)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS objective_control_operations (
                team_id TEXT NOT NULL,
                objective_id TEXT NOT NULL,
                action TEXT NOT NULL,
                request_id TEXT NOT NULL,
                person_id TEXT NOT NULL,
                seen_version TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (team_id, objective_id)
            )
            """
        )
        ensure_ledger_tables(conn, self._dialect)


    def _backfill_canonical_owners(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            """
            SELECT objective_record_id, objective_data
            FROM objectives
            WHERE owner_canonical_user_id IS NULL
               OR owner_canonical_user_id = ''
            """
        ).fetchall()
        updated = 0
        for row in rows:
            # By position: a PostgreSQL row is a mapping, and unpacking it gives its column names.
            record_id, objective_data = row[0], row[1]
            try:
                owner = str(
                    ObjectiveRecord.model_validate_json(
                        objective_data
                    ).owner_canonical_user_id
                    or ""
                ).strip()
            except Exception:
                self._logger.warning(
                    "Objective canonical-owner backfill skipped an unreadable row. "
                    "event=objective_owner_backfill_row_invalid record_id=%s",
                    record_id,
                    exc_info=True,
                )
                continue
            if not owner:
                continue
            conn.execute(
                f"""
                UPDATE objectives
                SET owner_canonical_user_id = {self._dialect.bind}
                WHERE objective_record_id = {self._dialect.bind}
                """,
                (owner, record_id),
            )
            updated += 1
        if updated:
            self._logger.warning(
                "Recovered normalized Objective canonical ownership from durable "
                "record data. event=objective_owner_backfill_completed rows=%d",
                updated,
            )

    # The columns a write sets from the record, in order (``_column_values``).
    _WRITTEN_COLUMNS = (
        "owner_agent_id",
        "owner_agent_name",
        "team_id",
        "owner_named_agent_type",
        "owner_canonical_user_id",
        "title",
        "status",
        "horizon",
        "priority",
        "current_plan_id",
        "root_conversation_id",
        "created_by_task_id",
        "promoted_from_task_id",
        "objective_data",
        "updated_at",
    )

    @staticmethod
    def _column_values(objective: ObjectiveRecord) -> tuple[Any, ...]:
        return (
            objective.owner_agent_id,
            objective.owner_agent_name,
            objective.team_id,
            objective.owner_named_agent_type,
            objective.owner_canonical_user_id,
            objective.title,
            objective.status.value,
            objective.horizon.value,
            objective.priority.value,
            objective.current_plan_id,
            objective.root_conversation_id,
            objective.created_by_task_id,
            objective.promoted_from_task_id,
            objective.model_dump_json(),
            objective.updated_at,
        )

    def _save_review(self, refused: ChangeRefused) -> None:
        if refused.review is None or repositories_are_read_only():
            return
        try:
            with self._connect() as conn:
                conn.begin_write()
                save_review(conn, self._dialect, refused.review)
                conn.commit()
        except Exception:
            self._logger.exception(
                "Could not save what a refused Objective request was shown. "
                "event=objective_ledger_review_failed request_id=%s case_id=%s",
                refused.review.request_id,
                refused.review.case_id,
            )

    @staticmethod
    def _ledger_now(timestamp: Optional[str] = None) -> datetime:
        if timestamp:
            try:
                parsed = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
                return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
            except ValueError:
                pass
        return datetime.now(timezone.utc)

    def _check_ledger(
        self,
        conn: Any,
        writer: Optional[ObjectiveWriter],
        planned: PlannedChange,
        *,
        now: datetime,
        skip_conflict: bool = False,
    ) -> None:
        if writer is None or not writer.team_id:
            return
        check_change(
            conn,
            self._dialect,
            team_id=writer.team_id,
            writer=writer.writer,
            change=planned,
            now=now,
            skip_conflict=skip_conflict,
        )

    def _record_ledger(
        self,
        conn: Any,
        writer: Optional[ObjectiveWriter],
        planned: PlannedChange,
        *,
        version: str,
        now: datetime,
    ) -> None:
        if writer is None or not writer.team_id:
            return
        record_change(
            conn,
            self._dialect,
            team_id=writer.team_id,
            writer=writer.writer,
            change=planned,
            version=version,
            now=now,
        )

    def insert_objective(
        self,
        objective: ObjectiveRecord,
        *,
        writer: Optional[ObjectiveWriter] = None,
    ) -> None:
        """Store a new Objective; an Objective with the same owner and id makes the insert fail.

        For creation and the team import into a fresh instance only. Every
        change to a stored Objective goes through ``change_objective``.
        """

        objective = ObjectiveRecord.model_validate(objective.model_dump(mode="python"))
        columns = ("objective_record_id", "objective_id", *self._WRITTEN_COLUMNS, "created_at")
        binds = ", ".join(self._dialect.bind for _ in columns)
        planned = planned_objective_creation(objective)
        now = self._ledger_now(objective.updated_at or objective.created_at)
        try:
            with self._connect() as conn:
                conn.begin_write()
                self._check_ledger(conn, writer, planned, now=now)
                record_id = self._objective_record_id(objective)
                conn.execute(
                    f"INSERT INTO objectives ({', '.join(columns)}) VALUES ({binds})",
                    (
                        record_id,
                        objective.objective_id,
                        *self._column_values(objective),
                        objective.created_at,
                    ),
                )
                _sync_objective_artifact_refs_in_tx(
                    conn,
                    self._dialect,
                    record_id=record_id,
                    objective=objective,
                )
                self._record_ledger(
                    conn,
                    writer,
                    planned,
                    version=objective_ledger_version(objective),
                    now=now,
                )
                conn.commit()
        except ChangeRefused as refused:
            self._save_review(refused)
            raise

    def change_objective(
        self,
        objective_id: str,
        *,
        owner_agent_id: str,
        change: ObjectiveChange,
        expected_version: Optional[str] = None,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[ObjectiveRecord]:
        """Change the stored Objective in one write transaction (module docstring).

        Returns the record after the change, the stored record unchanged when
        ``change`` returns False, or None when there is no such Objective (a
        deleted row stays deleted). With ``expected_version`` the change is
        refused with ``ChangeRefused`` (``changed_since_read``) unless the
        stored record still has that ``objective_version``. An error raised by
        ``change`` leaves the row as it was. The owner and id never change.
        """

        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        record_id = f"{owner_agent_id}::{objective_id}"
        lock = " FOR UPDATE" if self._dialect is POSTGRES else ""
        try:
            with self._connect() as conn:
                conn.begin_write()
                row = conn.execute(
                    f"SELECT objective_data FROM objectives WHERE objective_record_id = {self._dialect.bind}{lock}",
                    (record_id,),
                ).fetchone()
                if row is None:
                    return None
                objective = ObjectiveRecord.model_validate_json(row[0])
                if expected_version is not None and objective_version(objective) != expected_version:
                    self._logger.info(
                        "Refused an Objective change made from an older read. "
                        "event=objective_change_refused objective_id=%s reason=%s",
                        objective_id,
                        ChangeRefusal.CHANGED_SINCE_READ.value,
                    )
                    raise ChangeRefused(
                        ChangeRefusal.CHANGED_SINCE_READ,
                        f"Objective {objective_id} changed since you read it, so nothing was changed. "
                        "Read it again, check that your change still fits, and pass its new version.",
                        {"objective_id": objective_id},
                    )
                before = objective.model_copy(deep=True) if writer is not None and writer.team_id else None
                if not change(objective):
                    return objective
                if (objective.objective_id, objective.owner_agent_id) != (objective_id, owner_agent_id):
                    raise ValueError("An Objective change cannot move the record to another id or owner.")
                objective = ObjectiveRecord.model_validate(objective.model_dump(mode="python"))
                planned: Optional[PlannedChange] = None
                now = self._ledger_now(objective.updated_at)
                if before is not None and writer is not None and writer.team_id:
                    planned = planned_objective_update(
                        before, objective, current_version=objective_ledger_version(before)
                    )
                    self._check_ledger(
                        conn,
                        writer,
                        planned,
                        now=now,
                        skip_conflict=is_objective_disable_only(planned, objective),
                    )
                assignments = ", ".join(f"{column} = {self._dialect.bind}" for column in self._WRITTEN_COLUMNS)
                conn.execute(
                    f"UPDATE objectives SET {assignments} WHERE objective_record_id = {self._dialect.bind}",
                    (*self._column_values(objective), record_id),
                )
                _sync_objective_artifact_refs_in_tx(
                    conn,
                    self._dialect,
                    record_id=record_id,
                    objective=objective,
                )
                if planned is not None and planned.fields:
                    self._record_ledger(
                        conn,
                        writer,
                        planned,
                        version=objective_ledger_version(objective),
                        now=now,
                    )
                if objective.status is ObjectiveStatus.DELETED:
                    obj_team = (
                        writer.team_id if writer is not None and writer.team_id else ""
                    ) or str(objective.team_id or "")
                    on_record_removed(
                        conn,
                        self._dialect,
                        team_id=obj_team,
                        resource_key=f"record:objective:{objective_id}",
                        person_scope="",
                        now=now,
                    )
                conn.commit()
            return objective
        except ChangeRefused as refused:
            self._save_review(refused)
            raise

    def check_objective_change(
        self,
        objective_id: str,
        *,
        owner_agent_id: str,
        planned: Optional[PlannedChange] = None,
        expected_version: Optional[str] = None,
        writer: Optional[ObjectiveWriter] = None,
        now_ts: Optional[str] = None,
    ) -> Optional[ObjectiveRecord]:
        """Run expected_version and change-ledger checks without committing or consuming approvals."""

        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        record_id = f"{owner_agent_id}::{objective_id}"
        try:
            with self._connect() as conn:
                conn.begin_write()
                row = conn.execute(
                    f"SELECT objective_data FROM objectives WHERE objective_record_id = {self._dialect.bind}",
                    (record_id,),
                ).fetchone()
                if row is None:
                    conn.rollback()
                    return None
                objective = ObjectiveRecord.model_validate_json(row[0])
                if expected_version is not None and objective_version(objective) != expected_version:
                    conn.rollback()
                    self._logger.info(
                        "Refused an Objective change made from an older read. "
                        "event=objective_change_refused objective_id=%s reason=%s",
                        objective_id,
                        ChangeRefusal.CHANGED_SINCE_READ.value,
                    )
                    raise ChangeRefused(
                        ChangeRefusal.CHANGED_SINCE_READ,
                        f"Objective {objective_id} changed since you read it, so nothing was changed. "
                        "Read it again, check that your change still fits, and pass its new version.",
                        {"objective_id": objective_id},
                    )
                if planned is not None and writer is not None and writer.team_id:
                    now = self._ledger_now(now_ts or objective.updated_at)
                    self._check_ledger(conn, writer, planned, now=now)
                conn.rollback()
                return objective
        except ChangeRefused as refused:
            self._save_review(refused)
            raise

    def change_objective_plan(
        self,
        objective_id: str,
        *,
        owner_agent_id: str,
        plan_id: Optional[str],
        change: Callable[
            [ObjectiveRecord, Optional[PlanRecord]],
            Optional[tuple[Optional[PlanRecord], PlannedChange, str]],
        ],
        expected_version: Optional[str] = None,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[tuple[ObjectiveRecord, PlanRecord]]:
        """Atomically update an Objective and optionally one linked Plan inside a ledger-checked transaction (F2)."""

        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        record_id = f"{owner_agent_id}::{objective_id}"
        lock = " FOR UPDATE" if self._dialect is POSTGRES else ""
        try:
            with self._connect() as conn:
                conn.begin_write()
                row = conn.execute(
                    f"SELECT objective_data FROM objectives WHERE objective_record_id = {self._dialect.bind}{lock}",
                    (record_id,),
                ).fetchone()
                if row is None:
                    return None
                objective = ObjectiveRecord.model_validate_json(row[0])
                if expected_version is not None and objective_version(objective) != expected_version:
                    self._logger.info(
                        "Refused an Objective plan change made from an older read. "
                        "event=objective_change_refused objective_id=%s reason=%s",
                        objective_id,
                        ChangeRefusal.CHANGED_SINCE_READ.value,
                    )
                    raise ChangeRefused(
                        ChangeRefusal.CHANGED_SINCE_READ,
                        f"Objective {objective_id} changed since you read it, so nothing was changed. "
                        "Read it again, check that your change still fits, and pass its new version.",
                        {"objective_id": objective_id},
                    )
                resolved_plan_id = (plan_id or "").strip() or (objective.current_plan_id or "").strip()
                plan = (
                    get_plan_in_tx(
                        conn,
                        self._dialect,
                        resolved_plan_id,
                        owner_agent_id=owner_agent_id,
                        for_update=(self._dialect is POSTGRES),
                    )
                    if resolved_plan_id
                    else None
                )
                outcome = change(objective, plan)
                if outcome is None:
                    if plan is None:
                        return None
                    return objective, plan
                updated_plan, planned, recorded_version = outcome
                if (objective.objective_id, objective.owner_agent_id) != (objective_id, owner_agent_id):
                    raise ValueError("An Objective change cannot move the record to another id or owner.")
                objective = ObjectiveRecord.model_validate(objective.model_dump(mode="python"))
                now = self._ledger_now(objective.updated_at)
                if writer is not None and writer.team_id:
                    self._check_ledger(conn, writer, planned, now=now)
                assignments = ", ".join(f"{column} = {self._dialect.bind}" for column in self._WRITTEN_COLUMNS)
                conn.execute(
                    f"UPDATE objectives SET {assignments} WHERE objective_record_id = {self._dialect.bind}",
                    (*self._column_values(objective), record_id),
                )
                _sync_objective_artifact_refs_in_tx(
                    conn,
                    self._dialect,
                    record_id=record_id,
                    objective=objective,
                )
                if updated_plan is not None:
                    saved_plan: Optional[PlanRecord] = save_plan_in_tx(conn, self._dialect, updated_plan)
                else:
                    saved_plan = plan
                if writer is not None and writer.team_id and planned.fields:
                    self._record_ledger(
                        conn,
                        writer,
                        planned,
                        version=recorded_version,
                        now=now,
                    )
                conn.commit()
            if saved_plan is None:
                return None
            return objective, saved_plan
        except ChangeRefused as refused:
            self._save_review(refused)
            raise

    def get_objective(
        self,
        objective_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[ObjectiveRecord]:
        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT objective_data
                FROM objectives
                WHERE objective_id = {self._dialect.bind} AND owner_agent_id = {self._dialect.bind}
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (objective_id, owner_agent_id),
            ).fetchone()
        if not row:
            return None
        return ObjectiveRecord.model_validate_json(row[0])

    @staticmethod
    def _require_canonical_owner(owner_canonical_user_id: str) -> str:
        owner = str(owner_canonical_user_id or "").strip()
        if not owner:
            raise ValueError(
                "ObjectiveRepository user access requires owner_canonical_user_id."
            )
        return owner

    def get_objective_for_user(
        self,
        objective_id: str,
        *,
        owner_canonical_user_id: str,
        team_id: str,
    ) -> Optional[ObjectiveRecord]:
        owner = self._require_canonical_owner(owner_canonical_user_id)
        team = str(team_id or "").strip()
        if not team:
            raise ValueError("ObjectiveRepository user access requires team_id.")
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT objective_data
                FROM objectives
                WHERE objective_id = {self._dialect.bind}
                  AND owner_canonical_user_id = {self._dialect.bind}
                  AND (team_id = {self._dialect.bind} OR team_id IS NULL OR team_id = '')
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (objective_id, owner, team),
            ).fetchone()
        return ObjectiveRecord.model_validate_json(row[0]) if row else None

    def _objective_filter_clauses(
        self,
        *,
        statuses: Optional[List[str]] = None,
        horizons: Optional[List[str]] = None,
        include_closed: bool = False,
    ) -> tuple[list[str], list[object]]:
        clauses: list[str] = []
        params: list[object] = []
        if statuses:
            placeholders = ",".join(f"{self._dialect.bind}" for _ in statuses)
            clauses.append(f"AND status IN ({placeholders})")
            params.extend(statuses)
        elif not include_closed:
            placeholders = ",".join(f"{self._dialect.bind}" for _ in self._TERMINAL_STATUSES)
            clauses.append(f"AND status NOT IN ({placeholders})")
            params.extend(sorted(self._TERMINAL_STATUSES))
        if horizons:
            placeholders = ",".join(f"{self._dialect.bind}" for _ in horizons)
            clauses.append(f"AND horizon IN ({placeholders})")
            params.extend(horizons)
        return clauses, params

    def list_objectives_for_user_page(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: str,
        limit: int = 100,
        offset: int = 0,
        include_closed: bool = False,
        statuses: Optional[List[str]] = None,
        horizons: Optional[List[str]] = None,
    ) -> tuple[List[ObjectiveRecord], int]:
        owner = self._require_canonical_owner(owner_canonical_user_id)
        team = str(team_id or "").strip()
        if not team:
            raise ValueError("ObjectiveRepository user access requires team_id.")
        where_parts = [
            f"""
            WHERE owner_canonical_user_id = {self._dialect.bind}
              AND (team_id = {self._dialect.bind} OR team_id IS NULL OR team_id = '')
            """
        ]
        params: list[object] = [owner, team]
        filter_clauses, filter_params = self._objective_filter_clauses(
            statuses=statuses,
            horizons=horizons,
            include_closed=include_closed,
        )
        where_parts.extend(filter_clauses)
        params.extend(filter_params)
        where_sql = " ".join(where_parts)
        safe_limit = max(1, min(int(limit or 100), 500))
        safe_offset = max(0, int(offset or 0))
        with self._connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) FROM objectives {where_sql}",
                tuple(params),
            ).fetchone()
            total = int(total_row[0]) if total_row else 0
            rows = conn.execute(
                f"""
                SELECT objective_data
                FROM objectives
                {where_sql}
                ORDER BY updated_at DESC, objective_id ASC
                LIMIT {self._dialect.bind} OFFSET {self._dialect.bind}
                """,
                (*params, safe_limit, safe_offset),
            ).fetchall()
        return [ObjectiveRecord.model_validate_json(row[0]) for row in rows], total

    def list_objectives_for_user(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: str,
        limit: int = 100,
        include_closed: bool = False,
        statuses: Optional[List[str]] = None,
        horizons: Optional[List[str]] = None,
        offset: int = 0,
    ) -> List[ObjectiveRecord]:
        items, _total = self.list_objectives_for_user_page(
            owner_canonical_user_id=owner_canonical_user_id,
            team_id=team_id,
            limit=limit,
            offset=offset,
            include_closed=include_closed,
            statuses=statuses,
            horizons=horizons,
        )
        return items

    def list_team_objectives(
        self,
        *,
        team_id: str,
        include_closed: bool = False,
    ) -> List[ObjectiveRecord]:
        """Every objective of the team, of every owner, without a limit (read only).

        For the team export (``team_transfer.objectives``), which must see each
        open objective, including ones that belong to no person, so that none
        is left out of the transfer without being listed.
        """

        team = str(team_id or "").strip()
        if not team:
            raise ValueError("ObjectiveRepository team listing requires team_id.")
        query = [
            f"""
            SELECT objective_data
            FROM objectives
            WHERE (team_id = {self._dialect.bind} OR team_id IS NULL OR team_id = '')
            """
        ]
        params: list[object] = [team]
        if not include_closed:
            placeholders = ",".join(f"{self._dialect.bind}" for _ in self._TERMINAL_STATUSES)
            query.append(f"AND status NOT IN ({placeholders})")
            params.extend(sorted(self._TERMINAL_STATUSES))
        query.append("ORDER BY objective_record_id")
        with self._connect() as conn:
            rows = conn.execute(" ".join(query), tuple(params)).fetchall()
        return [ObjectiveRecord.model_validate_json(row[0]) for row in rows]

    def get_objective_by_plan(
        self,
        plan_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[ObjectiveRecord]:
        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT objective_data
                FROM objectives
                WHERE current_plan_id = {self._dialect.bind} AND owner_agent_id = {self._dialect.bind}
                   OR (owner_agent_id = {self._dialect.bind} AND objective_data LIKE {self._dialect.bind})
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (plan_id, owner_agent_id, owner_agent_id, f'%"{plan_id}"%'),
            ).fetchone()
        if not row:
            return None
        objective = ObjectiveRecord.model_validate_json(row[0])
        if objective.current_plan_id == plan_id or plan_id in objective.plan_ids:
            return objective
        return None

    def get_objective_by_task(
        self,
        task_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[ObjectiveRecord]:
        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT objective_data
                FROM objectives
                WHERE owner_agent_id = {self._dialect.bind} AND objective_data LIKE {self._dialect.bind}
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (owner_agent_id, f'%"{task_id}"%'),
            ).fetchone()
        if not row:
            return None
        objective = ObjectiveRecord.model_validate_json(row[0])
        if (
            objective.created_by_task_id == task_id
            or objective.promoted_from_task_id == task_id
            or objective.satisfied_by_task_id == task_id
            or task_id in objective.related_task_ids
            or task_id in objective.recovery_task_ids
        ):
            return objective
        return None

    def _view_clause(self, view: ObjectiveView) -> tuple[str, list[object]]:
        """The team's Objectives, plus the person's own when there is one."""

        team_only = "(owner_canonical_user_id IS NULL OR owner_canonical_user_id = '')"
        person = str(view.person_id or "").strip()
        if not person:
            return f"AND {team_only}", []
        return f"AND ({team_only} OR owner_canonical_user_id = {self._dialect.bind})", [person]

    def list_objectives_page(
        self,
        *,
        limit: int,
        offset: int = 0,
        owner_agent_id: str,
        statuses: Optional[List[str]] = None,
        horizons: Optional[List[str]] = None,
        include_closed: bool = False,
        view: Optional[ObjectiveView] = None,
    ) -> tuple[List[ObjectiveListRecord], int]:
        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        safe_limit = max(1, min(int(limit or 20), 100))
        safe_offset = max(0, int(offset or 0))
        where_parts = [f"WHERE owner_agent_id = {self._dialect.bind}"]
        params: List[object] = [owner_agent_id]
        filter_clauses, filter_params = self._objective_filter_clauses(
            statuses=statuses,
            horizons=horizons,
            include_closed=include_closed,
        )
        where_parts.extend(filter_clauses)
        params.extend(filter_params)
        if view is not None:
            clause, view_params = self._view_clause(view)
            where_parts.append(clause)
            params.extend(view_params)
        where_sql = " ".join(where_parts)

        with self._connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) FROM objectives {where_sql}",
                tuple(params),
            ).fetchone()
            total = int(total_row[0]) if total_row else 0
            rows = conn.execute(
                f"""
                SELECT objective_id, owner_agent_id, owner_agent_name, team_id,
                       owner_named_agent_type, owner_canonical_user_id,
                       title, status, horizon, priority,
                       current_plan_id, root_conversation_id, created_by_task_id,
                       promoted_from_task_id, created_at, updated_at, objective_data
                FROM objectives
                {where_sql}
                ORDER BY updated_at DESC, objective_id ASC
                LIMIT {self._dialect.bind} OFFSET {self._dialect.bind}
                """,
                (*params, safe_limit, safe_offset),
            ).fetchall()

        records = [
            ObjectiveListRecord(
                objective_id=row[0],
                owner_agent_id=row[1],
                owner_agent_name=row[2],
                team_id=row[3],
                owner_named_agent_type=row[4],
                owner_canonical_user_id=row[5],
                title=row[6],
                status=row[7],
                horizon=row[8],
                priority=row[9],
                current_plan_id=row[10],
                root_conversation_id=row[11],
                created_by_task_id=row[12],
                promoted_from_task_id=row[13],
                created_at=row[14],
                updated_at=row[15],
                version=objective_version(ObjectiveRecord.model_validate_json(row[16])),
            )
            for row in rows
        ]
        return records, total

    def list_objectives(
        self,
        *,
        limit: int,
        owner_agent_id: str,
        statuses: Optional[List[str]] = None,
        horizons: Optional[List[str]] = None,
        include_closed: bool = False,
        view: Optional[ObjectiveView] = None,
        offset: int = 0,
    ) -> List[ObjectiveListRecord]:
        records, _total = self.list_objectives_page(
            limit=limit,
            offset=offset,
            owner_agent_id=owner_agent_id,
            statuses=statuses,
            horizons=horizons,
            include_closed=include_closed,
            view=view,
        )
        return records

    def get_control_operation(
        self,
        team_id: str,
        objective_id: str,
    ) -> Optional[ObjectiveControlOperation]:
        team = str(team_id or "").strip() or "default"
        p = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT team_id, objective_id, action, request_id, person_id, seen_version, updated_at
                FROM objective_control_operations
                WHERE team_id = {p} AND objective_id = {p}
                """,
                (team, objective_id),
            ).fetchone()
        if row is None:
            return None
        return ObjectiveControlOperation(
            team_id=str(row[0]),
            objective_id=str(row[1]),
            action=str(row[2]),
            request_id=str(row[3]),
            person_id=str(row[4]),
            seen_version=str(row[5]),
            updated_at=str(row[6]),
        )

    def record_control_operation(
        self,
        team_id: str,
        objective_id: str,
        *,
        action: str,
        request_id: str,
        person_id: str,
        seen_version: str,
        updated_at: str,
    ) -> None:
        team = str(team_id or "").strip() or "default"
        p = self._dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""
                INSERT INTO objective_control_operations
                    (team_id, objective_id, action, request_id, person_id, seen_version, updated_at)
                VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT (team_id, objective_id) DO UPDATE SET
                    action = excluded.action,
                    request_id = excluded.request_id,
                    person_id = excluded.person_id,
                    seen_version = excluded.seen_version,
                    updated_at = excluded.updated_at
                """,
                (team, objective_id, action, request_id, person_id, seen_version, updated_at),
            )
            conn.commit()

    def _lock_scope_id(self) -> str:
        return f"objective_lifecycle:{self._dialect.name}:{getattr(self, '_db_path', '') or getattr(self, '_dsn', '')}"

    @contextlib.contextmanager
    def _reentrant_lock_guard(self, lock_key: str) -> Iterator[bool]:
        """Track per-thread re-entrancy so nested lock calls do not deadlock."""

        with reentrant_lock_guard(self._lock_scope_id(), lock_key) as (must_acquire, _slot):
            yield must_acquire

    @contextlib.contextmanager
    def objective_lifecycle_lock(
        self,
        team_id: str,
        objective_id: str,
        *,
        timeout_seconds: float = _DEFAULT_LIFECYCLE_LOCK_TIMEOUT_SECONDS,
        lease_seconds: float = _DEFAULT_LIFECYCLE_LOCK_LEASE_SECONDS,
    ) -> Iterator[None]:
        """Serialize multi-step Objective lifecycle changes across processes (Step 8 C04)."""

        raise NotImplementedError


class SqliteObjectiveRepository(SqliteRepositoryMixin, _RelationalObjectiveRepository):
    """SQLite lifecycle and database-specific operations."""

    @contextlib.contextmanager
    def objective_lifecycle_lock(
        self,
        team_id: str,
        objective_id: str,
        *,
        timeout_seconds: float = _DEFAULT_LIFECYCLE_LOCK_TIMEOUT_SECONDS,
        lease_seconds: float = _DEFAULT_LIFECYCLE_LOCK_LEASE_SECONDS,
    ) -> Iterator[None]:
        lock_key = _lifecycle_lock_token(team_id, objective_id)
        with self._reentrant_lock_guard(lock_key) as must_acquire:
            if not must_acquire:
                yield
                return
            lease = acquire_sqlite_lease(
                self._connect,
                table_name=_LIFECYCLE_LOCK_TABLE,
                lock_key=lock_key,
                owner_prefix="objlock",
                timeout_seconds=timeout_seconds,
                lease_seconds=lease_seconds,
                timeout_exc_cls=ObjectiveLifecycleLockTimeout,
                timeout_message=f"Timed out waiting for Objective lifecycle lock on {objective_id}.",
                poll_seconds=_LIFECYCLE_LOCK_POLL_SECONDS,
            )
            try:
                yield
            finally:
                release_sqlite_lease(
                    self._connect,
                    table_name=_LIFECYCLE_LOCK_TABLE,
                    lock_key=lease.lock_key,
                    owner_token=lease.owner_token,
                    logger=self._logger,
                    event_name="objective_lifecycle_lock_release_failed",
                )


class PostgresObjectiveRepository(PostgresRepositoryMixin, _RelationalObjectiveRepository):
    """Postgres implementation for durable objective persistence."""

    @contextlib.contextmanager
    def objective_lifecycle_lock(
        self,
        team_id: str,
        objective_id: str,
        *,
        timeout_seconds: float = _DEFAULT_LIFECYCLE_LOCK_TIMEOUT_SECONDS,
        lease_seconds: float = _DEFAULT_LIFECYCLE_LOCK_LEASE_SECONDS,
    ) -> Iterator[None]:
        _ = lease_seconds  # PostgreSQL releases session advisory locks automatically on disconnect.
        lock_key = _lifecycle_lock_token(team_id, objective_id)
        with self._reentrant_lock_guard(lock_key) as must_acquire:
            if not must_acquire:
                yield
                return
            # Session-level pg_try_advisory_lock must own a dedicated unpooled socket
            # so closing the lease connection ends the PostgreSQL session immediately (C59).
            pg_lease = acquire_pg_advisory_lease(
                lambda: connect_postgres(self._dsn, pooled=False),
                namespace=_LIFECYCLE_LOCK_NAMESPACE,
                lock_key=lock_key,
                owner_prefix="objlock",
                timeout_seconds=timeout_seconds,
                timeout_exc_cls=ObjectiveLifecycleLockTimeout,
                timeout_message=f"Timed out waiting for PostgreSQL Objective lifecycle lock on {objective_id}.",
                poll_seconds=_LIFECYCLE_LOCK_POLL_SECONDS,
            )
            try:
                yield
            finally:
                release_pg_advisory_lease(
                    pg_lease,
                    logger=self._logger,
                    event_name="objective_lifecycle_lock_release_failed",
                )


def create_objective_repository(
    storage_settings: StorageSettings,
    *,
    logger: Optional[logging.Logger] = None,
) -> ObjectiveRepository:
    return create_backend_repository(
        storage_settings,
        repository_name="ObjectiveRepository",
        sqlite_cls=SqliteObjectiveRepository,
        postgres_cls=PostgresObjectiveRepository,
        logger=logger,
    )


_TERMINAL_OBJECTIVE_STATUSES: frozenset[ObjectiveStatus] = frozenset(
    {
        ObjectiveStatus.SATISFIED,
        ObjectiveStatus.FAILED,
        ObjectiveStatus.CANCELLED,
        ObjectiveStatus.ABANDONED,
        ObjectiveStatus.DELETING,
        ObjectiveStatus.DELETED,
    }
)


def _objective_source_task_ids(objective: ObjectiveRecord) -> list[str]:
    """Collect task IDs whose offloaded outputs an Objective protects."""
    horizon = (
        objective.horizon.value
        if hasattr(objective.horizon, "value")
        else str(objective.horizon or "")
    )
    return objective_protected_task_ids(
        horizon=horizon,
        created_by_task_id=objective.created_by_task_id,
        promoted_from_task_id=objective.promoted_from_task_id,
        related_task_ids=objective.related_task_ids or (),
        recovery_task_ids=objective.recovery_task_ids or (),
    )


def _sync_objective_artifact_refs_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    record_id: str,
    objective: ObjectiveRecord,
) -> None:
    if objective.status in _TERMINAL_OBJECTIVE_STATUSES:
        release_artifact_references_for_targets_in_tx(
            conn,
            dialect,
            ref_kind=REF_KIND_OBJECTIVE,
            ref_ids=[record_id],
        )
        return
    paths = extract_artifact_paths_from_payload(objective.model_dump(mode="json"))
    task_ids = _objective_source_task_ids(objective)
    owner = str(objective.owner_canonical_user_id or "").strip()
    sync_artifact_references_for_target_in_tx(
        conn,
        dialect,
        storage_paths=paths,
        source_task_ids=task_ids,
        ref_kind=REF_KIND_OBJECTIVE,
        ref_id=record_id,
        team_id=str(objective.team_id or ""),
        owner_canonical_user_id=owner,
        team_shared_only=(not owner),
    )


def delete_objective_record_in_tx(conn: Any, dialect: SqlDialect, *, objective_record_id: str) -> int:
    """Delete one superseded ``objectives`` row by primary key inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here.
    Note: startup owner-scope reconciliation and orphaned-objective adoption
    call this without ``ObjectiveRepository.objective_lifecycle_lock``.
    """

    release_artifact_references_for_targets_in_tx(
        conn,
        dialect,
        ref_kind=REF_KIND_OBJECTIVE,
        ref_ids=[objective_record_id],
    )
    cur = conn.execute(
        f"DELETE FROM objectives WHERE objective_record_id={dialect.bind}",
        (objective_record_id,),
    )
    return int(cur.rowcount or 0)


def rebind_objective_owner_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    old_record_id: str,
    new_record_id: str,
    owner_agent_id: str,
    objective_data_json: str,
) -> int:
    """Rebind one ``objectives`` row to its durable owner key inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here.
    Note: startup owner-scope reconciliation and orphaned-objective adoption
    call this without ``ObjectiveRepository.objective_lifecycle_lock``.
    """

    bind = dialect.bind
    cur = conn.execute(
        f"UPDATE objectives SET objective_record_id={bind}, owner_agent_id={bind}, objective_data={bind} "
        f"WHERE objective_record_id={bind}",
        (new_record_id, owner_agent_id, objective_data_json, old_record_id),
    )
    updated = int(cur.rowcount or 0)
    if updated > 0:
        rebind_artifact_references_target_in_tx(
            conn,
            dialect,
            ref_kind=REF_KIND_OBJECTIVE,
            old_ref_id=old_record_id,
            new_ref_id=new_record_id,
        )
    return updated


def update_objective_manager_scope_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    objective_id: str,
    owner_agent_id: str,
    team_id: str,
    owner_named_agent_type: str,
) -> int:
    """Update manager scope columns on an adopted ``objectives`` row inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here.
    Note: orphaned-objective adoption calls this without
    ``ObjectiveRepository.objective_lifecycle_lock``.
    """

    bind = dialect.bind
    cur = conn.execute(
        f"""
        UPDATE objectives
        SET team_id={bind}, owner_named_agent_type={bind}
        WHERE objective_id={bind} AND owner_agent_id={bind}
        """,
        (team_id, owner_named_agent_type, objective_id, owner_agent_id),
    )
    return int(cur.rowcount or 0)
