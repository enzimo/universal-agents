"""Backend-neutral repository boundary for durable plan persistence."""

from __future__ import annotations

from storage.sql_dialect import SqlDialect

import logging
import sqlite3
from dataclasses import dataclass
from typing import Any, List, Optional, Protocol

from custom_messages.records.plans import PlanRecord

from .artifact_repository import (
    REF_KIND_PLAN,
    extract_artifact_paths_from_payload,
    rebind_artifact_references_target_in_tx,
    release_artifact_references_for_targets_in_tx,
    sync_artifact_references_for_target_in_tx,
)
from .config import StorageSettings
from .postgres_connection import (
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
class PlanListRecord:
    plan_id: str
    owner_agent_id: Optional[str]
    owner_agent_name: Optional[str]
    team_id: Optional[str]
    owner_named_agent_type: Optional[str]
    root_task_id: Optional[str]
    root_conversation_id: Optional[str]
    objective_id: Optional[str]
    objective_title: Optional[str]
    status: str
    created_at: Optional[str]
    updated_at: Optional[str]


class PlanRepository(Protocol):
    def save_plan(self, plan: PlanRecord) -> None: ...

    def get_plan(
        self,
        plan_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[PlanRecord]: ...

    def get_plan_by_root_task(
        self,
        root_task_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[PlanRecord]: ...

    def get_plan_by_task(
        self,
        task_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[PlanRecord]: ...

    def list_plans(
        self,
        *,
        limit: int,
        owner_agent_id: str,
    ) -> List[PlanListRecord]: ...


class _RelationalPlanRepository:
    """Shared record operations for durable plan persistence."""

    _dialect: SqlDialect


    @staticmethod
    def _plan_record_id(plan: PlanRecord) -> str:
        owner_scope = plan.owner_agent_id or "unknown_agent"
        return f"{owner_scope}::{plan.plan_id}"

    @staticmethod
    def _require_owner_agent_id(owner_agent_id: Optional[str]) -> str:
        if not owner_agent_id:
            raise ValueError("PlanRepository access requires owner_agent_id.")
        return owner_agent_id

    def _init_schema(self) -> None:
        backend_name = self._dialect.name
        storage_target = redact_postgres_dsn(self._dsn) if backend_name == "Postgres" else self._db_path
        try:
            ensure_storage_parent_dir(self._db_path)
            with self._connect() as conn:
                self._create_schema(conn)
                conn.commit()
            self._logger.info(f"{backend_name} plan repository initialized at {storage_target}")
        except Exception as exc:
            self._logger.error(f"Failed to initialize {backend_name} plan repository: {exc}")
            raise

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        begin_schema_setup(conn, __name__)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS plans (
                plan_record_id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL,
                owner_agent_id TEXT,
                owner_agent_name TEXT,
                team_id TEXT,
                owner_named_agent_type TEXT,
                root_task_id TEXT,
                root_conversation_id TEXT,
                objective_id TEXT,
                objective_title TEXT,
                status TEXT,
                plan_data TEXT NOT NULL,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        ensure_column(conn, "plans", "team_id", "TEXT", logger=self._logger)
        ensure_column(conn, "plans", "owner_named_agent_type", "TEXT", logger=self._logger)
        ensure_column(conn, "plans", "root_conversation_id", "TEXT", logger=self._logger)
        ensure_column(conn, "plans", "objective_id", "TEXT", logger=self._logger)
        ensure_column(conn, "plans", "objective_title", "TEXT", logger=self._logger)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_plans_plan_id ON plans(plan_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_plans_root_task ON plans(root_task_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_plans_objective_id ON plans(objective_id)")
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_plans_owner
            ON plans(owner_agent_id, updated_at DESC)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_plans_team_type
            ON plans(team_id, owner_named_agent_type, updated_at DESC)
            """
        )


    def save_plan(self, plan: PlanRecord) -> None:
        record_id = self._plan_record_id(plan)
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO plans
                    (
                        plan_record_id, plan_id, owner_agent_id, owner_agent_name,
                        team_id, owner_named_agent_type, root_task_id,
                        root_conversation_id, objective_id, objective_title,
                        status, plan_data, created_at, updated_at
                    )
                VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT(plan_record_id) DO UPDATE SET
                    owner_agent_id = excluded.owner_agent_id,
                    owner_agent_name = excluded.owner_agent_name,
                    team_id = excluded.team_id,
                    owner_named_agent_type = excluded.owner_named_agent_type,
                    root_task_id = excluded.root_task_id,
                    root_conversation_id = excluded.root_conversation_id,
                    objective_id = excluded.objective_id,
                    objective_title = excluded.objective_title,
                    status = excluded.status,
                    plan_data = excluded.plan_data,
                    updated_at = excluded.updated_at
                """,
                (
                    record_id,
                    plan.plan_id,
                    plan.owner_agent_id,
                    plan.owner_agent_name,
                    plan.team_id,
                    plan.owner_named_agent_type,
                    plan.root_task_id,
                    plan.root_conversation_id,
                    plan.objective_id,
                    plan.objective_title,
                    plan.status.value,
                    plan.model_dump_json(),
                    plan.created_at,
                    plan.updated_at,
                ),
            )
            if str(plan.status.value or "").strip().lower() in {"completed", "failed", "cancelled", "abandoned"}:
                release_artifact_references_for_targets_in_tx(
                    conn,
                    self._dialect,
                    ref_kind=REF_KIND_PLAN,
                    ref_ids=[record_id],
                )
            else:
                paths = extract_artifact_paths_from_payload(plan.model_dump(mode="json"))
                task_ids = _plan_source_task_ids(plan)
                sync_artifact_references_for_target_in_tx(
                    conn,
                    self._dialect,
                    storage_paths=paths,
                    source_task_ids=task_ids,
                    ref_kind=REF_KIND_PLAN,
                    ref_id=record_id,
                    team_id=str(plan.team_id or ""),
                )
            conn.commit()

    def get_plan(
        self,
        plan_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[PlanRecord]:
        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT plan_data
                FROM plans
                WHERE plan_id = {self._dialect.bind} AND owner_agent_id = {self._dialect.bind}
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (plan_id, owner_agent_id),
            ).fetchone()
        if not row:
            return None
        return PlanRecord.model_validate_json(row[0])

    def get_plan_by_root_task(
        self,
        root_task_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[PlanRecord]:
        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT plan_data
                FROM plans
                WHERE root_task_id = {self._dialect.bind} AND owner_agent_id = {self._dialect.bind}
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (root_task_id, owner_agent_id),
            ).fetchone()
        if not row:
            return None
        return PlanRecord.model_validate_json(row[0])

    def get_plan_by_task(
        self,
        task_id: str,
        *,
        owner_agent_id: str,
    ) -> Optional[PlanRecord]:
        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT plan_data
                FROM plans
                WHERE owner_agent_id = {self._dialect.bind}
                  AND (root_task_id = {self._dialect.bind} OR plan_data LIKE {self._dialect.bind})
                ORDER BY updated_at DESC
                """,
                (owner_agent_id, task_id, f'%"{task_id}"%'),
            ).fetchall()
        for row in rows:
            plan = PlanRecord.model_validate_json(row[0])
            if task_id == plan.root_task_id or task_id in plan.related_task_ids or task_id in plan.recovery_task_ids:
                return plan
        return None

    def list_plans(
        self,
        *,
        limit: int,
        owner_agent_id: str,
    ) -> List[PlanListRecord]:
        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        safe_limit = max(1, min(limit, 100))
        params: List[object] = [owner_agent_id]
        query = f"""
            SELECT plan_id, owner_agent_id, owner_agent_name, team_id,
                   owner_named_agent_type, root_task_id, root_conversation_id,
                   objective_id, objective_title, status, created_at, updated_at
            FROM plans
            WHERE owner_agent_id = {self._dialect.bind}
        """
        query += f" ORDER BY updated_at DESC LIMIT {self._dialect.bind}"
        params.append(safe_limit)

        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()

        return [
            PlanListRecord(
                plan_id=row[0],
                owner_agent_id=row[1],
                owner_agent_name=row[2],
                team_id=row[3],
                owner_named_agent_type=row[4],
                root_task_id=row[5],
                root_conversation_id=row[6],
                objective_id=row[7],
                objective_title=row[8],
                status=row[9],
                created_at=row[10],
                updated_at=row[11],
            )
            for row in rows
        ]


class SqlitePlanRepository(SqliteRepositoryMixin, _RelationalPlanRepository):
    """SQLite lifecycle and database-specific operations."""


class PostgresPlanRepository(PostgresRepositoryMixin, _RelationalPlanRepository):
    """Postgres implementation for durable plan persistence."""


def create_plan_repository(
    storage_settings: StorageSettings,
    *,
    logger: Optional[logging.Logger] = None,
) -> PlanRepository:
    return create_backend_repository(
        storage_settings,
        repository_name="PlanRepository",
        sqlite_cls=SqlitePlanRepository,
        postgres_cls=PostgresPlanRepository,
        logger=logger,
    )


def _plan_source_task_ids(plan: PlanRecord) -> list[str]:
    """Collect every task ID associated with a Plan so its offloaded outputs stay protected."""
    ids: list[str] = []
    seen: set[str] = set()

    def _add(raw: Optional[str]) -> None:
        clean = str(raw or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            ids.append(clean)

    _add(plan.root_task_id)
    _add(plan.active_execution_task_id)
    _add(getattr(plan, "source_task_id", None))
    for tid in plan.related_task_ids or ():
        _add(tid)
    for tid in plan.recovery_task_ids or ():
        _add(tid)
    for step in getattr(plan, "plan_steps", None) or ():
        _add(getattr(step, "task_id", None))
        _add(getattr(step, "related_task_id", None))
        _add(getattr(step, "recovery_task_id", None))
        _add(getattr(step, "current_step_task_id", None))
        for stid in getattr(step, "step_task_ids", None) or ():
            _add(stid)
    return ids


def delete_plan_record_in_tx(conn: Any, dialect: SqlDialect, *, plan_record_id: str) -> int:
    """Delete one superseded ``plans`` row by primary key inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here.
    Note: startup owner-scope reconciliation and orphaned-objective adoption
    call this without ``ObjectiveRepository.objective_lifecycle_lock``.
    """

    release_artifact_references_for_targets_in_tx(
        conn,
        dialect,
        ref_kind=REF_KIND_PLAN,
        ref_ids=[plan_record_id],
    )
    cur = conn.execute(
        f"DELETE FROM plans WHERE plan_record_id={dialect.bind}",
        (plan_record_id,),
    )
    return int(cur.rowcount or 0)


def rebind_plan_owner_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    old_record_id: str,
    new_record_id: str,
    owner_agent_id: str,
    plan_data_json: str,
) -> int:
    """Rebind one ``plans`` row to its durable owner key inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here.
    Note: startup owner-scope reconciliation and orphaned-objective adoption
    call this without ``ObjectiveRepository.objective_lifecycle_lock``.
    """

    bind = dialect.bind
    cur = conn.execute(
        f"UPDATE plans SET plan_record_id={bind}, owner_agent_id={bind}, plan_data={bind} "
        f"WHERE plan_record_id={bind}",
        (new_record_id, owner_agent_id, plan_data_json, old_record_id),
    )
    updated = int(cur.rowcount or 0)
    if updated > 0:
        rebind_artifact_references_target_in_tx(
            conn,
            dialect,
            ref_kind=REF_KIND_PLAN,
            old_ref_id=old_record_id,
            new_ref_id=new_record_id,
        )
    return updated


def update_plan_manager_scope_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    objective_id: str,
    owner_agent_id: str,
    team_id: str,
    owner_named_agent_type: str,
) -> int:
    """Update manager scope columns on adopted ``plans`` rows inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here.
    Note: orphaned-objective adoption calls this without
    ``ObjectiveRepository.objective_lifecycle_lock``.
    """

    bind = dialect.bind
    cur = conn.execute(
        f"""
        UPDATE plans
        SET team_id={bind}, owner_named_agent_type={bind}
        WHERE objective_id={bind} AND owner_agent_id={bind}
        """,
        (team_id, owner_named_agent_type, objective_id, owner_agent_id),
    )
    return int(cur.rowcount or 0)
