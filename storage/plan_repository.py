"""Backend-neutral repository boundary for durable plan persistence."""

from __future__ import annotations

from storage.sql_dialect import SqlDialect, table_exists

import logging
import sqlite3
from dataclasses import dataclass
from typing import Any, List, Optional, Protocol

from custom_messages.records.plans import PlanRecord

from .artifact_repository import (
    REF_KIND_PLAN,
    extract_artifact_paths_from_payload,
    plan_protected_task_ids_from_dict,
    rebind_artifact_references_target_in_tx,
    release_artifact_references_for_targets_in_tx,
    resolve_plan_owner_in_tx,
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

    def list_active_plans_for_person(
        self,
        *,
        limit: int,
        owner_agent_id: str,
        person_id: str,
    ) -> List[PlanListRecord]: ...


def get_plan_in_tx(
    conn: Any,
    dialect: SqlDialect,
    plan_id: str,
    *,
    owner_agent_id: str,
    for_update: bool = False,
) -> Optional[PlanRecord]:
    """Read one Plan row inside an existing repository transaction (optional Postgres row lock)."""

    if not owner_agent_id:
        raise ValueError("PlanRepository access requires owner_agent_id.")
    lock = " FOR UPDATE" if for_update and dialect.name == "Postgres" else ""
    row = conn.execute(
        f"""
        SELECT plan_data
        FROM plans
        WHERE plan_id = {dialect.bind} AND owner_agent_id = {dialect.bind}
        ORDER BY updated_at DESC
        LIMIT 1{lock}
        """,
        (plan_id, owner_agent_id),
    ).fetchone()
    if not row:
        return None
    return PlanRecord.model_validate_json(row[0])


def save_plan_in_tx(conn: Any, dialect: SqlDialect, plan: PlanRecord) -> PlanRecord:
    """Persist one Plan row and synchronize its artifact references inside an existing transaction."""

    plan = PlanRecord.model_validate(plan.model_dump(mode="python"))
    owner_scope = plan.owner_agent_id or "unknown_agent"
    record_id = f"{owner_scope}::{plan.plan_id}"
    conn.execute(
        f"""
        INSERT INTO plans
            (
                plan_record_id, plan_id, owner_agent_id, owner_agent_name,
                team_id, owner_named_agent_type, root_task_id,
                root_conversation_id, objective_id, objective_title,
                status, plan_data, created_at, updated_at
            )
        VALUES ({dialect.bind}, {dialect.bind}, {dialect.bind}, {dialect.bind}, {dialect.bind}, {dialect.bind}, {dialect.bind}, {dialect.bind}, {dialect.bind}, {dialect.bind}, {dialect.bind}, {dialect.bind}, {dialect.bind}, {dialect.bind})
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
            dialect,
            ref_kind=REF_KIND_PLAN,
            ref_ids=[record_id],
        )
    else:
        plan_payload = plan.model_dump(mode="json")
        paths = extract_artifact_paths_from_payload(plan_payload)
        task_ids = plan_protected_task_ids_from_dict(plan_payload)
        plan_owner = resolve_plan_owner_in_tx(
            conn,
            dialect,
            objective_id=plan.objective_id,
            root_conversation_id=plan.root_conversation_id,
        )
        sync_artifact_references_for_target_in_tx(
            conn,
            dialect,
            storage_paths=paths,
            source_task_ids=task_ids,
            ref_kind=REF_KIND_PLAN,
            ref_id=record_id,
            team_id=str(plan.team_id or ""),
            owner_canonical_user_id=plan_owner,
            team_shared_only=(not plan_owner),
        )
    return plan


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
        with self._connect() as conn:
            save_plan_in_tx(conn, self._dialect, plan)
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

    def list_active_plans_for_person(
        self,
        *,
        limit: int,
        owner_agent_id: str,
        person_id: str,
    ) -> List[PlanListRecord]:
        """List active plans visible to one verified person, filtered and bounded in SQL.

        Effective plan owner matches ``resolve_plan_owner_in_tx``: linked Objective's
        ``owner_canonical_user_id`` when non-empty, else linked root conversation's
        ``owner_canonical_user_id``, else ownerless team work.
        """
        owner_agent_id = self._require_owner_agent_id(owner_agent_id)
        clean_person = str(person_id or "").strip()
        if not clean_person:
            return []
        safe_limit = max(1, min(int(limit or 10), 100))
        b = self._dialect.bind
        with self._connect() as conn:
            has_objectives = table_exists(conn, self._dialect, "objectives")
            has_threads = table_exists(conn, self._dialect, "conversation_threads")
            if has_objectives:
                obj_owner_expr = (
                    "NULLIF(TRIM(COALESCE("
                    "(SELECT o.owner_canonical_user_id FROM objectives o "
                    "WHERE o.objective_id = p.objective_id "
                    "AND COALESCE(TRIM(o.owner_canonical_user_id), '') != '' "
                    "ORDER BY o.updated_at DESC LIMIT 1), ''"
                    ")), '')"
                )
            else:
                obj_owner_expr = "NULL"
            if has_threads:
                conv_owner_expr = (
                    "NULLIF(TRIM(COALESCE("
                    "(SELECT ct.owner_canonical_user_id FROM conversation_threads ct "
                    "WHERE ct.conversation_id = p.root_conversation_id LIMIT 1), ''"
                    ")), '')"
                )
            else:
                conv_owner_expr = "NULL"

            extra_guards: list[str] = []
            if not has_objectives:
                extra_guards.append("COALESCE(TRIM(p.objective_id), '') = ''")
            if not has_threads:
                extra_guards.append("COALESCE(TRIM(p.root_conversation_id), '') = ''")
            extra_sql = (" AND " + " AND ".join(extra_guards)) if extra_guards else ""

            effective_owner = f"COALESCE({obj_owner_expr}, {conv_owner_expr}, '')"
            if has_threads:
                unowned_team_guard = (
                    f"({effective_owner} = '' AND ("
                    "COALESCE(TRIM(p.root_conversation_id), '') = '' "
                    "OR EXISTS ("
                    "SELECT 1 FROM conversation_threads ct "
                    "WHERE ct.conversation_id = p.root_conversation_id "
                    "AND COALESCE(TRIM(ct.owner_canonical_user_id), '') = ''"
                    ")))"
                )
            else:
                unowned_team_guard = f"({effective_owner} = '' AND COALESCE(TRIM(p.root_conversation_id), '') = '')"
            rows = conn.execute(
                f"""
                SELECT p.plan_id, p.owner_agent_id, p.owner_agent_name, p.team_id,
                       p.owner_named_agent_type, p.root_task_id, p.root_conversation_id,
                       p.objective_id, p.objective_title, p.status, p.created_at, p.updated_at
                FROM plans p
                WHERE p.owner_agent_id = {b}
                  AND LOWER(COALESCE(p.status, '')) NOT IN ('completed', 'failed', 'cancelled', 'abandoned')
                  AND ({unowned_team_guard} OR {effective_owner} = {b}){extra_sql}
                ORDER BY p.updated_at DESC, p.plan_id ASC
                LIMIT {b}
                """,
                (owner_agent_id, clean_person, safe_limit),
            ).fetchall()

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
