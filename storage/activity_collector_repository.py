"""Backend-neutral repository boundary for curated TaskActivityEvent storage."""

from __future__ import annotations

from storage.sql_dialect import SQLITE, POSTGRES, SqlDialect

import json
import logging
import sqlite3
from dataclasses import dataclass
from typing import Any, List, Optional, Protocol, Sequence

from .backends import STORAGE_BACKEND_POSTGRES

from custom_messages.contracts.activity_v1 import TaskActivityEvent
from default_values import STORAGE_DEFAULTS

from .config import StorageSettings
from .postgres_connection import (
    PostgresConnection,
    connect_postgres,
    ensure_storage_parent_dir,
    redact_postgres_dsn,
    validate_postgres_connection,
)
from .retention_runner import (
    RetentionRuleContext,
    RetentionRuleHandler,
    RetentionRuleOutcome,
    run_batched_sql_delete,
    storage_dialect,
)
from .runtime import describe_storage_capabilities, require_repository_backend
from .schema_setup import begin_schema_setup
from .sqlite_connection import connect_sqlite
from .table_columns import ensure_column


_ACTIVITY_EVENT_COLUMNS: tuple[tuple[str, str], ...] = (
    ("activity_event_id", "TEXT"),
    ("created_at", "TEXT"),
    ("sequence", "INTEGER"),
    ("team_id", "TEXT"),
    ("manager_agent_id", "TEXT"),
    ("manager_name", "TEXT"),
    ("top_level_task_id", "TEXT"),
    ("task_id", "TEXT"),
    ("parent_task_id", "TEXT"),
    ("objective_id", "TEXT"),
    ("objective_title", "TEXT"),
    ("correlation_id", "TEXT"),
    ("conversation_id", "TEXT"),
    ("session_key", "TEXT"),
    ("agent_id", "TEXT"),
    ("agent_name", "TEXT"),
    ("named_agent_type", "TEXT"),
    ("activity_type", "TEXT"),
    ("stage", "TEXT"),
    ("summary", "TEXT"),
    ("detail", "TEXT"),
    ("user_visible", "INTEGER"),
    ("trace_id", "TEXT"),
    ("span_id", "TEXT"),
    ("details_json", "TEXT"),
    ("full_event_json", "TEXT"),
)


@dataclass(frozen=True)
class ActivityCollectorHealth:
    total_events: int
    distinct_teams: int
    latest_created_at: Optional[str]


class ActivityCollectorRepository(Protocol):
    def upsert_events(self, events: List[TaskActivityEvent]) -> int: ...

    def list_recent_events(
        self,
        *,
        limit: int = 200,
        team_id: Optional[str] = None,
        user_visible: Optional[bool] = None,
        top_level_task_id: Optional[str] = None,
        objective_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        exclude_activity_types: Optional[Sequence[str]] = None,
    ) -> List[TaskActivityEvent]: ...

    def find_latest_top_level_task_id(
        self,
        *,
        conversation_id: str,
        team_id: Optional[str] = None,
        created_after: Optional[str] = None,
    ) -> Optional[str]: ...

    def get_health(self) -> ActivityCollectorHealth: ...


_SELECT_EVENT_COLUMNS = (
    "activity_event_id, created_at, sequence, team_id, manager_agent_id, manager_name, "
    "top_level_task_id, task_id, parent_task_id, objective_id, objective_title, "
    "correlation_id, conversation_id, session_key, agent_id, agent_name, named_agent_type, "
    "activity_type, stage, summary, detail, user_visible, trace_id, span_id, "
    "details_json, full_event_json"
)


def _event_from_row(row: Any) -> TaskActivityEvent:
    """Reconstruct ``TaskActivityEvent`` from columns + ``details_json``, reading legacy ``full_event_json`` too.

    Accepts any integer-indexed row (``tuple``, ``sqlite3.Row``, or PostgreSQL
    ``DatabaseRow``). Do NOT pass ``tuple(row)`` because ``DatabaseRow`` is a
    ``Mapping`` whose iterator yields column names rather than values (F1).
    """

    legacy_json = row[25]
    if isinstance(legacy_json, str) and legacy_json.strip():
        return TaskActivityEvent.model_validate_json(legacy_json)
    raw_details = row[24]
    details: dict[str, object] = {}
    if isinstance(raw_details, str) and raw_details.strip():
        parsed = json.loads(raw_details)
        if isinstance(parsed, dict):
            details = parsed
    return TaskActivityEvent.model_validate(
        {
            "activity_event_id": row[0],
            "created_at": row[1],
            "sequence": int(row[2] or 0) if isinstance(row[2], (int, str)) else 0,
            "team_id": row[3],
            "manager_agent_id": row[4],
            "manager_name": row[5],
            "top_level_task_id": row[6],
            "task_id": row[7],
            "parent_task_id": row[8],
            "objective_id": row[9],
            "objective_title": row[10],
            "correlation_id": row[11],
            "conversation_id": row[12],
            "session_key": row[13],
            "agent_id": row[14],
            "agent_name": row[15],
            "named_agent_type": row[16],
            "activity_type": row[17],
            "stage": row[18],
            "summary": row[19],
            "detail": row[20],
            "user_visible": bool(row[21]),
            "trace_id": row[22],
            "span_id": row[23],
            "details": details,
        }
    )


class _RelationalActivityCollectorRepository:
    _dialect: SqlDialect


    def list_recent_events(
        self,
        *,
        limit: int = 200,
        team_id: Optional[str] = None,
        user_visible: Optional[bool] = None,
        top_level_task_id: Optional[str] = None,
        objective_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        exclude_activity_types: Optional[Sequence[str]] = None,
    ) -> List[TaskActivityEvent]:
        query_parts = [f"SELECT {_SELECT_EVENT_COLUMNS} FROM activity_events WHERE 1=1"]
        params: list[object] = []
        if team_id:
            query_parts.append(f"AND team_id = {self._dialect.bind}")
            params.append(team_id)
        if user_visible is not None:
            query_parts.append(f"AND user_visible = {self._dialect.bind}")
            params.append(1 if user_visible else 0)
        if top_level_task_id:
            query_parts.append(f"AND top_level_task_id = {self._dialect.bind}")
            params.append(top_level_task_id)
        if objective_id:
            query_parts.append(f"AND objective_id = {self._dialect.bind}")
            params.append(objective_id)
        if agent_id:
            query_parts.append(f"AND agent_id = {self._dialect.bind}")
            params.append(agent_id)
        excluded = [str(value).strip() for value in (exclude_activity_types or ()) if str(value).strip()]
        if excluded:
            placeholders = ", ".join(self._dialect.bind for _ in excluded)
            query_parts.append(f"AND activity_type NOT IN ({placeholders})")
            params.extend(excluded)
        query_parts.append(f"ORDER BY created_at DESC, sequence DESC LIMIT {self._dialect.bind}")
        params.append(max(1, int(limit)))
        try:
            with self._connect() as conn:
                rows = conn.execute(" ".join(query_parts), params).fetchall()
            return [_event_from_row(row) for row in rows]
        except Exception as exc:
            self._logger.error("Failed to query activity events: %s", exc)
            return []

    def find_latest_top_level_task_id(
        self,
        *,
        conversation_id: str,
        team_id: Optional[str] = None,
        created_after: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve the newest root task id for ``conversation_id`` within a bounded time window."""

        normalized_conv = str(conversation_id or "").strip()
        if not normalized_conv:
            return None
        query_parts = [
            "SELECT top_level_task_id FROM activity_events",
            "WHERE top_level_task_id IS NOT NULL AND top_level_task_id != ''",
        ]
        params: list[object] = []
        if created_after:
            query_parts.append(f"AND created_at >= {self._dialect.bind}")
            params.append(created_after)
        if team_id:
            query_parts.append(f"AND team_id = {self._dialect.bind}")
            params.append(team_id)
        query_parts.append(f"AND conversation_id = {self._dialect.bind}")
        params.append(normalized_conv)
        query_parts.append("ORDER BY created_at DESC, sequence DESC LIMIT 1")
        try:
            with self._connect() as conn:
                row = conn.execute(" ".join(query_parts), params).fetchone()
            if not row or not row[0]:
                return None
            return str(row[0]).strip() or None
        except Exception as exc:
            self._logger.error("Failed to resolve latest top_level_task_id for conversation: %s", exc)
            return None

    def get_health(self) -> ActivityCollectorHealth:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS total_events,
                           COUNT(DISTINCT COALESCE(team_id, '')) AS distinct_teams,
                           MAX(created_at) AS latest_created_at
                    FROM activity_events
                    """
                ).fetchone()
            return ActivityCollectorHealth(
                total_events=int(row[0] or 0),
                distinct_teams=int(row[1] or 0),
                latest_created_at=row[2],
            )
        except Exception as exc:
            self._logger.error("Failed to read collector health: %s", exc)
            return ActivityCollectorHealth(total_events=0, distinct_teams=0, latest_created_at=None)


class SqliteActivityCollectorRepository(_RelationalActivityCollectorRepository):
    """SQLite lifecycle and database-specific operations."""

    _dialect = SQLITE

    def __init__(self, db_path: str, logger: Optional[logging.Logger] = None) -> None:
        self._db_path = db_path
        self._logger = logger or logging.getLogger(__name__)
        self._init_schema()


    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self._db_path, logger=self._logger)


    def _ensure_activity_event_columns(self, conn: sqlite3.Connection) -> None:
        for column_name, column_type in _ACTIVITY_EVENT_COLUMNS:
            ensure_column(conn, "activity_events", column_name, column_type, logger=self._logger)


    def _init_schema(self) -> None:
        try:
            ensure_storage_parent_dir(self._db_path)
            with self._connect() as conn:
                begin_schema_setup(conn, __name__)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS activity_events (
                        activity_event_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        sequence INTEGER NOT NULL,
                        team_id TEXT,
                        manager_agent_id TEXT,
                        manager_name TEXT,
                        top_level_task_id TEXT,
                        task_id TEXT,
                        parent_task_id TEXT,
                        objective_id TEXT,
                        objective_title TEXT,
                        correlation_id TEXT,
                        conversation_id TEXT,
                        session_key TEXT,
                        agent_id TEXT,
                        agent_name TEXT,
                        named_agent_type TEXT,
                        activity_type TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        detail TEXT,
                        user_visible INTEGER NOT NULL,
                        trace_id TEXT,
                        span_id TEXT,
                        details_json TEXT NOT NULL,
                        full_event_json TEXT NOT NULL
                    )
                    """
                )
                self._ensure_activity_event_columns(conn)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_activity_events_created_at ON activity_events(created_at DESC)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_activity_events_team_id ON activity_events(team_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_activity_events_top_level_task_id ON activity_events(top_level_task_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_activity_events_objective_id ON activity_events(objective_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_activity_events_agent_id ON activity_events(agent_id)"
                )
                conn.commit()
        except Exception as exc:
            self._logger.error("Failed to initialize SQLite activity collector repository: %s", exc)
            raise


    def upsert_events(self, events: List[TaskActivityEvent]) -> int:
        if not events:
            return 0
        inserted = 0
        try:
            with self._connect() as conn:
                for event in events:
                    cursor = conn.execute(
                        f"""
                        INSERT OR IGNORE INTO activity_events (
                            activity_event_id, created_at, sequence, team_id, manager_agent_id, manager_name,
                            top_level_task_id, task_id, parent_task_id, objective_id, objective_title,
                            correlation_id, conversation_id,
                            session_key, agent_id, agent_name, named_agent_type, activity_type, stage,
                            summary, detail, user_visible, trace_id, span_id, details_json, full_event_json
                        ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                        """,
                        (
                            event.activity_event_id,
                            event.created_at,
                            event.sequence,
                            event.team_id,
                            event.manager_agent_id,
                            event.manager_name,
                            event.top_level_task_id,
                            event.task_id,
                            event.parent_task_id,
                            event.objective_id,
                            event.objective_title,
                            event.correlation_id,
                            event.conversation_id,
                            event.session_key,
                            event.agent_id,
                            event.agent_name,
                            event.named_agent_type,
                            event.activity_type.value,
                            event.stage.value,
                            event.summary,
                            event.detail,
                            1 if event.user_visible else 0,
                            event.trace_id,
                            event.span_id,
                            json.dumps(event.details or {}),
                            # Stop duplicating the entire event JSON: all scalar fields live in
                            # dedicated columns + details_json (full_event_json stays TEXT NOT NULL
                            # for zero-DDL 0.9 upgrade compatibility).
                            "",
                        ),
                    )
                    if cursor.rowcount > 0:
                        inserted += 1
                conn.commit()
        except Exception as exc:
            self._logger.error("Failed to persist activity events: %s", exc)
            raise
        return inserted


class PostgresActivityCollectorRepository(_RelationalActivityCollectorRepository):
    _dialect = POSTGRES

    def __init__(self, dsn: str, logger: Optional[logging.Logger] = None) -> None:
        self._dsn = dsn
        self._logger = logger or logging.getLogger(__name__)
        validate_postgres_connection(dsn)
        self._init_schema()

    def _connect(self) -> PostgresConnection:
        return connect_postgres(self._dsn)

    def _ensure_activity_event_columns(self, conn: PostgresConnection) -> None:
        for column_name, column_type in _ACTIVITY_EVENT_COLUMNS:
            ensure_column(conn, "activity_events", column_name, column_type, logger=self._logger)

    def _init_schema(self) -> None:
        storage_target = redact_postgres_dsn(self._dsn)
        try:
            with self._connect() as conn:
                begin_schema_setup(conn, __name__)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS activity_events (
                        activity_event_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        sequence INTEGER NOT NULL,
                        team_id TEXT,
                        manager_agent_id TEXT,
                        manager_name TEXT,
                        top_level_task_id TEXT,
                        task_id TEXT,
                        parent_task_id TEXT,
                        objective_id TEXT,
                        objective_title TEXT,
                        correlation_id TEXT,
                        conversation_id TEXT,
                        session_key TEXT,
                        agent_id TEXT,
                        agent_name TEXT,
                        named_agent_type TEXT,
                        activity_type TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        detail TEXT,
                        user_visible INTEGER NOT NULL,
                        trace_id TEXT,
                        span_id TEXT,
                        details_json TEXT NOT NULL,
                        full_event_json TEXT NOT NULL
                    )
                    """
                )
                self._ensure_activity_event_columns(conn)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_activity_events_created_at ON activity_events(created_at DESC)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_activity_events_team_id ON activity_events(team_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_activity_events_top_level_task_id ON activity_events(top_level_task_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_activity_events_objective_id ON activity_events(objective_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_activity_events_agent_id ON activity_events(agent_id)"
                )
                conn.commit()
            self._logger.info("Postgres activity collector repository initialized at %s", storage_target)
        except Exception as exc:
            self._logger.error("Failed to initialize Postgres activity collector repository: %s", exc)
            raise

    def upsert_events(self, events: List[TaskActivityEvent]) -> int:
        if not events:
            return 0
        inserted = 0
        try:
            with self._connect() as conn:
                for event in events:
                    cursor = conn.execute(
                        f"""
                        INSERT INTO activity_events (
                            activity_event_id, created_at, sequence, team_id, manager_agent_id, manager_name,
                            top_level_task_id, task_id, parent_task_id, objective_id, objective_title,
                            correlation_id, conversation_id,
                            session_key, agent_id, agent_name, named_agent_type, activity_type, stage,
                            summary, detail, user_visible, trace_id, span_id, details_json, full_event_json
                        ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                        ON CONFLICT (activity_event_id) DO NOTHING
                        """,
                        (
                            event.activity_event_id,
                            event.created_at,
                            event.sequence,
                            event.team_id,
                            event.manager_agent_id,
                            event.manager_name,
                            event.top_level_task_id,
                            event.task_id,
                            event.parent_task_id,
                            event.objective_id,
                            event.objective_title,
                            event.correlation_id,
                            event.conversation_id,
                            event.session_key,
                            event.agent_id,
                            event.agent_name,
                            event.named_agent_type,
                            event.activity_type.value,
                            event.stage.value,
                            event.summary,
                            event.detail,
                            1 if event.user_visible else 0,
                            event.trace_id,
                            event.span_id,
                            json.dumps(event.details or {}),
                            # Stop duplicating the entire event JSON: all scalar fields live in
                            # dedicated columns + details_json (full_event_json stays TEXT NOT NULL
                            # for zero-DDL 0.9 upgrade compatibility).
                            "",
                        ),
                    )
                    if cursor.rowcount > 0:
                        inserted += 1
                conn.commit()
        except Exception as exc:
            self._logger.error("Failed to persist activity events: %s", exc)
            raise
        return inserted


def create_activity_collector_repository(
    storage_settings: StorageSettings,
    *,
    logger: Optional[logging.Logger] = None,
) -> ActivityCollectorRepository:
    capabilities = describe_storage_capabilities(storage_settings)
    require_repository_backend(
        storage_settings,
        repository_name="ActivityCollectorRepository",
        capability_supported=capabilities.supports_runtime_repositories,
    )
    if storage_settings.backend == STORAGE_BACKEND_POSTGRES:
        return PostgresActivityCollectorRepository(storage_settings.postgres_dsn or "", logger=logger)
    return SqliteActivityCollectorRepository(
        storage_settings.sqlite_path or STORAGE_DEFAULTS.activity_collector_db_path.value,
        logger=logger,
    )


def build_activity_collector_retention_handlers(
    settings: StorageSettings,
) -> dict[str, RetentionRuleHandler]:
    """Return retention rule handlers for the activity collector database."""

    def _prune_activity_events(ctx: RetentionRuleContext) -> RetentionRuleOutcome:
        p = storage_dialect(settings).bind
        return run_batched_sql_delete(
            settings,
            ctx=ctx,
            pk_columns=("activity_event_id",),
            where_sql=f"created_at < {p}",
            params=(ctx.cutoff_iso,),
        )

    return {"activity_events": _prune_activity_events}
