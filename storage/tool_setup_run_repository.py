"""The stored state of ``set_up_tools`` runs on SQLite or PostgreSQL.

One row per run (``custom_messages.records.tool_setup_runs.ToolSetupRunV1``), in the
manager's database next to the task it pauses, so a run survives restarts
of the agent and of the gateway: setup results and access decisions that
arrive later still find it. A compare-and-swap version fences concurrent
updates (two results arriving together). Rows hold states and ids only,
never credentials or page addresses.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from pydantic import ValidationError

from custom_messages.records.tool_setup_runs import (
    RUN_STOPPED,
    RUN_WAITING,
    TASK_ENDED_STOP_REASON,
    ToolSetupRunV1,
)
from custom_messages.contracts.access_workflow_v2 import utc_now
from storage.config import StorageSettings
from storage.postgres_connection import connect_postgres, ensure_storage_parent_dir
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SQLITE
from storage.sqlite_connection import connect_sqlite

RUN_TABLE = "tool_setup_runs"


class ToolSetupRunConflict(RuntimeError):
    """The run changed since it was read."""


class UnreadableToolSetupRunError(ValueError):
    """A stored tool setup run cannot be validated against the current schema (e.g. from an older version)."""

    def __init__(self, message: str, *, run_id: str | None = None, task_id: str | None = None) -> None:
        super().__init__(message)
        self.run_id = run_id
        self.task_id = task_id


def _parse_row(payload_json: str, *, run_id: str | None = None, task_id: str | None = None) -> ToolSetupRunV1:
    try:
        return ToolSetupRunV1.model_validate_json(payload_json)
    except ValidationError as exc:
        raise UnreadableToolSetupRunError(
            f"Stored tool setup run {run_id or '<unknown>'} cannot be validated.",
            run_id=run_id,
            task_id=task_id,
        ) from exc


class ToolSetupRunRepository:
    def __init__(self, settings: StorageSettings) -> None:
        self.settings = settings
        self.dialect = POSTGRES if settings.postgres_dsn else SQLITE
        if not settings.postgres_dsn and not settings.sqlite_path:
            raise ValueError("Tool setup runs need SQLite or PostgreSQL.")
        ensure_storage_parent_dir(settings.sqlite_path)
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            conn.execute(f"""CREATE TABLE IF NOT EXISTS {RUN_TABLE} (
                run_id TEXT PRIMARY KEY,
                team_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                status TEXT NOT NULL,
                version INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )""")
            conn.execute(f"CREATE INDEX IF NOT EXISTS tool_setup_runs_task ON {RUN_TABLE}(team_id, task_id)")
            conn.execute(f"CREATE INDEX IF NOT EXISTS tool_setup_runs_status ON {RUN_TABLE}(team_id, status)")
            conn.commit()

    def _connect(self) -> Any:
        if self.settings.postgres_dsn:
            return connect_postgres(self.settings.postgres_dsn)
        return connect_sqlite(str(self.settings.sqlite_path), row_factory=sqlite3.Row)

    def get(self, run_id: str) -> ToolSetupRunV1 | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT task_id, payload_json FROM {RUN_TABLE} WHERE run_id={self.dialect.bind}", (run_id,)
            ).fetchone()
        if not row:
            return None
        return _parse_row(row[1], run_id=run_id, task_id=str(row[0] or "") or None)

    def for_task(self, *, team_id: str, task_id: str) -> list[ToolSetupRunV1]:
        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT run_id, payload_json FROM {RUN_TABLE} WHERE team_id={p} AND task_id={p} ORDER BY updated_at",
                (team_id, task_id),
            ).fetchall()
        return [_parse_row(row[1], run_id=str(row[0] or "") or None, task_id=task_id) for row in rows]

    def for_task_partitioned(
        self, *, team_id: str, task_id: str
    ) -> tuple[list[ToolSetupRunV1], list[UnreadableToolSetupRunError]]:
        """Return ``(readable_runs, unreadable_errors)`` for ``task_id``; database errors propagate."""

        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT run_id, payload_json FROM {RUN_TABLE} WHERE team_id={p} AND task_id={p} ORDER BY updated_at",
                (team_id, task_id),
            ).fetchall()
        readable: list[ToolSetupRunV1] = []
        unreadable: list[UnreadableToolSetupRunError] = []
        for row in rows:
            row_run_id = str(row[0] or "") or None
            try:
                readable.append(_parse_row(row[1], run_id=row_run_id, task_id=task_id))
            except UnreadableToolSetupRunError as exc:
                unreadable.append(exc)
        return readable, unreadable

    def list_waiting(self, *, team_id: str) -> list[ToolSetupRunV1]:
        """Return every readable ``RUN_WAITING`` setup run for ``team_id``."""

        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT run_id, task_id, payload_json FROM {RUN_TABLE} WHERE team_id={p} AND status={p} ORDER BY updated_at",
                (team_id, RUN_WAITING),
            ).fetchall()
        return [
            _parse_row(row[2], run_id=str(row[0] or "") or None, task_id=str(row[1] or "") or None)
            for row in rows
        ]

    def list_waiting_partitioned(
        self, *, team_id: str
    ) -> tuple[list[ToolSetupRunV1], list[UnreadableToolSetupRunError]]:
        """Return ``(readable_waiting_runs, unreadable_errors)`` for ``team_id``; database errors propagate."""

        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT run_id, task_id, payload_json FROM {RUN_TABLE} WHERE team_id={p} AND status={p} ORDER BY updated_at",
                (team_id, RUN_WAITING),
            ).fetchall()
        readable: list[ToolSetupRunV1] = []
        unreadable: list[UnreadableToolSetupRunError] = []
        for row in rows:
            row_run_id = str(row[0] or "") or None
            row_task_id = str(row[1] or "") or None
            try:
                readable.append(_parse_row(row[2], run_id=row_run_id, task_id=row_task_id))
            except UnreadableToolSetupRunError as exc:
                unreadable.append(exc)
        return readable, unreadable

    def create(self, run: ToolSetupRunV1) -> ToolSetupRunV1:
        """Store a new run; an existing run with the same id is returned unchanged."""

        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"INSERT INTO {RUN_TABLE} (run_id,team_id,task_id,status,version,updated_at,payload_json) "
                f"VALUES ({','.join([p] * 7)}) ON CONFLICT DO NOTHING",
                (
                    run.run_id,
                    run.team_id,
                    run.task_id,
                    run.status,
                    run.version,
                    run.updated_at_utc.isoformat(),
                    run.model_dump_json(),
                ),
            )
            row = conn.execute(f"SELECT payload_json FROM {RUN_TABLE} WHERE run_id={p}", (run.run_id,)).fetchone()
            conn.commit()
        return _parse_row(row[0], run_id=run.run_id, task_id=run.task_id)

    def save(self, run: ToolSetupRunV1) -> ToolSetupRunV1:
        """Store a changed run over the version it was read at; raises ``ToolSetupRunConflict``."""

        changed = run.model_copy(update={"version": run.version + 1, "updated_at_utc": utc_now()})
        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            result = conn.execute(
                f"UPDATE {RUN_TABLE} SET status={p},version={p},updated_at={p},payload_json={p} "
                f"WHERE run_id={p} AND version={p}",
                (
                    changed.status,
                    changed.version,
                    changed.updated_at_utc.isoformat(),
                    changed.model_dump_json(),
                    run.run_id,
                    run.version,
                ),
            )
            if result.rowcount != 1:
                raise ToolSetupRunConflict("The tool setup run changed; read it again.")
            conn.commit()
        return changed

    def stop_waiting(self, run_id: str, *, stop_reason: str = TASK_ENDED_STOP_REASON) -> bool:
        """Transition one ``RUN_WAITING`` setup run to ``RUN_STOPPED`` via CAS; True when stopped."""

        for _ in range(3):
            current = self.get(run_id)
            if current is None or current.status != RUN_WAITING:
                return False
            try:
                self.save(current.model_copy(update={"status": RUN_STOPPED, "stop_reason": stop_reason}))
                return True
            except ToolSetupRunConflict:
                continue
        return False


def run_repository_for_agent(agent: Any, *, optional: bool = False) -> ToolSetupRunRepository | None:
    """Return the cached ``ToolSetupRunRepository`` for ``agent``.

    When ``optional`` is True, returns ``None`` if ``agent.task_manager`` has no
    configured SQLite or PostgreSQL ``StorageSettings``; otherwise constructs
    the repository directly from ``agent.task_manager.storage_settings``.
    """

    existing = getattr(agent, "_tool_setup_run_repository", None)
    if isinstance(existing, ToolSetupRunRepository):
        return existing
    if optional:
        settings = getattr(getattr(agent, "task_manager", None), "storage_settings", None)
        if not isinstance(settings, StorageSettings) or (not settings.postgres_dsn and not settings.sqlite_path):
            return None
    else:
        settings = agent.task_manager.storage_settings
    repository = ToolSetupRunRepository(settings)
    agent._tool_setup_run_repository = repository
    return repository


def run_repository(agent: Any) -> ToolSetupRunRepository:
    """The agent's run store over its task storage (cached on the agent)."""

    repository = run_repository_for_agent(agent, optional=False)
    assert repository is not None
    return repository


__all__ = [
    "RUN_TABLE",
    "ToolSetupRunConflict",
    "ToolSetupRunRepository",
    "UnreadableToolSetupRunError",
    "run_repository",
    "run_repository_for_agent",
]
