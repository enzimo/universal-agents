"""Single-transaction atomicity, lock-guard, and SQL-parity tests for single-writer SQL commands."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from storage.config import resolve_storage_settings
from storage.deferred_messages_sql import (
    check_deferred_message,
    delete_deferred_messages_row_in_tx,
    insert_deferred_messages_row_in_tx,
    locked_deferred_messages_in_tx,
    replace_deferred_messages_recovery_in_tx,
    update_deferred_messages_row_in_tx,
)
from storage.gateway_state_repository import (
    SqliteGatewayStateRepository,
    assign_unowned_gateway_rows_in_tx,
    rebuild_thread_trail,
    record_request_agent,
)
from storage.multi_user_owner_migration import (
    GATEWAY_OWNER_TABLES,
    migrate_legacy_null_owner_rows,
)
from storage.runtime_custody import DeferredMessageClaim, RuntimeCustodyLost
from storage.runtime_state_repository import SqliteRuntimeStateRepository
from storage.schedule_repository import RowWrite, SqliteScheduleRepository
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite
from ua_kernel.gateway_domain.agent_trail import TrailAgent


class _NoTxBoundaryConn:
    """Wrap a DB connection so any in-tx command attempting commit/rollback/BEGIN fails immediately."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.dialect = inner.dialect
        self.statements: list[tuple[str, tuple[Any, ...]]] = []

    def execute(self, sql: str, params: Any = ()) -> Any:
        upper = sql.strip().upper()
        if upper.startswith(("BEGIN", "COMMIT", "ROLLBACK")):
            raise AssertionError(f"In-transaction command must not manage transaction boundaries: {sql!r}")
        normalized = " ".join(sql.split())
        self.statements.append((normalized, tuple(params) if not isinstance(params, tuple) else params))
        return self._inner.execute(sql, params)

    def commit(self) -> None:
        raise AssertionError("In-transaction command must not call commit()")

    def rollback(self) -> None:
        raise AssertionError("In-transaction command must not call rollback()")

    def begin_write(self) -> None:
        raise AssertionError("In-transaction command must not call begin_write()")


class _RecordingResult:
    def __init__(self, rows: list[Any] | None = None, rowcount: int = 1) -> None:
        self._rows = list(rows or [])
        self.rowcount = rowcount

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[Any]:
        return list(self._rows)


class _RecordingPostgresConn:
    """Recording fake PostgreSQL connection proving SQL/placeholder/FOR UPDATE parity without a PG server."""

    dialect: SqlDialect = POSTGRES

    def __init__(self, scripted_results: list[_RecordingResult] | None = None) -> None:
        self._scripted = list(scripted_results or [])
        self.statements: list[tuple[str, tuple[Any, ...]]] = []

    def execute(self, sql: str, params: Any = ()) -> _RecordingResult:
        upper = sql.strip().upper()
        if upper.startswith(("BEGIN", "COMMIT", "ROLLBACK")):
            raise AssertionError(f"In-transaction command must not manage transaction boundaries: {sql!r}")
        self.statements.append((" ".join(sql.split()), tuple(params) if not isinstance(params, tuple) else params))
        if self._scripted:
            return self._scripted.pop(0)
        return _RecordingResult()

    def commit(self) -> None:
        raise AssertionError("In-transaction command must not call commit()")

    def rollback(self) -> None:
        raise AssertionError("In-transaction command must not call rollback()")

    def begin_write(self) -> None:
        raise AssertionError("In-transaction command must not call begin_write()")


def test_deferred_messages_in_tx_forbids_tx_control_and_matches_postgres_sql(tmp_path: Path) -> None:
    db_path = str(tmp_path / "runtime.db")
    SqliteRuntimeStateRepository(db_path)
    envelope = {"msg_header": {"message_id": "msg-1"}}
    now = "2026-01-01T00:00:00+00:00"

    with connect_sqlite(db_path) as conn:
        conn.begin_write()
        wrapped = _NoTxBoundaryConn(conn)
        insert_deferred_messages_row_in_tx(
            wrapped,
            SQLITE,
            owner_agent_id="agent-1",
            owner_agent_name="Agent One",
            team_id="team-1",
            owner_named_agent_type="worker",
            messages=[envelope],
            updated_at=now,
        )
        loaded = locked_deferred_messages_in_tx(wrapped, SQLITE, "agent-1")
        assert loaded == [envelope]
        check_deferred_message(
            wrapped,
            SQLITE,
            DeferredMessageClaim(owner_agent_id="agent-1", message_id="msg-1"),
            consume=True,
            logger=logging.getLogger(__name__),
        )
        assert locked_deferred_messages_in_tx(wrapped, SQLITE, "agent-1") == []
        update_deferred_messages_row_in_tx(
            wrapped, SQLITE, owner_agent_id="agent-1", messages=[envelope], updated_at=now
        )
        replace_deferred_messages_recovery_in_tx(
            wrapped,
            SQLITE,
            expected={"agent-1": ("agent-1", "Agent One", "team-1", "worker", json.dumps([envelope]), now)},
            replacement_values=("agent-2", "Agent Two", "team-1", "worker", json.dumps([envelope]), now),
            updated_at=now,
        )
        delete_deferred_messages_row_in_tx(wrapped, SQLITE, "agent-2")
        conn.commit()

    # Verify PostgreSQL dialect SQL uses %s binds and FOR UPDATE without touching transaction boundaries.
    pg = _RecordingPostgresConn(
        scripted_results=[
            _RecordingResult(rows=[(json.dumps([envelope]),)]),
            _RecordingResult(rowcount=1),
        ]
    )
    check_deferred_message(
        pg,
        POSTGRES,
        DeferredMessageClaim(owner_agent_id="agent-1", message_id="msg-1"),
        consume=True,
        logger=logging.getLogger(__name__),
    )
    assert pg.statements[0] == (
        "SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = %s FOR UPDATE",
        ("agent-1",),
    )
    assert pg.statements[1][0] == (
        "UPDATE agent_deferred_messages SET messages_json = %s, updated_at = %s WHERE owner_agent_id = %s"
    )
    assert pg.statements[1][1][0] == "[]"
    assert pg.statements[1][1][2] == "agent-1"


def test_schedule_mutation_rolls_back_deferred_message_consumption_on_mid_tx_error(tmp_path: Path) -> None:
    """If schedule mutation fails AFTER check_deferred_message consumes the inbox message, both roll back."""

    db_path = str(tmp_path / "shared.db")
    runtime_repo = SqliteRuntimeStateRepository(db_path)
    schedule_repo = SqliteScheduleRepository(db_path)
    envelope_json = json.dumps({"msg_header": {"message_id": "msg-retry-1"}})
    runtime_repo.add_deferred_message(
        owner_agent_id="agent-lead",
        owner_agent_name="Lead",
        team_id="team-1",
        owner_named_agent_type="lead",
        message_id="msg-retry-1",
        envelope_json=envelope_json,
        first=False,
        expect_existing=False,
    )

    def _boom(_row: dict[str, Any] | None) -> RowWrite:
        raise RuntimeError("injected failure after deferred consumption")

    with pytest.raises(RuntimeError, match="injected failure after deferred consumption"):
        schedule_repo.write_locked(
            "sched-rollback-1",
            _boom,
            deferred_message=DeferredMessageClaim(owner_agent_id="agent-lead", message_id="msg-retry-1"),
        )

    # Deferred message MUST still be intact because the transaction rolled back.
    rows = runtime_repo.load_deferred_messages_by_owner("agent-lead")
    assert len(rows) == 1
    assert json.loads(rows[0].messages_json) == [{"msg_header": {"message_id": "msg-retry-1"}}]

    # Confirm missing message raises RuntimeCustodyLost without mutating.
    with pytest.raises(RuntimeCustodyLost):
        schedule_repo.write_locked(
            "sched-rollback-1",
            lambda _row: RowWrite(),
            deferred_message=DeferredMessageClaim(owner_agent_id="agent-lead", message_id="msg-missing"),
        )


def test_gateway_agent_trail_and_owner_migration_rollback_and_postgres_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "gateway.db")
    repo = SqliteGatewayStateRepository(db_path)
    now = datetime(2026, 1, 2, 12, 0, 0, tzinfo=timezone.utc).isoformat()
    with connect_sqlite(db_path, row_factory=sqlite3.Row) as conn:
        conn.begin_write()
        conn.execute(
            "INSERT INTO gateway_sessions (session_key, session_alias, conversation_id, channel_name, user_id, chat_id, status, created_at, updated_at, owner_canonical_user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            ("sess-1", "alias-1", "conv-1", "web", "u1", "c1", "active", now, now),
        )
        conn.execute(
            "INSERT INTO gateway_requests (correlation_id, session_key, request_kind, request_text, status, run_state, active_task_id, created_at, owner_canonical_user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            ("corr-1", "sess-1", "chat", "hello", "open", "running", "task-1", now),
        )
        conn.commit()

    # Rollback test: inject failure AFTER record_request_agent updates gateway_requests (inside rebuild_thread_trail).
    from storage import gateway_state_repository as gsr

    real_rebuild = gsr.rebuild_thread_trail

    def _fail_rebuild(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("injected rebuild failure")

    monkeypatch.setattr(gsr, "rebuild_thread_trail", _fail_rebuild)
    with pytest.raises(RuntimeError, match="injected rebuild failure"):
        repo.record_request_agent(active_task_id="task-1", agent_type="lead", lead=True)
    monkeypatch.setattr(gsr, "rebuild_thread_trail", real_rebuild)

    with connect_sqlite(db_path, row_factory=sqlite3.Row) as conn:
        req = conn.execute("SELECT agent_types_json, first_agent_at FROM gateway_requests WHERE correlation_id = 'corr-1'").fetchone()
        assert req["agent_types_json"] is None
        assert req["first_agent_at"] is None

    # No-tx-boundary check on in-tx commands.
    with connect_sqlite(db_path, row_factory=sqlite3.Row) as conn:
        conn.begin_write()
        wrapped = _NoTxBoundaryConn(conn)
        assert (
            record_request_agent(
                wrapped,
                SQLITE,
                active_task_id="task-1",
                agent=TrailAgent("lead", True),
                logger=logging.getLogger(__name__),
                now=now,
            )
            == "sess-1"
        )
        rebuild_thread_trail(wrapped, SQLITE, "sess-1", logger=logging.getLogger(__name__))
        conn.commit()

    # Rollback test for multi_user_owner_migration after gateway_sessions has been updated.
    from storage import multi_user_owner_migration as muom

    real_assign = muom.assign_unowned_gateway_rows_in_tx

    def _fail_on_requests(conn: Any, dialect: SqlDialect, *, table: str, owner_canonical_user_id: str) -> int:
        if table == "gateway_requests":
            raise RuntimeError("injected migration failure after gateway_sessions write")
        return real_assign(conn, dialect, table=table, owner_canonical_user_id=owner_canonical_user_id)

    monkeypatch.setattr(muom, "assign_unowned_gateway_rows_in_tx", _fail_on_requests)
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    with pytest.raises(RuntimeError, match="injected migration failure"):
        migrate_legacy_null_owner_rows(owner_canonical_user_id="admin-1", gateway_storage_settings=settings)
    monkeypatch.setattr(muom, "assign_unowned_gateway_rows_in_tx", real_assign)

    with connect_sqlite(db_path, row_factory=sqlite3.Row) as conn:
        assert conn.execute("SELECT owner_canonical_user_id FROM gateway_sessions WHERE session_key = 'sess-1'").fetchone()[0] is None
        assert conn.execute("SELECT owner_canonical_user_id FROM gateway_requests WHERE correlation_id = 'corr-1'").fetchone()[0] is None

    # Success path assigns all unowned gateway rows atomically.
    report = migrate_legacy_null_owner_rows(owner_canonical_user_id="admin-1", gateway_storage_settings=settings)
    assert report.updated_rows == 2
    with connect_sqlite(db_path, row_factory=sqlite3.Row) as conn:
        assert conn.execute("SELECT owner_canonical_user_id FROM gateway_sessions WHERE session_key = 'sess-1'").fetchone()[0] == "admin-1"
        assert conn.execute("SELECT owner_canonical_user_id FROM gateway_requests WHERE correlation_id = 'corr-1'").fetchone()[0] == "admin-1"

    # PostgreSQL SQL parity for assign_unowned_gateway_rows_in_tx across all 7 gateway tables.
    pg = _RecordingPostgresConn()
    for table in GATEWAY_OWNER_TABLES:
        assign_unowned_gateway_rows_in_tx(pg, POSTGRES, table=table, owner_canonical_user_id="admin-1")
    assert pg.statements == [
        (f"UPDATE {table} SET owner_canonical_user_id = %s WHERE owner_canonical_user_id IS NULL", ("admin-1",))
        for table in GATEWAY_OWNER_TABLES
    ]
