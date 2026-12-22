"""Single-transaction atomicity, lock-guard, and SQL-parity tests for single-writer SQL commands."""

from __future__ import annotations

import json
import logging
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from storage.config import resolve_storage_settings
from storage.conversation_repository import (
    SqliteConversationRepository,
    delete_conversation_turn_batch_in_tx,
    prune_conversation_turns_for_cleanup_in_tx,
)
from storage.deferred_messages_sql import (
    check_deferred_message,
    delete_deferred_messages_row_in_tx,
    insert_deferred_messages_row_in_tx,
    locked_deferred_messages_in_tx,
    replace_deferred_messages_recovery_in_tx,
    update_deferred_messages_row_in_tx,
)
from storage.durable_owner_scope_repository import DurableOwnerScopeRepository
from storage.execution_control_repository import delete_run_attempts_in_tx
from storage.gateway_state_repository import (
    SqliteGatewayStateRepository,
    assign_unowned_gateway_rows_in_tx,
    rebuild_thread_trail,
    record_request_agent,
)
from storage.history_cleanup_repository import (
    ConversationSelectionV1,
    HistoryCleanupPlanV1,
    HistoryCleanupRepository,
)
from storage.memory_review_cleanup_repository import MemoryReviewCleanupRepository
from storage.memory_review_repository import (
    SqliteMemoryReviewRepository,
    delete_memory_review_job_in_tx,
    delete_memory_review_jobs_by_ids_in_tx,
    delete_memory_review_jobs_for_conversation_turns_in_tx,
    update_memory_review_job_status_in_tx,
)
from storage.multi_user_owner_migration import (
    GATEWAY_OWNER_TABLES,
    migrate_legacy_null_owner_rows,
)
from storage.objective_repository import (
    SqliteObjectiveRepository,
    delete_objective_record_in_tx,
    rebind_objective_owner_in_tx,
    update_objective_manager_scope_in_tx,
)
from storage.objective_work_repository import (
    SqliteObjectiveWorkRepository,
    delete_objective_work_record_in_tx,
    rebind_objective_work_owner_in_tx,
)
from storage.person_departure_repository import _HOLDABLE_TABLES, PersonDepartureRepository
from storage.plan_repository import (
    SqlitePlanRepository,
    delete_plan_record_in_tx,
    rebind_plan_owner_in_tx,
    update_plan_manager_scope_in_tx,
)
from storage.runtime_custody import DeferredMessageClaim, RuntimeCustodyLost
from storage.runtime_state_repository import (
    SqliteRuntimeStateRepository,
    delete_retired_owner_snapshot_in_tx,
)
from storage.schedule_repository import (
    RowWrite,
    SqliteScheduleRepository,
    apply_schedule_worker_target_in_tx,
)
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite
from storage.task_archive_repository import (
    SqliteTaskArchiveRepository,
    delete_completed_tasks_by_ids_in_tx,
    delete_completed_tasks_for_owner_in_tx,
)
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

    # Verify PostgreSQL dialect SQL uses %s binds, FOR UPDATE, ORDER BY, and plain INSERT
    # across every deferred_messages_sql helper without touching transaction boundaries.
    pg = _RecordingPostgresConn(
        scripted_results=[
            _RecordingResult(rows=[(json.dumps([envelope]),)]),
            _RecordingResult(rowcount=1),
            _RecordingResult(rows=[(json.dumps([envelope]),)]),
            _RecordingResult(rowcount=1),
            _RecordingResult(rowcount=1),
            _RecordingResult(rowcount=1),
            _RecordingResult(
                rows=[("agent-1", "Agent One", "team-1", "worker", json.dumps([envelope]), now)]
            ),
            _RecordingResult(rowcount=1),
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
    assert locked_deferred_messages_in_tx(pg, POSTGRES, "agent-1") == [envelope]
    insert_deferred_messages_row_in_tx(
        pg,
        POSTGRES,
        owner_agent_id="agent-1",
        owner_agent_name="Agent One",
        team_id="team-1",
        owner_named_agent_type="worker",
        messages=[envelope],
        updated_at=now,
    )
    update_deferred_messages_row_in_tx(pg, POSTGRES, owner_agent_id="agent-1", messages=[], updated_at=now)
    delete_deferred_messages_row_in_tx(pg, POSTGRES, "agent-1")
    replace_deferred_messages_recovery_in_tx(
        pg,
        POSTGRES,
        expected={"agent-1": ("agent-1", "Agent One", "team-1", "worker", json.dumps([envelope]), now)},
        replacement_values=("agent-2", "Agent Two", "team-1", "worker", json.dumps([envelope]), now),
        updated_at=now,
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
    assert pg.statements[2] == (
        "SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = %s FOR UPDATE",
        ("agent-1",),
    )
    assert pg.statements[3] == (
        "INSERT INTO agent_deferred_messages (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, messages_json, updated_at) VALUES (%s, %s, %s, %s, %s, %s)",
        ("agent-1", "Agent One", "team-1", "worker", json.dumps([envelope]), now),
    )
    assert pg.statements[4] == (
        "UPDATE agent_deferred_messages SET messages_json = %s, updated_at = %s WHERE owner_agent_id = %s",
        ("[]", now, "agent-1"),
    )
    assert pg.statements[5] == (
        "DELETE FROM agent_deferred_messages WHERE owner_agent_id = %s",
        ("agent-1",),
    )
    # Recovery path: ordered FOR UPDATE lock over source + destination, DELETE source, plain INSERT (no ON CONFLICT).
    assert pg.statements[6] == (
        "SELECT owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, messages_json, updated_at "
        "FROM agent_deferred_messages WHERE owner_agent_id IN (%s,%s) ORDER BY owner_agent_id FOR UPDATE",
        ("agent-1", "agent-2"),
    )
    assert pg.statements[7] == (
        "DELETE FROM agent_deferred_messages WHERE owner_agent_id IN (%s)",
        ("agent-1",),
    )
    assert pg.statements[8] == (
        "INSERT INTO agent_deferred_messages (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, messages_json, updated_at) VALUES (%s, %s, %s, %s, %s, %s)",
        ("agent-2", "Agent Two", "team-1", "worker", json.dumps([envelope]), now),
    )
    assert "ON CONFLICT" not in pg.statements[8][0].upper()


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

    # PostgreSQL SQL parity for record_request_agent + rebuild_thread_trail lock order:
    # gateway_requests row FOR UPDATE first, UPDATE gateway_requests, then gateway_sessions row FOR UPDATE,
    # SELECT recorded requests, UPDATE gateway_sessions.
    pg_trail = _RecordingPostgresConn(
        scripted_results=[
            _RecordingResult(rows=[{"correlation_id": "corr-1", "session_key": "sess-1", "agent_types_json": None}]),
            _RecordingResult(rowcount=1),
            _RecordingResult(rows=[{"session_key": "sess-1"}]),
            _RecordingResult(
                rows=[{"correlation_id": "corr-1", "agent_types_json": json.dumps([{"type": "lead", "lead": True}])}]
            ),
            _RecordingResult(rowcount=1),
        ]
    )
    assert (
        record_request_agent(
            pg_trail,
            POSTGRES,
            active_task_id="task-1",
            agent=TrailAgent("lead", True),
            logger=logging.getLogger(__name__),
            now=now,
        )
        == "sess-1"
    )
    assert pg_trail.statements[0] == (
        "SELECT correlation_id, session_key, agent_types_json FROM gateway_requests WHERE active_task_id = %s AND run_state IS NOT NULL LIMIT 1 FOR UPDATE",
        ("task-1",),
    )
    assert pg_trail.statements[1][0] == (
        "UPDATE gateway_requests SET agent_types_json = %s, first_agent_at = COALESCE(first_agent_at, %s) WHERE correlation_id = %s"
    )
    assert pg_trail.statements[2] == (
        "SELECT session_key FROM gateway_sessions WHERE session_key = %s FOR UPDATE",
        ("sess-1",),
    )
    assert pg_trail.statements[3] == (
        "SELECT correlation_id, agent_types_json FROM gateway_requests WHERE session_key = %s AND run_state IS NOT NULL AND agent_types_json IS NOT NULL ORDER BY first_agent_at, correlation_id",
        ("sess-1",),
    )
    assert pg_trail.statements[4][0] == "UPDATE gateway_sessions SET agent_trail_json = %s WHERE session_key = %s"
    assert pg_trail.statements[4][1][1] == "sess-1"

    # PostgreSQL SQL parity for assign_unowned_gateway_rows_in_tx across all 7 gateway tables.
    pg = _RecordingPostgresConn()
    for table in GATEWAY_OWNER_TABLES:
        assign_unowned_gateway_rows_in_tx(pg, POSTGRES, table=table, owner_canonical_user_id="admin-1")
    assert pg.statements == [
        (f"UPDATE {table} SET owner_canonical_user_id = %s WHERE owner_canonical_user_id IS NULL", ("admin-1",))
        for table in GATEWAY_OWNER_TABLES
    ]


def test_person_departure_hold_restore_only_restores_previously_held_rows(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Only rows held in person_held_rows for matching (team_id, person_id) and holdable tables can be restored."""

    db_path = str(tmp_path / "departure.db")
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    conv_repo = SqliteConversationRepository(db_path, artifacts_dir=tmp_path / "artifacts")
    dep_repo = PersonDepartureRepository(settings)
    now = datetime(2026, 1, 2, 12, 0, 0, tzinfo=timezone.utc)

    conv_repo.ensure_thread(
        conversation_id="conv-alice",
        root_task_id="task-alice-1",
        owner_agent_id="agent-1",
        owner_agent_name="Agent One",
        requester_name="Alice",
        requester_id="alice",
        team_id="team-1",
        owner_canonical_user_id="alice",
        subject_preview="Alice question",
    )
    conv_repo.append_turn(
        conversation_id="conv-alice",
        task_id="task-alice-1",
        followup_to_task_id=None,
        owner_agent_id="agent-1",
        requester_name="Alice",
        requester_id="alice",
        correlation_id="corr-alice",
        problem_text="Alice question",
        owner_canonical_user_id="alice",
    )
    conv_repo.ensure_thread(
        conversation_id="conv-bob",
        root_task_id="task-bob-1",
        owner_agent_id="agent-1",
        owner_agent_name="Agent One",
        requester_name="Bob",
        requester_id="bob",
        team_id="team-1",
        owner_canonical_user_id="bob",
        subject_preview="Bob question",
    )
    conv_repo.append_turn(
        conversation_id="conv-bob",
        task_id="task-bob-1",
        followup_to_task_id=None,
        owner_agent_id="agent-1",
        requester_name="Bob",
        requester_id="bob",
        correlation_id="corr-bob",
        problem_text="Bob question",
        owner_canonical_user_id="bob",
    )

    # Restoring before holding inserts nothing.
    assert dep_repo.restore_person_records("team-1", "alice") == 0

    # Verify _HOLDABLE_TABLES matches _held_record_sets exactly when the person has conversations.
    with connect_sqlite(db_path, row_factory=sqlite3.Row) as conn:
        assert {rs.table for rs in dep_repo._held_record_sets(conn, "alice")} == _HOLDABLE_TABLES

    held_count = dep_repo.hold_person_records("team-1", "alice", at=now)
    assert held_count >= 2
    assert dep_repo.held_row_count("team-1", "alice") == held_count

    # Restoring for another person or another team restores nothing and leaves Alice's held rows intact.
    assert dep_repo.restore_person_records("team-1", "bob") == 0
    assert dep_repo.restore_person_records("team-other", "alice") == 0
    assert dep_repo.held_row_count("team-1", "alice") == held_count

    # Restoring Alice's held rows brings back only her previously held rows and empties the holding table.
    restored = dep_repo.restore_person_records("team-1", "alice")
    assert restored == held_count
    assert dep_repo.held_row_count("team-1", "alice") == 0
    assert dep_repo.restore_person_records("team-1", "alice") == 0

    with connect_sqlite(db_path) as conn:
        alice_links = conn.execute(
            "SELECT task_id FROM conversation_task_links WHERE conversation_id = 'conv-alice'"
        ).fetchall()
        bob_links = conn.execute(
            "SELECT task_id FROM conversation_task_links WHERE conversation_id = 'conv-bob'"
        ).fetchall()
    assert [r[0] for r in alice_links] == ["task-alice-1"]
    assert [r[0] for r in bob_links] == ["task-bob-1"]

    # Plant a person_held_rows entry naming an existing non-holdable table and verify restore refuses it.
    with connect_sqlite(db_path) as conn:
        conn.begin_write()
        conn.execute(
            "INSERT INTO person_held_rows (held_row_id, team_id, person_id, position, source_table, row_json, held_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "held-rogue-1",
                "team-1",
                "alice",
                0,
                "person_departure_sweeps",
                json.dumps(
                    {
                        "team_id": "team-rogue",
                        "last_swept_at": now.isoformat(),
                        "people_count": 99,
                        "purged_count": 99,
                        "problems_json": "[]",
                        "skipped_reason": None,
                    }
                ),
                now.isoformat(),
            ),
        )
        conn.commit()
    with caplog.at_level(logging.WARNING):
        assert dep_repo.restore_person_records("team-1", "alice") == 0
    assert "event=person_held_row_table_not_holdable" in caplog.text
    with connect_sqlite(db_path) as conn:
        assert (
            conn.execute("SELECT COUNT(*) FROM person_departure_sweeps WHERE team_id = 'team-rogue'").fetchone()[0]
            == 0
        )
        # Refusal must be non-destructive: the refused row remains in person_held_rows for inspection.
        assert (
            conn.execute("SELECT COUNT(*) FROM person_held_rows WHERE held_row_id = 'held-rogue-1'").fetchone()[0]
            == 1
        )

    # PostgreSQL SQL parity for delete_retired_owner_snapshot_in_tx.
    pg = _RecordingPostgresConn(scripted_results=[_RecordingResult(rowcount=2), _RecordingResult(rowcount=1)])
    assert (
        delete_retired_owner_snapshot_in_tx(
            pg, POSTGRES, owner_agent_id="agent-retired", team_id="team-1", delete_records=True
        )
        == 1
    )
    assert pg.statements == [
        ("DELETE FROM active_task_runtime_records WHERE owner_agent_id = %s", ("agent-retired",)),
        ("DELETE FROM active_task_runtime WHERE owner_agent_id = %s AND team_id = %s", ("agent-retired", "team-1")),
    ]


def test_capture_postgres_schema_cli_help_runs_from_repo_root() -> None:
    """Running scripts/capture_postgres_schema.py directly from repo root must succeed (sys.path bootstrap)."""

    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "scripts/capture_postgres_schema.py", "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr


def test_execution_schedule_and_owner_scope_in_tx_commands_rollback_and_postgres_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PostgreSQL SQL parity and real SQLite post-write rollback for execution, schedule, and owner scope."""

    # 1. PostgreSQL SQL parity for delete_run_attempts_in_tx.
    pg_exec = _RecordingPostgresConn(scripted_results=[_RecordingResult(rowcount=2), _RecordingResult(rowcount=1)])
    assert delete_run_attempts_in_tx(pg_exec, POSTGRES, ["r1", "r2", "r3"], chunk_size=2) == 3
    assert pg_exec.statements == [
        ("DELETE FROM execution_run_attempts WHERE run_id IN (%s, %s)", ("r1", "r2")),
        ("DELETE FROM execution_run_attempts WHERE run_id IN (%s)", ("r3",)),
    ]

    # 2. PostgreSQL SQL parity for apply_schedule_worker_target_in_tx.
    class _StubSchedule:
        schedule_id = "sched-1"
        claim_named_agent_type = "worker_a"
        claim_agent_id = "agent-w1"
        enabled = True

        @staticmethod
        def model_dump_json() -> str:
            return '{"schedule_id":"sched-1"}'

    pg_sched = _RecordingPostgresConn()
    apply_schedule_worker_target_in_tx(pg_sched, POSTGRES, _StubSchedule())
    assert pg_sched.statements == [
        (
            "UPDATE scheduled_messages SET claim_named_agent_type=%s,claim_agent_id=%s,schedule_json=%s,enabled=%s WHERE schedule_id=%s",
            ("worker_a", "agent-w1", '{"schedule_id":"sched-1"}', 1, "sched-1"),
        )
    ]

    # 3. PostgreSQL SQL parity for objective / plan / objective_work owner-scope commands.
    pg_scope = _RecordingPostgresConn()
    delete_objective_record_in_tx(pg_scope, POSTGRES, objective_record_id="old::obj-1")
    rebind_objective_owner_in_tx(
        pg_scope,
        POSTGRES,
        old_record_id="old::obj-1",
        new_record_id="new::obj-1",
        owner_agent_id="new",
        objective_data_json="{}",
    )
    update_objective_manager_scope_in_tx(
        pg_scope,
        POSTGRES,
        objective_id="obj-1",
        owner_agent_id="new",
        team_id="team-1",
        owner_named_agent_type="lead",
    )
    delete_plan_record_in_tx(pg_scope, POSTGRES, plan_record_id="old::plan-1")
    rebind_plan_owner_in_tx(
        pg_scope,
        POSTGRES,
        old_record_id="old::plan-1",
        new_record_id="new::plan-1",
        owner_agent_id="new",
        plan_data_json="{}",
    )
    update_plan_manager_scope_in_tx(
        pg_scope,
        POSTGRES,
        objective_id="obj-1",
        owner_agent_id="new",
        team_id="team-1",
        owner_named_agent_type="lead",
    )
    delete_objective_work_record_in_tx(
        pg_scope, POSTGRES, table_name="objective_work_policies", record_id="old::pol-1"
    )
    rebind_objective_work_owner_in_tx(
        pg_scope,
        POSTGRES,
        table_name="objective_work_sessions",
        old_record_id="old::sess-1",
        new_record_id="new::sess-1",
        owner_agent_id="new",
        data_json="{}",
    )
    non_ref_checks = [
        stmt
        for stmt in pg_scope.statements
        if "pg_catalog.pg_class" not in stmt[0]
    ]
    assert non_ref_checks == [
        ("DELETE FROM objectives WHERE objective_record_id=%s", ("old::obj-1",)),
        (
            "UPDATE objectives SET objective_record_id=%s, owner_agent_id=%s, objective_data=%s WHERE objective_record_id=%s",
            ("new::obj-1", "new", "{}", "old::obj-1"),
        ),
        (
            "UPDATE objectives SET team_id=%s, owner_named_agent_type=%s WHERE objective_id=%s AND owner_agent_id=%s",
            ("team-1", "lead", "obj-1", "new"),
        ),
        ("DELETE FROM plans WHERE plan_record_id=%s", ("old::plan-1",)),
        (
            "UPDATE plans SET plan_record_id=%s, owner_agent_id=%s, plan_data=%s WHERE plan_record_id=%s",
            ("new::plan-1", "new", "{}", "old::plan-1"),
        ),
        (
            "UPDATE plans SET team_id=%s, owner_named_agent_type=%s WHERE objective_id=%s AND owner_agent_id=%s",
            ("team-1", "lead", "obj-1", "new"),
        ),
        ("DELETE FROM objective_work_policies WHERE policy_record_id=%s", ("old::pol-1",)),
        (
            "UPDATE objective_work_sessions SET session_record_id=%s, owner_agent_id=%s, session_data=%s WHERE session_record_id=%s",
            ("new::sess-1", "new", "{}", "old::sess-1"),
        ),
    ]

    # 4. Real SQLite rollback test for DurableOwnerScopeRepository: inject failure AFTER objectives
    # rebind/scope update commits into the transaction, before plans update completes.
    db_path = str(tmp_path / "scope.db")
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    obj_repo = SqliteObjectiveRepository(db_path)
    plan_repo = SqlitePlanRepository(db_path)
    SqliteObjectiveWorkRepository(db_path)
    scope_repo = DurableOwnerScopeRepository(settings)

    from custom_messages.records.objectives import ObjectiveRecord
    from custom_messages.records.plans import PlanRecord

    from ua_kernel.durable_owner_scope import MANAGER_SCOPE_PREFIX

    obj = ObjectiveRecord(
        objective_id="obj-adopt-1",
        title="Adopt Objective",
        desired_outcome="Ship cleanly",
        why="Verify atomic adoption rollback",
        horizon="finite",
        owner_agent_id="runtime-old-1",
        owner_agent_name="Old Lead",
        team_id="team-1",
        owner_named_agent_type="old_lead",
        owner_canonical_user_id="alice",
    )
    obj_repo.insert_objective(obj)
    plan = PlanRecord(
        plan_id="plan-adopt-1",
        objective_id="obj-adopt-1",
        objective_title="Adopt Objective",
        summary="Plan summary",
        owner_agent_id="runtime-old-1",
        owner_agent_name="Old Lead",
        team_id="team-1",
        owner_named_agent_type="old_lead",
        owner_canonical_user_id="alice",
    )
    plan_repo.save_plan(plan)

    from storage import durable_owner_scope_repository as dosr

    def _fail_plan_scope(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("injected plan scope failure after objective write")

    monkeypatch.setattr(dosr, "update_plan_manager_scope_in_tx", _fail_plan_scope)
    with pytest.raises(RuntimeError, match="injected plan scope failure"):
        scope_repo.adopt_user_owned_objective(
            objective_id="obj-adopt-1",
            owner_canonical_user_id="alice",
            team_id="team-1",
            named_agent_type="new_lead",
            durable_owner_agent_id=f"{MANAGER_SCOPE_PREFIX}:team-1:new_lead",
            include_objective_work=True,
        )

    # Objective row MUST be rolled back to its original runtime-old-1 owner and old_lead scope.
    with connect_sqlite(db_path) as conn:
        row = conn.execute(
            "SELECT objective_record_id, owner_agent_id, owner_named_agent_type FROM objectives WHERE objective_id = 'obj-adopt-1'"
        ).fetchone()
    assert tuple(row) == ("runtime-old-1::obj-adopt-1", "runtime-old-1", "old_lead")


def test_history_cleanup_memory_review_and_retention_rollback_and_postgres_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PostgreSQL SQL parity and real SQLite post-write rollback across history cleanup and review purge."""

    # 1. PostgreSQL SQL parity for task_archive, conversation, and memory_review in-tx commands.
    pg_ta = _RecordingPostgresConn(scripted_results=[_RecordingResult(rowcount=2), _RecordingResult(rowcount=2)])
    assert (
        delete_completed_tasks_for_owner_in_tx(
            pg_ta, POSTGRES, owner_canonical_user_id="alice", task_ids=["t1", "t2"]
        )
        == 2
    )
    assert delete_completed_tasks_by_ids_in_tx(pg_ta, POSTGRES, ["t1", "t2"]) == 2
    assert pg_ta.statements == [
        ("DELETE FROM completed_tasks WHERE owner_canonical_user_id = %s AND task_id IN (%s, %s)", ("alice", "t1", "t2")),
        ("DELETE FROM completed_tasks WHERE task_id IN (%s, %s)", ("t1", "t2")),
    ]

    pg_conv = _RecordingPostgresConn(
        scripted_results=[
            _RecordingResult(rows=[("conv-1",)]),  # SELECT conversation_threads FOR UPDATE
            _RecordingResult(rows=[(1,)]),  # matching guard
            _RecordingResult(rowcount=1),  # conversation_task_links
            _RecordingResult(rowcount=1),  # conversation_turn_tags
            _RecordingResult(rowcount=1),  # conversation_context_epochs
            _RecordingResult(rowcount=1),  # conversation_artifacts
            _RecordingResult(rows=[]),  # no remaining turns
            _RecordingResult(rowcount=1),  # conversation_thread_tags
            _RecordingResult(rowcount=1),  # conversation_threads
        ]
    )
    matched, conv_counts = prune_conversation_turns_for_cleanup_in_tx(
        pg_conv,
        POSTGRES,
        conversation_id="conv-1",
        through_turn_index=2,
        selected_at="2026-01-02T00:00:00+00:00",
        keep_from=None,
        existing_tables={
            "conversation_task_links",
            "conversation_turn_tags",
            "conversation_context_epochs",
            "conversation_artifacts",
            "conversation_thread_tags",
            "conversation_threads",
        },
    )
    assert matched is True
    assert conv_counts["conversation_threads"] == 1
    assert pg_conv.statements[0] == (
        "SELECT conversation_id FROM conversation_threads WHERE conversation_id = %s FOR UPDATE",
        ("conv-1",),
    )
    assert pg_conv.statements[2][0].startswith("DELETE FROM conversation_task_links WHERE conversation_id = %s")
    assert pg_conv.statements[-1] == ("DELETE FROM conversation_threads WHERE conversation_id = %s", ("conv-1",))

    pg_ret = _RecordingPostgresConn(
        scripted_results=[
            _RecordingResult(rowcount=1),  # delete link
            _RecordingResult(rowcount=1),  # delete turn tag
            _RecordingResult(rows=[("conv-1",)]),  # SELECT conversation_threads FOR UPDATE
            _RecordingResult(rows=[]),  # remaining turn check
            _RecordingResult(rows=[]),  # remaining artifact check
            _RecordingResult(rowcount=1),  # DELETE conversation_threads
            _RecordingResult(rowcount=1),  # DELETE conversation_thread_tags
            _RecordingResult(rowcount=1),  # DELETE conversation_context_epochs
        ]
    )
    links_del, ret_related = delete_conversation_turn_batch_in_tx(
        pg_ret,
        POSTGRES,
        items=[("conv-1", "task-1", 1)],
        has_turn_tags=True,
        has_threads=True,
        has_artifacts=True,
        has_thread_tags=True,
        has_epochs=True,
    )
    assert links_del == 1 and ret_related["conversation_threads"] == 1
    assert pg_ret.statements[2] == (
        "SELECT conversation_id FROM conversation_threads WHERE conversation_id = %s FOR UPDATE",
        ("conv-1",),
    )

    pg_mr = _RecordingPostgresConn(
        scripted_results=[
            _RecordingResult(rowcount=1),
            _RecordingResult(rowcount=1),
            _RecordingResult(rowcount=1),
            _RecordingResult(rowcount=1),
        ]
    )
    assert (
        delete_memory_review_jobs_for_conversation_turns_in_tx(
            pg_mr, POSTGRES, conversation_id="conv-1", through_turn_index=2
        )
        == 1
    )
    assert (
        update_memory_review_job_status_in_tx(
            pg_mr,
            POSTGRES,
            team_id="team-1",
            review_job_id="job-1",
            status="purged",
            error_text="expired",
            updated_at="2026-01-02T00:00:00+00:00",
        )
        == 1
    )
    assert delete_memory_review_job_in_tx(pg_mr, POSTGRES, team_id="team-1", review_job_id="job-1") == 1
    assert delete_memory_review_jobs_by_ids_in_tx(pg_mr, POSTGRES, ["job-2"]) == 1
    assert pg_mr.statements == [
        ("DELETE FROM memory_review_jobs WHERE conversation_id = %s AND turn_index <= %s", ("conv-1", 2)),
        (
            "UPDATE memory_review_jobs SET status=%s, error_text=%s, updated_at=%s WHERE review_job_id=%s AND owner_team_id=%s",
            ("purged", "expired", "2026-01-02T00:00:00+00:00", "job-1", "team-1"),
        ),
        ("DELETE FROM memory_review_jobs WHERE owner_team_id=%s AND review_job_id=%s", ("team-1", "job-1")),
        ("DELETE FROM memory_review_jobs WHERE review_job_id=%s", ("job-2",)),
    ]

    # 2. Real SQLite post-write rollback for HistoryCleanupRepository.delete_manager_records:
    # inject failure inside delete_memory_review_jobs_for_conversation_turns_in_tx AFTER
    # prune_conversation_turns_for_cleanup_in_tx has already deleted conversation rows.
    db_path = str(tmp_path / "cleanup.db")
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    conv_repo = SqliteConversationRepository(db_path, artifacts_dir=tmp_path / "artifacts")
    SqliteTaskArchiveRepository(db_path)
    mr_repo = SqliteMemoryReviewRepository(db_path)
    hc_repo = HistoryCleanupRepository(settings)

    conv_repo.ensure_thread(
        conversation_id="conv-clean",
        root_task_id="task-clean-1",
        owner_agent_id="agent-1",
        owner_agent_name="Agent One",
        requester_name="Alice",
        requester_id="alice",
        team_id="team-1",
        owner_canonical_user_id="alice",
        subject_preview="Cleanup test",
    )
    conv_repo.append_turn(
        conversation_id="conv-clean",
        task_id="task-clean-1",
        followup_to_task_id=None,
        owner_agent_id="agent-1",
        requester_name="Alice",
        requester_id="alice",
        correlation_id="corr-clean-1",
        problem_text="Cleanup test",
        owner_canonical_user_id="alice",
    )
    plan = HistoryCleanupPlanV1(
        order_id="order-rollback-1",
        team_id="team-1",
        person_id="alice",
        actor_agent_id="agent-1",
        actor_agent_type="lead",
        source_task_id="task-source-1",
        authority_mode="person_approval",
        what="both",
        created_at="2026-01-01T00:00:00+00:00",
        expires_at="2099-01-02T00:00:00+00:00",
        selected_at="2099-01-01T00:00:00+00:00",
        conversations=[
            ConversationSelectionV1(
                conversation_id="conv-clean",
                through_turn_index=5,
                whole=True,
                turns=1,
                first_at="2026-01-01T00:00:00+00:00",
                last_at="2026-01-01T00:00:00+00:00",
            )
        ],
    )
    hc_repo.save_plan(plan, at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert hc_repo.start_deleting(
        plan.order_id,
        approval={"approved_by": "alice"},
        artifact_paths=[],
        at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    from storage import history_cleanup_repository as hcr

    def _fail_mr_cleanup(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("injected memory review failure after conversation delete")

    monkeypatch.setattr(hcr, "delete_memory_review_jobs_for_conversation_turns_in_tx", _fail_mr_cleanup)
    with pytest.raises(RuntimeError, match="injected memory review failure"):
        hc_repo.delete_manager_records(plan, task_ids=[], turn_task_ids=["task-clean-1"])

    # Conversation rows MUST still exist because the transaction rolled back.
    with connect_sqlite(db_path) as conn:
        assert (
            conn.execute("SELECT COUNT(*) FROM conversation_task_links WHERE conversation_id = 'conv-clean'").fetchone()[0]
            == 1
        )
        assert (
            conn.execute("SELECT COUNT(*) FROM conversation_threads WHERE conversation_id = 'conv-clean'").fetchone()[0]
            == 1
        )

    # 3. Real SQLite post-write rollback for MemoryReviewCleanupRepository.maintain(operation='purge'):
    # inject failure inside delete_memory_review_job_in_tx AFTER status update + event insert ran.
    cleanup_repo = MemoryReviewCleanupRepository(settings)
    archived_time = "2025-01-01T00:00:00+00:00"
    with connect_sqlite(db_path) as conn:
        conn.begin_write()
        conn.execute(
            "INSERT INTO memory_review_jobs "
            "(review_job_id, owner_team_id, owner_named_agent_type, conversation_id, task_id, turn_index, "
            "source_payload_json, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "mrj-purge-1",
                "team-1",
                "worker",
                "conv-clean",
                "task-clean-1",
                1,
                json.dumps({"canonical_user_id": "alice"}),
                "archived",
                archived_time,
                archived_time,
            ),
        )
        conn.commit()
    inspected = cleanup_repo.inspect("team-1")
    from custom_messages.contracts.common_v1 import contract_sha256

    digest = contract_sha256({"jobs": inspected})
    from storage import memory_review_cleanup_repository as mrcr

    def _fail_purge_delete(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("injected purge delete failure after status update")

    monkeypatch.setattr(mrcr, "delete_memory_review_job_in_tx", _fail_purge_delete)
    with pytest.raises(RuntimeError, match="injected purge delete failure"):
        cleanup_repo.maintain(
            "team-1",
            ["mrj-purge-1"],
            operation="purge",
            expected_digest=digest,
            actor_id="admin-1",
            reason="retention elapsed",
            now=datetime(2026, 6, 1, tzinfo=timezone.utc),
            retention_days=30,
        )

    # Status must remain 'archived' and zero cleanup events committed.
    with connect_sqlite(db_path) as conn:
        assert (
            conn.execute("SELECT status FROM memory_review_jobs WHERE review_job_id = 'mrj-purge-1'").fetchone()[0]
            == "archived"
        )
        has_events = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_review_cleanup_events'"
            ).fetchone()
            is not None
        )
        if has_events:
            assert conn.execute("SELECT COUNT(*) FROM memory_review_cleanup_events").fetchone()[0] == 0
    assert mr_repo.get_review_job("mrj-purge-1") is not None


def test_manager_retention_quiet_scheduled_runs_rollback_after_conversation_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If completed_tasks delete raises AFTER conversation deletes in quiet_scheduled_runs, everything rolls back."""

    from storage import manager_retention as mr
    from storage.retention_rules import RetentionProcess, RetentionSettingGroup, rules_for_owner
    from storage.retention_runner import RetentionRuleContext

    db_path = str(tmp_path / "retention_rollback.db")
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    conv_repo = SqliteConversationRepository(db_path, artifacts_dir=tmp_path / "artifacts")
    ta_repo = SqliteTaskArchiveRepository(db_path)

    old_iso = "2026-01-01T00:00:00+00:00"
    conv_repo.ensure_thread(
        conversation_id="conv-timer-1",
        root_task_id="task-timer-1",
        owner_agent_id="agent-1",
        owner_agent_name="Agent One",
        requester_name="Schedule",
        requester_id="sched-1",
        team_id="team-1",
        owner_canonical_user_id="alice",
        subject_preview="Quiet timer",
    )
    conv_repo.append_turn(
        conversation_id="conv-timer-1",
        task_id="task-timer-1",
        followup_to_task_id=None,
        owner_agent_id="agent-1",
        requester_name="Schedule",
        requester_id="sched-1",
        correlation_id="corr-timer-1",
        problem_text="Quiet timer",
        owner_canonical_user_id="alice",
        requester_type="timer_req",
        delivery_mode="suppressed",
        delivery_state="suppressed",
        task_status="completed",
    )
    conv_repo.tag_turn(
        conversation_id="conv-timer-1",
        turn_index=1,
        tag="routine",
        team_id="team-1",
        canonical_user_id="alice",
    )
    ta_repo.save_completed_task(
        archive_id="arch-timer-1",
        task_id="task-timer-1",
        owner_agent_id="agent-1",
        owner_agent_name="Agent One",
        team_id="team-1",
        task_json='{"task_id": "task-timer-1"}',
        status="completed",
        owner_canonical_user_id="alice",
    )
    with connect_sqlite(db_path) as conn:
        conn.begin_write()
        conn.execute(
            "UPDATE conversation_task_links SET created_at = ?, updated_at = ? WHERE task_id = 'task-timer-1'",
            (old_iso, old_iso),
        )
        conn.commit()

    def _fail_completed(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("injected completed_tasks failure after conversation delete")

    monkeypatch.setattr(mr, "delete_completed_tasks_by_ids_in_tx", _fail_completed)
    rule = next(r for r in rules_for_owner(RetentionProcess.MANAGER) if r.rule_id == "quiet_scheduled_runs")
    ctx = RetentionRuleContext(
        rule=rule,
        now=datetime(2026, 6, 1, tzinfo=timezone.utc),
        cutoff=datetime(2026, 5, 1, tzinfo=timezone.utc),
        retention_days=14,
        dry_run=False,
        batch_size=100,
        deadline_monotonic=float("inf"),
    )
    handler = mr.build_manager_retention_handlers(settings)["quiet_scheduled_runs"]
    with pytest.raises(RuntimeError, match="injected completed_tasks failure"):
        handler(ctx)

    # Links, turn tag, thread, and completed task MUST all still exist after rollback.
    with connect_sqlite(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversation_task_links WHERE task_id = 'task-timer-1'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM conversation_turn_tags WHERE conversation_id = 'conv-timer-1'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM conversation_threads WHERE conversation_id = 'conv-timer-1'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM completed_tasks WHERE task_id = 'task-timer-1'").fetchone()[0] == 1
    _ = RetentionSettingGroup.QUIET_SCHEDULED_RUNS


def test_restore_held_records_with_deps_reports_unrestored_rows(tmp_path: Path) -> None:
    """When held rows cannot be restored and remain in person_held_rows, runtime reports a problem."""

    import asyncio
    from types import SimpleNamespace

    from custom_agents.person_departure_runtime import _restore_held_records_with_deps
    from custom_messages.contracts.control_v1 import PersonWorkOutcomeV1
    from storage.person_departure_repository import PersonDepartureRepository

    db_path = str(tmp_path / "restore_problem.db")
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    dep_repo = PersonDepartureRepository(settings)
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    dep_repo.record_hold("team-1", "alice", at=now, hold_until=datetime(2026, 7, 1, tzinfo=timezone.utc))
    dep_repo.mark_restored("team-1", "alice", at=now)

    with connect_sqlite(db_path) as conn:
        conn.begin_write()
        conn.execute(
            "INSERT INTO person_held_rows (held_row_id, team_id, person_id, position, source_table, row_json, held_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "held-unrestorable-1",
                "team-1",
                "alice",
                0,
                "person_departure_sweeps",
                json.dumps({"team_id": "team-rogue"}),
                now.isoformat(),
            ),
        )
        conn.commit()

    deps = SimpleNamespace(departures=dep_repo, team_id="team-1", layout=None)
    outcome = PersonWorkOutcomeV1(person_id="alice", standing="active")
    asyncio.run(_restore_held_records_with_deps(deps, "alice", outcome))

    assert outcome.restored_record_count == 0
    assert outcome.problems == ["1 held record(s) could not be put back and were kept for review."]
    assert dep_repo.held_row_count("team-1", "alice") == 1


def test_table_parameter_helpers_refuse_foreign_tables_at_runtime(tmp_path: Path) -> None:
    """Own-table helpers taking a table parameter refuse foreign tables at runtime."""

    from storage.execution_control_repository import SqliteExecutionControlRepository
    from storage.memory_graph_repository import SqliteMemoryGraphRepository

    exec_repo = SqliteExecutionControlRepository(str(tmp_path / "exec.db"))
    with pytest.raises(ValueError, match="not an allowed immutable execution table"):
        exec_repo._put_immutable(
            table="scheduled_messages",
            id_column="schedule_id",
            record_id="s-1",
            model=None,  # type: ignore[arg-type]
            model_type=object,  # type: ignore[arg-type]
        )

    mg_repo = SqliteMemoryGraphRepository(str(tmp_path / "mg.db"), vector_enabled=False)
    with connect_sqlite(str(tmp_path / "mg.db")) as conn:
        with pytest.raises(ValueError, match="not an allowed memory graph migration table"):
            mg_repo._rename_or_copy_column(conn, "objectives", "old_col", "new_col", "TEXT")
