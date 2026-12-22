"""The in-place upgrade test option (tests/upgrade_schemas.py) and its fixture."""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import ModuleType, SimpleNamespace

import pytest

from scripts.upgrade_schema_fixture import is_vector_table
from storage.config import resolve_storage_settings
from tests import upgrade_schemas
from tests.upgrade_schemas import (
    _Schemas,
    previous_minor_fixture,
    previous_minor_postgres_fixture,
    read_schema_statements,
)

FIXTURE = previous_minor_fixture()
POSTGRES_FIXTURE = previous_minor_postgres_fixture()


def test_the_previous_minor_versions_tables_load_into_an_empty_database():
    # What it checks is 0.10's; it changes when UPGRADE_FROM moves to 0.11.
    statements = read_schema_statements(FIXTURE)

    conn = sqlite3.connect(":memory:")
    conn.isolation_level = None
    conn.execute("BEGIN")
    for statement in statements:
        if is_vector_table(statement):
            continue
        conn.execute(statement)
    conn.execute("COMMIT")

    names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {
        "scheduled_messages",
        "change_ledger",
        "knowledge_pages",
        "pinned_memory_facts_active",
        "team_services_steering_sessions",
    } <= names
    # 0.10 ledger entries carry changed_fields.
    assert "changed_fields" in {row[1] for row in conn.execute("PRAGMA table_info(change_ledger)")}
    assert "memory_graph_vector_records" in names
    # Created only by tests that need the Cedar authorizer built.
    assert "tool_setup_runs" in names
    assert "embedding_profile_id" in {row[1] for row in conn.execute("PRAGMA table_info(memory_entities)")}
    assert "memory_review_status" in {row[1] for row in conn.execute("PRAGMA table_info(conversation_task_links)")}
    conn.close()


def test_databases_stores_create_start_with_the_older_tables_and_tests_own_do_not(tmp_path, monkeypatch):
    from storage.heartbeat_repository import create_heartbeat_repository
    from storage.sqlite_connection import connect_sqlite

    schemas = _Schemas(seed=("CREATE TABLE older (value TEXT)",), capture=None)
    monkeypatch.setattr(sqlite3, "connect", schemas.connect)
    store_path = tmp_path / "heartbeat.db"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(store_path)}})

    create_heartbeat_repository(settings, logger=logging.getLogger("test"))
    with connect_sqlite(str(store_path)) as conn:
        assert {"older", "heartbeat_items"} <= _tables(conn)
        conn.execute("INSERT INTO older VALUES ('kept')")
    create_heartbeat_repository(settings, logger=logging.getLogger("test"))  # Not new any more.
    with connect_sqlite(str(store_path)) as conn:
        assert conn.execute("SELECT value FROM older").fetchall() == [("kept",)]

    with connect_sqlite(str(tmp_path / "own.db")) as own:  # A test's own database keeps what it builds.
        assert _tables(own) == set()
    assert _tables(sqlite3.connect(":memory:")) == set()


def test_a_store_opened_through_a_tests_connect_wrapper_still_starts_with_the_older_tables(tmp_path, monkeypatch):
    from storage.heartbeat_repository import create_heartbeat_repository
    from tests.loop_storage_support import record_loop_opens

    schemas = _Schemas(seed=("CREATE TABLE older (value TEXT)",), capture=None)
    monkeypatch.setattr(sqlite3, "connect", schemas.connect)
    store_path = tmp_path / "heartbeat.db"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(store_path)}})
    with record_loop_opens(monkeypatch):  # Wraps sqlite3.connect; the store still decides.
        create_heartbeat_repository(settings, logger=logging.getLogger("test"))

    with upgrade_schemas._original_connect(str(store_path)) as conn:
        assert {"older", "heartbeat_items"} <= _tables(conn)


def test_a_seeding_failure_fails_the_run_even_when_product_code_catches_it(tmp_path, monkeypatch):
    schemas = _Schemas(seed=("CREATE TABLE broken (",), capture=None)
    schemas.test = "tests/test_status.py::catches_everything"
    monkeypatch.setattr(schemas, "_product_caller", lambda: True)
    try:  # As product code that logs every error and carries on.
        schemas.connect(str(tmp_path / "store.db"))
    except Exception:
        pass
    session = SimpleNamespace(exitstatus=pytest.ExitCode.OK)
    schemas.pytest_sessionfinish(session=session, exitstatus=0)

    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED
    lines: list[str] = []
    schemas.pytest_terminal_summary(SimpleNamespace(write_line=lambda line, **markup: lines.append(line)))
    assert lines == [
        "--upgrade-from failed 1 time(s); the first: tests/test_status.py::catches_everything: "
        f"--upgrade-from could not create its tables in {str(tmp_path / 'store.db')!r}: incomplete input"
    ]


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def test_capture_records_the_tables_product_code_creates_and_not_the_tests_own(tmp_path, monkeypatch):
    from scripts.upgrade_schema_fixture import build
    from storage.heartbeat_repository import create_heartbeat_repository

    capture = tmp_path / "capture.sql"
    schemas = _Schemas(seed=(), capture=capture)
    monkeypatch.setattr(sqlite3, "connect", schemas.connect)

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "heartbeat.db")}})
    create_heartbeat_repository(settings, logger=logging.getLogger("test"))
    own = sqlite3.connect(str(tmp_path / "own.db"))
    own.execute("CREATE TABLE test_only (value TEXT)")
    own.close()
    fixture_only = build(["CREATE TABLE fixture_test_only (value TEXT)"])
    fixture_only.close()
    schemas.finish(passed=True)

    captured = read_schema_statements(capture)
    assert any(statement.startswith("CREATE TABLE IF NOT EXISTS heartbeat_items") for statement in captured)
    assert not any("test_only" in statement for statement in captured)


def test_capture_records_the_columns_an_upgrade_step_adds(tmp_path, monkeypatch):
    from storage.sqlite_connection import connect_sqlite
    from storage.table_columns import ensure_column

    capture = tmp_path / "capture.sql"
    schemas = _Schemas(seed=(), capture=capture)
    monkeypatch.setattr(sqlite3, "connect", schemas.connect)
    with connect_sqlite(str(tmp_path / "older.db")) as conn:
        conn.execute("CREATE TABLE older (value TEXT)")  # The test's own older table.
        ensure_column(conn, "older", "added", "TEXT")
    schemas.finish(passed=True)

    # Replayed after the release's own CREATE TABLE, it gives the table the
    # form a real database of that release has (scripts/upgrade_schema_fixture.py).
    assert read_schema_statements(capture) == ("ALTER TABLE older ADD COLUMN added TEXT",)
    assert capture.read_text().startswith("-- release: ")


def _report(nodeid: str, outcome: str) -> SimpleNamespace:
    return SimpleNamespace(nodeid=nodeid, failed=outcome == "failed", skipped=outcome == "skipped")


@pytest.mark.parametrize(
    ("reports", "exitstatus"),
    [
        ([("tests/a.py::t", "failed")], 1),  # A test that failed may be the only one creating a table.
        ([], 2),  # Stopped early (interrupted, or -x after a failure): later tests never ran.
    ],
)
def test_capture_from_a_run_that_did_not_pass_is_not_saved(tmp_path, reports, exitstatus):
    capture = tmp_path / "capture.sql"
    schemas = _Schemas(seed=(), capture=capture)
    schemas._captured["CREATE TABLE IF NOT EXISTS kept (value TEXT)"] = None
    for nodeid, outcome in reports:
        schemas.pytest_runtest_logreport(_report(nodeid, outcome))
    schemas.pytest_sessionfinish(session=SimpleNamespace(exitstatus=exitstatus), exitstatus=exitstatus)

    assert not capture.exists()
    lines: list[tuple[str, dict]] = []
    schemas.pytest_terminal_summary(SimpleNamespace(write_line=lambda line, **markup: lines.append((line, markup))))
    assert lines and "not saved" in lines[0][0] and lines[0][1]["red"]


def test_capture_lists_the_tests_its_run_skipped(tmp_path):
    from scripts.upgrade_schema_fixture import skipped_tests

    capture = tmp_path / "capture.sql"
    schemas = _Schemas(seed=(), capture=capture)
    schemas._captured["CREATE TABLE IF NOT EXISTS kept (value TEXT)"] = None
    schemas.pytest_collectreport(_report("tests/test_module_skip.py", "skipped"))
    schemas.pytest_runtest_logreport(_report("tests/a.py::needs_cedar", "skipped"))
    schemas.pytest_runtest_logreport(_report("tests/a.py::passes", "passed"))
    expected_failure = _report("tests/a.py::xfail", "skipped")
    expected_failure.wasxfail = "known"  # It ran.
    schemas.pytest_runtest_logreport(expected_failure)
    schemas.pytest_sessionfinish(session=SimpleNamespace(exitstatus=0), exitstatus=0)

    assert skipped_tests(capture) == ["tests/test_module_skip.py", "tests/a.py::needs_cedar"]
    assert read_schema_statements(capture) == ("CREATE TABLE IF NOT EXISTS kept (value TEXT)",)
    lines: list[tuple[str, dict]] = []
    schemas.pytest_terminal_summary(SimpleNamespace(write_line=lambda line, **markup: lines.append((line, markup))))
    assert "2 skipped test(s)" in lines[0][0] and lines[0][1]["yellow"]


@pytest.mark.own_database
def test_upgraded_db_with_unloadable_vec0_entry_opens_stores_runs_cleanup_retention_and_growth_checks(
    tmp_path: Path,
) -> None:
    """An upgraded 0.10.x SQLite database retaining an unloadable vec0 sqlite_master entry and all 12 shadow tables works cleanly across current stores, history cleanup, manager retention, and storage-growth inspection."""
    from datetime import datetime, timezone
    from assistant_gateway.storage_growth import _sqlite_top_tables_fallback, sqlite_top_tables
    from storage.conversation_repository import create_conversation_repository
    from storage.heartbeat_repository import create_heartbeat_repository
    from storage.history_cleanup_repository import (
        ConversationSelectionV1,
        HistoryCleanupPlanV1,
        HistoryCleanupRepository,
    )
    from storage.knowledge_repository import create_knowledge_repository
    from storage.manager_retention import build_manager_retention_handlers
    from storage.person_storage_usage_repository import PersonStorageUsageRepository
    from storage.pinned_memory_repository import create_pinned_memory_repository
    from storage.retention_rules import RetentionProcess, RetentionSettingGroup, rules_for_owner
    from storage.retention_runner import run_retention_pass
    from storage.task_archive_repository import create_task_archive_repository

    statements = read_schema_statements(FIXTURE)
    vector_stmt = next(stmt for stmt in statements if is_vector_table(stmt))
    path = tmp_path / "upgraded_vec0.db"
    shadow_tables = (
        "memory_graph_vectors_rowids",
        "memory_graph_vectors_chunks",
        "memory_graph_vectors_vector_chunks00",
        "memory_graph_vectors_metadatachunks00",
        "memory_graph_vectors_metadatachunks01",
        "memory_graph_vectors_metadatachunks02",
        "memory_graph_vectors_metadatachunks03",
        "memory_graph_vectors_metadatatext00",
        "memory_graph_vectors_metadatatext01",
        "memory_graph_vectors_metadatatext02",
        "memory_graph_vectors_metadatatext03",
        "memory_graph_vectors_info",
    )
    conn = sqlite3.connect(str(path))
    try:
        with conn:
            for stmt in statements:
                if is_vector_table(stmt):
                    continue
                conn.execute(stmt)
            for shadow in shadow_tables:
                conn.execute(f"CREATE TABLE {shadow} (id INTEGER PRIMARY KEY, payload BLOB)")
                conn.execute(f"INSERT INTO {shadow} (payload) VALUES (?)", (b"legacy_vec_payload",))
            conn.execute("PRAGMA writable_schema = ON")
            conn.execute(
                "INSERT INTO sqlite_master (type, name, tbl_name, rootpage, sql) "
                "VALUES ('table', 'memory_graph_vectors', 'memory_graph_vectors', 0, ?)",
                (vector_stmt,),
            )
            conn.execute("PRAGMA writable_schema = OFF")
            conn.execute(
                "INSERT INTO memory_graph_vector_index_state VALUES ('default', 'sqlite_vec', 2, '0.1.9', 'old', 'old')"
            )
            conn.execute(
                "INSERT INTO memory_graph_vector_records "
                "(vec_rowid, record_kind, record_id, subject_id, embedding_profile_id, embedding_dimension, updated_at) "
                "VALUES (1, 'case_memory', 'case_legacy_010', 'subj_1', '', 2, '2026-01-01T00:00:00+00:00')"
            )
            conn.execute(
                "INSERT INTO case_memories (case_memory_id, task_id, conversation_id, case_type, created_at) "
                "VALUES ('case_legacy_010', 'task_old', 'conv_old', 'task', '2026-01-01T00:00:00+00:00')"
            )
            conn.execute(
                "INSERT INTO task_turn_deltas (delta_id, task_id, conversation_id, source_kind, turn_kind, extracted_at) "
                "VALUES ('d_old', 'task_old', 'conv_old', 'turn', 'summary', '2026-01-01T00:00:00+00:00')"
            )
            conn.execute(
                "INSERT INTO task_state_snapshots (snapshot_id, task_id, conversation_id, through_turn_index, created_at) "
                "VALUES ('s_1', 'task_snap', 'conv_keep', 1, '2026-01-01T00:00:00+00:00'), "
                "('s_2', 'task_snap', 'conv_keep', 2, '2026-01-02T00:00:00+00:00')"
            )
    finally:
        conn.close()

    # 1. Open active current stores against the upgraded DB holding an unloadable vec0 entry.
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(path)}}, base_dir=str(tmp_path))
    create_conversation_repository(settings, logger=logging.getLogger("test.vec0"), artifacts_dir=tmp_path / "art")
    create_task_archive_repository(settings, logger=logging.getLogger("test.vec0"))
    create_pinned_memory_repository(settings, logger=logging.getLogger("test.vec0"))
    create_knowledge_repository(settings)
    create_heartbeat_repository(settings, logger=logging.getLogger("test.vec0"))
    PersonStorageUsageRepository(settings)
    cleanup_repo = HistoryCleanupRepository(settings)

    # 2. Storage-growth table inspection (dbstat and non-dbstat fallback) skips unloadable vec0 cleanly.
    top_report = sqlite_top_tables(path, limit=10)
    assert isinstance(top_report.tables, tuple)
    with sqlite3.connect(str(path)) as check_conn:
        fallback_report = _sqlite_top_tables_fallback(check_conn, limit=10)
        assert fallback_report.approximate is True
        assert all(tbl != "memory_graph_vectors" for tbl, _ in fallback_report.tables)

    # 3. Manager retention prunes legacy task_state_snapshots safely with unloadable vec0 present.
    handlers = build_manager_retention_handlers(settings)
    rules = tuple(r for r in rules_for_owner(RetentionProcess.MANAGER) if r.rule_id == "task_state_snapshots_cap")
    outcome = run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=rules,
        handlers=handlers,
        group_days={
            RetentionSettingGroup.QUIET_SCHEDULED_RUNS.value: 14,
            RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90,
            RetentionSettingGroup.EXECUTION_RECORDS.value: 60,
        },
        record_path=tmp_path / "state" / "retention_run_manager.json",
        dry_run_override=False,
        now=datetime(2026, 12, 22, tzinfo=timezone.utc),
    )
    assert outcome.succeeded is True
    with sqlite3.connect(str(path)) as check_conn:
        remaining_snaps = [r[0] for r in check_conn.execute("SELECT snapshot_id FROM task_state_snapshots").fetchall()]
        assert remaining_snaps == ["s_2"]

    # 4. History cleanup purges case_memories, task_turn_deltas, metadata tables, and all 12 vec0 shadow tables.
    now_iso = "2026-12-22T00:00:00+00:00"
    expires_iso = "2026-12-29T00:00:00+00:00"
    plan = HistoryCleanupPlanV1(
        order_id="ord_vec0_upgrade",
        team_id="team_1",
        person_id="person_1",
        actor_agent_id="lead_1",
        actor_agent_type="TeamArchitect",
        source_task_id="task_cleanup",
        authority_mode="agreement",
        what="conversations",
        created_at=now_iso,
        expires_at=expires_iso,
        selected_at=now_iso,
        conversations=(
            ConversationSelectionV1(
                conversation_id="conv_old",
                whole=True,
                through_turn_index=1,
                turns=1,
                first_at="2026-01-01T00:00:00+00:00",
                last_at="2026-01-01T00:00:00+00:00",
                text_chars=10,
            ),
        ),
    )
    cleanup_repo.save_plan(plan, at=datetime(2026, 12, 22, tzinfo=timezone.utc))
    assert cleanup_repo.start_deleting(
        "ord_vec0_upgrade",
        approval={"mode": "agreement"},
        artifact_paths=[],
        at=datetime(2026, 12, 22, tzinfo=timezone.utc),
    )
    cleanup_repo.delete_manager_records(plan, task_ids=[], turn_task_ids=["task_old"])
    with sqlite3.connect(str(path)) as check_conn:
        assert check_conn.execute("SELECT COUNT(*) FROM case_memories").fetchone()[0] == 0
        assert check_conn.execute("SELECT COUNT(*) FROM task_turn_deltas").fetchone()[0] == 0
        assert check_conn.execute("SELECT COUNT(*) FROM memory_graph_vector_records").fetchone()[0] == 0
        assert check_conn.execute("SELECT COUNT(*) FROM memory_graph_vector_index_state").fetchone()[0] == 0
        for shadow in shadow_tables:
            assert check_conn.execute(f"SELECT COUNT(*) FROM {shadow}").fetchone()[0] == 0, shadow


def test_configured_alternate_driver_seeds_and_captures_an_active_store(tmp_path, monkeypatch):
    from functools import partial
    import storage.repository_base as repo_base
    from storage.heartbeat_repository import create_heartbeat_repository

    # A separate module has a separate connect attribute, as pysqlite3 does.
    driver = ModuleType("alternate_sqlite")
    driver.__dict__.update(sqlite3.__dict__)
    driver.connect = upgrade_schemas._original_connect
    monkeypatch.setattr(upgrade_schemas, "_DRIVERS", (driver,))
    monkeypatch.setitem(upgrade_schemas._ORIGINAL_CONNECTS, driver, driver.connect)
    monkeypatch.setattr(repo_base, "connect_sqlite", partial(repo_base.connect_sqlite, sqlite_module=driver))
    fixture = tmp_path / "older.sql"
    fixture.write_text("CREATE TABLE older (value TEXT);\n")
    capture = tmp_path / "capture.sql"
    options = {"--upgrade-from": str(fixture), "--capture-schema": str(capture)}
    plugins: list[object] = []
    config = SimpleNamespace(
        getoption=options.get, stash={}, pluginmanager=SimpleNamespace(register=lambda plugin, name: plugins.append(plugin))
    )
    upgrade_schemas.pytest_configure(config)
    try:
        db_path = tmp_path / "heartbeat.db"
        settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
        repo = create_heartbeat_repository(settings, logger=logging.getLogger("test.alt_driver"))
        with repo._connect() as conn:
            assert "older" in _tables(conn)
    finally:
        upgrade_schemas.pytest_unconfigure(config)
    plugins[0].pytest_sessionfinish(session=SimpleNamespace(exitstatus=0), exitstatus=0)
    assert any("CREATE TABLE IF NOT EXISTS heartbeat_items" in statement for statement in read_schema_statements(capture))
    assert driver.connect is upgrade_schemas._original_connect


def test_concurrent_first_open_seeds_once(tmp_path, monkeypatch):
    from storage.heartbeat_repository import create_heartbeat_repository

    path = tmp_path / "heartbeat.db"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(path)}})
    barrier = Barrier(2, timeout=10)
    is_new = upgrade_schemas._is_new_database

    def simultaneous_first_open(target):
        new = is_new(target)
        if new and str(target) == str(path):
            barrier.wait()
        return new

    schemas = _Schemas(seed=("CREATE TABLE older (value TEXT)",), capture=None)
    monkeypatch.setattr(upgrade_schemas, "_is_new_database", simultaneous_first_open)
    monkeypatch.setattr(sqlite3, "connect", schemas.connect)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(create_heartbeat_repository, settings, logger=logging.getLogger("test")) for _ in range(2)]
        for result in results:
            result.result(timeout=15)
    with upgrade_schemas._original_connect(str(path)) as conn:
        assert {"older", "heartbeat_items"} <= _tables(conn)


def test_spawn_only_store_uses_previous_tables_and_is_captured(tmp_path):
    root = tmp_path / "spawn"
    capture = tmp_path / "spawn.sql"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider",
         "tests/test_knowledge_concurrency.py::test_write_limit_is_exact_across_processes[sqlite]",
         "--upgrade-from", str(FIXTURE), "--capture-schema", str(capture), "--basetemp", str(root)],
        cwd=FIXTURE.parents[3],
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "true"},
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    path, = root.rglob("knowledge.db")
    with upgrade_schemas._original_connect(str(path)) as conn:
        assert {"scheduled_messages", "pinned_memory_facts_active", "knowledge_pages"} <= _tables(conn)
    assert any("CREATE TABLE IF NOT EXISTS knowledge_pages" in statement for statement in read_schema_statements(capture))


def test_the_previous_minor_versions_postgres_fixture_is_well_formed_and_complete():
    """Verify 0.10-postgres.sql captures all 0.10 PostgreSQL tables, indexes, and triggers
    in valid PostgreSQL replay order."""
    from scripts.capture_postgres_schema import _parse_table_columns, _split_top_level

    assert POSTGRES_FIXTURE.is_file(), f"Missing PostgreSQL upgrade fixture: {POSTGRES_FIXTURE}"
    text = POSTGRES_FIXTURE.read_text(encoding="utf-8")
    assert "v0.10.0" in text
    assert "upgrade-postgres" in text
    assert "scripts/capture_postgres_schema.py" in text
    statements = read_schema_statements(POSTGRES_FIXTURE)
    assert len(statements) >= 300

    table_defs: dict[str, str] = {}
    table_cols: dict[str, set[str]] = {}
    for stmt in statements:
        upper = stmt.upper()
        if upper.startswith("CREATE TABLE"):
            tbl, cols = _parse_table_columns(stmt)
            assert tbl is not None, f"Unparseable CREATE TABLE: {stmt}"
            # PostgreSQL rejects forward FOREIGN KEY references; every target must precede referrers.
            for ref in re.findall(r"\bREFERENCES\s+(?:public\.)?\"?([a-zA-Z_][a-zA-Z0-9_]*)\"?", stmt, re.I):
                ref_l = ref.lower()
                assert ref_l == tbl or ref_l in table_defs, (
                    f"Table {tbl} references {ref_l} before {ref_l} is created"
                )
            table_defs[tbl] = stmt
            table_cols[tbl] = set(cols)
        elif upper.startswith("ALTER TABLE"):
            am = re.match(
                r"^ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s+ADD\s+(?:COLUMN\s+)?(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z_][a-zA-Z0-9_]*)",
                stmt,
                re.I,
            )
            assert am is not None, f"Unparseable ALTER TABLE: {stmt}"
            tbl, col = am.group(1).lower(), am.group(2).lower()
            assert tbl in table_cols, f"ALTER TABLE references unknown table {tbl}"
            table_cols[tbl].add(col)
        elif upper.startswith(("CREATE INDEX", "CREATE UNIQUE INDEX")):
            im = re.match(
                r"^CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s+ON\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+USING\s+[a-zA-Z_][a-zA-Z0-9_]*)?\s*\((.+?)\)(?:\s+WHERE\s+(.+))?$",
                stmt,
                re.I,
            )
            assert im is not None, f"Unparseable CREATE INDEX: {stmt}"
            idx, tbl, cols_expr, where_clause = im.group(1), im.group(2).lower(), im.group(3), im.group(4)
            assert tbl in table_cols, f"Index {idx} references unknown table {tbl}"
            for part in _split_top_level(cols_expr):
                col_token = part.strip().split()[0].strip('"').lower()
                if col_token.isidentifier():
                    assert col_token in table_cols[tbl], (
                        f"Index {idx} references missing column {tbl}.{col_token}"
                    )
            if where_clause:
                sql_keywords = {"and", "or", "not", "is", "null", "true", "false", "in"}
                stripped_literals = re.sub(r"'[^']*'", "", where_clause)
                for ident in re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", stripped_literals):
                    if ident.lower() not in sql_keywords:
                        assert ident.lower() in table_cols[tbl], (
                            f"Partial index {idx} WHERE clause references missing column {tbl}.{ident}"
                        )

    assert {
        "scheduled_messages",
        "change_ledger",
        "knowledge_pages",
        "knowledge_page_search",
        "pinned_memory_facts_active",
        "tool_setup_runs",
        "retired_task_runtime",
        "durable_owner_scope_reconciliation_archive",
        "gateway_adapter_registrations",
        "memory_entities",
        "conversation_task_links",
    } <= set(table_defs)
    # 0.10 change_ledger already carries changed_fields.
    assert "changed_fields" in table_defs["change_ledger"]
    # Every 0.9 release added these columns when its stores opened.
    assert any(
        "embedding_profile_id" in stmt
        for stmt in statements
        if "memory_entities" in stmt
    )
    assert any(
        "memory_review_status" in stmt
        for stmt in statements
        if "conversation_task_links" in stmt
    )
    assert any("CREATE OR REPLACE FUNCTION knowledge_page_search_sync" in stmt for stmt in statements)
    assert any("CREATE OR REPLACE TRIGGER knowledge_page_search_sync" in stmt for stmt in statements)

    # Phase 0.5 CI alignment: tests.yml and start_service.py match Dockerfile.bundle PostgreSQL 18,
    # and security-quality.yml covers custom_transport/, installation_authority/, and team_services/.
    repo_root = POSTGRES_FIXTURE.parents[3]
    dockerfile = (repo_root / "Dockerfile.bundle").read_text(encoding="utf-8")
    assert "ARG POSTGRES_MAJOR=18" in dockerfile
    tests_yml = (repo_root / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    start_svc = (repo_root / ".github" / "runner" / "start_service.py").read_text(encoding="utf-8")
    assert "postgres:18-alpine" in tests_yml and "postgres:16-alpine" not in tests_yml
    assert "postgres:18-alpine" in start_svc and "postgres:16-alpine" not in start_svc
    sec_yml = (repo_root / ".github" / "workflows" / "security-quality.yml").read_text(encoding="utf-8")
    for pkg in ("custom_transport/", "installation_authority/", "team_services/"):
        assert sec_yml.count(pkg) >= 2, f"{pkg} should be checked by both Ruff and Vulture in security-quality.yml"


def test_postgres_store_initializers_import_and_open_cleanly_with_recording_driver(tmp_path: Path):
    """Verify in the hermetic suite that every PostgreSQL initializer imports and opens cleanly,
    that upgrading the replayed 0.10 fixture produces the exact fresh 0.11 column set for every
    shared table, and that no storage/*.py module containing CREATE TABLE is silently skipped."""
    import psycopg
    from psycopg.conninfo import make_conninfo
    from scripts.capture_postgres_schema import open_all_postgres_stores, recording_psycopg_driver
    from storage.change_ledger_schema import ensure_ledger_tables
    from storage.postgres_connection import connect_postgres
    from storage.sql_dialect import POSTGRES

    assert callable(make_conninfo)
    assert callable(ensure_ledger_tables)
    assert callable(connect_postgres)
    assert POSTGRES is not None

    scoped = make_conninfo(
        "postgresql://postgres:postgres@127.0.0.1:5432/ua_test",
        options="-csearch_path=ua_upg09_hermetic",
    )
    assert "search_path=ua_upg09_hermetic" in scoped

    # 1. Fresh 0.10 schema open
    with recording_psycopg_driver() as fresh_state:
        opened, errors = open_all_postgres_stores(
            scoped,
            artifacts_dir=str(tmp_path / "fresh_artifacts"),
            logger=logging.getLogger("test.pg_upgrade_fresh"),
            strict=True,
        )
    assert errors == []
    assert len(opened) >= 35
    assert "storage.change_ledger_schema.ensure_ledger_tables" in opened
    assert "changed_fields" in fresh_state.tables_cols.get("change_ledger", set())
    assert "knowledge_page_search" in fresh_state.tables_cols

    # 2. C39: Upgraded 0.9 -> 0.10 schema must match fresh 0.10 column sets for every shared table
    fixture_statements = read_schema_statements(POSTGRES_FIXTURE)
    with recording_psycopg_driver() as upgraded_state:
        with psycopg.connect(scoped) as conn:
            for stmt in fixture_statements:
                conn.execute(stmt)
        fixture_tables = set(upgraded_state.tables_cols)
        _opened_upg, errors_upg = open_all_postgres_stores(
            scoped,
            artifacts_dir=str(tmp_path / "upgraded_artifacts"),
            logger=logging.getLogger("test.pg_upgrade_seeded"),
            strict=True,
        )
    assert errors_upg == []
    missing_tables = sorted(set(fresh_state.tables_cols) - set(upgraded_state.tables_cols))
    assert missing_tables == [], (
        f"Upgraded 0.10->0.11 PostgreSQL schema is missing fresh 0.11 tables: {missing_tables}"
    )
    missing_fresh_cols = {
        table: sorted(fresh_state.tables_cols[table] - upgraded_state.tables_cols[table])
        for table in sorted(fresh_state.tables_cols)
        if not (fresh_state.tables_cols[table] <= upgraded_state.tables_cols[table])
    }
    assert missing_fresh_cols == {}, (
        f"Upgraded 0.10->0.11 PostgreSQL schema is missing fresh 0.11 columns: {missing_fresh_cols}"
    )
    shared_tables = sorted(fixture_tables & set(fresh_state.tables_cols))
    assert len(shared_tables) >= 150
    mismatches: dict[str, tuple[set[str], set[str]]] = {}
    for table in shared_tables:
        missing = fresh_state.tables_cols[table] - upgraded_state.tables_cols[table]
        extra = upgraded_state.tables_cols[table] - fresh_state.tables_cols[table]
        if missing or extra:
            mismatches[table] = (missing, extra)
    assert mismatches == {}, f"Upgraded 0.10->0.11 PostgreSQL columns differ from fresh 0.11: {mismatches}"

    # 3. C39: Every storage/*.py module containing CREATE TABLE must be opened directly or explicitly
    # accounted for as a helper whose tables another opened store creates (so new stores aren't silently skipped).
    opened_modules = {".".join(name.split(".")[:2]) for name in opened}
    transitive_or_doc_modules = {
        "storage.db_locks",  # docstring example only
        "storage.deferred_messages_sql",  # called by runtime_state_repository
        "storage.runtime_snapshot_maintenance",  # offline repair helper (capture-only)
        "storage.schedule_occurrences",  # called by schedule_repository
        "storage.sqlite_connection",  # docstring/SQLite helper
        "storage.table_columns",  # docstring example only
        "storage.team_late_work_sql",  # called by team_custody_repository
        "storage.team_steering_sql",  # called by team_custody_repository
        "storage.thread_record_sql",  # called by runtime_state_repository
        "storage.work_ledger_sql",  # called by runtime_state_repository
    }
    storage_dir = POSTGRES_FIXTURE.parents[3] / "storage"
    ddl_modules = {
        f"storage.{py.stem}"
        for py in sorted(storage_dir.glob("*.py"))
        if "CREATE TABLE" in py.read_text(encoding="utf-8").upper()
    }
    unaccounted = sorted(ddl_modules - opened_modules - transitive_or_doc_modules)
    assert unaccounted == [], (
        f"New storage modules with CREATE TABLE are not covered by open_all_postgres_stores: {unaccounted}"
    )


@pytest.mark.live
@pytest.mark.postgres
def test_live_postgres_upgrade_from_previous_minor_fixture(tmp_path: Path):
    """Replay 0.10-postgres.sql into an isolated schema on live PostgreSQL, open every 0.11
    store initializer, and compare every shared table's columns against a fresh 0.11 schema."""
    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN") or os.environ.get("POSTGRES_DSN")
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN or POSTGRES_DSN is required for live PostgreSQL upgrade tests")
    import secrets
    import psycopg
    from psycopg.conninfo import make_conninfo
    from scripts.capture_postgres_schema import open_all_postgres_stores

    token = secrets.token_hex(6)
    upgraded_schema = f"ua_upg10_{token}"
    fresh_schema = f"ua_fresh11_{token}"
    upgraded_dsn = make_conninfo(dsn, options=f"-csearch_path={upgraded_schema}")
    fresh_dsn = make_conninfo(dsn, options=f"-csearch_path={fresh_schema}")
    statements = read_schema_statements(POSTGRES_FIXTURE)
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(f"CREATE SCHEMA {upgraded_schema}")
        admin.execute(f"CREATE SCHEMA {fresh_schema}")
    try:
        with psycopg.connect(upgraded_dsn) as conn:
            for stmt in statements:
                conn.execute(stmt)
            conn.commit()
        opened_upg, errors_upg = open_all_postgres_stores(
            upgraded_dsn,
            artifacts_dir=str(tmp_path / "upgraded_artifacts"),
            logger=logging.getLogger("test.pg_upgrade"),
            strict=True,
        )
        assert errors_upg == []
        assert "storage.change_ledger_schema.ensure_ledger_tables" in opened_upg

        _opened_fresh, errors_fresh = open_all_postgres_stores(
            fresh_dsn,
            artifacts_dir=str(tmp_path / "fresh_artifacts"),
            logger=logging.getLogger("test.pg_fresh"),
            strict=True,
        )
        assert errors_fresh == []

        def _schema_columns(schema_name: str) -> dict[str, set[str]]:
            result: dict[str, set[str]] = {}
            with psycopg.connect(dsn) as conn:
                rows = conn.execute(
                    "SELECT table_name, column_name FROM information_schema.columns "
                    "WHERE table_schema = %s",
                    (schema_name,),
                ).fetchall()
            for table_name, column_name in rows:
                result.setdefault(str(table_name), set()).add(str(column_name))
            return result

        upg_cols = _schema_columns(upgraded_schema)
        fresh_cols = _schema_columns(fresh_schema)
        assert "changed_fields" in upg_cols.get("change_ledger", set())
        missing_tables = sorted(set(fresh_cols) - set(upg_cols))
        assert missing_tables == [], (
            f"Live PostgreSQL upgraded schema is missing fresh 0.10 tables: {missing_tables}"
        )
        missing_fresh_cols = {
            t: sorted(fresh_cols[t] - upg_cols[t])
            for t in sorted(fresh_cols)
            if not (fresh_cols[t] <= upg_cols[t])
        }
        assert missing_fresh_cols == {}, (
            f"Live PostgreSQL upgraded schema is missing fresh 0.10 columns: {missing_fresh_cols}"
        )
        shared = sorted(set(upg_cols) & set(fresh_cols))
        assert len(shared) >= 125
        mismatches = {
            t: (fresh_cols[t] - upg_cols[t], upg_cols[t] - fresh_cols[t])
            for t in shared
            if fresh_cols[t] != upg_cols[t]
        }
        assert mismatches == {}, f"Live PostgreSQL upgraded columns differ from fresh 0.10: {mismatches}"
    finally:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(f"DROP SCHEMA IF EXISTS {upgraded_schema} CASCADE")
            admin.execute(f"DROP SCHEMA IF EXISTS {fresh_schema} CASCADE")


@pytest.mark.own_database
def test_previous_minor_conversation_store_upgrades_epoch_snapshot_columns_and_working_briefs(
    tmp_path: Path,
) -> None:
    from storage.conversation_repository import create_conversation_repository

    statements = read_schema_statements(FIXTURE)
    db_path = tmp_path / "upgraded_conv.db"
    conn = sqlite3.connect(str(db_path))
    with conn:
        for statement in statements:
            if is_vector_table(statement):
                continue
            conn.execute(statement)
        conn.execute(
            """
            INSERT INTO conversation_threads (
                conversation_id, team_id, owner_canonical_user_id, owner_agent_id,
                owner_agent_name, requester_name, requester_id, root_task_id,
                latest_task_id, status, subject_preview, created_at, updated_at
            ) VALUES (
                'conv_old', 'team_1', 'person_1', 'lead', 'Lead', 'User', 'person_1',
                'task_1', 'task_1', 'active', 'Old thread',
                '2026-10-01T00:00:00+00:00', '2026-10-01T00:00:00+00:00'
            )
            """
        )
        conn.execute(
            """
            INSERT INTO conversation_context_epochs (
                context_epoch_id, conversation_id, epoch_index, owner_canonical_user_id,
                trigger, status, through_turn_index, preserved_suffix_start_turn,
                summary_json, summary_markdown, created_at, updated_at
            ) VALUES (
                'epoch_old', 'conv_old', 1, 'person_1',
                'post_turn', 'active', 4, 5,
                '{"goals": ["Old goal"]}', '### Goals\n- Old goal',
                '2026-10-01T00:00:00+00:00', '2026-10-01T00:00:00+00:00'
            )
            """
        )
    conn.close()

    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(db_path)}},
        base_dir=str(tmp_path),
    )
    repo = create_conversation_repository(
        settings,
        logger=logging.getLogger("test.upgrade_conv"),
        artifacts_dir=tmp_path / "artifacts",
    )

    legacy = repo.get_latest_context_epoch("conv_old")
    assert legacy is not None
    assert legacy["context_epoch_id"] == "epoch_old"
    assert legacy["through_turn_index"] == 4
    assert legacy["summary_markdown"] == "### Goals\n- Old goal"
    assert legacy["base_snapshot_json"] is None
    assert legacy["delta_rev"] == 0
    assert legacy["quality_degraded"] is False

    # Freeze Layer-2 snapshot in place onto the upgraded legacy epoch without losing summary state.
    frozen = repo.commit_context_epoch(
        conversation_id="conv_old",
        trigger="snapshot_init",
        expected_epoch_id="epoch_old",
        expected_snapshot_revision=legacy["snapshot_revision"],
        expected_delta_rev=legacy["delta_rev"],
        in_place_snapshot_only=True,
        base_snapshot_sha256="sha_upgraded",
        base_snapshot_json={"schema_version": 1, "sections": {}},
    )
    assert frozen["context_epoch_id"] == "epoch_old"
    assert frozen["through_turn_index"] == 4
    assert frozen["base_snapshot_sha256"] == "sha_upgraded"

    # task_working_briefs table is created and usable immediately after upgrade.
    saved_brief = repo.upsert_working_brief(
        lineage_key="task_1",
        owner_agent_id="lead",
        task_id="task_1",
        root_task_id="task_1",
        conversation_id="conv_old",
        team_id="team_1",
        owner_canonical_user_id="person_1",
        context_epoch_id="epoch_old",
        base_snapshot_sha256="sha_upgraded",
        active_topic="general",
        brief_json={"active_topic": "general"},
        brief_markdown="## Active Working Brief",
    )
    assert saved_brief["lineage_key"] == "task_1"
    assert repo.delete_working_brief(lineage_key="task_1", owner_agent_id="lead") == 1


@pytest.mark.own_database
def test_previous_minor_departure_and_pinned_memory_stores_add_epoch_columns_without_conversation_store(
    tmp_path: Path,
) -> None:
    """PersonDepartureRepository and PinnedMemoryRepository upgrade 0.9 epoch columns before ConversationStore opens."""
    from datetime import datetime, timezone

    from storage.person_departure_repository import PersonDepartureRepository
    from storage.pinned_memory_changes import MemoryWriter
    from storage.pinned_memory_repository import PinnedMemoryRepository, create_pinned_memory_repository

    statements = read_schema_statements(FIXTURE)

    def _seed_09_db(name: str) -> Path:
        db_path = tmp_path / name
        conn = sqlite3.connect(str(db_path))
        try:
            with conn:
                for stmt in statements:
                    if is_vector_table(stmt):
                        continue
                    conn.execute(stmt)
                conn.execute(
                    "INSERT INTO conversation_threads "
                    "(conversation_id, team_id, owner_canonical_user_id, owner_agent_id, status) "
                    "VALUES ('conv_09', 'team_1', 'person_1', 'lead', 'active')"
                )
                conn.execute(
                    "INSERT INTO conversation_context_epochs "
                    "(context_epoch_id, conversation_id, epoch_index, owner_canonical_user_id, trigger, status, "
                    "through_turn_index, preserved_suffix_start_turn, summary_json, summary_markdown) "
                    "VALUES ('epoch_09', 'conv_09', 1, 'person_1', 'post_turn', 'active', 2, 3, '{}', 'prior')"
                )
        finally:
            conn.close()
        return db_path

    # 1. Opening PersonDepartureRepository alone on a 0.9 DB adds epoch columns and clears snapshots cleanly.
    dep_db = _seed_09_db("dep_only_09.db")
    dep_settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(dep_db)}},
        base_dir=str(tmp_path),
    )
    dep_repo = PersonDepartureRepository(dep_settings)
    snapshots_cleared, _briefs_deleted = dep_repo.clear_departed_person_snapshots_and_briefs(
        team_id="team_1",
        person_id="person_1",
        standing="removed",
        at=datetime(2026, 12, 20, tzinfo=timezone.utc),
    )
    assert snapshots_cleared >= 1

    # 2. Opening PinnedMemoryRepository alone on a 0.9 DB adds epoch columns and deletes facts cleanly.
    mem_db = _seed_09_db("mem_only_09.db")
    mem_settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(mem_db)}},
        base_dir=str(tmp_path),
    )
    mem_repo: PinnedMemoryRepository = create_pinned_memory_repository(mem_settings)
    writer = MemoryWriter.system("team_1")
    created = mem_repo.create_usermem(
        canonical_user_id="person_1",
        fact_text="Remember preferred timezone is UTC",
        capacity=50,
        writer=writer,
    )
    assert created.fact is not None
    deleted = mem_repo.delete_usermem(
        canonical_user_id="person_1",
        memory_id=created.fact.memory_id,
        writer=writer,
    )
    assert deleted is not None
