"""Unit tests for shared SQL dialect helpers, repository mixins, and byte-exact row codecs."""

from __future__ import annotations

import ast
import json
import logging
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from storage.config import PostgresStorageSettings, SqliteStorageSettings, StorageSettings
from storage.repository_base import (
    DualBackendStore,
    PostgresRepositoryMixin,
    SqliteRepositoryMixin,
    create_backend_repository,
)
from storage.row_codecs import (
    FIXED_UTC_FORMAT,
    as_utc,
    chunks,
    iso_utc_fixed,
    json_dumps_compact,
    json_dumps_compact_unicode,
    json_dumps_sorted,
    json_loads_dict,
    opt_iso_utc_fixed,
    opt_parse_utc_naive_local,
    parse_utc,
    parse_utc_naive_local,
    parse_utc_str_optional,
    utc_now_iso,
)
from storage.sql_dialect import (
    POSTGRES,
    SQLITE,
    begin_row_claim,
    is_integrity_error,
    pg_advisory_xact_lock,
    table_exists,
)


class _RecordingConn:
    def __init__(self, *, fetchone_result: Any = None) -> None:
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.begin_write_calls = 0
        self._fetchone_result = fetchone_result

    def begin_write(self) -> None:
        self.begin_write_calls += 1

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        self.statements.append((sql, tuple(params)))
        result = MagicMock()
        result.fetchone.return_value = self._fetchone_result
        return result


# -- storage.sql_dialect -------------------------------------------------------


def test_sql_dialect_clauses_and_placeholders() -> None:
    assert SQLITE.is_sqlite and not SQLITE.is_postgres
    assert POSTGRES.is_postgres and not POSTGRES.is_sqlite

    assert SQLITE.bind == "?"
    assert POSTGRES.bind == "%s"

    assert SQLITE.for_update == ""
    assert SQLITE.for_share == ""
    assert SQLITE.for_update_skip_locked == ""

    assert POSTGRES.for_update == " FOR UPDATE"
    assert POSTGRES.for_share == " FOR SHARE"
    assert POSTGRES.for_update_skip_locked == " FOR UPDATE SKIP LOCKED"

    assert SQLITE.placeholders(1) == "?"
    assert SQLITE.placeholders(3) == "?, ?, ?"
    assert POSTGRES.placeholders(1) == "%s"
    assert POSTGRES.placeholders(3) == "%s, %s, %s"

    with pytest.raises(ValueError, match="at least 1"):
        SQLITE.placeholders(0)
    with pytest.raises(ValueError, match="at least 1"):
        POSTGRES.placeholders(-2)

    assert SQLITE.text_bytes("body") == "COALESCE(LENGTH(CAST(body AS BLOB)), 0)"
    assert POSTGRES.text_bytes("body") == "COALESCE(octet_length(body), 0)"
    assert SQLITE.contains("body") == "instr(body, ?) > 0"
    assert POSTGRES.contains("body") == "strpos(body, %s) > 0"


def test_sql_dialect_json_text_field_and_identifier_validation() -> None:
    assert SQLITE.json_text_field("task_json", "status") == "json_extract(task_json, '$.status')"
    assert POSTGRES.json_text_field("task_json", "status") == "CAST(task_json AS JSONB) ->> 'status'"

    for bad in ("task_json; DROP TABLE x", "a.b", "1bad", ""):
        with pytest.raises(ValueError, match="Invalid SQL column identifier"):
            SQLITE.json_text_field(bad, "status")
        with pytest.raises(ValueError, match="Invalid JSON field identifier"):
            POSTGRES.json_text_field("task_json", bad)


def test_table_exists_sqlite_real_and_postgres_regclass() -> None:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE sample_rows (id INTEGER PRIMARY KEY)")
        conn.execute("CREATE VIEW sample_view AS SELECT id FROM sample_rows")
        assert table_exists(conn, SQLITE, "sample_rows") is True
        assert table_exists(conn, SQLITE, "missing_table") is False
        assert table_exists(conn, SQLITE, "sample_view") is False
    finally:
        conn.close()

    pg_present = _RecordingConn(fetchone_result=(1,))
    assert table_exists(pg_present, POSTGRES, "completed_tasks") is True
    assert pg_present.statements == [
        (
            "SELECT 1 FROM pg_catalog.pg_class WHERE oid = to_regclass(%s) AND relkind IN ('r', 'p')",
            ("completed_tasks",),
        )
    ]

    pg_missing = _RecordingConn(fetchone_result=None)
    assert table_exists(pg_missing, POSTGRES, "missing_table") is False
    assert "public." not in pg_missing.statements[0][0]


def test_begin_row_claim_is_integrity_error_and_pg_advisory_xact_lock() -> None:
    sqlite_conn = _RecordingConn()
    pg_conn = _RecordingConn()

    begin_row_claim(sqlite_conn, SQLITE)
    begin_row_claim(pg_conn, POSTGRES)
    assert sqlite_conn.begin_write_calls == 1
    assert pg_conn.begin_write_calls == 0

    class UniqueViolation(Exception):
        pass

    class IntegrityError(Exception):
        pass

    assert is_integrity_error(sqlite3.IntegrityError("dup")) is True
    assert is_integrity_error(UniqueViolation("dup")) is True
    assert is_integrity_error(IntegrityError("dup")) is True
    assert is_integrity_error(RuntimeError("other")) is False

    pg_advisory_xact_lock(sqlite_conn, SQLITE, 42)
    pg_advisory_xact_lock(sqlite_conn, SQLITE, "lock-name")
    assert sqlite_conn.statements == []

    pg_advisory_xact_lock(pg_conn, POSTGRES, 42)
    pg_advisory_xact_lock(pg_conn, POSTGRES, "lock-name")
    assert pg_conn.statements == [
        ("SELECT pg_advisory_xact_lock(%s)", (42,)),
        ("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", ("lock-name",)),
    ]


# -- storage.repository_base ---------------------------------------------------


def test_sqlite_and_postgres_repository_mixins_and_factory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    connect_sqlite_calls: list[tuple[str, dict[str, Any]]] = []
    connect_postgres_calls: list[tuple[str, dict[str, Any]]] = []
    validated_dsns: list[str] = []

    def _fake_connect_sqlite(path: str, **kwargs: Any) -> str:
        connect_sqlite_calls.append((path, kwargs))
        return "sqlite-conn"

    def _fake_connect_postgres(dsn: str, **kwargs: Any) -> str:
        connect_postgres_calls.append((dsn, kwargs))
        return "pg-conn"

    monkeypatch.setattr("storage.repository_base.connect_sqlite", _fake_connect_sqlite)
    monkeypatch.setattr("storage.repository_base.connect_postgres", _fake_connect_postgres)
    monkeypatch.setattr("storage.repository_base.validate_postgres_connection", validated_dsns.append)

    class _DummySqliteRepo(SqliteRepositoryMixin):
        _sqlite_row_factory = sqlite3.Row
        _sqlite_defer_flush = True

        def __init__(self, db_path: str, logger: logging.Logger | None = None, *, extra: str = "default") -> None:
            self.extra = extra
            self.inited = False
            super().__init__(db_path, logger=logger)

        def _init_schema(self) -> None:
            self.inited = True

    class _DummyPostgresRepo(PostgresRepositoryMixin):
        _postgres_write_lock_key = 999

        def __init__(self, dsn: str, logger: logging.Logger | None = None, *, extra: str = "default") -> None:
            self.extra = extra
            self.inited = False
            super().__init__(dsn, logger=logger)

        def _init_schema(self) -> None:
            self.inited = True

    sqlite_settings = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / "repo.db")),
    )
    s_repo = create_backend_repository(
        sqlite_settings,
        repository_name="dummy_repository",
        sqlite_cls=_DummySqliteRepo,
        postgres_cls=_DummyPostgresRepo,
        extra="custom",
    )
    assert isinstance(s_repo, _DummySqliteRepo)
    assert s_repo.inited is True
    assert s_repo.extra == "custom"
    assert s_repo._dialect == SQLITE
    assert s_repo._connect() == "sqlite-conn"
    assert connect_sqlite_calls[-1][0] == str(tmp_path / "repo.db")
    assert connect_sqlite_calls[-1][1]["row_factory"] is sqlite3.Row
    assert connect_sqlite_calls[-1][1]["defer_flush"] is True

    pg_settings = StorageSettings(
        backend="postgres",
        postgres=PostgresStorageSettings(dsn="postgresql://user@localhost/db"),
    )
    p_repo = create_backend_repository(
        pg_settings,
        repository_name="dummy_repository",
        sqlite_cls=_DummySqliteRepo,
        postgres_cls=_DummyPostgresRepo,
        extra="pg-custom",
    )
    assert isinstance(p_repo, _DummyPostgresRepo)
    assert p_repo.inited is True
    assert p_repo.extra == "pg-custom"
    assert p_repo._dialect == POSTGRES
    assert validated_dsns == ["postgresql://user@localhost/db"]
    assert p_repo._connect() == "pg-conn"
    assert connect_postgres_calls[-1] == ("postgresql://user@localhost/db", {"write_lock_key": 999})


def test_dual_backend_store_sqlite_and_postgres_init(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sqlite_calls: list[tuple[str, dict[str, Any]]] = []
    pg_calls: list[tuple[str, dict[str, Any]]] = []

    monkeypatch.setattr(
        "storage.repository_base.connect_sqlite",
        lambda path, **kwargs: (sqlite_calls.append((path, kwargs)) or "sqlite"),
    )
    monkeypatch.setattr(
        "storage.repository_base.connect_postgres",
        lambda dsn, **kwargs: (pg_calls.append((dsn, kwargs)) or "pg"),
    )

    class _SampleDualStore(DualBackendStore):
        _postgres_write_lock_key = 12345

        def __init__(self, settings: StorageSettings) -> None:
            self._init_storage(settings, missing_storage_message="Missing storage!")

    with pytest.raises(ValueError, match="Missing storage!"):
        _SampleDualStore(StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path="")))

    nested_sqlite = tmp_path / "nested" / "store.db"
    s_store = _SampleDualStore(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(nested_sqlite)))
    )
    assert s_store.dialect == SQLITE
    assert nested_sqlite.parent.is_dir()
    assert s_store._connect() == "sqlite"
    assert sqlite_calls[-1] == (str(nested_sqlite), {"row_factory": sqlite3.Row})

    untouched_dir = tmp_path / "should_not_be_created"
    p_store = _SampleDualStore(
        StorageSettings(
            backend="postgres",
            sqlite=SqliteStorageSettings(path=str(untouched_dir / "unused.db")),
            postgres=PostgresStorageSettings(dsn="postgresql://user@localhost/db"),
        )
    )
    assert p_store.dialect == POSTGRES
    assert not untouched_dir.exists()
    assert p_store._connect() == "pg"
    assert pg_calls[-1] == ("postgresql://user@localhost/db", {"write_lock_key": 12345})


# -- storage.row_codecs (table-driven byte-identity verification) --------------


@pytest.mark.parametrize(
    ("dt", "expected_fixed", "expected_isoformat"),
    [
        # Zero microseconds: fixed-width keeps .000000Z while isoformat omits fractional seconds.
        (
            datetime(2026, 3, 15, 12, 30, 45, tzinfo=timezone.utc),
            "2026-03-15T12:30:45.000000Z",
            "2026-03-15T12:30:45+00:00",
        ),
        # Non-zero microseconds.
        (
            datetime(2026, 3, 15, 12, 30, 45, 123456, tzinfo=timezone.utc),
            "2026-03-15T12:30:45.123456Z",
            "2026-03-15T12:30:45.123456+00:00",
        ),
        # Naive datetime treated as UTC by as_utc / iso_utc_fixed.
        (
            datetime(2026, 3, 15, 12, 30, 45),
            "2026-03-15T12:30:45.000000Z",
            "2026-03-15T12:30:45+00:00",
        ),
        # Non-UTC offset converted to UTC.
        (
            datetime(2026, 3, 15, 14, 30, 45, 500, tzinfo=timezone(timedelta(hours=2))),
            "2026-03-15T12:30:45.000500Z",
            "2026-03-15T12:30:45.000500+00:00",
        ),
    ],
)
def test_timestamp_codecs_byte_identity_and_format_separation(
    dt: datetime,
    expected_fixed: str,
    expected_isoformat: str,
) -> None:
    assert iso_utc_fixed(dt) == expected_fixed
    assert opt_iso_utc_fixed(dt) == expected_fixed
    assert as_utc(dt).isoformat() == expected_isoformat
    assert iso_utc_fixed(dt) != expected_isoformat

    expected_utc = as_utc(dt)
    assert parse_utc(expected_fixed) == expected_utc
    assert parse_utc(expected_isoformat) == expected_utc
    assert parse_utc_str_optional(expected_fixed) == expected_utc
    assert parse_utc_str_optional(expected_isoformat) == expected_utc


def test_timestamp_fixed_width_preserves_sql_lexicographical_ordering() -> None:
    zero_us = datetime(2026, 3, 15, 12, 30, 45, 0, tzinfo=timezone.utc)
    one_us = datetime(2026, 3, 15, 12, 30, 45, 1, tzinfo=timezone.utc)
    assert iso_utc_fixed(zero_us) < iso_utc_fixed(one_us)
    assert opt_iso_utc_fixed(None) is None
    assert utc_now_iso().endswith("+00:00")
    assert datetime.strptime(iso_utc_fixed(zero_us), FIXED_UTC_FORMAT)


def test_timestamp_codecs_under_non_utc_timezone_preserve_naive_utc_vs_naive_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify naive-as-UTC vs naive-as-local separation and error handling under TZ=America/New_York."""

    old_tz = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "America/New_York")
    if hasattr(time, "tzset"):
        time.tzset()
    try:
        # 2026-03-15 is EDT (UTC-4): naive-as-local shifts 12:30:45 to 16:30:45+00:00,
        # whereas naive-as-UTC keeps 12:30:45+00:00.
        naive_str = "2026-03-15T12:30:45"
        assert parse_utc(naive_str) == datetime(2026, 3, 15, 12, 30, 45, tzinfo=timezone.utc)
        assert parse_utc_str_optional(naive_str) == datetime(2026, 3, 15, 12, 30, 45, tzinfo=timezone.utc)
        assert parse_utc_naive_local(naive_str) == datetime(2026, 3, 15, 16, 30, 45, tzinfo=timezone.utc)
        assert opt_parse_utc_naive_local(naive_str) == datetime(2026, 3, 15, 16, 30, 45, tzinfo=timezone.utc)
        assert iso_utc_fixed(datetime(2026, 3, 15, 12, 30, 45)) == "2026-03-15T12:30:45.000000Z"

        # Empty/invalid input handling: strict parsers raise ValueError, optional string parser returns None.
        assert opt_parse_utc_naive_local(None) is None
        for bad in ("", "   ", "not-a-timestamp"):
            with pytest.raises(ValueError):
                parse_utc(bad)
            with pytest.raises(ValueError):
                parse_utc_naive_local(bad)
            with pytest.raises(ValueError):
                opt_parse_utc_naive_local(bad)
            assert parse_utc_str_optional(bad) is None

        # Non-strings return None from parse_utc_str_optional (matching execution/manager retention).
        assert parse_utc_str_optional(None) is None
        assert parse_utc_str_optional(12345) is None
        assert parse_utc_str_optional(datetime(2026, 3, 15, 12, 30, 45)) is None

        # Non-adopted helpers with distinct behavior stay untouched:
        # knowledge_repository.utc_text reads naive datetime as local time;
        # team_steering_sql._opt_parse_utc returns None for empty/non-str;
        # work_ledger_sql._json_loads_list filters to mapping items only.
        from storage import knowledge_repository, team_steering_sql, work_ledger_sql

        assert knowledge_repository.utc_text(datetime(2026, 3, 15, 12, 30, 45)) == "2026-03-15T16:30:45.000000Z"
        assert team_steering_sql._opt_parse_utc("") is None
        assert team_steering_sql._opt_parse_utc(123) is None
        assert work_ledger_sql._json_loads_list('[{"a": 1}, "skip", 2]') == [{"a": 1}]
    finally:
        if old_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old_tz
        if hasattr(time, "tzset"):
            time.tzset()


def test_json_codecs_byte_identity_with_non_ascii_and_decode_fallbacks() -> None:
    payload = {"z": "café 日本語", "a": [1, True, None]}

    sorted_raw = json_dumps_sorted(payload)
    compact_raw = json_dumps_compact(payload)
    unicode_raw = json_dumps_compact_unicode(payload)

    assert sorted_raw == json.dumps(payload, sort_keys=True)
    assert compact_raw == json.dumps(payload, sort_keys=True, separators=(",", ":"))
    assert unicode_raw == json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    # All three variants must stay distinct on non-ASCII inputs.
    assert len({sorted_raw, compact_raw, unicode_raw}) == 3
    assert "café" not in compact_raw
    assert "café 日本語" in unicode_raw

    assert json_loads_dict(sorted_raw) == payload
    assert json_loads_dict({"k": 1}) == {"k": 1}
    assert json_loads_dict("[1, 2]") == {}
    assert json_loads_dict("{bad") == {}
    assert json_loads_dict("") == {}
    assert json_loads_dict(None) == {}
    assert json_loads_dict(123) == {}


def test_chunks_helper() -> None:
    assert [list(c) for c in chunks([1, 2, 3, 4, 5], size=2)] == [[1, 2], [3, 4], [5]]
    assert [list(c) for c in chunks([1, 2, 3, 4], size=2)] == [[1, 2], [3, 4]]
    assert [list(c) for c in chunks([], size=5)] == []
    assert [list(c) for c in chunks([1, 2], size=0)] == [[1], [2]]


def test_adopted_dual_backend_stores_preserve_connection_settings() -> None:
    from storage.access_workflow_repository import AccessWorkflowRepository
    from storage.agent_launch_repository import AgentLaunchRepository
    from storage.blob_index_repository import BlobIndexRepository
    from storage.delegated_task_repository import DelegatedTaskRepository
    from storage.history_cleanup_repository import HistoryCleanupRepository
    from storage.person_departure_repository import PersonDepartureRepository
    from storage.person_storage_usage_repository import PersonStorageUsageRepository
    from storage.postgres_connection import (
        BLOB_INDEX_WRITE_LOCK_KEY,
        DELEGATED_TASKS_WRITE_LOCK_KEY,
        PROTOCOL1_OUTBOX_WRITE_LOCK_KEY,
    )
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.schedule_worker_repository import ScheduleWorkerRepository
    from storage.stuck_work_repository import StuckWorkRepository
    from storage.tool_setup_run_repository import ToolSetupRunRepository
    from storage.worker_handback_repository import WorkerHandbackRepository
    from storage.worker_pool_repository import WorkerPoolRepository

    expected: list[tuple[type[DualBackendStore], Any, bool, int | None]] = [
        (AccessWorkflowRepository, sqlite3.Row, False, None),
        (AgentLaunchRepository, sqlite3.Row, False, None),
        (BlobIndexRepository, sqlite3.Row, False, BLOB_INDEX_WRITE_LOCK_KEY),
        (DelegatedTaskRepository, sqlite3.Row, False, DELEGATED_TASKS_WRITE_LOCK_KEY),
        (HistoryCleanupRepository, sqlite3.Row, False, None),
        (PersonDepartureRepository, sqlite3.Row, False, None),
        (PersonStorageUsageRepository, sqlite3.Row, True, None),
        (Protocol1DurableOutboxRepository, sqlite3.Row, False, PROTOCOL1_OUTBOX_WRITE_LOCK_KEY),
        (ScheduleWorkerRepository, sqlite3.Row, False, None),
        (StuckWorkRepository, sqlite3.Row, False, None),
        (ToolSetupRunRepository, sqlite3.Row, False, None),
        (WorkerHandbackRepository, sqlite3.Row, False, None),
        (WorkerPoolRepository, sqlite3.Row, False, None),
    ]
    for cls, row_factory, defer_flush, lock_key in expected:
        assert issubclass(cls, DualBackendStore), cls.__name__
        assert cls._sqlite_row_factory is row_factory, cls.__name__
        assert cls._sqlite_defer_flush is defer_flush, cls.__name__
        assert cls._postgres_write_lock_key == lock_key, cls.__name__


def test_all_shared_storage_helper_exports_have_production_callers() -> None:
    """Every public helper in sql_dialect, repository_base, and row_codecs must be used in production."""

    import storage.repository_base as rb
    import storage.row_codecs as rc
    import storage.sql_dialect as sd

    repo_root = Path(__file__).resolve().parents[1]
    imported_by_mod: dict[str, set[str]] = {
        "sql_dialect": set(),
        "repository_base": set(),
        "row_codecs": set(),
    }
    for path in (repo_root / "storage").glob("*.py"):
        if path.stem in imported_by_mod:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                mod_tail = node.module.split(".")[-1]
                if mod_tail in imported_by_mod:
                    imported_by_mod[mod_tail].update(alias.name for alias in node.names)

    for mod_name, mod_obj, internal_constants in (
        ("sql_dialect", sd, set()),
        ("repository_base", rb, set()),
        ("row_codecs", rc, {"FIXED_UTC_FORMAT"}),
    ):
        exported = set(mod_obj.__all__) - internal_constants
        unused = sorted(exported - imported_by_mod[mod_name])
        assert not unused, f"Unused export(s) in storage.{mod_name}: {unused}"


# -- Adopted twin repository connection settings and MRO invariants ------------


def test_adopted_twin_repositories_preserve_connection_settings_and_gateway_mro() -> None:
    from storage.adapter_host_repository import PostgresAdapterHostRepository, SqliteAdapterHostRepository
    from storage.after_action_report_repository import (
        PostgresAfterActionReportRepository,
        SqliteAfterActionReportRepository,
    )
    from storage.agent_state_repository import PostgresAgentStateRepository, SqliteAgentStateRepository
    from storage.conversation_repository import PostgresConversationRepository, SqliteConversationRepository
    from storage.execution_control_repository import (
        PostgresExecutionControlRepository,
        SqliteExecutionControlRepository,
    )
    from storage.gateway_state_repository import (
        PostgresGatewayStateRepository,
        SqliteGatewayStateRepository,
        _RelationalGatewayStateRepository,
    )
    from storage.heartbeat_repository import PostgresHeartbeatRepository, SqliteHeartbeatRepository
    from storage.knowledge_repository import PostgresKnowledgeRepository, SqliteKnowledgeRepository
    from storage.memory_review_repository import PostgresMemoryReviewRepository, SqliteMemoryReviewRepository
    from storage.objective_repository import PostgresObjectiveRepository, SqliteObjectiveRepository
    from storage.objective_work_repository import PostgresObjectiveWorkRepository, SqliteObjectiveWorkRepository
    from storage.pinned_memory_repository import PostgresPinnedMemoryRepository, SqlitePinnedMemoryRepository
    from storage.plan_repository import PostgresPlanRepository, SqlitePlanRepository
    from storage.postgres_connection import (
        CONVERSATION_TAG_WRITE_LOCK_KEY,
        MEMORY_REVIEW_WRITE_LOCK_KEY,
        PINNED_MEMORY_WRITE_LOCK_KEY,
    )
    from storage.runtime_state_repository import PostgresRuntimeStateRepository, SqliteRuntimeStateRepository
    from storage.schedule_repository import PostgresScheduleRepository, SqliteScheduleRepository
    from storage.solution_variation_repository import (
        PostgresSolutionVariationRepository,
        SqliteSolutionVariationRepository,
    )
    from storage.task_archive_repository import PostgresTaskArchiveRepository, SqliteTaskArchiveRepository

    expected_sqlite: list[tuple[type[Any], Any, bool]] = [
        (SqlitePlanRepository, None, False),
        (SqliteHeartbeatRepository, sqlite3.Row, False),
        (SqliteAfterActionReportRepository, None, False),
        (SqliteObjectiveWorkRepository, None, False),
        (SqliteSolutionVariationRepository, None, False),
        (SqlitePinnedMemoryRepository, sqlite3.Row, False),
        (SqliteAgentStateRepository, None, True),
        (SqliteAdapterHostRepository, sqlite3.Row, False),
        (SqliteConversationRepository, sqlite3.Row, True),
        (SqliteObjectiveRepository, None, False),
        (SqliteKnowledgeRepository, sqlite3.Row, False),
        (SqliteGatewayStateRepository, sqlite3.Row, False),
        (SqliteRuntimeStateRepository, None, True),
        (SqliteTaskArchiveRepository, None, False),
        (SqliteMemoryReviewRepository, sqlite3.Row, False),
        (SqliteExecutionControlRepository, sqlite3.Row, False),
        (SqliteScheduleRepository, sqlite3.Row, False),
    ]
    for cls, row_factory, defer_flush in expected_sqlite:
        assert cls._dialect == SQLITE, cls.__name__
        assert cls._sqlite_row_factory is row_factory, cls.__name__
        assert cls._sqlite_defer_flush is defer_flush, cls.__name__

    expected_postgres: list[tuple[type[Any], int | None]] = [
        (PostgresPlanRepository, None),
        (PostgresHeartbeatRepository, None),
        (PostgresAfterActionReportRepository, None),
        (PostgresObjectiveWorkRepository, None),
        (PostgresSolutionVariationRepository, None),
        (PostgresPinnedMemoryRepository, PINNED_MEMORY_WRITE_LOCK_KEY),
        (PostgresAgentStateRepository, None),
        (PostgresAdapterHostRepository, None),
        (PostgresConversationRepository, CONVERSATION_TAG_WRITE_LOCK_KEY),
        (PostgresObjectiveRepository, None),
        (PostgresKnowledgeRepository, None),
        (PostgresGatewayStateRepository, None),
        (PostgresRuntimeStateRepository, None),
        (PostgresTaskArchiveRepository, None),
        (PostgresMemoryReviewRepository, MEMORY_REVIEW_WRITE_LOCK_KEY),
        (PostgresExecutionControlRepository, None),
        (PostgresScheduleRepository, None),
    ]
    for cls, lock_key in expected_postgres:
        assert cls._dialect == POSTGRES, cls.__name__
        assert cls._postgres_write_lock_key == lock_key, cls.__name__

    # Gateway repositories must keep _RelationalGatewayStateRepository._connect first in MRO.
    assert SqliteGatewayStateRepository._connect is _RelationalGatewayStateRepository._connect
    assert PostgresGatewayStateRepository._connect is _RelationalGatewayStateRepository._connect


# -- Collapsed twin-method PostgreSQL SQL recording parity ---------------------


class _ScriptedPgConn:
    def __init__(self, responses: list[Any] | None = None) -> None:
        self._responses = list(responses or [])
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.begin_write_calls = 0
        self.commits = 0

    def __enter__(self) -> _ScriptedPgConn:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def begin_write(self) -> None:
        self.begin_write_calls += 1

    def execute(self, sql: str, params: Any = ()) -> Any:
        self.statements.append((" ".join(sql.split()), tuple(params)))
        val = self._responses.pop(0) if self._responses else None
        cursor = MagicMock()
        cursor.fetchone.return_value = val
        cursor.fetchall.return_value = val if isinstance(val, list) else ([] if val is None else [val])
        cursor.rowcount = 1
        return cursor

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        return None


def test_collapsed_task_archive_memory_review_schedule_and_execution_postgres_sql_parity() -> None:
    from storage.execution_control_repository import (
        PostgresExecutionControlRepository,
        SqliteExecutionControlRepository,
    )
    from storage.memory_review_repository import PostgresMemoryReviewRepository
    from storage.schedule_repository import PostgresScheduleRepository
    from storage.task_archive_repository import PostgresTaskArchiveRepository

    # 1. TaskArchiveRepository on Postgres
    ta_repo = object.__new__(PostgresTaskArchiveRepository)
    ta_conn = _ScriptedPgConn([None, [], (1,), []])
    ta_repo._connect = lambda: ta_conn  # type: ignore[method-assign]
    ta_repo.save_completed_task(
        archive_id="arch-1",
        task_id="task-1",
        owner_agent_id="ag-1",
        owner_agent_name="Agent",
        team_id="team-1",
        task_json='{"parent_task_id": "p-1"}',
        status="completed",
    )
    ta_repo.get_subtask_task_jsons("p-1")
    ta_repo.list_archived_tasks(limit=5, status="completed", owner_agent_id="ag-1", include_all_agents=False)
    assert "ON CONFLICT(archive_id) DO UPDATE SET" in ta_conn.statements[0][0]
    # The subtask lookup searches the stored text and reads the candidates in Python: PostgreSQL
    # refuses to parse a document holding an escaped NUL (tests/test_storage_security_audit.py).
    assert "WHERE strpos(task_data, %s) > 0" in ta_conn.statements[1][0]
    assert ta_conn.statements[1][1] == ('"p-1"',)
    assert "JSONB" not in ta_conn.statements[1][0]
    assert ta_conn.statements[2] == (
        "SELECT 1 FROM pg_catalog.pg_class WHERE oid = to_regclass(%s) AND relkind IN ('r', 'p')",
        ("conversation_task_links",),
    )
    assert "public." not in ta_conn.statements[2][0]

    # 2. MemoryReviewRepository on Postgres: FOR UPDATE SKIP LOCKED without begin_write()
    mr_repo = object.__new__(PostgresMemoryReviewRepository)
    mr_conn = _ScriptedPgConn([[], None])
    mr_repo._connect = lambda: mr_conn  # type: ignore[method-assign]
    assert (
        mr_repo.claim_review_jobs_for_role(
            owner_team_id="team-1",
            owner_named_agent_type="MemReviewer",
            claimer_agent_id="ag-1",
        )
        == []
    )
    assert (
        mr_repo.claim_review_job(
            "job-1",
            owner_team_id="team-1",
            owner_named_agent_type="MemReviewer",
            claimer_agent_id="ag-1",
        )
        is None
    )
    assert mr_conn.begin_write_calls == 0
    assert mr_conn.statements[0][0].endswith("LIMIT %s FOR UPDATE SKIP LOCKED")
    assert mr_conn.statements[1][0].endswith("AND status = 'queued' FOR UPDATE SKIP LOCKED")

    # 3. ScheduleRepository on Postgres: advisory lock + FOR UPDATE on _locked_row,
    #    ON CONFLICT DO NOTHING on insert, FOR UPDATE SKIP LOCKED without begin_write() on claims.
    sched_repo = object.__new__(PostgresScheduleRepository)
    sched_conn = _ScriptedPgConn([None, None, None, None, None])
    sched_repo._connect = lambda: sched_conn  # type: ignore[method-assign]
    sched_repo._locked_row(sched_conn, "sched-1")
    sched_repo.add_schedule_row_if_absent(
        schedule_id="sched-1",
        payload_json="{}",
        schedule_json=None,
        schedule_name="s",
        objective_id=None,
        interval_ms=60000,
        cron_expression=None,
        repeat_count=None,
        remaining_count=None,
        next_fire_at="2026-06-01T00:00:00+00:00",
        paused_until=None,
        created_at="2026-06-01T00:00:00+00:00",
        enabled=True,
    )
    sched_repo.claim_next_due(
        now_iso="2026-06-01T00:00:00+00:00",
        claim_expires_at="2026-06-01T00:05:00+00:00",
        claimer_agent_id="ag-1",
        claimer_named_agent_type="Worker",
        claimer_team_id="team-1",
        claim_token="tok-1",
    )
    sched_repo.claim_next_due_fixed_message(
        now_iso="2026-06-01T00:00:00+00:00",
        claim_expires_at="2026-06-01T00:05:00+00:00",
        claimer_id="team-svc",
        claim_token="tok-2",
        team_id="team-1",
    )
    assert sched_conn.begin_write_calls == 0
    assert sched_conn.statements[0] == (
        "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
        ("scheduled_messages:sched-1",),
    )
    assert sched_conn.statements[1] == (
        "SELECT * FROM scheduled_messages WHERE schedule_id = %s FOR UPDATE",
        ("sched-1",),
    )
    assert "ON CONFLICT(schedule_id) DO NOTHING" in sched_conn.statements[2][0]
    assert sched_conn.statements[3][0].endswith("ORDER BY next_fire_at ASC LIMIT 1 FOR UPDATE SKIP LOCKED")
    assert sched_conn.statements[4][0].endswith("ORDER BY next_fire_at ASC LIMIT 1 FOR UPDATE SKIP LOCKED")

    # 4. ExecutionControlRepository dialect hooks on SQLite vs Postgres
    assert SqliteExecutionControlRepository._lock_clause() == ""
    assert SqliteExecutionControlRepository._share_lock_clause() == ""
    assert "FOR UPDATE SKIP LOCKED" not in SqliteExecutionControlRepository._claim_select_sql()
    assert PostgresExecutionControlRepository._lock_clause() == " FOR UPDATE"
    assert PostgresExecutionControlRepository._share_lock_clause() == " FOR SHARE"
    assert PostgresExecutionControlRepository._claim_select_sql().strip().endswith("FOR UPDATE SKIP LOCKED")

    sqlite_claim_conn = _ScriptedPgConn()
    pg_claim_conn = _ScriptedPgConn()
    SqliteExecutionControlRepository._begin_claim(sqlite_claim_conn)
    PostgresExecutionControlRepository._begin_claim(pg_claim_conn)
    assert sqlite_claim_conn.begin_write_calls == 1
    assert pg_claim_conn.begin_write_calls == 0


def test_conversation_search_and_snapshot_postgres_sql_dialect_parity(tmp_path: Path) -> None:
    """PostgresConversationRepository executes every follow-up query with %s placeholders and zero '?' binds."""
    from storage.conversation_repository import PostgresConversationRepository

    pg_repo = object.__new__(PostgresConversationRepository)
    pg_repo._dialect = POSTGRES
    pg_repo._artifacts_dir = tmp_path

    class _ScriptedConvConn:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)
            self.statements: list[tuple[str, tuple[Any, ...]]] = []

        def __enter__(self) -> "_ScriptedConvConn":
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
            self.statements.append((sql, tuple(params)))
            payload = self._responses.pop(0) if self._responses else []
            res = MagicMock()
            res.fetchall.return_value = payload if isinstance(payload, list) else []
            res.fetchone.return_value = payload if not isinstance(payload, list) else (payload[0] if payload else None)
            return res

    thread_row = {
        "conversation_id": "conv_pg_1",
        "team_id": "team-1",
        "owner_canonical_user_id": "alice",
        "status": "in_progress",
        "subject_preview": "Budget de l'école 100%_ok",
        "created_at": "2026-06-01T00:00:00+00:00",
        "updated_at": "2026-06-02T00:00:00+00:00",
        "synopsis_markdown": "Synopsis text",
    }
    search_conn = _ScriptedConvConn(
        [
            [thread_row],  # conversation_threads batch
            [{"conversation_id": "conv_pg_1", "summary_markdown": "Epoch summary"}],  # epochs
            [{"conversation_id": "conv_pg_1", "tag": "roadmap"}],  # thread tags
            [{"conversation_id": "conv_pg_1", "tag": "milestone"}],  # turn tags
            [{"conversation_id": "conv_pg_1", "cnt": 2}],  # artifacts
            [],  # terminal taint
            [{"conversation_id": "conv_pg_1", "task_id": "t_run_1", "origin_class": "", "external_content_tainted": 0, "taint_sources_json": "[]"}],  # running turns
            [{"root_task_id": "t_run_1", "external_content_tainted": 1, "taint_sources_json": '["exa_search"]'}],  # task_provenance_taint
        ]
    )
    pg_repo._connect = lambda: search_conn  # type: ignore[method-assign]
    res = pg_repo.search_past_threads(
        owner_canonical_user_id="alice",
        team_id="team-1",
        query="ÉCOLE 100%_ok",
        tags=["roadmap"],
        date_from="2026-01-01",
        date_to="2026-12-31",
        limit=5,
    )
    assert len(res["threads"]) == 1
    assert res["threads"][0]["external_content_tainted"] is True
    assert res["threads"][0]["artifact_count"] == 2
    assert len(search_conn.statements) == 8
    for sql_text, _params in search_conn.statements:
        assert "%s" in sql_text and "?" not in sql_text

    recent_conn = _ScriptedConvConn(
        [
            [{**thread_row, "open_task_count": 1}],
            [{"conversation_id": "conv_pg_1", "tag": "roadmap"}],
        ]
    )
    pg_repo._connect = lambda: recent_conn  # type: ignore[method-assign]
    recent = pg_repo.list_recent_threads_for_person(
        owner_canonical_user_id="alice",
        team_id="team-1",
        exclude_conversation_id="conv-cur",
        recent_since_utc="2026-05-01T00:00:00+00:00",
        limit=6,
    )
    assert len(recent) == 1
    assert len(recent_conn.statements) == 2
    for sql_text, _params in recent_conn.statements:
        assert "%s" in sql_text and "?" not in sql_text

    snap_conn = _ScriptedConvConn(
        [
            thread_row,  # thread row
            [{"conversation_id": "conv_pg_1", "summary_markdown": "Epoch summary"}],  # epochs
            [{"conversation_id": "conv_pg_1", "tag": "roadmap"}],  # thread tags
            [{"conversation_id": "conv_pg_1", "cnt": 1}],  # artifacts
            [],  # terminal taint
            [{"conversation_id": "conv_pg_1", "task_id": "t_run_1", "origin_class": "", "external_content_tainted": 0, "taint_sources_json": "[]"}],  # running turns
            [],  # task_provenance_taint
            [{"conversation_id": "conv_pg_1", "cnt": 1}],  # non-memory-review turn count
            [{"conversation_id": "conv_pg_1", "synopsis_markdown": "Synopsis text", "compaction_state_json": "{}"}],  # thread metadata
            [],  # latest epoch manifest
            {"cnt": 1},  # open count
            [{"turn_index": 1, "task_id": "t_run_1", "task_status": "in_progress", "problem_text": "hi", "user_request_summary": "hi", "assistant_response_summary": "", "context_summary_text": "", "turn_summary_text": "", "final_answer_text": "", "created_at": "2026-06-01T00:00:00+00:00", "updated_at": "2026-06-01T00:00:00+00:00"}],
        ]
    )
    pg_repo._connect = lambda: snap_conn  # type: ignore[method-assign]
    snap = pg_repo.get_thread_reference_snapshot("conv_pg_1")
    assert snap is not None and snap["external_content_tainted"] is False
    assert len(snap_conn.statements) == 12
    for sql_text, _params in snap_conn.statements:
        assert "%s" in sql_text and "?" not in sql_text


def _assert_taint_and_search_parity(repo: Any, *, team_id: str) -> None:
    """Shared verification run against both SQLite and live PostgreSQL repositories."""
    def _seed_thread(cid: str, title: str, task_id: str, *, status: str) -> None:
        repo.ensure_thread(
            conversation_id=cid,
            team_id=team_id,
            owner_canonical_user_id="alice",
            owner_agent_id="lead_1",
            owner_agent_name="Lead",
            requester_name="Alice",
            requester_id="alice",
            root_task_id=task_id,
            subject_preview=title,
        )
        repo.append_turn(
            conversation_id=cid,
            task_id=task_id,
            followup_to_task_id=None,
            owner_agent_id="lead_1",
            requester_name="Alice",
            requester_id="alice",
            correlation_id=f"corr_{task_id}",
            problem_text=title,
            task_status=status,
            owner_canonical_user_id="alice",
        )

    # 1. Legacy v0.10 terminal row: origin_class='' with external_content_tainted=0 -> fail closed tainted.
    _seed_thread(f"{team_id}_legacy", "Legacy thread", f"{team_id}_t_legacy", status="completed")
    b = repo._dialect.bind
    with repo._connect() as conn:
        conn.execute(
            f"UPDATE conversation_task_links SET origin_class = '', external_content_tainted = 0 WHERE task_id = {b}",
            (f"{team_id}_t_legacy",),
        )
        conn.commit()

    # 2. Running turn with durable taint in task_provenance_taint -> tainted immediately.
    _seed_thread(f"{team_id}_run_t", "Running web task", f"{team_id}_t_run_t", status="in_progress")
    repo.record_task_provenance_taint(
        f"{team_id}_t_run_t",
        team_id=team_id,
        tainted=True,
        taint_sources=["exa_search"],
    )

    # 3. Running clean turn (no durable taint) -> clean.
    _seed_thread(f"{team_id}_run_c", "Running clean task", f"{team_id}_t_run_c", status="accepted")

    # 4. System-origin terminal turn with external_content_tainted=1 -> tainted.
    _seed_thread(f"{team_id}_sys_t", "Scheduled web digest", f"{team_id}_t_sys_t", status="in_progress")
    repo.update_turn_completion(
        task_id=f"{team_id}_t_sys_t",
        task_status="completed",
        final_answer_text="Digest",
        turn_summary_text="Digest",
        origin_class="system",
        external_content_tainted=True,
        taint_sources=["brave_web_search_artifact"],
    )

    # 5. Clean completed person turn with Unicode + literal wildcards.
    _seed_thread(f"{team_id}_clean", "Budget de l'école 100%_ready", f"{team_id}_t_clean", status="in_progress")
    repo.update_turn_completion(
        task_id=f"{team_id}_t_clean",
        task_status="completed",
        final_answer_text="Done",
        turn_summary_text="Done",
        origin_class="person",
        external_content_tainted=False,
        taint_sources=[],
    )
    _seed_thread(f"{team_id}_other", "Growth target 100Xready", f"{team_id}_t_other", status="in_progress")

    by_id = {
        item["conversation_id"]: item
        for item in repo.search_past_threads(owner_canonical_user_id="alice", team_id=team_id, limit=10)["threads"]
    }
    assert by_id[f"{team_id}_legacy"]["external_content_tainted"] is True
    assert by_id[f"{team_id}_run_t"]["external_content_tainted"] is True
    assert by_id[f"{team_id}_run_c"]["external_content_tainted"] is False
    assert by_id[f"{team_id}_sys_t"]["external_content_tainted"] is True
    assert by_id[f"{team_id}_clean"]["external_content_tainted"] is False

    assert repo.get_thread_reference_snapshot(f"{team_id}_legacy")["external_content_tainted"] is True
    assert repo.get_thread_reference_snapshot(f"{team_id}_run_t")["external_content_tainted"] is True
    assert repo.get_thread_reference_snapshot(f"{team_id}_run_c")["external_content_tainted"] is False
    assert repo.get_thread_reference_snapshot(f"{team_id}_sys_t")["external_content_tainted"] is True
    assert repo.get_thread_reference_snapshot(f"{team_id}_clean")["external_content_tainted"] is False

    uni = repo.search_past_threads(owner_canonical_user_id="alice", team_id=team_id, query="ÉCOLE")["threads"]
    assert [h["conversation_id"] for h in uni] == [f"{team_id}_clean"]
    lit = repo.search_past_threads(owner_canonical_user_id="alice", team_id=team_id, query="100%_")["threads"]
    assert [h["conversation_id"] for h in lit] == [f"{team_id}_clean"]


def test_conversation_taint_aggregation_and_unicode_search_sqlite(tmp_path: Path) -> None:
    """SQLite backend passes full taint aggregation and Unicode/wildcard search parity checks."""
    from storage.conversation_repository import SqliteConversationRepository

    repo = SqliteConversationRepository(
        str(tmp_path / "conv_taint.db"),
        artifacts_dir=tmp_path / "artifacts",
    )
    _assert_taint_and_search_parity(repo, team_id="team_sqlite")


@pytest.mark.live
@pytest.mark.postgres
def test_conversation_taint_aggregation_and_unicode_search_postgres_live(tmp_path: Path) -> None:
    """Live PostgreSQL backend passes identical taint aggregation and Unicode/wildcard search parity checks."""
    import uuid
    from storage.conversation_repository import PostgresConversationRepository

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is not set")
    repo = PostgresConversationRepository(dsn, artifacts_dir=tmp_path / "pg_artifacts")
    _assert_taint_and_search_parity(repo, team_id=f"team_pg_{uuid.uuid4().hex[:8]}")


def test_search_past_threads_redacts_before_truncation_prioritizes_tags_and_reports_scan_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Credentials straddling truncation limits are redacted first, matched tags appear first, and scan caps surface explicitly."""
    import storage.conversation_repository as conv_mod
    from storage.conversation_repository import SqliteConversationRepository

    repo = SqliteConversationRepository(
        str(tmp_path / "conv_edges.db"),
        artifacts_dir=tmp_path / "artifacts",
    )
    # 1. Credential straddling 200-char (user_summary) and 240-char (synopsis / assistant_summary) boundaries.
    secret_a = "sk-proj-A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    secret_b = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
    long_synopsis = ("x" * 230) + " " + secret_a + " tail"
    long_user = ("u" * 192) + " " + secret_a + " tail"
    long_asst = ("a" * 232) + " " + secret_b + " tail"

    repo.ensure_thread(
        conversation_id="conv_redact",
        team_id="team_e",
        owner_canonical_user_id="alice",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        requester_name="Alice",
        requester_id="alice",
        root_task_id="t_red",
        subject_preview=f"Rotate {secret_a}",
    )
    with repo._connect() as conn:
        conn.execute(
            "UPDATE conversation_threads SET synopsis_markdown = ? WHERE conversation_id = 'conv_redact'",
            (long_synopsis,),
        )
        conn.commit()
    repo.append_turn(
        conversation_id="conv_redact",
        task_id="t_red",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name="Alice",
        requester_id="alice",
        correlation_id="c_red",
        problem_text=long_user,
        task_status="in_progress",
        owner_canonical_user_id="alice",
    )
    repo.update_turn_completion(
        task_id="t_red",
        task_status="completed",
        final_answer_text=long_asst,
        turn_summary_text=long_asst,
        origin_class="person",
        external_content_tainted=False,
        taint_sources=[],
    )
    # Seed 12 tags and verify filtering by the oldest tag-00 keeps it in matched_tags[:8].
    for idx in range(12):
        repo.tag_thread(
            conversation_id="conv_redact",
            tag=f"tag-{idx:02d}",
            team_id="team_e",
            canonical_user_id="alice",
        )

    res = repo.search_past_threads(
        owner_canonical_user_id="alice",
        team_id="team_e",
        tags=["tag-00"],
        limit=5,
    )
    card = res["threads"][0]
    assert "sk-proj-" not in card["synopsis"]
    assert "sk-proj-" not in card["title"]
    assert "[REDACTED]" in card["title"]
    assert card["matched_tags"][0] == "tag-00"

    snap = repo.get_thread_reference_snapshot("conv_redact")
    assert snap is not None
    assert "sk-proj-" not in snap["recent_turns"][0]["user_summary"]
    assert "ghp_" not in snap["recent_turns"][0]["assistant_summary"]

    # 2. Scan cap surfaced explicitly when candidate scan reaches _SEARCH_CANDIDATE_MAX_SCAN.
    for idx in range(5):
        cid = f"conv_cap_{idx}"
        repo.ensure_thread(
            conversation_id=cid,
            team_id="team_cap",
            owner_canonical_user_id="alice",
            owner_agent_id="lead_1",
            owner_agent_name="Lead",
            requester_name="Alice",
            requester_id="alice",
            root_task_id=f"t_cap_{idx}",
            subject_preview="needle-old" if idx == 0 else f"newer-{idx}",
        )
        with repo._connect() as conn:
            conn.execute(
                "UPDATE conversation_threads SET updated_at = ? WHERE conversation_id = ?",
                (f"2026-06-0{idx + 1}T00:00:00+00:00", cid),
            )
            conn.commit()
    monkeypatch.setattr(conv_mod, "_SEARCH_CANDIDATE_MAX_SCAN", 3)
    monkeypatch.setattr(conv_mod, "_SEARCH_CANDIDATE_BATCH_SIZE", 2)
    capped = repo.search_past_threads(
        owner_canonical_user_id="alice",
        team_id="team_cap",
        query="needle-old",
        limit=5,
    )
    assert capped["threads"] == []
    assert capped["scan_truncated"] is True
    assert capped["scanned_count"] == 3


def test_postgres_sql_parity_for_person_scoped_plans_and_work_ledger() -> None:
    """PostgreSQL SQL for person-scoped active plans and work-ledger tasks uses %s binds and SQL LIMIT."""
    from contextlib import contextmanager
    from storage.plan_repository import PostgresPlanRepository
    from storage.work_ledger_sql import (
        list_ledger_subtask_labels_for_person_on_conn,
        list_ledger_tasks_for_person_on_conn,
    )

    # 1. PostgresPlanRepository.list_active_plans_for_person
    plan_conn = _ScriptedPgConn(
        [
            (1,),  # table_exists(objectives)
            (1,),  # table_exists(conversation_threads)
            [
                (
                    "plan_1",
                    "lead_1",
                    "Lead",
                    "team_1",
                    "TeamArchitect",
                    "root_1",
                    "conv_1",
                    "obj_1",
                    "Ship release",
                    "executing",
                    "2026-12-20T00:00:00Z",
                    "2026-12-22T00:00:00Z",
                )
            ],
        ]
    )
    pg_plan_repo = object.__new__(PostgresPlanRepository)

    @contextmanager
    def _connect_plan():
        yield plan_conn

    pg_plan_repo._connect = _connect_plan  # type: ignore[method-assign]
    plans = pg_plan_repo.list_active_plans_for_person(limit=5, owner_agent_id="lead_1", person_id="alice")
    assert len(plans) == 1 and plans[0].plan_id == "plan_1"
    plan_sql, plan_params = plan_conn.statements[-1]
    assert "%s" in plan_sql and "?" not in plan_sql
    assert "LIMIT %s" in plan_sql
    assert "objectives" in plan_sql and "conversation_threads" in plan_sql
    assert "EXISTS (SELECT 1 FROM conversation_threads ct" in plan_sql
    assert plan_params == ("lead_1", "alice", 5)

    # 2. list_ledger_tasks_for_person_on_conn & list_ledger_subtask_labels_for_person_on_conn on POSTGRES
    # Use a real DatabaseRow to ensure PostgreSQL row conversion handles non-empty subtask rows cleanly.
    from storage.postgres_connection import DatabaseRow

    subtask_columns = [
        "task_number",
        "team_id",
        "owner_agent_id",
        "task_id",
        "label_kind",
        "label_number",
        "record_id",
        "idempotency_key",
        "state",
        "summary",
        "metadata_json",
        "created_at",
        "updated_at",
        "last_event_seq",
    ]
    pg_subtask_row = DatabaseRow(
        subtask_columns,
        (
            7,
            "team_1",
            "lead_1",
            "task_root_7",
            "subtask",
            2,
            "sub_pg_1",
            None,
            "open",
            "worker note",
            '{"target": "WebResearchAgent"}',
            "2026-12-22T10:00:00Z",
            "2026-12-22T12:00:00Z",
            4,
        ),
    )
    assert pg_subtask_row[1:4] == ("team_1", "lead_1", "task_root_7")
    ledger_conn = _ScriptedPgConn([[], [pg_subtask_row]])
    assert (
        list_ledger_tasks_for_person_on_conn(
            ledger_conn,
            POSTGRES,
            team_id="team_1",
            owner_agent_id="lead_1",
            person_ref="alice",
            completed_since_utc="2026-12-21T00:00:00Z",
            limit=6,
        )
        == []
    )
    pg_subtasks = list_ledger_subtask_labels_for_person_on_conn(
        ledger_conn,
        POSTGRES,
        team_id="team_1",
        owner_agent_id="lead_1",
        person_ref="alice",
        completed_since_utc="2026-12-21T00:00:00Z",
        limit=6,
    )
    assert len(pg_subtasks) == 1
    assert pg_subtasks[0].task_number == 7
    assert pg_subtasks[0].task_id == "task_root_7"
    assert pg_subtasks[0].label.record_id == "sub_pg_1"
    assert pg_subtasks[0].label.metadata == {"target": "WebResearchAgent"}
    for sql, params in ledger_conn.statements:
        assert "%s" in sql and "?" not in sql
        assert "LIMIT %s" in sql
        assert "alice" in params and 6 in params

    # 3. ScheduledRunProblems.open_problem_schedule_ids_on_conn on POSTGRES
    from storage.scheduled_run_problems import ScheduledRunProblems

    prob_conn = _ScriptedPgConn([(1,), [("sched_fail_1",)]])
    failed = ScheduledRunProblems.open_problem_schedule_ids_on_conn(
        prob_conn,
        POSTGRES,
        team_id="team_1",
        schedule_ids=("sched_fail_1", "sched_ok_2"),
    )
    assert failed == frozenset({"sched_fail_1"})
    prob_sql, prob_params = prob_conn.statements[-1]
    assert "%s" in prob_sql and "?" not in prob_sql
    assert "recovered_json IS NULL" in prob_sql
    assert prob_params == ("team_1", "sched_fail_1", "sched_ok_2")


def test_search_past_threads_deduplicates_across_offset_batches_and_filters_team(tmp_path: Path, monkeypatch) -> None:
    """OFFSET pagination deduplicates repeated conversation_ids and team_id isolates threads across teams."""
    import storage.conversation_repository as conv_repo_mod
    from storage.conversation_repository import SqliteConversationRepository

    repo = SqliteConversationRepository(
        tmp_path / "search_dedupe.db",
        artifacts_dir=tmp_path / "artifacts",
    )
    for idx, (cid, team, updated_at) in enumerate(
        (
            ("conv_t1_a", "team_alpha", "2026-12-20T00:00:00Z"),
            ("conv_t1_b", "team_alpha", "2026-12-21T00:00:00Z"),
            ("conv_t1_c", "team_alpha", "2026-12-22T00:00:00Z"),
            ("conv_t2_a", "team_beta", "2026-12-23T00:00:00Z"),
        ),
        start=1,
    ):
        repo.ensure_thread(
            conversation_id=cid,
            team_id=team,
            owner_canonical_user_id="alice",
            owner_agent_id="lead_1",
            owner_agent_name="TeamLead",
            requester_name="Alice",
            requester_id="alice",
            root_task_id=f"root_{idx}",
            subject_preview=f"Quarterly roadmap review {cid}",
        )
        with repo._connect() as conn:
            conn.execute(
                "UPDATE conversation_threads SET updated_at = ? WHERE conversation_id = ?",
                (updated_at, cid),
            )
            conn.commit()

    # Team filter returns only team_alpha threads for alice.
    alpha_only = repo.search_past_threads(
        owner_canonical_user_id="alice",
        team_id="team_alpha",
        query="roadmap",
        limit=10,
    )
    assert {t["conversation_id"] for t in alpha_only["threads"]} == {"conv_t1_a", "conv_t1_b", "conv_t1_c"}

    # Force batch_size=2 and simulate concurrent update bumping the OLDEST row (conv_t1_a)
    # to the top between page 1 and page 2 so conv_t1_b shifts from OFFSET 1 into OFFSET 2.
    monkeypatch.setattr(conv_repo_mod, "_SEARCH_CANDIDATE_BATCH_SIZE", 2)
    orig_connect = repo._connect
    batch_num = {"n": 0}
    page2_raw_cids: list[str] = []

    class _ShiftingConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, params=()):
            if "OFFSET" in sql:
                batch_num["n"] += 1
                if batch_num["n"] == 2:
                    self._inner.execute(
                        "UPDATE conversation_threads SET updated_at = '2099-01-01T00:00:00Z' WHERE conversation_id = 'conv_t1_a'"
                    )
                    cur = self._inner.execute(sql, params)
                    rows = cur.fetchall()
                    page2_raw_cids.extend(str(r["conversation_id"]) for r in rows)

                    class _ReplayCur:
                        def fetchall(self):
                            return rows

                    return _ReplayCur()
            return self._inner.execute(sql, params)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

    monkeypatch.setattr(repo, "_connect", lambda: _ShiftingConn(orig_connect()))
    deduped = repo.search_past_threads(
        owner_canonical_user_id="alice",
        team_id="team_alpha",
        query="roadmap",
        limit=10,
    )
    assert "conv_t1_b" in page2_raw_cids  # confirms conv_t1_b genuinely reappeared on page 2
    returned_ids = [t["conversation_id"] for t in deduped["threads"]]
    assert returned_ids == ["conv_t1_c", "conv_t1_b"]
    assert len(returned_ids) == len(set(returned_ids))
