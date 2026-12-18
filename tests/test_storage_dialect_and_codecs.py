"""Unit tests for shared SQL dialect helpers, repository mixins, and byte-exact row codecs."""

from __future__ import annotations

import json
import logging
import sqlite3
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
    iso_utc_isoformat,
    iso_utc_strict,
    json_dumps_compact,
    json_dumps_compact_unicode,
    json_dumps_sorted,
    json_loads_dict,
    json_loads_list,
    opt_iso_utc_fixed,
    opt_iso_utc_isoformat,
    opt_parse_utc,
    parse_utc,
    parse_utc_optional,
    utc_now,
    utc_now_fixed,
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
        # Zero microseconds: isoformat() omits fractional seconds while fixed-width keeps .000000Z.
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
        # Naive datetime treated as UTC by iso_utc_fixed and iso_utc_isoformat.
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
    assert iso_utc_isoformat(dt) == expected_isoformat
    assert opt_iso_utc_isoformat(dt) == expected_isoformat
    assert iso_utc_fixed(dt) != iso_utc_isoformat(dt)

    if dt.tzinfo is None:
        with pytest.raises(ValueError, match="timezone-aware"):
            iso_utc_strict(dt)
    else:
        assert iso_utc_strict(dt) == expected_isoformat

    # Round-trip both formats through parse_utc and parse_utc_optional.
    expected_utc = as_utc(dt)
    assert parse_utc(expected_fixed) == expected_utc
    assert parse_utc(expected_isoformat) == expected_utc
    assert parse_utc_optional(expected_fixed) == expected_utc
    assert parse_utc_optional(expected_isoformat) == expected_utc


def test_timestamp_fixed_width_preserves_sql_lexicographical_ordering() -> None:
    zero_us = datetime(2026, 3, 15, 12, 30, 45, 0, tzinfo=timezone.utc)
    one_us = datetime(2026, 3, 15, 12, 30, 45, 1, tzinfo=timezone.utc)
    assert iso_utc_fixed(zero_us) < iso_utc_fixed(one_us)
    # In contrast, variable-width isoformat puts '+' (0x2B) before '.' (0x2E),
    # which is why repositories using SQL string ordering must keep fixed-width format.
    assert opt_iso_utc_fixed(None) is None
    assert opt_iso_utc_isoformat(None) is None
    assert utc_now().tzinfo == timezone.utc
    assert utc_now_iso().endswith("+00:00")
    assert datetime.strptime(utc_now_fixed(), FIXED_UTC_FORMAT)


def test_timestamp_parse_edge_cases() -> None:
    dt = datetime(2026, 3, 15, 12, 30, 45, tzinfo=timezone.utc)
    assert parse_utc(dt) == dt
    assert parse_utc("2026-03-15T12:30:45") == dt
    assert opt_parse_utc(None) is None
    assert opt_parse_utc("") is None
    assert opt_parse_utc("   ") is None
    assert opt_parse_utc("2026-03-15T12:30:45Z") == dt

    with pytest.raises(ValueError):
        parse_utc("not-a-timestamp")
    with pytest.raises(ValueError):
        opt_parse_utc("not-a-timestamp")

    assert parse_utc_optional(None) is None
    assert parse_utc_optional(12345) is None
    assert parse_utc_optional("  ") is None
    assert parse_utc_optional("not-a-timestamp") is None
    assert parse_utc_optional(datetime(2026, 3, 15, 12, 30, 45)) == dt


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

    assert json_loads_list("[1, 2, 3]") == [1, 2, 3]
    assert json_loads_list([1, 2]) == [1, 2]
    assert json_loads_list('{"k": 1}') == []
    assert json_loads_list("[bad") == []
    assert json_loads_list("") == []
    assert json_loads_list(None) == []


def test_chunks_helper() -> None:
    assert [list(c) for c in chunks([1, 2, 3, 4, 5], size=2)] == [[1, 2], [3, 4], [5]]
    assert [list(c) for c in chunks([1, 2, 3, 4], size=2)] == [[1, 2], [3, 4]]
    assert [list(c) for c in chunks([], size=5)] == []
    assert [list(c) for c in chunks([1, 2], size=0)] == [[1], [2]]
