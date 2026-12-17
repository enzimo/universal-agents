"""Tests for Status page storage growth findings with ``StorageLevels`` (M3, C01, C02, C03, C06)."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.status_page import StatusPage
from assistant_gateway.storage_capacity import (
    SpaceUse,
    StorageCapacity,
    StorageLevels,
    tells_administrators,
)
from assistant_gateway.storage_growth import (
    DATABASE_SIZE_THRESHOLD_BYTES,
    EXPORTS_IMPORT_THRESHOLD_BYTES,
    GROWTH_FINDING_PREFIX,
    HIGH_REVISION_FINDING_ID,
    KB_PAGE_COUNT_THRESHOLD,
    KB_TEXT_BYTES_THRESHOLD,
    SQLITE_BLOAT_MIN_BYTES,
    STORAGE_GROWTH_SOURCE,
    DatabaseGrowthTarget,
    ExportsImportSizes,
    SqliteFreePageStats,
    StorageGrowth,
    TableSizeReport,
    _postgres_identity,
    discover_database_growth_targets,
    high_revision_pages_finding,
    inspect_sqlite_free_pages,
    is_lower_db_size_tier_of_previous,
    knowledge_base_size_finding,
    measure_exports_and_import_sizes,
    measure_knowledge_base_stats,
    postgres_top_tables,
    sqlite_top_tables,
)
from assistant_gateway.storage_usage import GIGABYTE
from custom_messages.contracts.access_v2 import AccessNoticeKind
from custom_messages.contracts.status_v1 import StatusFindingV1, StatusSeverity
from custom_messages.records.knowledge import HighRevisionPage, KnowledgeActor, KnowledgeBaseStats
from knowledge_base.service import DraftInput, KnowledgeService
from ua_kernel.knowledge.vocabulary import ActorKind, KnowledgeSpace, PageStatus
from ua_kernel.instance_layout import InstanceLayout
from runtime_settings.knowledge import KnowledgeSettings
from storage.access_repository import AccessRepository
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.config import PostgresStorageSettings, SqliteStorageSettings, StorageSettings
from storage.knowledge_repository import create_knowledge_repository
from storage.postgres_connection import DatabaseRow, UNREADABLE_POSTGRES_DSN
from storage.read_only import repositories_are_read_only

START = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)


def _sqlite_settings(path: Path) -> StorageSettings:
    return StorageSettings(backend=STORAGE_BACKEND_SQLITE, sqlite=SqliteStorageSettings(path=str(path)))


def _postgres_settings(dsn: str) -> StorageSettings:
    return StorageSettings(backend=STORAGE_BACKEND_POSTGRES, postgres=PostgresStorageSettings(dsn=dsn))


def _table_report(*pairs: tuple[str, int], approximate: bool = False) -> TableSizeReport:
    return TableSizeReport(tables=tuple(pairs), approximate=approximate)


def _db_target(
    *,
    key: str = "task_database",
    label: str = "Task database",
    size_bytes: int,
    tables: TableSizeReport | None = None,
    top_tables_fn=None,
    free_pages: SqliteFreePageStats | None = None,
) -> DatabaseGrowthTarget:
    report = tables or _table_report(
        ("activity_events", 5 * GIGABYTE),
        ("knowledge_revisions", 3 * GIGABYTE),
        ("tasks", 2 * GIGABYTE),
    )
    return DatabaseGrowthTarget(
        key=key,
        label=label,
        backend=STORAGE_BACKEND_SQLITE,
        size_bytes=size_bytes,
        location="/instance/data/tasks.db",
        top_tables=top_tables_fn or (lambda: report),
        sqlite_free_pages=(lambda: free_pages) if free_pages is not None else None,
    )


def _gateway_config(tmp_path: Path) -> GatewayInstanceConfig:
    return GatewayInstanceConfig.model_validate(
        {"instance_name": "test-instance", "instance_root": str(tmp_path)}
    )


# -- (a) Database size thresholds, doublings, and top-10 tables --------------------------------


def test_database_size_thresholds_doublings_and_shrink_hysteresis(tmp_path: Path) -> None:
    """DB size triggers at 10 GB and doublings (20, 40 GB), respects 3% release hysteresis, and lists top 10 tables."""

    levels = StorageLevels(tmp_path / "storage-levels.json")
    current_size = [9 * GIGABYTE]
    top_10 = _table_report(*[(f"table_{i}", (12 - i) * 100_000_000) for i in range(1, 11)])
    growth = StorageGrowth(
        database_targets=lambda: [_db_target(size_bytes=current_size[0], tables=top_10)],
        expensive_scan_ttl_seconds=0.0,
    )

    t0 = START
    assert growth.findings(levels, now=t0) == []

    # Cross 10 GB at t1
    t1 = t0 + timedelta(minutes=5)
    current_size[0] = DATABASE_SIZE_THRESHOLD_BYTES
    found_10 = growth.findings(levels, now=t1)
    assert len(found_10) == 1
    assert found_10[0].severity is StatusSeverity.WARNING
    assert found_10[0].finding_id == f"{GROWTH_FINDING_PREFIX}db_size:task_database:10gb:20261201T100500Z"
    assert tells_administrators(found_10[0])
    assert "Top 10 largest tables by bytes:" in found_10[0].details
    assert "1. table_1:" in found_10[0].details
    assert "10. table_10:" in found_10[0].details

    # Fluctuate to 15 GB -> same finding_id (no repeat notice)
    t2 = t1 + timedelta(minutes=5)
    current_size[0] = 15 * GIGABYTE
    found_15 = growth.findings(levels, now=t2)
    assert [f.finding_id for f in found_15] == [found_10[0].finding_id]

    # Cross 20 GB doubling at t3
    t3 = t2 + timedelta(minutes=5)
    current_size[0] = 20 * GIGABYTE
    found_20 = growth.findings(levels, now=t3)
    assert [f.finding_id for f in found_20] == [f"{GROWTH_FINDING_PREFIX}db_size:task_database:20gb:20261201T101500Z"]

    # Cross 40 GB doubling at t4
    t4 = t3 + timedelta(minutes=5)
    current_size[0] = 40 * GIGABYTE
    found_40 = growth.findings(levels, now=t4)
    assert [f.finding_id for f in found_40] == [f"{GROWTH_FINDING_PREFIX}db_size:task_database:40gb:20261201T102000Z"]

    # Slight shrink to 39.2 GB (98% of 40 GB -> inside 3% release band) stays on 40 GB
    t5 = t4 + timedelta(minutes=5)
    current_size[0] = int(39.2 * GIGABYTE)
    found_hysteresis = growth.findings(levels, now=t5)
    assert [f.finding_id for f in found_hysteresis] == [found_40[0].finding_id]

    # Shrink below 97% of 40 GB (38 GB) releases 40 GB and returns to 20 GB with original t3 timestamp
    t6 = t5 + timedelta(minutes=5)
    current_size[0] = 38 * GIGABYTE
    found_back_to_20 = growth.findings(levels, now=t6)
    assert [f.finding_id for f in found_back_to_20] == [found_20[0].finding_id]

    # Shrink below 97% of 10 GB (9.5 GB) releases every tier
    t7 = t6 + timedelta(minutes=5)
    current_size[0] = int(9.5 * GIGABYTE)
    assert growth.findings(levels, now=t7) == []

    # Growing back above 10 GB enters anew with a new timestamp
    t8 = t7 + timedelta(minutes=5)
    current_size[0] = int(10.5 * GIGABYTE)
    found_again = growth.findings(levels, now=t8)
    assert [f.finding_id for f in found_again] == [
        f"{GROWTH_FINDING_PREFIX}db_size:task_database:10gb:20261201T104000Z"
    ]


def test_database_size_jump_to_25gb_enters_lower_tiers_together_c06(tmp_path: Path) -> None:
    """C06: jumping directly to 25 GB enters both 10 GB and 20 GB at t0 and survives restarts."""

    levels_path = tmp_path / "storage-levels.json"
    levels = StorageLevels(levels_path)
    current_size = [25 * GIGABYTE]
    growth = StorageGrowth(
        database_targets=lambda: [_db_target(size_bytes=current_size[0])],
        expensive_scan_ttl_seconds=0.0,
    )

    found = growth.findings(levels, now=START)
    assert [f.finding_id for f in found] == [f"{GROWTH_FINDING_PREFIX}db_size:task_database:20gb:20261201T100000Z"]
    assert set(levels.keys_with_prefix("db_size:task_database:")) == {
        "db_size:task_database:10gb",
        "db_size:task_database:20gb",
    }

    # Simulated restart: reload StorageLevels from disk -> keeps 20 GB with original t0
    reloaded = StorageLevels(levels_path)
    t1 = START + timedelta(minutes=10)
    assert [f.finding_id for f in growth.findings(reloaded, now=t1)] == [found[0].finding_id]

    # Shrink to 18 GB (< 97% of 20 GB, >= 10 GB): releases 20 GB, retains 10 GB entered at START
    t2 = t1 + timedelta(minutes=10)
    current_size[0] = 18 * GIGABYTE
    after_shrink = growth.findings(reloaded, now=t2)
    assert [f.finding_id for f in after_shrink] == [
        f"{GROWTH_FINDING_PREFIX}db_size:task_database:10gb:20261201T100000Z"
    ]


def test_database_size_still_emits_finding_when_top_tables_fails(tmp_path: Path) -> None:
    """A failure in top_tables logs a warning and still emits the DB growth finding without caching failure."""

    levels = StorageLevels(tmp_path / "storage-levels.json")
    calls = {"count": 0}

    def flaky_top_tables() -> TableSizeReport:
        calls["count"] += 1
        if calls["count"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return _table_report(("tasks", 11 * GIGABYTE))

    growth = StorageGrowth(
        database_targets=lambda: [_db_target(size_bytes=11 * GIGABYTE, top_tables_fn=flaky_top_tables)],
        expensive_scan_ttl_seconds=3600.0,
    )

    first = growth.findings(levels, now=START)
    assert len(first) == 1
    assert "Top tables: unavailable" in first[0].details

    # Because failures are not cached, the next call retries and succeeds
    second = growth.findings(levels, now=START + timedelta(minutes=5))
    assert len(second) == 1
    assert "1. tasks:" in second[0].details
    assert calls["count"] == 2


def test_sqlite_top_tables_uses_dbstat_and_sums_table_and_index_bytes(tmp_path: Path) -> None:
    """Real SQLite dbstat sums table + index pages under tbl_name and limits to top 10."""

    db_path = tmp_path / "metrics.db"
    conn = sqlite3.connect(db_path)
    try:
        for i in range(12):
            conn.execute(f"CREATE TABLE tbl_{i:02d} (id INTEGER PRIMARY KEY, payload TEXT)")
            payload = "x" * (4000 * (i + 1))
            conn.executemany(f"INSERT INTO tbl_{i:02d} (payload) VALUES (?)", [(payload,)] * 4)
        # Add a large index on tbl_00 so its combined size jumps near the top
        conn.execute("CREATE INDEX idx_tbl_00_payload ON tbl_00(payload)")
        conn.executemany("INSERT INTO tbl_00 (payload) VALUES (?)", [("y" * 16000,)] * 25)
        conn.commit()
    finally:
        conn.close()

    report = sqlite_top_tables(db_path, limit=10)
    assert report.approximate is False
    assert len(report.tables) == 10
    names = [name for name, _ in report.tables]
    sizes = [size for _, size in report.tables]
    assert sizes == sorted(sizes, reverse=True)
    assert names[0] == "tbl_00"
    assert all(not name.startswith("sqlite_") for name in names)


def test_sqlite_top_tables_fallback_skips_virtual_tables_and_unreadable_tables_c03(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C03: when dbstat is unavailable, fallback skips virtual tables (FTS5/vec0) and isolates table errors."""

    db_path = tmp_path / "fallback.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE big_table (id INTEGER PRIMARY KEY, body TEXT)")
        conn.execute("CREATE TABLE small_table (id INTEGER PRIMARY KEY, body TEXT)")
        conn.execute("CREATE TABLE broken_table (id INTEGER PRIMARY KEY, body TEXT)")
        conn.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(content)")
        conn.execute("INSERT INTO big_table (body) VALUES (?)", ("a" * 5000,))
        conn.execute("INSERT INTO small_table (body) VALUES (?)", ("b" * 100,))
        conn.execute("INSERT INTO docs_fts (content) VALUES (?)", ("searchable text",))
        conn.commit()
    finally:
        conn.close()

    real_open = __import__("assistant_gateway.storage_growth", fromlist=["_open_sqlite_readonly"])._open_sqlite_readonly

    class _NoDbstatConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def execute(self, sql: str, params=()):
            if "FROM dbstat" in sql:
                raise sqlite3.OperationalError("no such table: dbstat")
            if '"broken_table"' in sql and "SELECT" in sql:
                raise sqlite3.OperationalError("no such module: vec0")
            return self._inner.execute(sql, params)

        def close(self) -> None:
            self._inner.close()

    monkeypatch.setattr(
        "assistant_gateway.storage_growth._open_sqlite_readonly",
        lambda path: _NoDbstatConn(real_open(path)),
    )

    report = sqlite_top_tables(db_path, limit=10)
    assert report.approximate is True
    by_name = dict(report.tables)
    assert "docs_fts" not in by_name
    assert "broken_table" not in by_name
    assert by_name["big_table"] > by_name["small_table"] > 0


def test_discover_database_growth_targets_deduplicates_sqlite_paths_by_resolved_path_c03(tmp_path: Path) -> None:
    """C03: stores pointing to the same SQLite file (even via symlink or relative path) are measured once."""

    db_path = tmp_path / "shared.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE t (x TEXT)")
    conn.execute("INSERT INTO t VALUES ('hello')")
    conn.commit()
    conn.close()
    wal_path = Path(f"{db_path}-wal")
    wal_path.write_bytes(b"w" * 2048)

    alias = tmp_path / "subdir" / ".." / "shared.db"
    (tmp_path / "subdir").mkdir()
    symlink = tmp_path / "link.db"
    symlink.symlink_to(db_path)

    stores = [
        ("Task database", _sqlite_settings(alias)),
        ("Gateway database", _sqlite_settings(symlink)),
    ]
    targets = discover_database_growth_targets(stores)
    assert len(targets) == 1
    assert targets[0].label == "Task database and Gateway database"
    assert targets[0].size_bytes == db_path.stat().st_size + 2048


def test_postgres_top_tables_size_identity_and_error_handling(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F1/F2/F6/F10: DatabaseRow decoding, read-only enforcement, non-secret DSN identity, and safe error handling."""

    class _FakeCursor:
        def __init__(self, rows: list[DatabaseRow]) -> None:
            self._rows = rows

        def fetchall(self) -> list[DatabaseRow]:
            return self._rows

        def fetchone(self) -> DatabaseRow | None:
            return self._rows[0] if self._rows else None

    read_only_states: list[bool] = []

    class _FakeConn:
        def __init__(self, rows: list[DatabaseRow]) -> None:
            self._rows = rows

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params=()):
            if "pg_database_size" in sql:
                return _FakeCursor([DatabaseRow(["pg_database_size"], (12 * GIGABYTE,))])
            assert "pg_total_relation_size" in sql
            return _FakeCursor(self._rows)

    def fake_connect(dsn: str):
        read_only_states.append(repositories_are_read_only())
        return _FakeConn(
            [
                DatabaseRow(["table_name", "bytes"], ("activity_events", 8 * GIGABYTE)),
                DatabaseRow(["table_name", "bytes"], ("tasks", 4 * GIGABYTE)),
            ]
        )

    # F1: DSNs differing only in password or sslmode hash to the exact same canonical identity and deduplicate.
    dsn_a = "postgresql://user:secret_v1@db.example:5432/ua?sslmode=disable"
    dsn_b = "postgresql://other_user:rotated_secret_v2@DB.EXAMPLE/ua?sslmode=require&connect_timeout=5"
    assert _postgres_identity(dsn_a) == _postgres_identity(dsn_b)
    assert "secret_v1" not in _postgres_identity(dsn_a)
    assert _postgres_identity("not a valid :::// dsn") == UNREADABLE_POSTGRES_DSN

    with patch("assistant_gateway.storage_growth.connect_postgres", side_effect=fake_connect):
        report = postgres_top_tables(dsn_a, limit=10)
        assert report == TableSizeReport(
            tables=(("activity_events", 8 * GIGABYTE), ("tasks", 4 * GIGABYTE)),
            approximate=False,
        )
        targets = discover_database_growth_targets(
            [
                ("Task database", _postgres_settings(dsn_a)),
                ("Gateway database", _postgres_settings(dsn_b)),
            ]
        )
        assert len(targets) == 1
        assert targets[0].label == "Task database and Gateway database"
        assert targets[0].size_bytes == 12 * GIGABYTE
        assert targets[0].sqlite_free_pages is None
        targets_rotated = discover_database_growth_targets(
            [
                ("Task database", _postgres_settings(dsn_b)),
                ("Gateway database", _postgres_settings(dsn_b)),
            ]
        )
        assert targets_rotated[0].key == targets[0].key
        assert read_only_states and all(read_only_states)

    # F2 + F6: When pg_database_size fails, target carries size_bytes=None and marks STORAGE_GROWTH_SOURCE unavailable.
    with patch("assistant_gateway.storage_growth.connect_postgres", side_effect=RuntimeError("connection refused")):
        failed_targets = discover_database_growth_targets([("Task database", _postgres_settings(dsn_a))])
    assert len(failed_targets) == 1
    assert failed_targets[0].size_bytes is None
    unavailable: list[str] = []
    levels = StorageLevels(tmp_path / "pg-levels.json")
    growth = StorageGrowth(database_targets=lambda: failed_targets, expensive_scan_ttl_seconds=0.0)
    assert growth.findings(levels, now=START, unavailable=unavailable) == []
    assert unavailable == [STORAGE_GROWTH_SOURCE]

    # F10: Postgres top_tables failure logs only exception class name (never raw driver/DSN message).
    def failing_pg_top_tables() -> TableSizeReport:
        raise RuntimeError("FATAL: password authentication failed for super_secret_token")

    pg_target = DatabaseGrowthTarget(
        key="postgres_task_123",
        label="Task database",
        backend=STORAGE_BACKEND_POSTGRES,
        size_bytes=12 * GIGABYTE,
        location="PostgreSQL",
        top_tables=failing_pg_top_tables,
    )
    with caplog.at_level("WARNING", logger="assistant_gateway.storage_growth"):
        findings = StorageGrowth(database_targets=lambda: [pg_target], expensive_scan_ttl_seconds=0.0).findings(
            levels, now=START
        )
    assert len(findings) == 1
    assert "Top tables: unavailable" in findings[0].details
    assert "error=RuntimeError" in caplog.text
    assert "super_secret_token" not in caplog.text


# -- TTL cache & single-flight lock (C01, F5, F13) ---------------------------------------------


def test_expensive_scan_ttl_cache_reuses_result_and_single_flights_concurrent_calls_c01(tmp_path: Path) -> None:
    """C01/F13: concurrent refreshes genuinely contend on the per-key lock and reuse results within the TTL."""

    levels = StorageLevels(tmp_path / "storage-levels.json")
    now_mono = [100.0]
    in_loader = threading.Event()
    t2_entering = threading.Event()
    release = threading.Event()
    table_calls = {"count": 0}
    kb_calls = {"count": 0}

    def slow_top_tables() -> TableSizeReport:
        table_calls["count"] += 1
        in_loader.set()
        assert t2_entering.wait(timeout=5.0)
        release.wait(timeout=5.0)
        return _table_report(("tasks", 12 * GIGABYTE))

    def slow_kb_stats() -> KnowledgeBaseStats:
        kb_calls["count"] += 1
        return KnowledgeBaseStats(page_count=10_500, text_bytes=100_000, high_revision_pages=())

    growth = StorageGrowth(
        database_targets=lambda: [_db_target(size_bytes=12 * GIGABYTE, top_tables_fn=slow_top_tables)],
        knowledge_stats=slow_kb_stats,
        expensive_scan_ttl_seconds=3600.0,
        monotonic=lambda: now_mono[0],
    )

    results: list[list] = []

    def worker_1() -> None:
        results.append(growth.findings(levels, now=START))

    def worker_2() -> None:
        assert in_loader.wait(timeout=5.0)
        t2_entering.set()
        results.append(growth.findings(levels, now=START))

    t1 = threading.Thread(target=worker_1)
    t2 = threading.Thread(target=worker_2)
    t1.start()
    t2.start()
    assert t2_entering.wait(timeout=5.0)
    # Give worker_2 a moment to block on the per-key lock before releasing worker_1.
    threading.Event().wait(0.05)
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert len(results) == 2
    assert table_calls["count"] == 1
    assert kb_calls["count"] == 1

    # Within TTL: still cached
    now_mono[0] += 300.0
    growth.findings(levels, now=START + timedelta(minutes=5))
    assert table_calls["count"] == 1
    assert kb_calls["count"] == 1

    # Past TTL: refreshes once
    now_mono[0] += 3400.0
    growth.findings(levels, now=START + timedelta(hours=1, minutes=5))
    assert table_calls["count"] == 2
    assert kb_calls["count"] == 2


def test_top_tables_cache_invalidates_when_crossing_new_doubling_tier_f5(tmp_path: Path) -> None:
    """F5: repeated checks within 10 GB reuse cache, while crossing 20 GB within TTL runs a fresh top-tables scan."""

    levels = StorageLevels(tmp_path / "storage-levels.json")
    now_mono = [100.0]
    size = [12 * GIGABYTE]
    calls = {"count": 0}

    def dynamic_top_tables() -> TableSizeReport:
        calls["count"] += 1
        if calls["count"] == 1:
            return _table_report(("tasks", 12 * GIGABYTE))
        return _table_report(("runaway_table", 11 * GIGABYTE), ("tasks", 10 * GIGABYTE))

    growth = StorageGrowth(
        database_targets=lambda: [_db_target(size_bytes=size[0], top_tables_fn=dynamic_top_tables)],
        expensive_scan_ttl_seconds=3600.0,
        monotonic=lambda: now_mono[0],
    )

    first = growth.findings(levels, now=START)
    assert calls["count"] == 1
    assert "1. tasks:" in first[0].details

    # Still within 10 GB tier and within TTL -> cached
    now_mono[0] += 300.0
    size[0] = 15 * GIGABYTE
    second = growth.findings(levels, now=START + timedelta(minutes=5))
    assert calls["count"] == 1
    assert "1. tasks:" in second[0].details

    # Cross 20 GB within TTL -> cache key includes tier (20), so top_tables refreshes immediately
    now_mono[0] += 300.0
    size[0] = 21 * GIGABYTE
    third = growth.findings(levels, now=START + timedelta(minutes=10))
    assert calls["count"] == 2
    assert "1. runaway_table:" in third[0].details


# -- (b) Knowledge base size threshold, high-revision NOTE & read-only safety (C02) -----------


def test_knowledge_base_size_triggers_on_page_count_or_text_bytes(tmp_path: Path) -> None:
    """KB size fires at >= 10,000 pages OR >= 1 GB of page + revision text, with release hysteresis."""

    levels = StorageLevels(tmp_path / "storage-levels.json")
    stats = [KnowledgeBaseStats(page_count=KB_PAGE_COUNT_THRESHOLD - 1, text_bytes=500_000_000, high_revision_pages=())]
    growth = StorageGrowth(knowledge_stats=lambda: stats[0], expensive_scan_ttl_seconds=0.0)

    assert growth.findings(levels, now=START) == []

    # Cross 10,000 pages
    stats[0] = KnowledgeBaseStats(page_count=KB_PAGE_COUNT_THRESHOLD, text_bytes=500_000_000, high_revision_pages=())
    found = growth.findings(levels, now=START)
    assert len(found) == 1
    assert found[0].severity is StatusSeverity.WARNING
    assert found[0].finding_id == f"{GROWTH_FINDING_PREFIX}kb_size:20261201T100000Z"
    assert tells_administrators(found[0])
    assert "10,000 pages" in found[0].summary

    # Drop below 97% releases
    stats[0] = KnowledgeBaseStats(page_count=9_000, text_bytes=500_000_000, high_revision_pages=())
    assert growth.findings(levels, now=START + timedelta(minutes=5)) == []

    # Cross 1 GB text bytes with small page count
    t2 = START + timedelta(minutes=10)
    stats[0] = KnowledgeBaseStats(page_count=5, text_bytes=KB_TEXT_BYTES_THRESHOLD, high_revision_pages=())
    found_bytes = growth.findings(levels, now=t2)
    assert len(found_bytes) == 1
    assert found_bytes[0].finding_id == f"{GROWTH_FINDING_PREFIX}kb_size:20261201T101000Z"
    assert "1 GB of page and revision text" in found_bytes[0].summary


def test_high_revision_pages_note_anonymizes_personal_and_labels_archived() -> None:
    """High-revision Status finding is a NOTE (no STATUS_PROBLEMS notice) and anonymizes personal pages."""

    stats = KnowledgeBaseStats(
        page_count=3,
        text_bytes=10_000,
        high_revision_pages=(
            HighRevisionPage(
                team_id="team-1",
                page_id="page-team-active",
                space=KnowledgeSpace.TEAM,
                slug="ops/runbook",
                title="Operations Runbook",
                revision=52,
                status=PageStatus.ACTIVE,
            ),
            HighRevisionPage(
                team_id="team-1",
                page_id="page-team-archived",
                space=KnowledgeSpace.TEAM,
                slug="ops/old",
                title="Old Guide",
                revision=24,
                status=PageStatus.ARCHIVED,
            ),
            HighRevisionPage(
                team_id="team-1",
                page_id="page-personal-secret",
                space=KnowledgeSpace.PERSONAL,
                slug="private-journal",
                title="Secret Personal Notes",
                revision=21,
                status=PageStatus.ACTIVE,
            ),
        ),
    )

    finding = high_revision_pages_finding(stats=stats)
    assert finding.finding_id == HIGH_REVISION_FINDING_ID
    assert finding.severity is StatusSeverity.NOTE
    assert not tells_administrators(finding)
    assert "Operations Runbook (team/ops/runbook): 52 revisions" in finding.details
    assert "Old Guide (team/ops/old) [archived]: 24 revisions" in finding.details
    assert "personal page (page-personal-secret): 21 revisions" in finding.details
    assert "private-journal" not in finding.details
    assert "Secret Personal Notes" not in finding.details


def test_high_revision_count_exact_beyond_50_limit_f4(tmp_path: Path) -> None:
    """F4: exact count of >=20-revision pages is reported even when total exceeds the display/query limit."""

    sample = tuple(
        HighRevisionPage(
            team_id="team-1",
            page_id=f"page-{i:03d}",
            space=KnowledgeSpace.TEAM,
            slug=f"ops/page-{i:03d}",
            title=f"Page {i}",
            revision=100 - i,
            status=PageStatus.ACTIVE,
        )
        for i in range(50)
    )
    stats = KnowledgeBaseStats(
        page_count=12_000,
        text_bytes=500_000_000,
        high_revision_pages=sample,
        high_revision_count=80,
    )
    kb_finding = knowledge_base_size_finding(stats=stats, since=START)
    hi_finding = high_revision_pages_finding(stats=stats)
    assert "Pages with 20+ revisions: 80" in kb_finding.details
    assert hi_finding.title == "80 knowledge page(s) have 20 or more revisions"
    assert "... and 60 more page(s)" in hi_finding.details

    # Real repository aggregate returns exact high_revision_count even with high_revision_limit < total.
    db_path = tmp_path / "kb_count.db"
    repo = create_knowledge_repository(_sqlite_settings(db_path))
    svc = KnowledgeService(repo, settings=KnowledgeSettings(), clock=lambda: START)
    actor = KnowledgeActor(kind=ActorKind.PERSON, actor_id="usr_alice", team_id="team-1", work_person_id="usr_alice")
    for idx in range(4):
        page = svc.write(actor, f"team/p-{idx}", DraftInput(title=f"P{idx}", body="v1"), base_revision=0).page
        assert page is not None
        for rev in range(2, 21):
            page = svc.write(actor, f"team/p-{idx}", DraftInput(body=f"v{rev}"), base_revision=rev - 1).page
            assert page is not None
    # Plus one low-revision page that must NOT be counted as high-revision.
    svc.write(actor, "team/low", DraftInput(title="Low", body="v1"), base_revision=0)

    measured = repo.knowledge_base_stats(team_id="team-1", min_revision=20, high_revision_limit=2)
    assert measured.page_count == 5
    assert len(measured.high_revision_pages) == 2
    assert measured.high_revision_count == 4
    assert measured.total_high_revision_pages == 4


def test_measure_knowledge_base_stats_is_read_only_and_creates_no_tables_c02(tmp_path: Path) -> None:
    """C02: measuring KB stats never creates a missing SQLite file or missing tables."""

    missing = tmp_path / "missing.db"
    stats_missing = measure_knowledge_base_stats("team-1", _sqlite_settings(missing))
    assert stats_missing == KnowledgeBaseStats(page_count=0, text_bytes=0, high_revision_pages=(), high_revision_count=0)
    assert not missing.exists()

    empty_db = tmp_path / "empty.db"
    sqlite3.connect(empty_db).close()
    stats_empty = measure_knowledge_base_stats("team-1", _sqlite_settings(empty_db))
    assert stats_empty == KnowledgeBaseStats(page_count=0, text_bytes=0, high_revision_pages=(), high_revision_count=0)
    conn = sqlite3.connect(empty_db)
    try:
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        assert tables == []
    finally:
        conn.close()


# -- (c) exports/ + import/ combined >= 5 GB (symlink-safe, never deleting) -------------------


def test_exports_and_import_size_measurement_is_symlink_safe_and_non_destructive(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Symlinks in or replacing exports/ or import/ are ignored and no archive files are ever deleted (F13)."""

    layout = InstanceLayout(tmp_path)
    exports_dir = layout.exports_dir
    import_dir = layout.import_dir
    exports_dir.mkdir(parents=True)
    import_dir.mkdir(parents=True)

    outside = tmp_path / "outside_huge.bin"
    outside.write_bytes(b"z" * 50_000)

    export_file = exports_dir / "bundle-1.tar.gz"
    import_file = import_dir / "incoming-1.tar.gz"
    export_file.write_bytes(b"e" * 1200)
    import_file.write_bytes(b"i" * 800)
    (exports_dir / "escape-link").symlink_to(outside)

    sizes = measure_exports_and_import_sizes(layout)
    assert sizes == ExportsImportSizes(exports_bytes=1200, import_bytes=800)
    assert sizes.total == 2000
    assert export_file.is_file()
    assert import_file.is_file()

    # Replacing exports/ itself with a symlink to an external directory counts 0 and logs a warning.
    symlink_root = tmp_path / "symlink_instance"
    symlink_root.mkdir()
    outside_dir = tmp_path / "outside_archives"
    outside_dir.mkdir()
    (outside_dir / "huge.tar.gz").write_bytes(b"y" * 20_000)
    symlink_layout = InstanceLayout(symlink_root)
    symlink_layout.exports_dir.symlink_to(outside_dir)
    with caplog.at_level("WARNING", logger="assistant_gateway.storage_growth"):
        symlink_sizes = measure_exports_and_import_sizes(symlink_layout)
    assert symlink_sizes == ExportsImportSizes(exports_bytes=0, import_bytes=0)
    assert "event=storage_growth_folder_unmeasured" in caplog.text


def test_exports_import_threshold_5gb_triggers_warning_and_never_deletes(tmp_path: Path) -> None:
    """Combined exports/ + import/ >= 5 GB emits a WARNING growth finding without deleting files."""

    levels = StorageLevels(tmp_path / "storage-levels.json")
    sizes = [ExportsImportSizes(exports_bytes=3 * GIGABYTE, import_bytes=1 * GIGABYTE)]
    growth = StorageGrowth(exports_import=lambda: sizes[0], expensive_scan_ttl_seconds=0.0)

    assert growth.findings(levels, now=START) == []

    sizes[0] = ExportsImportSizes(exports_bytes=3 * GIGABYTE, import_bytes=2 * GIGABYTE)
    found = growth.findings(levels, now=START)
    assert len(found) == 1
    assert found[0].severity is StatusSeverity.WARNING
    assert found[0].finding_id == f"{GROWTH_FINDING_PREFIX}exports_import_size:20261201T100000Z"
    assert tells_administrators(found[0])
    assert "never deletes" in found[0].summary
    assert "exports/" in found[0].details and "import/" in found[0].details
    assert EXPORTS_IMPORT_THRESHOLD_BYTES == 5 * GIGABYTE


# -- (d) SQLite free-page bloat (auto_vacuum=NONE, >30% free pages, >10 MB) -------------------


def _create_bloated_sqlite_db(path: Path, *, auto_vacuum_mode: str) -> None:
    """Create a real SQLite DB >10 MB with >50% free pages under the given auto_vacuum mode."""

    conn = sqlite3.connect(path)
    try:
        conn.execute(f"PRAGMA auto_vacuum = {auto_vacuum_mode}")
        conn.execute("CREATE TABLE blobs (id INTEGER PRIMARY KEY, data BLOB)")
        chunk = b"x" * 100_000
        # Insert 120 rows (~12 MB) so file exceeds SQLITE_BLOAT_MIN_BYTES (10 MB)
        conn.executemany("INSERT INTO blobs (data) VALUES (?)", [(chunk,)] * 120)
        conn.commit()
        # Delete 80 rows (~66% free pages) without vacuuming
        conn.execute("DELETE FROM blobs WHERE id <= 80")
        conn.commit()
    finally:
        conn.close()


def test_sqlite_free_pages_real_db_inspection_none_vs_incremental(tmp_path: Path) -> None:
    """Real SQLite DB in auto_vacuum=NONE with >30% free pages and >10 MB triggers; INCREMENTAL does not."""

    none_db = tmp_path / "none.db"
    inc_db = tmp_path / "incremental.db"
    _create_bloated_sqlite_db(none_db, auto_vacuum_mode="NONE")
    _create_bloated_sqlite_db(inc_db, auto_vacuum_mode="INCREMENTAL")

    none_stats = inspect_sqlite_free_pages(none_db)
    inc_stats = inspect_sqlite_free_pages(inc_db)
    assert none_stats is not None and none_stats.auto_vacuum == 0
    assert none_stats.file_bytes > SQLITE_BLOAT_MIN_BYTES
    assert none_stats.free_ratio > 0.30

    assert inc_stats is not None and inc_stats.auto_vacuum == 2
    assert inc_stats.file_bytes > SQLITE_BLOAT_MIN_BYTES
    assert inc_stats.free_ratio > 0.30

    levels = StorageLevels(tmp_path / "storage-levels.json")
    targets = discover_database_growth_targets(
        [
            ("Legacy database", _sqlite_settings(none_db)),
            ("Migrated database", _sqlite_settings(inc_db)),
        ]
    )
    growth = StorageGrowth(database_targets=lambda: targets, expensive_scan_ttl_seconds=0.0)
    found = growth.findings(levels, now=START)
    assert len(found) == 1
    assert found[0].severity is StatusSeverity.WARNING
    assert found[0].finding_id == f"{GROWTH_FINDING_PREFIX}sqlite_free_pages:legacy_database:20261201T100000Z"
    assert tells_administrators(found[0])
    assert "assistant_cli.py storage compact" in found[0].action
    assert "auto_vacuum=NONE" in found[0].title


def test_sqlite_free_pages_boundary_conditions_not_triggered(tmp_path: Path) -> None:
    """Does not trigger at <=30% free pages, <=10 MB file size, or auto_vacuum != NONE; clears once compacted."""

    levels = StorageLevels(tmp_path / "storage-levels.json")
    stats = [
        SqliteFreePageStats(auto_vacuum=0, page_count=10_000, freelist_count=3_000, page_size=4096, file_bytes=40_960_000)
    ]
    growth = StorageGrowth(
        database_targets=lambda: [_db_target(size_bytes=40_960_000, free_pages=stats[0])],
        expensive_scan_ttl_seconds=0.0,
    )

    # Exact 30.0% does NOT trigger (>30% required)
    assert growth.findings(levels, now=START) == []

    # 60% free pages but <= 10 MB file size does NOT trigger
    stats[0] = SqliteFreePageStats(
        auto_vacuum=0, page_count=2_000, freelist_count=1_200, page_size=4096, file_bytes=SQLITE_BLOAT_MIN_BYTES
    )
    assert growth.findings(levels, now=START) == []

    # auto_vacuum=FULL (1) or INCREMENTAL (2) with 60% free pages and 50 MB does NOT trigger
    for mode in (1, 2):
        stats[0] = SqliteFreePageStats(
            auto_vacuum=mode, page_count=12_500, freelist_count=7_500, page_size=4096, file_bytes=50_000_000
        )
        assert growth.findings(levels, now=START) == []

    # Above 30% (31%) with NONE and >10 MB triggers
    stats[0] = SqliteFreePageStats(
        auto_vacuum=0, page_count=10_000, freelist_count=3_100, page_size=4096, file_bytes=40_960_000
    )
    found = growth.findings(levels, now=START)
    assert len(found) == 1

    # After compacting (auto_vacuum=INCREMENTAL), the finding clears immediately
    stats[0] = SqliteFreePageStats(
        auto_vacuum=2, page_count=10_000, freelist_count=3_100, page_size=4096, file_bytes=40_960_000
    )
    assert growth.findings(levels, now=START + timedelta(minutes=5)) == []


# -- (e) End-to-end StatusPage.notify_new_problems() silent admin Inbox notices ----------------


@pytest.mark.asyncio
async def test_status_page_emits_silent_admin_inbox_notices_once_across_rechecks_and_restarts(
    tmp_path: Path,
) -> None:
    """All 4 growth warnings emit silent admin Inbox notices once on level entry and survive restarts; NOTE does not."""

    config = _gateway_config(tmp_path)
    repo = AccessRepository(config.state_storage_settings)
    team_id = config.manager.team_id

    now = [START]
    db_size = [12 * GIGABYTE]
    kb_stats = [
        KnowledgeBaseStats(
            page_count=10_200,
            text_bytes=500_000_000,
            high_revision_pages=(
                HighRevisionPage(
                    team_id=team_id,
                    page_id="p-hi",
                    space=KnowledgeSpace.TEAM,
                    slug="ops/guide",
                    title="Ops Guide",
                    revision=25,
                    status=PageStatus.ACTIVE,
                ),
            ),
        )
    ]
    archive_sizes = [ExportsImportSizes(exports_bytes=3 * GIGABYTE, import_bytes=3 * GIGABYTE)]
    bloat = [
        SqliteFreePageStats(
            auto_vacuum=0, page_count=10_000, freelist_count=5_000, page_size=4096, file_bytes=40_960_000
        )
    ]

    def make_page() -> StatusPage:
        levels = StorageLevels(config.layout.storage_levels_path)
        growth = StorageGrowth(
            database_targets=lambda: [_db_target(size_bytes=db_size[0], free_pages=bloat[0])],
            knowledge_stats=lambda: kb_stats[0],
            exports_import=lambda: archive_sizes[0],
            expensive_scan_ttl_seconds=0.0,
        )
        capacity = StorageCapacity(
            disks=lambda: [SpaceUse(key="disk:instance", label="Instance disk", used=10 * GIGABYTE, capacity=100 * GIGABYTE)],
            databases=lambda: [],
            levels=levels,
            nearing_limit_percent=80,
            nearly_full_percent=95,
            message_storage_kind="file",
            growth=growth,
            now=lambda: now[0],
        )

        async def healthy_keys() -> dict:
            return {"endpoints": [{"address": "https://openrouter.ai", "state": "stored"}]}

        return StatusPage(
            config=config,
            model_key_status=healthy_keys,
            send_notice_once=repo.create_notice_if_absent,
            open_access_store=lambda: repo,
            storage=capacity,
            now=lambda: now[0],
        )

    def admin_status_notices() -> list:
        return [
            notice
            for notice, _read in repo.notices_for(team_id, person_id="admin-1", roles=("admin",))
            if notice.kind is AccessNoticeKind.STATUS_PROBLEMS
        ]

    page = make_page()
    await page.notify_new_problems()
    status_notices = admin_status_notices()
    assert len(status_notices) == 1
    assert status_notices[0].recipient_roles == ("admin",)
    assert status_notices[0].recipient_person_id is None
    assert "passed 10 GB" in status_notices[0].summary
    assert "knowledge base has grown large" in status_notices[0].summary
    assert "exports/ and import/" in status_notices[0].summary
    assert "unused free pages" in status_notices[0].summary

    # Recheck while sizes move within the same tiers (12 GB -> 16 GB) -> NO new notice
    now[0] += timedelta(minutes=5)
    db_size[0] = 16 * GIGABYTE
    await page.notify_new_problems()
    assert len(admin_status_notices()) == 1

    # Simulated restart (fresh StatusPage + StorageLevels from disk) -> NO repeat notice
    now[0] += timedelta(minutes=5)
    restarted_page = make_page()
    await restarted_page.notify_new_problems()
    assert len(admin_status_notices()) == 1

    # DB crosses the 20 GB doubling -> emits ONE new notice
    now[0] += timedelta(minutes=5)
    db_size[0] = 21 * GIGABYTE
    await restarted_page.notify_new_problems()
    after_doubling = admin_status_notices()
    assert len(after_doubling) == 2
    assert any("passed 20 GB" in n.summary for n in after_doubling)


@pytest.mark.asyncio
async def test_high_revision_note_alone_does_not_emit_status_problems_notice(tmp_path: Path) -> None:
    """The >=20-revision Status NOTE is visible on the Status page but does not trigger a STATUS_PROBLEMS notice."""

    config = _gateway_config(tmp_path)
    repo = AccessRepository(config.state_storage_settings)
    team_id = config.manager.team_id
    levels = StorageLevels(config.layout.storage_levels_path)
    growth = StorageGrowth(
        knowledge_stats=lambda: KnowledgeBaseStats(
            page_count=10,
            text_bytes=50_000,
            high_revision_pages=(
                HighRevisionPage(
                    team_id=team_id,
                    page_id="p-hi",
                    space=KnowledgeSpace.TEAM,
                    slug="ops/guide",
                    title="Ops Guide",
                    revision=25,
                    status=PageStatus.ACTIVE,
                ),
            ),
        ),
        expensive_scan_ttl_seconds=0.0,
    )
    capacity = StorageCapacity(
        disks=lambda: [SpaceUse(key="disk:instance", label="Instance disk", used=10 * GIGABYTE, capacity=100 * GIGABYTE)],
        databases=lambda: [],
        levels=levels,
        nearing_limit_percent=80,
        nearly_full_percent=95,
        message_storage_kind="file",
        growth=growth,
        now=lambda: START,
    )

    async def healthy_keys() -> dict:
        return {"endpoints": [{"address": "https://openrouter.ai", "state": "stored"}]}

    page = StatusPage(
        config=config,
        model_key_status=healthy_keys,
        send_notice_once=repo.create_notice_if_absent,
        open_access_store=lambda: repo,
        storage=capacity,
        now=lambda: START,
    )

    report = await page.report()
    assert any(f.finding_id == HIGH_REVISION_FINDING_ID for f in report.findings)
    await page.notify_new_problems()
    notices = repo.notices_for(team_id, person_id="admin-1", roles=("admin",))
    assert [notice for notice, _read in notices if notice.kind is AccessNoticeKind.STATUS_PROBLEMS] == []


@pytest.mark.asyncio
async def test_transient_growth_failure_marks_unavailable_and_avoids_duplicate_notice_on_recovery_f2(
    tmp_path: Path,
) -> None:
    """F2: transient growth check failure populates unavailable_sources, keeps PreviousProblems, and skips duplicate notice."""

    config = _gateway_config(tmp_path)
    repo = AccessRepository(config.state_storage_settings)
    team_id = config.manager.team_id
    now = [START]
    fail_kb = [False]
    extra_findings: list[StatusFindingV1] = []

    def kb_loader() -> KnowledgeBaseStats:
        if fail_kb[0]:
            raise sqlite3.OperationalError("database is locked")
        return KnowledgeBaseStats(page_count=10_500, text_bytes=100_000, high_revision_pages=(), high_revision_count=0)

    levels = StorageLevels(config.layout.storage_levels_path)
    growth = StorageGrowth(knowledge_stats=kb_loader, expensive_scan_ttl_seconds=0.0)
    capacity = StorageCapacity(
        disks=lambda: [SpaceUse(key="disk:instance", label="Instance disk", used=10 * GIGABYTE, capacity=100 * GIGABYTE)],
        databases=lambda: [],
        levels=levels,
        nearing_limit_percent=80,
        nearly_full_percent=95,
        message_storage_kind="file",
        growth=growth,
        now=lambda: now[0],
    )

    async def healthy_keys() -> dict:
        return {"endpoints": [{"address": "https://openrouter.ai", "state": "stored"}]}

    page = StatusPage(
        config=config,
        model_key_status=healthy_keys,
        send_notice_once=repo.create_notice_if_absent,
        open_access_store=lambda: repo,
        storage=capacity,
        team_findings=lambda: list(extra_findings),
        now=lambda: now[0],
    )

    def admin_status_notices() -> list:
        return [
            notice
            for notice, _read in repo.notices_for(team_id, person_id="admin-1", roles=("admin",))
            if notice.kind is AccessNoticeKind.STATUS_PROBLEMS
        ]

    # 1. Initial check crosses KB threshold -> 1 silent admin Inbox notice.
    await page.notify_new_problems()
    assert len(admin_status_notices()) == 1

    # 2. Transient SQLite lock during KB check -> marks STORAGE_GROWTH_SOURCE unavailable, keeps PreviousProblems.
    now[0] += timedelta(minutes=5)
    fail_kb[0] = True
    failed_report = await page.report()
    assert STORAGE_GROWTH_SOURCE in failed_report.unavailable_sources
    await page.notify_new_problems()
    assert len(admin_status_notices()) == 1

    # 3. Even if another finding existed before recovery (changing any new digest), recovery does NOT duplicate.
    now[0] += timedelta(minutes=5)
    fail_kb[0] = False
    # Delete stored notices to simulate 180-day pruning so PreviousProblems retention is truly proved.
    with sqlite3.connect(str(config.state_storage_settings.sqlite_path)) as conn:
        conn.execute("DELETE FROM access_notices")
        conn.commit()
    await page.notify_new_problems()
    assert admin_status_notices() == []


@pytest.mark.asyncio
async def test_database_shrink_from_higher_doubling_tier_suppresses_spurious_lower_tier_notice_f3(
    tmp_path: Path,
) -> None:
    """F3: shrinking from 25->15 GB (or 10->20->15 GB) keeps 10 GB on Status without sending a spurious notice."""

    assert is_lower_db_size_tier_of_previous(
        "storage_growth:db_size:task_database:10gb:20261201T100000Z",
        frozenset({"storage_growth:db_size:task_database:20gb:20261201T100000Z"}),
    )
    assert not is_lower_db_size_tier_of_previous(
        "storage_growth:db_size:task_database:20gb:20261201T101000Z",
        frozenset({"storage_growth:db_size:task_database:10gb:20261201T100000Z"}),
    )

    config = _gateway_config(tmp_path)
    repo = AccessRepository(config.state_storage_settings)
    team_id = config.manager.team_id
    now = [START]
    db_size = [25 * GIGABYTE]
    extra_findings: list[StatusFindingV1] = []

    levels = StorageLevels(config.layout.storage_levels_path)
    growth = StorageGrowth(
        database_targets=lambda: [_db_target(size_bytes=db_size[0])],
        expensive_scan_ttl_seconds=0.0,
    )
    capacity = StorageCapacity(
        disks=lambda: [SpaceUse(key="disk:instance", label="Instance disk", used=10 * GIGABYTE, capacity=100 * GIGABYTE)],
        databases=lambda: [],
        levels=levels,
        nearing_limit_percent=80,
        nearly_full_percent=95,
        message_storage_kind="file",
        growth=growth,
        now=lambda: now[0],
    )

    async def healthy_keys() -> dict:
        return {"endpoints": [{"address": "https://openrouter.ai", "state": "stored"}]}

    page = StatusPage(
        config=config,
        model_key_status=healthy_keys,
        send_notice_once=repo.create_notice_if_absent,
        open_access_store=lambda: repo,
        storage=capacity,
        team_findings=lambda: list(extra_findings),
        now=lambda: now[0],
    )

    def admin_status_notices() -> list:
        return [
            notice
            for notice, _read in repo.notices_for(team_id, person_id="admin-1", roles=("admin",))
            if notice.kind is AccessNoticeKind.STATUS_PROBLEMS
        ]

    # Jump straight to 25 GB at t0 -> 1 notice for 20 GB.
    await page.notify_new_problems()
    assert len(admin_status_notices()) == 1
    assert "passed 20 GB" in admin_status_notices()[0].summary

    # Shrink to 15 GB at t1 -> Status accurately displays 10 GB, but 0 new notices are sent!
    now[0] += timedelta(minutes=5)
    db_size[0] = 15 * GIGABYTE
    shrink_report = await page.report()
    assert any(f.finding_id.startswith("storage_growth:db_size:task_database:10gb:") for f in shrink_report.findings)
    await page.notify_new_problems()
    assert len(admin_status_notices()) == 1

    # Re-grow to 22 GB at t2 -> enters 20 GB at a new timestamp -> 1 new 20 GB notice!
    now[0] += timedelta(minutes=5)
    db_size[0] = 22 * GIGABYTE
    await page.notify_new_problems()
    assert len(admin_status_notices()) == 2

    # Drop to 8 GB at t3 -> clears all tiers (0 new notices).
    now[0] += timedelta(minutes=5)
    db_size[0] = 8 * GIGABYTE
    await page.notify_new_problems()
    assert len(admin_status_notices()) == 2

    # Re-grow to 12 GB at t4 -> fresh 10 GB crossing -> 1 new 10 GB notice!
    now[0] += timedelta(minutes=5)
    db_size[0] = 12 * GIGABYTE
    await page.notify_new_problems()
    assert len(admin_status_notices()) == 3

    # Gradual 10 -> 20 -> 15 GB with another finding changing in between -> still 0 spurious lower-tier notice!
    now[0] += timedelta(minutes=5)
    db_size[0] = 22 * GIGABYTE
    extra_findings.append(
        StatusFindingV1(
            finding_id="unrelated_problem_1",
            severity=StatusSeverity.PROBLEM,
            title="Unrelated issue",
            source="gateway",
        )
    )
    await page.notify_new_problems()
    assert len(admin_status_notices()) == 4

    now[0] += timedelta(minutes=5)
    extra_findings.clear()
    db_size[0] = 15 * GIGABYTE
    await page.notify_new_problems()
    assert len(admin_status_notices()) == 4
