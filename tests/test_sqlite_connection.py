from __future__ import annotations

import gc
import logging
import os
import sqlite3
import sys
import threading
import time

import pytest

from storage import sqlite_connection
from storage.sqlite_connection import (
    connect_sqlite,
    prepare_sqlite_database,
)
from tests.sqlite_lock_support import hold_exclusive_lock, release_exclusive_lock


def test_transaction_scope_commits_or_rolls_back_and_always_closes(tmp_path):
    path = str(tmp_path / "owned.db")
    with connect_sqlite(path) as conn:
        conn.execute("CREATE TABLE work (value TEXT)")
        conn.execute("INSERT INTO work VALUES ('committed')")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")
    with pytest.raises(ValueError):
        with connect_sqlite(path) as failed:
            failed.execute("INSERT INTO work VALUES ('rolled back')")
            raise ValueError("abort")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        failed.execute("SELECT 1")
    with connect_sqlite(path) as check:
        assert check.execute("SELECT value FROM work").fetchall() == [("committed",)]


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="Linux descriptor probe")
def test_repository_scopes_release_descriptors_without_collection(tmp_path):
    from storage.runtime_state_repository import SqliteRuntimeStateRepository

    repo = SqliteRuntimeStateRepository(str(tmp_path / "runtime.db"))
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        before = len(os.listdir("/proc/self/fd"))
        for _ in range(100):
            repo.load_task_runtime_by_owner("missing")
        assert len(os.listdir("/proc/self/fd")) <= before
    finally:
        if was_enabled:
            gc.enable()


# -- lock contention and WAL handling -----------------------------------------------------
#
# Regression for a live gateway stall: every connection re-ran the WAL switch and
# retried it five times after each full busy_timeout wait (about 13 seconds at
# the 2.5 second default), and closing the last connection checkpointed the WAL
# under an exclusive lock that every new connection had to wait for.


def _wal_database(path) -> str:
    with connect_sqlite(str(path)) as conn:
        conn.execute("CREATE TABLE work (value TEXT)")
    return str(path)


def _exclusive_holder(path: str) -> sqlite3.Connection:
    """Hold the exclusive file lock, as a close-time checkpoint in another process does.

    Its release does no disk work, so a timed release frees the lock on time on
    any disk (``tests.sqlite_lock_support``).
    """

    holder = hold_exclusive_lock(path)
    holder.execute("INSERT INTO work VALUES ('held')")
    return holder


def test_closing_a_connection_keeps_the_wal_instead_of_checkpointing_it(tmp_path):
    path = _wal_database(tmp_path / "kept.db")
    with connect_sqlite(path) as conn:
        assert conn.getconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE) is True
        conn.execute("INSERT INTO work VALUES ('committed')")
    # The last connection closed: without the setting SQLite would have
    # checkpointed and deleted the WAL under an exclusive lock.
    assert os.path.exists(f"{path}-wal")
    with connect_sqlite(path) as check:
        assert check.execute("SELECT value FROM work").fetchall() == [("committed",)]
        assert check.execute("PRAGMA journal_size_limit").fetchone()[0] == (
            sqlite_connection.DEFAULT_SQLITE_WAL_SIZE_LIMIT_BYTES
        )


def test_open_is_not_blocked_by_another_connections_write_transaction(tmp_path):
    path = _wal_database(tmp_path / "writer.db")
    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("INSERT INTO work VALUES ('uncommitted')")
    try:
        started = time.monotonic()
        with connect_sqlite(path) as conn:
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert conn.execute("SELECT count(*) FROM work").fetchone()[0] == 0
        assert time.monotonic() - started < 0.5
    finally:
        writer.execute("ROLLBACK")
        writer.close()


def test_open_waits_for_an_exclusive_lock_released_within_the_busy_timeout(tmp_path):
    path = _wal_database(tmp_path / "released.db")
    holder = _exclusive_holder(path)
    timer = threading.Timer(0.3, release_exclusive_lock, args=(holder,))
    timer.start()
    try:
        started = time.monotonic()
        with connect_sqlite(path, busy_timeout_ms=3000) as conn:
            assert conn.execute("SELECT value FROM work").fetchall() == [("held",)]
        assert 0.2 <= time.monotonic() - started < 2.0
    finally:
        timer.join()


# --- startup preparation before several processes open a file ----------------


def test_preparing_switches_an_existing_file_without_changing_its_content(tmp_path):
    path = str(tmp_path / "old.db")
    raw = sqlite3.connect(path)
    raw.execute("CREATE TABLE work (value TEXT)")
    raw.execute("INSERT INTO work VALUES ('kept')")
    raw.execute("PRAGMA user_version = 7")
    raw.commit()
    raw.close()

    assert prepare_sqlite_database(path) is True
    raw = sqlite3.connect(path)
    try:
        assert raw.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 7
        assert raw.execute("SELECT value FROM work").fetchall() == [("kept",)]
    finally:
        raw.close()


def test_preparing_recovers_spilled_uncommitted_wal_before_other_writers_start(tmp_path):
    import subprocess

    path = str(tmp_path / "spilled.db")
    process = subprocess.run([sys.executable, "-c", """
import os
import sqlite3
import sys
c = sqlite3.connect(sys.argv[1])
c.execute('CREATE TABLE work (value BLOB)')
c.commit()
c.execute('PRAGMA journal_mode=WAL')
c.execute('PRAGMA cache_size=5')
c.execute('BEGIN')
for _ in range(50):
    c.execute('INSERT INTO work VALUES (zeroblob(10000))')
os._exit(73)
""", path], check=False, timeout=15, capture_output=True, text=True)
    assert process.returncode == 73, process.stderr
    assert os.path.getsize(path + "-wal") > 100_000, "real cache spill left full but uncommitted frames"
    assert prepare_sqlite_database(path) is True
    with connect_sqlite(path) as conn:
        assert conn.execute("SELECT count(*) FROM work").fetchone()[0] == 0
        conn.execute("INSERT INTO work VALUES ('new committed work')")
    with connect_sqlite(path) as conn:
        assert conn.execute("SELECT value FROM work").fetchall() == [("new committed work",)]


def test_a_statement_runs_again_when_the_schema_changed_while_it_was_prepared(caplog):
    calls = []

    def execute(sql, parameters):
        calls.append(sql)
        if len(calls) <= 2:
            raise sqlite3.OperationalError("database schema has changed")
        return "result"

    with caplog.at_level(logging.WARNING, logger="storage.sqlite_connection"):
        result = sqlite_connection._execute_with_schema_retry(
            execute, "SELECT count(*) FROM sqlite_master", (), db_path="task_history.db"
        )
    assert result == "result" and len(calls) == 3
    assert caplog.text.count("event=sqlite_schema_changed_retry") == 2
    assert "statement=SELECT count(*) FROM sqlite_master" in caplog.text


def _record_fsync(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    synced: list[str] = []
    real_fsync = os.fsync

    def recording_fsync(descriptor: int) -> None:
        synced.append(os.readlink(f"/proc/self/fd/{descriptor}"))
        real_fsync(descriptor)

    monkeypatch.setattr(sqlite_connection.os, "fsync", recording_fsync)
    return synced


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/fd")
def test_sync_commits_to_disk_flushes_the_wal_file_holding_the_commits(tmp_path, monkeypatch):
    db_path = tmp_path / "durable.db"
    conn = sqlite_connection.connect_sqlite(str(db_path))
    with conn:
        conn.execute("CREATE TABLE t (v TEXT)")
        conn.execute("INSERT INTO t VALUES ('kept')")
    conn.close()
    assert (tmp_path / "durable.db-wal").exists()
    synced = _record_fsync(monkeypatch)

    assert sqlite_connection.sync_sqlite_commits_to_disk(str(db_path)) == f"{db_path}-wal"
    assert synced == [f"{db_path}-wal"]
