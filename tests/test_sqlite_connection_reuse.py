"""Closing a SQLite connection keeps the one underneath for the next open, and callers never notice."""

from __future__ import annotations

import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from storage import sqlite_connection
from storage.sqlite_connection import close_held_open_databases, connect_sqlite


@pytest.fixture(autouse=True)
def no_kept_connections():
    close_held_open_databases()
    yield
    close_held_open_databases()


@pytest.fixture
def path(tmp_path: Path) -> str:
    target = str(tmp_path / "reuse.db")
    with connect_sqlite(target) as conn:
        conn.execute("CREATE TABLE work (value INTEGER)")
        conn.executemany("INSERT INTO work VALUES (?)", [(number,) for number in range(1000)])
    return target


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The database of every connection opened with full setup from here on."""

    real, databases = sqlite_connection.configure_sqlite_connection, []

    def recording(conn, *, db_path="", **kwargs):
        databases.append(db_path)
        return real(conn, db_path=db_path, **kwargs)

    monkeypatch.setattr(sqlite_connection, "configure_sqlite_connection", recording)
    return databases


def kept() -> int:
    return len(sqlite_connection._IDLE)


def test_many_short_uses_open_the_file_once(path: str, opened: list[str]) -> None:
    for _ in range(50):
        with connect_sqlite(path) as conn:
            assert conn.execute("SELECT count(*) FROM work").fetchone() == (1000,)
    assert opened == []
    assert kept() == 1


def test_uses_at_the_same_time_never_share_a_connection(path: str) -> None:
    with connect_sqlite(path) as first, connect_sqlite(path) as second:
        assert first._raw is not second._raw
        first.begin_write()
        first.execute("INSERT INTO work VALUES (-1)")
        assert second.execute("SELECT count(*) FROM work WHERE value = -1").fetchone() == (0,)


def test_a_closed_connection_never_works_again_and_cannot_close_the_next_use(path: str) -> None:
    first = connect_sqlite(path)
    first.close()
    second = connect_sqlite(path)
    first.close()
    for use in (
        lambda: first.execute("SELECT 1"),
        first.commit,
        first.rollback,
        first.cursor,
        first.begin_write,
        lambda: first.in_transaction,
        lambda: first.executemany("INSERT INTO work VALUES (?)", [(1,)]),
    ):
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            use()
    assert second.execute("SELECT count(*) FROM work").fetchone() == (1000,)
    second.close()


def test_a_connection_belongs_to_the_thread_that_opened_it(path: str) -> None:
    conn = connect_sqlite(path)
    with ThreadPoolExecutor(1) as other:
        with pytest.raises(sqlite3.ProgrammingError, match="thread"):
            other.submit(conn.execute, "SELECT 1").result()
    conn.close()

    def count() -> tuple[int]:
        with connect_sqlite(path) as reused:
            return reused.execute("SELECT count(*) FROM work").fetchone()

    with ThreadPoolExecutor(1) as other:
        assert other.submit(count).result() == (1000,)
    assert kept() == 1


def test_settings_of_one_use_do_not_reach_the_next(path: str) -> None:
    with connect_sqlite(path, row_factory=sqlite3.Row) as conn:
        assert conn.execute("SELECT value FROM work").fetchone()["value"] == 0
    with connect_sqlite(path) as conn:
        assert conn.execute("SELECT value FROM work").fetchone() == (0,)
        assert conn.total_changes == 0


@pytest.mark.parametrize(
    "statement",
    ["PRAGMA query_only=ON", "CREATE TEMP TABLE mine (value)", "ATTACH DATABASE ':memory:' AS other"],
)
def test_a_connection_whose_own_state_changed_is_not_kept(path: str, statement: str) -> None:
    with connect_sqlite(path) as conn:
        conn.execute(statement)
    assert kept() == 0


def test_a_connection_is_not_kept_after_a_failure_or_with_a_transaction_open(path: str) -> None:
    with pytest.raises(ValueError):
        with connect_sqlite(path) as conn:
            conn.execute("INSERT INTO work VALUES (-1)")
            raise ValueError("abort")
    assert kept() == 0
    conn = connect_sqlite(path)
    conn.execute("INSERT INTO work VALUES (-1)")
    conn.close()
    assert kept() == 0
    with connect_sqlite(path) as conn:
        assert conn.execute("SELECT count(*) FROM work WHERE value = -1").fetchone() == (0,)


def test_a_half_read_query_does_not_hold_back_the_wal(path: str) -> None:
    conn = connect_sqlite(path)
    cursor = conn.execute("SELECT value FROM work")
    assert cursor.fetchone() == (0,)
    conn.close()
    assert kept() == 1
    with pytest.raises(sqlite3.ProgrammingError):
        cursor.fetchone()
    with connect_sqlite(path) as writer:
        writer.execute("INSERT INTO work VALUES (-1)")
        writer.commit()
        busy, _wal, _checkpointed = writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    assert busy == 0


def test_a_replaced_file_is_opened_anew(path: str, tmp_path: Path, opened: list[str]) -> None:
    with connect_sqlite(path) as conn:
        conn.execute("SELECT 1")
    other = tmp_path / "other.db"
    with sqlite3.connect(other) as replacement:
        replacement.execute("CREATE TABLE work (value INTEGER)")
    replacement.close()
    for suffix in ("-wal", "-shm"):
        Path(path + suffix).unlink(missing_ok=True)
    os.replace(other, path)
    with connect_sqlite(path) as conn:
        assert conn.execute("SELECT count(*) FROM work").fetchone() == (0,)
    assert opened == [path]


def test_schema_changes_by_another_connection_are_seen(path: str) -> None:
    with connect_sqlite(path) as conn:
        conn.execute("SELECT * FROM work").fetchone()
    with sqlite3.connect(path) as other:
        other.execute("ALTER TABLE work ADD COLUMN note TEXT DEFAULT 'new'")
    other.close()
    with connect_sqlite(path) as conn:
        assert conn.execute("SELECT * FROM work").fetchone() == (0, "new")


def test_deferred_and_immediate_flushing_never_share_a_connection(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # The level the product uses; the test run lowers it for speed (conftest.py).
    monkeypatch.setattr(sqlite_connection, "SQLITE_SYNCHRONOUS", "FULL")
    close_held_open_databases()
    monkeypatch.setattr(sqlite_connection, "_FLUSHES_DEFERRED", True)
    monkeypatch.setattr(sqlite_connection, "_UNFLUSHED", {})
    for _ in range(2):
        with connect_sqlite(path, defer_flush=True) as conn:
            assert conn.execute("PRAGMA synchronous").fetchone() == (1,)
        assert not sqlite_connection.has_unflushed_commits()
        with connect_sqlite(path) as conn:
            assert conn.execute("PRAGMA synchronous").fetchone() == (2,)
    assert kept() == 2
    with connect_sqlite(path, defer_flush=True) as conn:
        conn.execute("INSERT INTO work VALUES (-1)")
    assert sqlite_connection.has_unflushed_commits()


def test_only_a_bounded_number_is_kept(path: str) -> None:
    many = [connect_sqlite(path) for _ in range(sqlite_connection.IDLE_CONNECTIONS + 5)]
    for conn in many:
        conn.close()
    assert kept() == sqlite_connection.IDLE_CONNECTIONS


def test_many_threads_write_correctly_through_kept_connections(path: str) -> None:
    ready = threading.Barrier(8)

    def add(_worker: int) -> None:
        ready.wait()
        for _ in range(25):
            with connect_sqlite(path) as conn:
                conn.begin_write()
                (total,) = conn.execute("SELECT max(value) FROM work").fetchone()
                conn.execute("INSERT INTO work VALUES (?)", (total + 1,))

    with ThreadPoolExecutor(8) as workers:
        list(workers.map(add, range(8)))
    with connect_sqlite(path) as conn:
        assert conn.execute("SELECT max(value), count(*) FROM work").fetchone() == (1199, 1200)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_does_not_use_the_parents_connections(path: str) -> None:
    with connect_sqlite(path) as conn:
        conn.execute("SELECT 1")
    assert kept() == 1
    child = os.fork()
    if child == 0:
        os._exit(0 if kept() == 0 else 1)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    assert kept() == 1
