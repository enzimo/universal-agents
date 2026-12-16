"""Unit tests for the stdlib-backed non-blocking PostgreSQL connection pool (Phase 1.6b / C09)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest

from storage import postgres_connection as pg_mod
from storage.read_only import read_only_repositories


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeCursor:
    def __init__(self, conn: "_FakePsycopgConn") -> None:
        self._conn = conn
        self.description = [("ok",)]
        self.rowcount = 1

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, query: str, params: Any = None) -> None:
        self._conn.queries.append((query, params))
        if query == "SELECT 1" and self._conn.fail_ping:
            self._conn.broken = True
            raise RuntimeError("server closed the connection unexpectedly")
        self._conn.info.transaction_status = 2  # INTRANS

    def fetchone(self) -> tuple[Any, ...]:
        return (1,)

    def fetchall(self) -> list[tuple[Any, ...]]:
        return [(1,)]


class _FakePsycopgConn:
    """Fake psycopg.Connection tracking lifecycle, pings, transactions, and read_only state."""

    def __init__(self, dsn: str, *, conn_id: int) -> None:
        self.dsn = dsn
        self.conn_id = conn_id
        self.closed = False
        self.broken = False
        self.info = SimpleNamespace(transaction_status=0)  # 0 == IDLE
        self.queries: list[tuple[str, Any]] = []
        self.commits = 0
        self.rollbacks = 0
        self.close_calls = 0
        self.fail_ping = False
        self.fail_read_only_set = False
        self._read_only = False

    @property
    def read_only(self) -> bool:
        return self._read_only

    @read_only.setter
    def read_only(self, value: bool) -> None:
        if self.fail_read_only_set:
            raise RuntimeError("cannot set read_only on dead socket")
        if self.info.transaction_status != 0:
            raise RuntimeError("cannot change read_only while INTRANS")
        self._read_only = bool(value)

    def cursor(self, **_kwargs: Any) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1
        self.info.transaction_status = 0

    def rollback(self) -> None:
        self.rollbacks += 1
        self.info.transaction_status = 0

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True


@pytest.fixture
def fake_pool(monkeypatch: pytest.MonkeyPatch):
    clock = _FakeClock()
    pool = pg_mod._PostgresConnectionPool(
        max_idle_per_dsn=2,
        max_idle_total=4,
        idle_ttl_seconds=45.0,
        ping_after_idle_seconds=5.0,
        clock=clock,
    )
    created: list[_FakePsycopgConn] = []

    def fake_connect(dsn: str) -> _FakePsycopgConn:
        conn = _FakePsycopgConn(dsn, conn_id=len(created) + 1)
        created.append(conn)
        return conn

    monkeypatch.setattr(pg_mod, "_POSTGRES_POOL", pool)
    monkeypatch.setattr(pg_mod, "_connect_psycopg", fake_connect)
    monkeypatch.setattr(pg_mod, "_is_poolable_connection", lambda c: isinstance(c, _FakePsycopgConn))
    return SimpleNamespace(clock=clock, pool=pool, created=created)


def test_non_psycopg_test_doubles_are_never_pooled(monkeypatch: pytest.MonkeyPatch) -> None:
    """C09: Test doubles that are not real psycopg.Connection instances bypass the pool."""
    pool = pg_mod._PostgresConnectionPool()
    closed_doubles: list[int] = []

    class _PlainStub:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.closed = False

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True
            closed_doubles.append(self.idx)

    counter = 0

    def fake_connect(_dsn: str) -> _PlainStub:
        nonlocal counter
        counter += 1
        return _PlainStub(counter)

    monkeypatch.setattr(pg_mod, "_POSTGRES_POOL", pool)
    monkeypatch.setattr(pg_mod, "_connect_psycopg", fake_connect)

    with pg_mod.connect_postgres("postgresql://user:pw@localhost/db") as c1:
        assert not c1.closed
    with pg_mod.connect_postgres("postgresql://user:pw@localhost/db") as c2:
        assert not c2.closed
    assert counter == 2
    assert closed_doubles == [1, 2]
    assert pool.idle_count() == 0


def test_lifo_reuse_and_wrapper_closed_flag(fake_pool: Any) -> None:
    dsn = "postgresql://user:pw@localhost/db1"
    with pg_mod.connect_postgres(dsn) as conn1:
        conn1.execute("SELECT 42").fetchone()
        raw1 = conn1._conn
        assert not conn1.closed
    assert conn1.closed
    assert not raw1.closed
    assert fake_pool.pool.idle_count(dsn) == 1

    with pg_mod.connect_postgres(dsn) as conn2:
        assert conn2._conn is raw1
        conn2.execute("SELECT 99").fetchone()
    assert len(fake_pool.created) == 1
    assert fake_pool.pool.idle_count(dsn) == 1


def test_checkout_never_blocks_and_caps_idle_per_dsn(fake_pool: Any) -> None:
    """C09: Opening more concurrent connections than max_idle_per_dsn never blocks; excess close on release."""
    dsn = "postgresql://user:pw@localhost/db_burst"
    holders = [pg_mod.connect_postgres(dsn) for _ in range(5)]
    assert len(fake_pool.created) == 5
    assert fake_pool.pool.idle_count(dsn) == 0

    for wrapper in holders:
        wrapper.close()
        assert wrapper.closed
        # Idempotent double-close does nothing extra.
        wrapper.close()

    assert fake_pool.pool.idle_count(dsn) == 2
    closed_count = sum(1 for raw in fake_pool.created if raw.closed)
    open_count = sum(1 for raw in fake_pool.created if not raw.closed)
    assert closed_count == 3
    assert open_count == 2


def test_global_idle_cap_evicts_oldest_connection_across_dsns(fake_pool: Any) -> None:
    """C09: Total idle connections across all DSNs stay capped, evicting the globally oldest."""
    # max_idle_total=4, max_idle_per_dsn=2
    dsns = [f"postgresql://user:pw@localhost/db_{i}" for i in range(5)]
    for idx, dsn in enumerate(dsns):
        fake_pool.clock.advance(1.0)
        with pg_mod.connect_postgres(dsn):
            pass
        assert fake_pool.pool.idle_count() <= 4
        if idx == 4:
            # First DSN's connection was the globally oldest and must have been evicted & closed.
            assert fake_pool.created[0].closed
            assert fake_pool.pool.idle_count(dsns[0]) == 0
            assert fake_pool.pool.idle_count() == 4


def test_idle_ttl_prunes_expired_connections_and_opens_fresh_one(fake_pool: Any) -> None:
    dsn = "postgresql://user:pw@localhost/db_ttl"
    with pg_mod.connect_postgres(dsn) as conn1:
        raw1 = conn1._conn
    assert fake_pool.pool.idle_count(dsn) == 1

    fake_pool.clock.advance(46.0)  # exceeds idle_ttl_seconds=45.0
    with pg_mod.connect_postgres(dsn) as conn2:
        raw2 = conn2._conn
    assert raw1.closed
    assert raw2 is not raw1
    assert len(fake_pool.created) == 2


def test_idle_ping_reuses_healthy_and_replaces_dead_connections(fake_pool: Any) -> None:
    """C09: Connections idle >= ping_after_idle_seconds are pinged and replaced transparently on failure."""
    dsn = "postgresql://user:pw@localhost/db_ping"
    with pg_mod.connect_postgres(dsn) as c1:
        raw1 = c1._conn
    # Idle < 5s -> no ping
    fake_pool.clock.advance(2.0)
    with pg_mod.connect_postgres(dsn) as c2:
        assert c2._conn is raw1
    assert ("SELECT 1", None) not in raw1.queries

    # Idle >= 5s -> healthy ping reuses raw1 and leaves it IDLE before returning to caller
    fake_pool.clock.advance(6.0)
    with pg_mod.connect_postgres(dsn) as c3:
        assert c3._conn is raw1
        assert raw1.info.transaction_status == 0
    assert ("SELECT 1", None) in raw1.queries

    # Idle >= 5s with failed ping (server restart) -> closes raw1 and transparently opens raw2
    raw1.fail_ping = True
    fake_pool.clock.advance(6.0)
    with pg_mod.connect_postgres(dsn) as c4:
        assert c4._conn is not raw1
        assert raw1.closed
        assert not c4._conn.closed
    assert len(fake_pool.created) == 2


def test_exception_exit_and_dirty_close_never_pool_connection(fake_pool: Any) -> None:
    dsn = "postgresql://user:pw@localhost/db_err"
    with pytest.raises(ValueError, match="boom"):
        with pg_mod.connect_postgres(dsn) as c1:
            raw1 = c1._conn
            c1.execute("SELECT 10")
            raise ValueError("boom")
    assert raw1.rollbacks == 1
    assert raw1.closed
    assert fake_pool.pool.idle_count(dsn) == 0

    # Calling .close() while INTRANS discards/closes instead of pooling uncommitted state.
    c2 = pg_mod.connect_postgres(dsn)
    raw2 = c2._conn
    c2.execute("SELECT 20")
    assert raw2.info.transaction_status == 2
    c2.close()
    assert raw2.closed
    assert fake_pool.pool.idle_count(dsn) == 0


def test_read_only_mode_resets_before_parking_and_on_next_checkout(fake_pool: Any) -> None:
    dsn = "postgresql://user:pw@localhost/db_ro"
    with read_only_repositories():
        with pg_mod.connect_postgres(dsn) as c1:
            raw1 = c1._conn
            assert raw1.read_only is True
    # Parked connection must have read_only reset to False.
    assert raw1.read_only is False
    assert fake_pool.pool.idle_count(dsn) == 1

    # Re-entering read-only mode sets read_only=True again cleanly; if that fails on a
    # pooled connection, it replaces it with a fresh connection.
    raw1.fail_read_only_set = True
    with read_only_repositories():
        with pg_mod.connect_postgres(dsn) as c2:
            assert c2._conn is not raw1
            assert raw1.closed
            assert c2._conn.read_only is True


def test_fork_drops_parent_pool_without_closing_parent_sockets(
    fake_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    dsn = "postgresql://user:pw@localhost/db_fork"
    with pg_mod.connect_postgres(dsn) as c1:
        parent_raw = c1._conn
    assert fake_pool.pool.idle_count(dsn) == 1

    # Simulate forked child process with a new PID.
    child_pid = fake_pool.pool._pid + 1000
    monkeypatch.setattr(pg_mod.os, "getpid", lambda: child_pid)
    with pg_mod.connect_postgres(dsn) as c2:
        child_raw = c2._conn
    assert child_raw is not parent_raw
    assert parent_raw.close_calls == 0  # parent's socket was NOT closed by the child!
    assert fake_pool.pool.idle_count(dsn) == 1


def test_close_postgres_pools_closes_targeted_or_all_dsns(fake_pool: Any) -> None:
    dsn_a = "postgresql://user:pw@localhost/db_a"
    dsn_b = "postgresql://user:pw@localhost/db_b"
    with pg_mod.connect_postgres(dsn_a) as ca:
        raw_a = ca._conn
    with pg_mod.connect_postgres(dsn_b) as cb:
        raw_b = cb._conn
    assert fake_pool.pool.idle_count() == 2

    pg_mod.close_postgres_pools(dsn_a)
    assert raw_a.closed and not raw_b.closed
    assert fake_pool.pool.idle_count(dsn_a) == 0
    assert fake_pool.pool.idle_count(dsn_b) == 1

    pg_mod.close_postgres_pools()
    assert raw_b.closed
    assert fake_pool.pool.idle_count() == 0


def test_pool_is_thread_safe_under_concurrent_load(fake_pool: Any) -> None:
    dsns = [f"postgresql://user:pw@localhost/db_t{i}" for i in range(3)]

    def worker(idx: int) -> None:
        dsn = dsns[idx % len(dsns)]
        for _ in range(15):
            with pg_mod.connect_postgres(dsn) as conn:
                conn.execute("SELECT 42").fetchone()

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker, i) for i in range(8)]
        for fut in futures:
            fut.result()

    assert fake_pool.pool.idle_count() <= 4
    pg_mod.close_postgres_pools()
    assert fake_pool.pool.idle_count() == 0
    assert all(raw.closed for raw in fake_pool.created)
