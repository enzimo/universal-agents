"""Unit and live-PostgreSQL tests for the stdlib non-blocking connection pool (Phase 1.6b / C09, C59-C63)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import socket
import threading
import time
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest

from storage import postgres_connection as pg_mod
from storage.db_locks import acquire_pg_advisory_lease, release_pg_advisory_lease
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
        self._next_row: tuple[Any, ...] = (1,)

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, query: str, params: Any = None) -> None:
        self._conn.queries.append((query, params))
        if query == "SELECT 1" and self._conn.fail_ping:
            self._conn.broken = True
            raise RuntimeError("server closed the connection unexpectedly")
        if "pg_try_advisory_lock" in query:
            self._next_row = (True,)
        elif "pg_advisory_unlock" in query:
            self._next_row = (True,)
        else:
            self._next_row = (1,)
        self._conn.info.transaction_status = 2  # INTRANS

    def fetchone(self) -> tuple[Any, ...]:
        return self._next_row

    def fetchall(self) -> list[tuple[Any, ...]]:
        return [self._next_row]


class _FakePsycopgConn(psycopg.Connection):  # type: ignore[type-arg]
    """Real ``psycopg.Connection`` subclass without a socket so ``_is_poolable_connection`` runs unmocked (C63)."""

    def __new__(cls, *_args: Any, **_kwargs: Any) -> "_FakePsycopgConn":
        return object.__new__(cls)

    def __init__(self, dsn: str, *, conn_id: int) -> None:
        self.dsn = dsn
        self.conn_id = conn_id
        self._closed = False
        self._broken = False
        self._info = SimpleNamespace(transaction_status=0)  # 0 == IDLE
        self.queries: list[tuple[str, Any]] = []
        self.commits = 0
        self.rollbacks = 0
        self.close_calls = 0
        self.fail_ping = False
        self.fail_read_only_set = False
        self.fail_rollback = False
        self.fail_commit_exc: BaseException | None = None
        self._read_only: bool | None = None
        self._prepared = SimpleNamespace(prepare_threshold=5)
        self._sock: socket.socket | None = None

    def __del__(self) -> None:
        return None

    def fileno(self) -> int:
        if self._sock is None:
            return -1
        return self._sock.fileno()

    @property
    def closed(self) -> bool:
        return self._closed

    @closed.setter
    def closed(self, value: bool) -> None:
        self._closed = bool(value)

    @property
    def broken(self) -> bool:
        return self._broken

    @broken.setter
    def broken(self, value: bool) -> None:
        self._broken = bool(value)

    @property
    def info(self) -> Any:
        return self._info

    @property
    def read_only(self) -> bool | None:
        return self._read_only

    @read_only.setter
    def read_only(self, value: bool | None) -> None:
        if self.fail_read_only_set:
            raise RuntimeError("cannot set read_only on dead socket")
        if self._info.transaction_status != 0:
            raise RuntimeError("cannot change read_only while INTRANS")
        self._read_only = None if value is None else bool(value)

    def cursor(self, **_kwargs: Any) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        if self.fail_commit_exc is not None:
            raise self.fail_commit_exc
        self.commits += 1
        self._info.transaction_status = 0

    def rollback(self) -> None:
        if self.fail_rollback:
            raise RuntimeError("rollback failed on dead socket")
        self.rollbacks += 1
        self._info.transaction_status = 0

    def close(self) -> None:
        self.close_calls += 1
        self._closed = True


def _actual_bucket_count(pool: pg_mod._PostgresConnectionPool) -> int:
    with pool._lock:
        return sum(len(bucket) for bucket in pool._idle_by_dsn.values())


@pytest.fixture
def fake_pool(monkeypatch: pytest.MonkeyPatch):
    clock = _FakeClock()
    pool = pg_mod._PostgresConnectionPool(
        max_idle_per_dsn=2,
        max_idle_total=4,
        idle_ttl_seconds=45.0,
        ping_after_idle_seconds=5.0,
        clock=clock,
        enable_expiry_timer=False,
    )
    created: list[_FakePsycopgConn] = []

    def fake_connect(dsn: str) -> _FakePsycopgConn:
        conn = _FakePsycopgConn(dsn, conn_id=len(created) + 1)
        created.append(conn)
        return conn

    monkeypatch.setattr(pg_mod, "_POSTGRES_POOL", pool)
    monkeypatch.setattr(pg_mod, "_connect_psycopg", fake_connect)
    # Note: _is_poolable_connection is NOT monkeypatched — every test goes through the real check (C63).
    return SimpleNamespace(clock=clock, pool=pool, created=created)


def test_non_psycopg_test_doubles_are_never_pooled(monkeypatch: pytest.MonkeyPatch) -> None:
    """C09: Test doubles that are not real psycopg.Connection instances bypass the pool."""
    pool = pg_mod._PostgresConnectionPool(enable_expiry_timer=False)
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


def test_lifo_reuse_and_closed_wrapper_cannot_touch_parked_connection(fake_pool: Any) -> None:
    """C59: Closed wrapper raises OperationalError instead of touching a parked or reused socket."""
    dsn = "postgresql://user:pw@localhost/db1"
    with pg_mod.connect_postgres(dsn) as conn1:
        conn1.execute("SELECT 42").fetchone()
        raw1 = conn1._conn
        assert not conn1.closed
    assert conn1.closed
    assert not raw1.closed
    assert fake_pool.pool.idle_count(dsn) == 1

    # Another caller checks raw1 out; conn1 MUST NOT be able to execute/commit/rollback on it.
    with pg_mod.connect_postgres(dsn) as conn2:
        assert conn2._conn is raw1
        conn2.execute("SELECT 99").fetchone()
        commits_before = raw1.commits
        with pytest.raises(psycopg.OperationalError, match="closed"):
            conn1.execute("SELECT 123")
        with pytest.raises(psycopg.OperationalError, match="closed"):
            conn1.commit()
        with pytest.raises(psycopg.OperationalError, match="closed"):
            conn1.rollback()
        assert raw1.commits == commits_before
    assert len(fake_pool.created) == 1
    assert fake_pool.pool.idle_count(dsn) == 1


def test_unpooled_advisory_lease_connection_always_closes_socket(fake_pool: Any) -> None:
    """C59: Session-level advisory lock connections opened with pooled=False are never parked."""
    dsn = "postgresql://user:pw@localhost/db_lock"
    # Pre-warm pool with a normal pooled connection; unpooled lease must NOT borrow it.
    with pg_mod.connect_postgres(dsn) as warm:
        warm_raw = warm._conn
    assert fake_pool.pool.idle_count(dsn) == 1

    lease = acquire_pg_advisory_lease(
        lambda: pg_mod.connect_postgres(dsn, pooled=False),
        namespace="test_lock",
        lock_key="k1",
        owner_prefix="tlock",
        timeout_seconds=1.0,
        timeout_exc_cls=TimeoutError,
        timeout_message="timeout",
    )
    lease_raw = lease.conn._conn
    assert lease_raw is not warm_raw
    release_pg_advisory_lease(lease, logger=pg_mod._LOGGER, event_name="test_lock_release_failed")
    assert lease.conn.closed
    assert lease_raw.closed  # closed for real, not parked!
    assert fake_pool.pool.idle_count(dsn) == 1

    # Fallback path: calling lease.conn.close() directly also closes the socket immediately.
    lease2 = acquire_pg_advisory_lease(
        lambda: pg_mod.connect_postgres(dsn, pooled=False),
        namespace="test_lock",
        lock_key="k2",
        owner_prefix="tlock",
        timeout_seconds=1.0,
        timeout_exc_cls=TimeoutError,
        timeout_message="timeout",
    )
    lease2_raw = lease2.conn._conn
    lease2.conn.close()
    assert lease2.conn.closed
    assert lease2_raw.closed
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
        wrapper.close()

    assert fake_pool.pool.idle_count(dsn) == 2
    assert _actual_bucket_count(fake_pool.pool) == 2
    assert sum(1 for raw in fake_pool.created if raw.closed) == 3
    assert sum(1 for raw in fake_pool.created if not raw.closed) == 2


def test_global_idle_cap_eviction_of_same_dsn_keeps_newly_parked_connection(fake_pool: Any) -> None:
    """C62: When global eviction empties the same DSN's bucket, the newly parked connection is retained."""
    # max_idle_total=4, max_idle_per_dsn=2
    dsn_a = "postgresql://user:pw@localhost/db_a"
    dsn_b = "postgresql://user:pw@localhost/db_b"
    dsn_c = "postgresql://user:pw@localhost/db_c"

    a1 = pg_mod.connect_postgres(dsn_a)
    a2 = pg_mod.connect_postgres(dsn_a)
    raw_a1, raw_a2 = a1._conn, a2._conn

    fake_pool.clock.advance(1.0)
    a1.close()  # A holds the globally oldest idle entry (t=101)
    assert fake_pool.pool.idle_count(dsn_a) == 1

    b1 = pg_mod.connect_postgres(dsn_b)
    b2 = pg_mod.connect_postgres(dsn_b)
    fake_pool.clock.advance(1.0)
    b1.close()
    fake_pool.clock.advance(1.0)
    b2.close()
    fake_pool.clock.advance(1.0)
    with pg_mod.connect_postgres(dsn_c):
        pass
    assert fake_pool.pool.idle_count() == 4

    # Closing a2 must evict a1 (globally oldest, emptying A's bucket) AND park a2 in A's bucket!
    fake_pool.clock.advance(1.0)
    a2.close()
    assert raw_a1.closed
    assert not raw_a2.closed
    assert fake_pool.pool.idle_count(dsn_a) == 1
    assert fake_pool.pool.idle_count() == 4
    assert _actual_bucket_count(fake_pool.pool) == fake_pool.pool.idle_count()

    # Next checkout for A reuses raw_a2!
    with pg_mod.connect_postgres(dsn_a) as a3:
        assert a3._conn is raw_a2


def test_idle_ttl_prunes_via_explicit_prune_and_daemon_timer(
    fake_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C60: Idle connections expire both via prune_expired() and automatically via the daemon timer."""
    dsn = "postgresql://user:pw@localhost/db_ttl"
    with pg_mod.connect_postgres(dsn) as conn1:
        raw1 = conn1._conn
    assert fake_pool.pool.idle_count(dsn) == 1

    fake_pool.clock.advance(46.0)
    assert fake_pool.pool.prune_expired() == 1
    assert raw1.closed
    assert fake_pool.pool.idle_count() == 0

    # Real daemon timer with short TTL closes a parked connection without any later pool call.
    timed_pool = pg_mod._PostgresConnectionPool(
        max_idle_per_dsn=2,
        max_idle_total=4,
        idle_ttl_seconds=0.06,
        ping_after_idle_seconds=5.0,
        enable_expiry_timer=True,
    )
    monkeypatch.setattr(pg_mod, "_POSTGRES_POOL", timed_pool)
    with pg_mod.connect_postgres(dsn) as conn2:
        raw2 = conn2._conn
    assert timed_pool.idle_count(dsn) == 1

    deadline = time.monotonic() + 2.0
    while not raw2.closed and time.monotonic() < deadline:
        time.sleep(0.02)
    assert raw2.closed
    assert timed_pool.idle_count() == 0
    assert timed_pool._expiry_timer is None


def test_expiry_timer_starts_once_across_many_cycles_and_survives_thread_limit(
    fake_pool: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C64: Repeated single-connection checkout/release starts only one timer thread, and a
    RuntimeError from Timer.start never fails a committed release or orphans the timer slot."""
    import logging

    dsn = "postgresql://user:pw@localhost/db_timer_reuse"
    started_timers: list[threading.Timer] = []
    orig_timer = threading.Timer

    def tracking_timer(interval: float, function: Any, *args: Any, **kwargs: Any) -> threading.Timer:
        timer = orig_timer(interval, function, *args, **kwargs)
        started_timers.append(timer)
        return timer

    monkeypatch.setattr(pg_mod.threading, "Timer", tracking_timer)
    timed_pool = pg_mod._PostgresConnectionPool(
        max_idle_per_dsn=2,
        max_idle_total=4,
        idle_ttl_seconds=30.0,
        ping_after_idle_seconds=5.0,
        enable_expiry_timer=True,
    )
    monkeypatch.setattr(pg_mod, "_POSTGRES_POOL", timed_pool)
    try:
        for _ in range(100):
            with pg_mod.connect_postgres(dsn) as conn:
                conn.execute("SELECT 42").fetchone()
        assert len(started_timers) == 1
        assert timed_pool.idle_count(dsn) == 1
    finally:
        timed_pool.close_all()

    # If Timer.start raises RuntimeError (thread limit reached), release() must not raise,
    # leaves the connection parked/reusable, and clears _expiry_timer so a later release can retry.
    class _FailingTimer:
        daemon = False

        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

        def cancel(self) -> None:
            return None

    monkeypatch.setattr(pg_mod.threading, "Timer", _FailingTimer)
    fail_pool = pg_mod._PostgresConnectionPool(
        max_idle_per_dsn=2,
        max_idle_total=4,
        idle_ttl_seconds=30.0,
        ping_after_idle_seconds=5.0,
        enable_expiry_timer=True,
    )
    monkeypatch.setattr(pg_mod, "_POSTGRES_POOL", fail_pool)
    with caplog.at_level(logging.WARNING, logger="storage.postgres_connection"):
        with pg_mod.connect_postgres(dsn) as c1:
            raw1 = c1._conn
            c1.execute("SELECT 7").fetchone()
    assert fail_pool._expiry_timer is None
    assert fail_pool.idle_count(dsn) == 1
    assert any("event=postgres_pool_timer_start_failed" in rec.message for rec in caplog.records)
    with pg_mod.connect_postgres(dsn) as c2:
        assert c2._conn is raw1
    fail_pool.close_all()


def test_idle_ping_reuses_healthy_and_replaces_dead_connections(fake_pool: Any) -> None:
    """C09: Connections idle >= ping_after_idle_seconds are pinged and replaced transparently on failure."""
    dsn = "postgresql://user:pw@localhost/db_ping"
    with pg_mod.connect_postgres(dsn) as c1:
        raw1 = c1._conn
    fake_pool.clock.advance(2.0)
    with pg_mod.connect_postgres(dsn) as c2:
        assert c2._conn is raw1
    assert ("SELECT 1", None) not in raw1.queries

    fake_pool.clock.advance(6.0)
    with pg_mod.connect_postgres(dsn) as c3:
        assert c3._conn is raw1
        assert raw1.info.transaction_status == 0
    assert ("SELECT 1", None) in raw1.queries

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
    assert raw1.read_only is None
    assert fake_pool.pool.idle_count(dsn) == 1

    raw1.fail_read_only_set = True
    with read_only_repositories():
        with pg_mod.connect_postgres(dsn) as c2:
            assert c2._conn is not raw1
            assert raw1.closed
            assert c2._conn.read_only is True


def test_reset_after_fork_never_deadlocks_when_parent_lock_held(fake_pool: Any) -> None:
    """C61: reset_after_fork replaces the lock without acquiring it so preexec_fn forks never hang."""
    dsn = "postgresql://user:pw@localhost/db_fork"
    with pg_mod.connect_postgres(dsn) as c1:
        parent_raw = c1._conn
    assert fake_pool.pool.idle_count(dsn) == 1

    locked = threading.Event()
    release_lock = threading.Event()

    def hold_parent_lock() -> None:
        with fake_pool.pool._lock:
            locked.set()
            release_lock.wait(timeout=5.0)

    holder = threading.Thread(target=hold_parent_lock, daemon=True)
    holder.start()
    assert locked.wait(timeout=2.0)

    done = threading.Event()

    def call_reset() -> None:
        fake_pool.pool.reset_after_fork()
        done.set()

    resetter = threading.Thread(target=call_reset, daemon=True)
    resetter.start()
    try:
        assert done.wait(timeout=1.0), "reset_after_fork deadlocked on inherited lock"
    finally:
        release_lock.set()
        holder.join(timeout=2.0)
        resetter.join(timeout=2.0)

    assert parent_raw.close_calls == 0  # parent socket not closed!
    assert fake_pool.pool.idle_count() == 0
    with pg_mod.connect_postgres(dsn) as c2:
        assert c2._conn is not parent_raw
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
    dsns = [f"postgresql://user:pw@localhost/db_t{i}" for i in range(5)]

    def worker(idx: int) -> None:
        dsn = dsns[idx % len(dsns)]
        for _ in range(20):
            fake_pool.clock.advance(0.001)
            with pg_mod.connect_postgres(dsn) as conn:
                conn.execute("SELECT 42").fetchone()

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker, i) for i in range(8)]
        for fut in futures:
            fut.result()

    assert fake_pool.pool.idle_count() <= 4
    assert fake_pool.pool.idle_count() == _actual_bucket_count(fake_pool.pool)
    pg_mod.close_postgres_pools()
    assert fake_pool.pool.idle_count() == 0
    assert _actual_bucket_count(fake_pool.pool) == 0
    assert all(raw.closed for raw in fake_pool.created)


def test_pool_defaults_and_prepare_threshold_disabled_on_pooled_connections(fake_pool: Any) -> None:
    """F3/F4: Pool defaults cap 1 idle per DSN / 4 total, and pooled connections disable prepared statements."""
    assert pg_mod.DEFAULT_MAX_IDLE_PER_DSN == 1
    assert pg_mod.DEFAULT_MAX_IDLE_TOTAL == 4

    dsn = "postgresql://user:pw@localhost/db_prep"
    with pg_mod.connect_postgres(dsn) as pooled_conn:
        assert pooled_conn._conn.prepare_threshold is None

    with pg_mod.connect_postgres(dsn, pooled=False) as unpooled_conn:
        assert unpooled_conn._conn.prepare_threshold == 5


def test_readable_eof_socket_triggers_ping_and_replacement_below_ping_threshold(fake_pool: Any) -> None:
    """F3: Server-side close/EOF arriving within <5s idle window is caught via zero-timeout readability poll."""
    dsn = "postgresql://user:pw@localhost/db_eof"
    client_sock, peer_sock = socket.socketpair()
    try:
        with pg_mod.connect_postgres(dsn) as c1:
            raw1 = c1._conn
            raw1._sock = client_sock
            c1.execute("SELECT 10")
        assert fake_pool.pool.idle_count(dsn) == 1

        # Peer closes socket -> client_sock becomes immediately readable (EOF) after only 1s (< 5s ping window).
        peer_sock.close()
        raw1.fail_ping = True
        fake_pool.clock.advance(1.0)

        with pg_mod.connect_postgres(dsn) as c2:
            assert c2._conn is not raw1
            assert raw1.closed
            assert any(q == "SELECT 1" for q, _ in raw1.queries)
            assert not c2._conn.closed
        assert len(fake_pool.created) == 2
    finally:
        client_sock.close()
        peer_sock.close()


def test_broken_socket_exit_preserves_original_exception_and_base_exception_closes(fake_pool: Any) -> None:
    """F3: Broken/errored rollback in __exit__ never masks original exception, and BaseException on commit closes."""
    dsn = "postgresql://user:pw@localhost/db_exit"

    # 1. Socket already marked broken when original exception exits the context manager.
    with pytest.raises(RuntimeError, match="original_query_error"):
        with pg_mod.connect_postgres(dsn) as c1:
            raw1 = c1._conn
            raw1.broken = True
            raw1.fail_rollback = True
            raise RuntimeError("original_query_error")
    assert raw1.rollbacks == 0
    assert raw1.closed
    assert fake_pool.pool.idle_count(dsn) == 0

    # 2. Socket not yet flagged broken, but rollback() itself fails -> original exception still wins.
    with pytest.raises(ValueError, match="original_app_error"):
        with pg_mod.connect_postgres(dsn) as c2:
            raw2 = c2._conn
            raw2.fail_rollback = True
            raise ValueError("original_app_error")
    assert raw2.closed
    assert fake_pool.pool.idle_count(dsn) == 0

    # 3. BaseException (e.g. KeyboardInterrupt / CancelledError) during commit closes connection instead of pooling.
    with pytest.raises(KeyboardInterrupt):
        with pg_mod.connect_postgres(dsn) as c3:
            raw3 = c3._conn
            raw3.fail_commit_exc = KeyboardInterrupt()
    assert raw3.closed
    assert fake_pool.pool.idle_count(dsn) == 0


def test_validate_postgres_connection_uses_unpooled_connection(fake_pool: Any) -> None:
    """F3: Startup validation uses pooled=False so it never parks an idle connection."""
    dsn = "postgresql://user:pw@localhost/db_validate"
    pg_mod.validate_postgres_connection(dsn)
    assert len(fake_pool.created) == 1
    assert fake_pool.created[0].closed
    assert fake_pool.pool.idle_count(dsn) == 0


@pytest.mark.live
@pytest.mark.postgres
def test_live_postgres_pool_reuses_backend_pid_and_replaces_terminated_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C63: Live PostgreSQL check of backend PID reuse and transparent replacement after session termination."""
    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN required")

    clock = _FakeClock(start=time.monotonic())
    pool = pg_mod._PostgresConnectionPool(
        max_idle_per_dsn=2,
        max_idle_total=4,
        idle_ttl_seconds=45.0,
        ping_after_idle_seconds=5.0,
        clock=clock,
        enable_expiry_timer=False,
    )
    monkeypatch.setattr(pg_mod, "_POSTGRES_POOL", pool)
    try:
        with pg_mod.connect_postgres(dsn) as c1:
            row1 = c1.execute("SELECT pg_backend_pid()").fetchone()
            assert row1 is not None
            pid1 = int(row1[0])

        with pg_mod.connect_postgres(dsn) as c2:
            row2 = c2.execute("SELECT pg_backend_pid()").fetchone()
            assert row2 is not None
            pid2 = int(row2[0])
        assert pid2 == pid1

        # Terminate the parked session from a dedicated unpooled connection.
        with pg_mod.connect_postgres(dsn, pooled=False) as killer:
            killer.execute("SELECT pg_terminate_backend(%s)", (pid1,)).fetchone()

        # Advance past ping threshold so the next checkout pings, discards the dead session,
        # and transparently opens a fresh backend session.
        clock.advance(6.0)
        with pg_mod.connect_postgres(dsn) as c3:
            row3 = c3.execute("SELECT pg_backend_pid()").fetchone()
            assert row3 is not None
            pid3 = int(row3[0])
        assert pid3 != pid1
    finally:
        pg_mod.close_postgres_pools()
