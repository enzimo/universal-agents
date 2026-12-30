"""Native PostgreSQL connections and repository row decoding."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
import atexit
import logging
import os
from pathlib import Path
import select
import sys
import threading
import time
from typing import Any, Optional
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from uuid import uuid4
from types import TracebackType
from .sql_dialect import POSTGRES

_LOGGER = logging.getLogger(__name__)

# Process-local bounded idle connection pool defaults.
# Checkout never blocks: these cap only idle connections kept warm for reuse.
# Concurrent checkouts beyond idle supply open fresh connections immediately
# and close excess ones on release.
DEFAULT_MAX_IDLE_PER_DSN = 1
DEFAULT_MAX_IDLE_TOTAL = 4
DEFAULT_IDLE_TTL_SECONDS = 45.0
DEFAULT_PING_AFTER_IDLE_SECONDS = 5.0

# Transaction-level advisory lock keys (``pg_advisory_xact_lock``), one per
# store that serializes its own writes in PostgreSQL the way ``BEGIN
# IMMEDIATE`` does in SQLite. A store's read-then-write steps (a uniqueness
# check before an insert, a read-modify-write of a JSON record) are only
# exact when its writers take turns; PostgreSQL's default READ COMMITTED
# isolation does not make them take turns. Each store has its own key, so
# unrelated stores never wait for each other. Keys must stay distinct.
# Schema setup uses named locks instead (storage.schema_setup).
KNOWLEDGE_WRITE_LOCK_KEY = 7_302_211_551
ACCESS_STORE_WRITE_LOCK_KEY = 7_302_211_552
# Team and personal memory facts (storage.pinned_memory_repository).
PINNED_MEMORY_WRITE_LOCK_KEY = 7_302_211_554
# Delegated-task records and the waits on them, check-back times included
# (storage.delegated_task_repository). 7_302_211_553 stays unused: the change
# ledger's schema setup once used it.
DELEGATED_TASKS_WRITE_LOCK_KEY = 7_302_211_555
# Protocol 1 UA1_BLOBS ownership index and pending-delete queue
# (storage.blob_index_repository).
BLOB_INDEX_WRITE_LOCK_KEY = 7_302_211_556
# Protocol 1 durable outbox entries and retry scheduling
# (storage.protocol1_durable_repository).
PROTOCOL1_OUTBOX_WRITE_LOCK_KEY = 7_302_211_557
# Pinned-memory review job queue (storage.memory_review_repository).
MEMORY_REVIEW_WRITE_LOCK_KEY = 7_302_211_558
# Reference-counted artifact metadata, references, and audit log
# (storage.artifact_repository).
ARTIFACT_REPOSITORY_WRITE_LOCK_KEY = 7_302_211_559
# Longitudinal Dream topic graph, episodes, bi-temporal decisions, cues, and index version
# (storage.dream_topic_repository).
DREAM_TOPIC_WRITE_LOCK_KEY = 7_302_211_560
# Conversation threads, turns, and tags (storage.conversation_repository &
# storage.manager_retention quiet_scheduled_runs).
CONVERSATION_TAG_WRITE_LOCK_KEY = int.from_bytes(b"uatopics", "big")


def ensure_storage_parent_dir(path: Optional[str]) -> None:
    raw = str(path or "").strip()
    if not raw:
        return
    if "://" in raw:
        return
    directory = Path(raw).expanduser().resolve().parent
    directory.mkdir(parents=True, exist_ok=True)


# Connection settings that may appear in logs and error messages. Every other
# setting is hidden, so a setting that carries a secret (``password``,
# ``sslpassword``, or one a later libpq adds) never shows just because nobody
# listed it here.
_SHOWN_POSTGRES_SETTINGS = frozenset(
    {
        "host",
        "hostaddr",
        "port",
        "dbname",
        "user",
        "sslmode",
        "connect_timeout",
        "application_name",
        "target_session_attrs",
    }
)
_HIDDEN_VALUE = "***"
# Shown instead of a connection string that cannot be read, because reading it
# is what tells the redaction which parts are secret.
UNREADABLE_POSTGRES_DSN = "<unreadable PostgreSQL connection string>"


def redact_postgres_dsn(raw_dsn: str) -> str:
    """The connection string with its password and other settings hidden, for logs and errors.

    libpq accepts two forms and parses both here: a URL
    (``postgresql://user:password@host/db?sslmode=require``) and keyword settings
    (``host=db user=ua password=...``). Both become redacted keyword settings.
    The user, host, port and database stay readable; an invalid connection
    string is replaced as a whole.
    """

    if not raw_dsn:
        return raw_dsn
    # URL-valued keyword settings and URI passwords containing ? or # are valid
    # in libpq. Generic URL parsing interprets them differently and can log the
    # password, so use the connection's parser for both forms before formatting.
    from psycopg import Error as PsycopgError
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    try:
        settings = conninfo_to_dict(raw_dsn)
        return make_conninfo(
            "",
            **{
                name: value if name in _SHOWN_POSTGRES_SETTINGS else _HIDDEN_VALUE
                for name, value in settings.items()
            },
        )
    except PsycopgError:
        return UNREADABLE_POSTGRES_DSN


# A deployment that runs its own PostgreSQL (the Docker bundle) names that
# server here as host:port. Every storage resolver then points the manager's and
# gateway's connection strings at it in memory, whatever host the saved
# instance_config.yaml or POSTGRES_DSN names; the saved file is never rewritten.
# Holds no secret: user, password and database stay in the saved setting or
# POSTGRES_DSN.
BUNDLED_POSTGRES_ADDRESS_ENV = "TEAM_BUNDLED_POSTGRES_ADDRESS"
_POSTGRES_SCHEMES = frozenset({"postgresql", "postgresql+psycopg"})


def postgres_dsn_at(raw_dsn: str, *, host: str, port: int) -> str:
    """The same connection string pointed at ``host:port`` (user, password, database and options kept)."""

    parts = urlsplit(str(raw_dsn or "").strip())
    if parts.scheme not in _POSTGRES_SCHEMES:
        raise ValueError(f"Unsupported Postgres DSN scheme: {redact_postgres_dsn(str(raw_dsn or ''))!r}")
    if not parts.path.lstrip("/"):
        raise ValueError("The Postgres DSN must include a database name.")
    netloc = host
    if parts.username is not None:
        username = quote(unquote(parts.username), safe="")
        if parts.password is not None:
            netloc = f"{username}:{quote(unquote(parts.password), safe='')}@{netloc}"
        else:
            netloc = f"{username}@{netloc}"
    return urlunsplit((parts.scheme, f"{netloc}:{port}", parts.path, parts.query, parts.fragment))


def bundled_postgres_address(env: Mapping[str, str]) -> tuple[str, int] | None:
    """The deployment's own PostgreSQL server (``BUNDLED_POSTGRES_ADDRESS_ENV``), if it runs one."""

    raw = str(env.get(BUNDLED_POSTGRES_ADDRESS_ENV) or "").strip()
    if not raw:
        return None
    host, separator, port = raw.rpartition(":")
    if not separator or not host or not port.isdigit():
        raise ValueError(f"{BUNDLED_POSTGRES_ADDRESS_ENV} must be host:port, not {raw!r}.")
    return host, int(port)


def with_bundled_postgres_address(dsn: Optional[str], env: Mapping[str, str]) -> Optional[str]:
    """``dsn`` pointed at the deployment's own PostgreSQL when it runs one, else unchanged."""

    address = bundled_postgres_address(env)
    if not dsn or address is None:
        return dsn
    return postgres_dsn_at(dsn, host=address[0], port=address[1])


class DatabaseRow(Mapping[str, Any]):
    """Mapping row wrapper that also supports tuple-style integer indexing."""

    def __init__(self, columns: list[str], values: tuple[Any, ...]):
        self._columns = columns
        self._values = values
        self._mapping = dict(zip(columns, values))

    def __getitem__(self, key: str | int | slice) -> Any:
        if isinstance(key, (int, slice)):
            return self._values[key]
        return self._mapping[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._mapping)

    def __len__(self) -> int:
        return len(self._mapping)


class PostgresCursor:
    def __init__(self, cursor: Any):
        self._cursor = cursor
        self._columns = [
            str(description[0]) for description in (cursor.description or [])
        ]

    @property
    def rowcount(self) -> int:
        return int(getattr(self._cursor, "rowcount", 0))

    def fetchone(self) -> Optional[DatabaseRow]:
        row = self._cursor.fetchone()
        if row is None:
            return None
        return DatabaseRow(self._columns, self._row_values(row))

    def fetchall(self) -> list[DatabaseRow]:
        rows = self._cursor.fetchall()
        return [DatabaseRow(self._columns, self._row_values(row)) for row in rows]

    def _row_values(self, row: Any) -> tuple[Any, ...]:
        if isinstance(row, Mapping):
            return tuple(row.get(column) for column in self._columns)
        mapping = getattr(row, "_mapping", None)
        if mapping is not None:
            return tuple(mapping.get(column) for column in self._columns)
        return tuple(row)


@dataclass(frozen=True, slots=True)
class _IdleEntry:
    conn: Any
    returned_at: float


def _is_poolable_connection(raw_conn: Any) -> bool:
    """Only pool real ``psycopg.Connection`` instances; never pool test doubles."""
    psycopg_mod = sys.modules.get("psycopg")
    if psycopg_mod is None:
        return False
    conn_type = getattr(psycopg_mod, "Connection", None)
    return isinstance(conn_type, type) and isinstance(raw_conn, conn_type)


def _is_connection_idle_and_open(raw_conn: Any) -> bool:
    if bool(getattr(raw_conn, "closed", False)) or bool(getattr(raw_conn, "broken", False)):
        return False
    info = getattr(raw_conn, "info", None)
    tx_status = getattr(info, "transaction_status", None) if info is not None else None
    if tx_status is not None and int(tx_status) != 0:  # 0 == psycopg.pq.TransactionStatus.IDLE
        return False
    return True


def _close_quietly(raw_conn: Any) -> None:
    try:
        raw_conn.close()
    except Exception as exc:
        _LOGGER.debug(
            "Ignoring error while closing pooled PostgreSQL connection. "
            "event=postgres_pool_close_failed error_type=%s",
            type(exc).__name__,
        )


def _socket_has_pending_input(raw_conn: Any) -> bool:
    """Return True when an idle connection's socket is immediately readable (EOF, HUP, or server error)."""
    fileno_fn = getattr(raw_conn, "fileno", None)
    if not callable(fileno_fn):
        return False
    try:
        fd = fileno_fn()
    except Exception as exc:
        _LOGGER.debug(
            "Unable to inspect pooled PostgreSQL socket fd; forcing ping. "
            "event=postgres_pool_fd_inspect_failed error_type=%s",
            type(exc).__name__,
        )
        return True
    if not isinstance(fd, int) or fd < 0:
        return False
    try:
        if hasattr(select, "poll"):
            poller = select.poll()
            poller.register(fd, select.POLLIN)
            return bool(poller.poll(0))
        readable, _, _ = select.select([fd], [], [], 0.0)
        return bool(readable)
    except Exception as exc:
        _LOGGER.debug(
            "Polling pooled PostgreSQL socket failed; forcing ping. "
            "event=postgres_pool_fd_poll_failed error_type=%s",
            type(exc).__name__,
        )
        return True


def _ping_connection(raw_conn: Any) -> bool:
    """Verify an idle connection still answers ``SELECT 1`` and leave it IDLE."""
    try:
        with raw_conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        raw_conn.rollback()
    except Exception as exc:
        _LOGGER.debug(
            "Discarding stale pooled PostgreSQL connection after failed ping. "
            "event=postgres_pool_ping_failed error_type=%s",
            type(exc).__name__,
        )
        return False
    return _is_connection_idle_and_open(raw_conn)


def _closed_connection_error() -> Exception:
    psycopg_mod = sys.modules.get("psycopg")
    op_err = getattr(psycopg_mod, "OperationalError", None) if psycopg_mod is not None else None
    if isinstance(op_err, type) and issubclass(op_err, Exception):
        return op_err("the connection is closed")
    return RuntimeError("the connection is closed")


class _ClosedConnection:
    """Stand-in installed on released wrappers so they can never touch a parked socket (C59)."""

    closed = True
    broken = False

    def cursor(self, *_args: Any, **_kwargs: Any) -> Any:
        raise _closed_connection_error()

    def commit(self) -> None:
        raise _closed_connection_error()

    def rollback(self) -> None:
        raise _closed_connection_error()

    def close(self) -> None:
        return None


_CLOSED_CONNECTION = _ClosedConnection()


class _PostgresConnectionPool:
    """Process-local, non-blocking idle pool for native ``psycopg.Connection`` handles.

    Checkout never blocks: an idle connection for the DSN is reused (LIFO) after
    checking idle TTL, local health, and a ``SELECT 1`` ping when idle longer
    than ``ping_after_idle_seconds``. When none is idle, a fresh connection is
    opened immediately via ``connect_fn``. On release, healthy IDLE connections
    are kept up to ``max_idle_per_dsn`` and ``max_idle_total`` (evicting the
    globally oldest idle connection when the total cap is reached); excess,
    dirty, or non-psycopg connections are closed immediately. A daemon timer
    closes expired idle connections even when the process goes quiet and stops
    once the pool is empty.
    """

    def __init__(
        self,
        *,
        max_idle_per_dsn: int = DEFAULT_MAX_IDLE_PER_DSN,
        max_idle_total: int = DEFAULT_MAX_IDLE_TOTAL,
        idle_ttl_seconds: float = DEFAULT_IDLE_TTL_SECONDS,
        ping_after_idle_seconds: float = DEFAULT_PING_AFTER_IDLE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        enable_expiry_timer: bool = True,
    ) -> None:
        self._max_idle_per_dsn = max(0, int(max_idle_per_dsn))
        self._max_idle_total = max(0, int(max_idle_total))
        self._idle_ttl_seconds = float(idle_ttl_seconds)
        self._ping_after_idle_seconds = float(ping_after_idle_seconds)
        self._clock = clock
        self._enable_expiry_timer = bool(enable_expiry_timer)
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._idle_by_dsn: dict[str, deque[_IdleEntry]] = {}
        self._total_idle = 0
        self._expiry_timer: threading.Timer | None = None

    def _reset_if_forked_locked(self) -> None:
        current_pid = os.getpid()
        if current_pid != self._pid:
            # Drop inherited parent references without closing parent sockets.
            self._idle_by_dsn.clear()
            self._total_idle = 0
            self._expiry_timer = None
            self._pid = current_pid

    def reset_after_fork(self) -> None:
        # Never acquire the inherited lock in a forked child: another parent
        # thread may have held it at fork time, which would deadlock preexec_fn
        # subprocesses (C61).
        self._lock = threading.Lock()
        self._idle_by_dsn = {}
        self._total_idle = 0
        self._expiry_timer = None
        self._pid = os.getpid()

    def _cancel_expiry_timer_locked(self) -> None:
        timer = self._expiry_timer
        self._expiry_timer = None
        if timer is not None:
            timer.cancel()

    def _earliest_expiry_locked(self) -> float | None:
        earliest: float | None = None
        for bucket in self._idle_by_dsn.values():
            if not bucket:
                continue
            exp = bucket[0].returned_at + self._idle_ttl_seconds
            if earliest is None or exp < earliest:
                earliest = exp
        return earliest

    def _schedule_expiry_timer_locked(self, now: float) -> None:
        if not self._enable_expiry_timer or self._idle_ttl_seconds <= 0:
            return
        if self._total_idle <= 0:
            self._cancel_expiry_timer_locked()
            return
        if self._expiry_timer is not None:
            return
        earliest = self._earliest_expiry_locked()
        if earliest is None:
            return
        delay = max(0.05, earliest - now)
        timer = threading.Timer(delay, self._on_expiry_timer)
        timer.daemon = True
        self._expiry_timer = timer
        try:
            timer.start()
        except RuntimeError as exc:
            self._expiry_timer = None
            _LOGGER.warning(
                "Could not start PostgreSQL idle pool expiry timer; expired connections "
                "will be pruned on next pool call. event=postgres_pool_timer_start_failed error=%s",
                exc,
            )

    def _on_expiry_timer(self) -> None:
        with self._lock:
            self._reset_if_forked_locked()
            if self._expiry_timer is not threading.current_thread():
                return
            self._expiry_timer = None
            now = self._clock()
            expired = self._prune_expired_locked(now)
            self._schedule_expiry_timer_locked(now)
        for conn in expired:
            _close_quietly(conn)

    def prune_expired(self) -> int:
        """Close any idle connections past ``idle_ttl_seconds`` and return how many closed."""
        with self._lock:
            self._reset_if_forked_locked()
            now = self._clock()
            expired = self._prune_expired_locked(now)
            if self._total_idle <= 0:
                self._cancel_expiry_timer_locked()
        for conn in expired:
            _close_quietly(conn)
        return len(expired)

    def _pop_idle_locked(self, dsn: str) -> _IdleEntry | None:
        bucket = self._idle_by_dsn.get(dsn)
        if not bucket:
            return None
        entry = bucket.pop()
        self._total_idle -= 1
        if not bucket:
            self._idle_by_dsn.pop(dsn, None)
        return entry

    def _evict_oldest_locked(self) -> Any | None:
        oldest_dsn: str | None = None
        oldest_ts: float | None = None
        for dsn, bucket in self._idle_by_dsn.items():
            if not bucket:
                continue
            head_ts = bucket[0].returned_at
            if oldest_ts is None or head_ts < oldest_ts:
                oldest_ts = head_ts
                oldest_dsn = dsn
        if oldest_dsn is None:
            return None
        bucket = self._idle_by_dsn[oldest_dsn]
        evicted = bucket.popleft()
        self._total_idle -= 1
        if not bucket:
            self._idle_by_dsn.pop(oldest_dsn, None)
        return evicted.conn

    def _prune_expired_locked(self, now: float) -> list[Any]:
        expired: list[Any] = []
        for dsn in list(self._idle_by_dsn):
            bucket = self._idle_by_dsn[dsn]
            while bucket and (now - bucket[0].returned_at) >= self._idle_ttl_seconds:
                expired.append(bucket.popleft().conn)
                self._total_idle -= 1
            if not bucket:
                self._idle_by_dsn.pop(dsn, None)
        return expired

    def acquire(self, dsn: str, connect_fn: Callable[[str], Any]) -> tuple[Any, bool]:
        """Return ``(raw_conn, from_pool)`` without ever blocking on pool capacity."""
        while True:
            with self._lock:
                self._reset_if_forked_locked()
                now = self._clock()
                expired = self._prune_expired_locked(now)
                entry = self._pop_idle_locked(dsn)
            for stale_conn in expired:
                _close_quietly(stale_conn)
            if entry is None:
                return connect_fn(dsn), False
            if not _is_connection_idle_and_open(entry.conn):
                _close_quietly(entry.conn)
                continue
            idle_age = now - entry.returned_at
            needs_ping = idle_age >= self._ping_after_idle_seconds or _socket_has_pending_input(entry.conn)
            if needs_ping and not _ping_connection(entry.conn):
                _close_quietly(entry.conn)
                continue
            return entry.conn, True

    def release(self, dsn: str, raw_conn: Any, *, reusable: bool) -> None:
        if (
            not reusable
            or self._max_idle_per_dsn <= 0
            or self._max_idle_total <= 0
            or not _is_poolable_connection(raw_conn)
            or not _is_connection_idle_and_open(raw_conn)
        ):
            _close_quietly(raw_conn)
            return
        if getattr(raw_conn, "read_only", None) is not None:
            try:
                raw_conn.read_only = None
            except Exception:
                _close_quietly(raw_conn)
                return
            if not _is_connection_idle_and_open(raw_conn):
                _close_quietly(raw_conn)
                return
        to_close: list[Any] = []
        with self._lock:
            self._reset_if_forked_locked()
            now = self._clock()
            to_close.extend(self._prune_expired_locked(now))
            bucket = self._idle_by_dsn.get(dsn)
            if bucket is not None and len(bucket) >= self._max_idle_per_dsn:
                to_close.append(raw_conn)
            else:
                while self._total_idle >= self._max_idle_total:
                    evicted = self._evict_oldest_locked()
                    if evicted is None:
                        break
                    to_close.append(evicted)
                # Re-fetch after eviction: _evict_oldest_locked may have emptied
                # and removed this DSN's bucket if it held the globally oldest entry (C62).
                bucket = self._idle_by_dsn.setdefault(dsn, deque())
                bucket.append(_IdleEntry(conn=raw_conn, returned_at=now))
                self._total_idle += 1
                self._schedule_expiry_timer_locked(now)
        for conn in to_close:
            _close_quietly(conn)

    def close_all(self, dsn: str | None = None) -> None:
        to_close: list[Any] = []
        with self._lock:
            self._reset_if_forked_locked()
            if dsn is None:
                for bucket in self._idle_by_dsn.values():
                    while bucket:
                        to_close.append(bucket.popleft().conn)
                self._idle_by_dsn.clear()
                self._total_idle = 0
                self._cancel_expiry_timer_locked()
            else:
                bucket = self._idle_by_dsn.pop(dsn, None)
                if bucket is not None:
                    self._total_idle -= len(bucket)
                    while bucket:
                        to_close.append(bucket.popleft().conn)
                if self._total_idle <= 0:
                    self._cancel_expiry_timer_locked()
        for conn in to_close:
            _close_quietly(conn)

    def idle_count(self, dsn: str | None = None) -> int:
        with self._lock:
            self._reset_if_forked_locked()
            if dsn is None:
                return self._total_idle
            bucket = self._idle_by_dsn.get(dsn)
            return len(bucket) if bucket is not None else 0


_POSTGRES_POOL = _PostgresConnectionPool()
atexit.register(_POSTGRES_POOL.close_all)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_POSTGRES_POOL.reset_after_fork)


def close_postgres_pools(dsn: str | None = None) -> None:
    """Close idle pooled PostgreSQL connections (for one DSN, or all DSNs when ``dsn`` is None)."""
    _POSTGRES_POOL.close_all(dsn)


class PostgresConnection:
    dialect = POSTGRES

    def begin_write(self) -> None:
        """Start a write: take the store's write lock when it has one.

        psycopg begins the transaction on the first statement. A store opened
        with ``write_lock_key`` takes its transaction-level advisory lock here,
        released at commit or rollback, so its writers take turns as they do in
        SQLite. Other stores lock the rows they change (SELECT FOR UPDATE),
        because their lock sets are domain-specific.
        """

        if self._write_lock_key is not None:
            self.execute("SELECT pg_advisory_xact_lock(%s)", (self._write_lock_key,))

    def __init__(self, dsn: str, *, write_lock_key: int | None = None, pooled: bool = True):
        self._dsn = dsn
        self._write_lock_key = write_lock_key
        self._pooled = bool(pooled)
        self._released = False
        if self._pooled:
            raw_conn, from_pool = _POSTGRES_POOL.acquire(dsn, _connect_psycopg)
            if not from_pool and _is_poolable_connection(raw_conn):
                # Disable psycopg's automatic server-side prepared statements on pooled
                # connections so pooled sessions carry no accumulated prepared-statement state.
                raw_conn.prepare_threshold = None
        else:
            raw_conn, from_pool = _connect_psycopg(dsn), False
        from storage.read_only import repositories_are_read_only

        if repositories_are_read_only():
            try:
                raw_conn.read_only = True
            except Exception:
                _close_quietly(raw_conn)
                if not from_pool:
                    self._released = True
                    self._conn = _CLOSED_CONNECTION
                    raise
                raw_conn = _connect_psycopg(dsn)
                if _is_poolable_connection(raw_conn):
                    raw_conn.prepare_threshold = None
                try:
                    raw_conn.read_only = True
                except Exception:
                    _close_quietly(raw_conn)
                    self._released = True
                    self._conn = _CLOSED_CONNECTION
                    raise
        self._conn = raw_conn

    def _release(self, *, reusable: bool) -> None:
        if self._released:
            return
        self._released = True
        raw_conn = self._conn
        self._conn = _CLOSED_CONNECTION
        _POSTGRES_POOL.release(self._dsn, raw_conn, reusable=reusable and self._pooled)

    def __enter__(self) -> "PostgresConnection":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        healthy = True
        try:
            if not self._released:
                if exc_type is not None:
                    if not bool(getattr(self._conn, "closed", False)) and not bool(
                        getattr(self._conn, "broken", False)
                    ):
                        try:
                            self._conn.rollback()
                        except Exception as rollback_exc:
                            healthy = False
                            _LOGGER.debug(
                                "Ignoring rollback failure on errored PostgreSQL connection to preserve "
                                "original exception. event=postgres_exit_rollback_failed error_type=%s",
                                type(rollback_exc).__name__,
                            )
                    else:
                        healthy = False
                else:
                    self._conn.commit()
        except BaseException:
            healthy = False
            raise
        finally:
            self._release(reusable=healthy and exc_type is None)

    def execute(self, query: str, params: Optional[object] = None) -> PostgresCursor:
        cursor = self._conn.cursor()
        if params is None:
            cursor.execute(query)
        else:
            cursor.execute(query, params)
        return PostgresCursor(cursor)

    def commit(self) -> None:
        self._conn.commit()

    def iterate(
        self, query: str, params: object = (), *, batch_size: int = 256
    ) -> Iterator[DatabaseRow]:
        """Use a server cursor so global ranking has bounded candidate memory."""
        with self._conn.cursor(name=f"ua_read_{uuid4().hex}") as cursor:
            cursor.execute(query, params)
            columns = [str(description[0]) for description in cursor.description]
            while rows := cursor.fetchmany(batch_size):
                for row in rows:
                    yield DatabaseRow(columns, tuple(row))

    def rollback(self) -> None:
        self._conn.rollback()

    @property
    def closed(self) -> bool:
        return self._released or bool(getattr(self._conn, "closed", False))

    def close(self) -> None:
        self._release(reusable=True)


def connect_postgres(
    dsn: str,
    *,
    write_lock_key: int | None = None,
    pooled: bool = True,
) -> PostgresConnection:
    """Open a connection; ``write_lock_key`` makes ``begin_write`` take that store's write lock.

    Pass ``pooled=False`` for connections that hold session-level state (such as
    ``pg_try_advisory_lock`` leases in ``storage.db_locks``) so closing the
    wrapper always ends the database session immediately.
    """

    return PostgresConnection(dsn, write_lock_key=write_lock_key, pooled=pooled)


def validate_postgres_connection(dsn: str) -> None:
    with connect_postgres(dsn, pooled=False) as conn:
        conn.execute("SELECT 1").fetchone()


def _connect_psycopg(dsn: str) -> Any:
    try:
        import psycopg
    except ImportError as exc:  # pragma: no cover - dependency check
        raise RuntimeError(
            "psycopg is required for storage.backend=postgres. Install psycopg[binary] in this runtime."
        ) from exc
    return psycopg.connect(dsn)
