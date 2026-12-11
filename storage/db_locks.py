"""Shared cross-process database lock primitives for SQLite and PostgreSQL repositories.

Both ``ObjectiveRepository`` and ``PersonDepartureRepository`` need cross-process
serialization keyed by ``(team_id, resource_id)``:

- On **PostgreSQL**, session-level ``pg_try_advisory_lock`` is used on a dedicated
  connection that commits immediately after acquiring the lock (never idle in
  transaction). The lock has no wall-clock TTL and is automatically released by
  PostgreSQL if the holder disconnects, avoiding cross-host clock skew and
  long-running timeout expirations. No lock table is created on PostgreSQL.
- On **SQLite**, a small per-repository lease table stores ``(lock_key,
  owner_token, acquired_at, expires_at)``. Holders can renew their lease
  periodically during long-running operations and verify ownership before
  destructive steps; crashed holders' expired rows are taken over cleanly.
- A thread-local re-entrancy guard prevents synchronous nested lock acquisitions
  on the same thread from self-deadlocking.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Optional, Type

from id_generation import new_id

_TABLE_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")
_HELD_LOCKS = threading.local()
_LOGGER = logging.getLogger(__name__)

DEFAULT_LOCK_POLL_SECONDS = 0.02


@dataclass(frozen=True)
class SqliteTableLease:
    """One active SQLite lease row in a repository lock table."""

    lock_key: str
    owner_token: str
    expires_at: float


@dataclass
class PostgresAdvisoryLease:
    """One active PostgreSQL session-level advisory lock held on a dedicated connection."""

    lock_key: str
    advisory_key: int
    owner_token: str
    conn: Any
    released: bool = False


def make_lock_key(team_id: str, resource_id: str) -> str:
    team = str(team_id or "").strip() or "default"
    return f"{team}::{resource_id}"


def pg_advisory_key(namespace: str, lock_key: str) -> int:
    digest = hashlib.blake2b(f"ua:{namespace}:{lock_key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


def _validate_table(table_name: str) -> str:
    if not _TABLE_IDENTIFIER.fullmatch(table_name):
        raise ValueError(f"Unsafe lock table identifier: {table_name!r}")
    return table_name


def ensure_sqlite_lease_table(conn: Any, table_name: str) -> None:
    """Create a SQLite cross-process lease table (never called on PostgreSQL)."""

    table = _validate_table(table_name)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            lock_key TEXT PRIMARY KEY,
            owner_token TEXT NOT NULL,
            acquired_at DOUBLE PRECISION NOT NULL,
            expires_at DOUBLE PRECISION NOT NULL
        )
        """
    )


def acquire_sqlite_lease(
    connect: Callable[[], Any],
    *,
    table_name: str,
    lock_key: str,
    owner_prefix: str,
    timeout_seconds: float,
    lease_seconds: float,
    timeout_exc_cls: Type[TimeoutError],
    timeout_message: str,
    poll_seconds: float = DEFAULT_LOCK_POLL_SECONDS,
) -> SqliteTableLease:
    """Acquire a cross-process SQLite table lease, taking over any expired row."""

    table = _validate_table(table_name)
    owner_token = new_id(owner_prefix)
    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    ttl = max(1.0, float(lease_seconds))

    while True:
        now = time.time()
        expires_at = now + ttl
        with connect() as conn:
            conn.begin_write()
            conn.execute(
                f"DELETE FROM {table} WHERE lock_key = ? AND expires_at <= ?",
                (lock_key, now),
            )
            cursor = conn.execute(
                f"""
                INSERT OR IGNORE INTO {table}
                    (lock_key, owner_token, acquired_at, expires_at)
                VALUES (?, ?, ?, ?)
                """,
                (lock_key, owner_token, now, expires_at),
            )
            conn.commit()
            if cursor.rowcount == 1:
                return SqliteTableLease(
                    lock_key=lock_key,
                    owner_token=owner_token,
                    expires_at=expires_at,
                )
        if time.monotonic() >= deadline:
            raise timeout_exc_cls(timeout_message)
        time.sleep(poll_seconds)


def renew_sqlite_lease(
    connect: Callable[[], Any],
    *,
    table_name: str,
    lock_key: str,
    owner_token: str,
    lease_seconds: float,
) -> Optional[float]:
    """Extend a held SQLite lease; returns new ``expires_at`` or ``None`` if no longer held."""

    table = _validate_table(table_name)
    ttl = max(1.0, float(lease_seconds))
    now = time.time()
    new_expires_at = now + ttl
    with connect() as conn:
        conn.begin_write()
        cursor = conn.execute(
            f"UPDATE {table} SET expires_at = ? WHERE lock_key = ? AND owner_token = ? AND expires_at > ?",
            (new_expires_at, lock_key, owner_token, now),
        )
        conn.commit()
        if cursor.rowcount == 1:
            return new_expires_at
    return None


def is_sqlite_lease_held(
    connect: Callable[[], Any],
    *,
    table_name: str,
    lock_key: str,
    owner_token: str,
) -> bool:
    """Return True iff ``owner_token`` currently holds an unexpired row for ``lock_key``."""

    table = _validate_table(table_name)
    now = time.time()
    with connect() as conn:
        row = conn.execute(
            f"SELECT 1 FROM {table} WHERE lock_key = ? AND owner_token = ? AND expires_at > ?",
            (lock_key, owner_token, now),
        ).fetchone()
    return row is not None


def release_sqlite_lease(
    connect: Callable[[], Any],
    *,
    table_name: str,
    lock_key: str,
    owner_token: str,
    logger: logging.Logger,
    event_name: str,
) -> None:
    """Release a SQLite lease row owned by ``owner_token``."""

    table = _validate_table(table_name)
    try:
        with connect() as conn:
            conn.begin_write()
            conn.execute(
                f"DELETE FROM {table} WHERE lock_key = ? AND owner_token = ?",
                (lock_key, owner_token),
            )
            conn.commit()
    except Exception:
        logger.warning(
            "Could not release SQLite lock; lease will expire. event=%s lock_key=%s",
            event_name,
            lock_key,
            exc_info=True,
        )


def acquire_pg_advisory_lease(
    connect: Callable[[], Any],
    *,
    namespace: str,
    lock_key: str,
    owner_prefix: str,
    timeout_seconds: float,
    timeout_exc_cls: Type[TimeoutError],
    timeout_message: str,
    poll_seconds: float = DEFAULT_LOCK_POLL_SECONDS,
) -> PostgresAdvisoryLease:
    """Acquire a PostgreSQL session advisory lock on a dedicated connection.

    Commits immediately after acquiring so the connection never sits idle in
    transaction; session advisory locks stay held until unlocked or closed.
    """

    advisory_key = pg_advisory_key(namespace, lock_key)
    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    conn = connect()
    try:
        while True:
            row = conn.execute("SELECT pg_try_advisory_lock(%s)", (advisory_key,)).fetchone()
            if row and bool(row[0]):
                conn.commit()
                return PostgresAdvisoryLease(
                    lock_key=lock_key,
                    advisory_key=advisory_key,
                    owner_token=new_id(owner_prefix),
                    conn=conn,
                )
            conn.rollback()
            if time.monotonic() >= deadline:
                raise timeout_exc_cls(timeout_message)
            time.sleep(poll_seconds)
    except BaseException:
        with contextlib.suppress(Exception):
            conn.close()
        raise


def is_pg_advisory_lease_held(
    lease: PostgresAdvisoryLease,
    *,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Verify the lock connection is open and PostgreSQL still holds this session advisory lock."""

    if lease.released or lease.conn is None:
        return False
    if bool(getattr(lease.conn, "closed", False)):
        return False
    unsigned_key = lease.advisory_key & 0xFFFFFFFFFFFFFFFF
    classid = (unsigned_key >> 32) & 0xFFFFFFFF
    objid = unsigned_key & 0xFFFFFFFF
    try:
        row = lease.conn.execute(
            "SELECT 1 FROM pg_locks "
            "WHERE locktype = 'advisory' "
            "  AND pid = pg_backend_pid() "
            "  AND objsubid = 1 "
            "  AND granted "
            "  AND classid = %s::oid "
            "  AND objid = %s::oid",
            (classid, objid),
        ).fetchone()
        lease.conn.commit()
        return row is not None
    except Exception as exc:
        (logger or _LOGGER).warning(
            "PostgreSQL advisory lease check failed; treating lock as lost. "
            "event=pg_advisory_lease_check_failed lock_key=%s error_type=%s error=%s",
            lease.lock_key,
            type(exc).__name__,
            exc,
        )
        with contextlib.suppress(Exception):
            lease.conn.rollback()
        return False


def release_pg_advisory_lease(
    lease: PostgresAdvisoryLease,
    *,
    logger: logging.Logger,
    event_name: str,
) -> None:
    if lease.released or lease.conn is None:
        return
    lease.released = True
    try:
        lease.conn.execute("SELECT pg_advisory_unlock(%s)", (lease.advisory_key,))
        lease.conn.commit()
    except Exception:
        logger.warning(
            "Could not release PostgreSQL advisory lock; closing connection. event=%s lock_key=%s",
            event_name,
            lease.lock_key,
            exc_info=True,
        )
    finally:
        with contextlib.suppress(Exception):
            lease.conn.close()


@dataclass
class _ReentrantSlot:
    depth: int = 0
    value: Any = None


@contextlib.contextmanager
def reentrant_lock_guard(scope_id: str, lock_key: str) -> Iterator[tuple[bool, _ReentrantSlot]]:
    """Track per-thread re-entrancy so nested synchronous lock calls do not deadlock.

    Yields ``(must_acquire, slot)``. When ``must_acquire`` is True, the caller
    acquires the underlying DB lock and may store its handle on ``slot.value``
    so nested entries receive it.
    """

    held: dict[tuple[str, str], _ReentrantSlot] | None = getattr(_HELD_LOCKS, "slots", None)
    if held is None:
        held = {}
        _HELD_LOCKS.slots = held
    token = (scope_id, lock_key)
    slot = held.get(token)
    if slot is not None and slot.depth > 0:
        slot.depth += 1
        try:
            yield False, slot
        finally:
            slot.depth -= 1
        return
    slot = _ReentrantSlot(depth=1, value=None)
    held[token] = slot
    try:
        yield True, slot
    finally:
        held.pop(token, None)


__all__ = [
    "DEFAULT_LOCK_POLL_SECONDS",
    "PostgresAdvisoryLease",
    "SqliteTableLease",
    "acquire_pg_advisory_lease",
    "acquire_sqlite_lease",
    "ensure_sqlite_lease_table",
    "is_pg_advisory_lease_held",
    "is_sqlite_lease_held",
    "make_lock_key",
    "pg_advisory_key",
    "reentrant_lock_guard",
    "release_pg_advisory_lease",
    "release_sqlite_lease",
    "renew_sqlite_lease",
]
