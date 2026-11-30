"""Transactional persistent replay ledger for protocol 1 durable frames (C03).

``contracts/messages/v1/README.md`` ("Delivery, expiry and idempotency"):

- Every durable receiver keeps the digest of each admitted frame under its
  ``ReplayKey`` — ``(installation, runtime, membership_epoch, message_id)`` — until
  ``accepted_until(frame)`` (after which ``verify_frame`` refuses it as ``expired``).
- Retries of the exact same frame carry the identical digest and are recognized as
  ``ReplayStatus.DUPLICATE`` (acknowledged without re-running side effects).
- A second frame reusing the same ``ReplayKey`` with different bytes is refused as
  ``ReplayStatus.CONFLICT`` (``replayed``, set aside in ``UA1_DLQ_<team>``).

**Atomic admission invariant (C03):**
To prevent a crash from committing either the domain state or the replay entry without
the other, ``ensure_replay_ledger_table``, ``lookup_replay``, ``record_replay``, and
``prune_replay_ledger`` execute directly on the admitting repository's open database
connection inside its write transaction (never calling ``conn.commit()`` themselves).
If the domain write raises or rolls back, the replay entry rolls back with it, so
JetStream redelivery admits the frame cleanly on retry.

Both SQLite (``BEGIN IMMEDIATE``) and PostgreSQL (``PROTOCOL1_OUTBOX_WRITE_LOCK_KEY``
or the admitting repository's own write transaction) use ``INSERT ... ON CONFLICT DO NOTHING``
followed by digest comparison on conflict, making admission race-free on both backends.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Callable, Optional

from storage.config import StorageSettings
from storage.postgres_connection import (
    PROTOCOL1_OUTBOX_WRITE_LOCK_KEY,
    connect_postgres,
    ensure_storage_parent_dir,
)
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite

if TYPE_CHECKING:
    from custom_messages.wire.frame import ReplayKey, VerifiedFrame


class ReplayStatus(StrEnum):
    """Result of atomically checking and recording a protocol 1 replay entry."""

    NEW = "new"
    DUPLICATE = "duplicate"
    CONFLICT = "conflict"


@dataclass(frozen=True)
class ReplayAdmission:
    """Replay-ledger entry for one verified durable protocol 1 frame."""

    receiver_scope: str
    installation: str
    runtime: str
    membership_epoch: int
    message_id: str
    kind: str
    frame_digest: str
    idempotency_key: str
    admitted_at_utc: datetime
    keep_until_utc: datetime

    @property
    def replay_key(self) -> ReplayKey:
        from custom_messages.wire.frame import ReplayKey

        return ReplayKey(
            installation=self.installation,
            runtime=self.runtime,
            membership_epoch=self.membership_epoch,
            message_id=self.message_id,
        )

    @classmethod
    def from_verified(
        cls,
        receiver_scope: str,
        verified: VerifiedFrame,
        *,
        now: datetime,
    ) -> "ReplayAdmission":
        from custom_transport.protocol1.replay import accepted_until

        if not receiver_scope or not receiver_scope.strip():
            raise ValueError("receiver_scope must be a non-empty string")
        key = verified.replay_key
        now_utc = _utc(now)
        keep_until = max(now_utc, _utc(accepted_until(verified.frame)))
        return cls(
            receiver_scope=receiver_scope,
            installation=key.installation,
            runtime=key.runtime,
            membership_epoch=int(key.membership_epoch),
            message_id=key.message_id,
            kind=verified.frame.kind,
            frame_digest=verified.frame_digest,
            idempotency_key=verified.frame.idempotency_key,
            admitted_at_utc=now_utc,
            keep_until_utc=keep_until,
        )


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _iso_utc(moment: datetime) -> str:
    return _utc(moment).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def ensure_replay_ledger_table(conn: Any, dialect: SqlDialect) -> None:
    """Create ``protocol1_replay_ledger`` and its pruning index on ``conn`` without committing."""

    _ = dialect  # DDL is identical on SQLite and PostgreSQL.
    # Shared table created by multiple stores: take the module-scoped advisory lock (after the
    # caller's own setup lock) so concurrent PostgreSQL startups serialize DDL (CON-1 / F10).
    begin_schema_setup(conn, __name__)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS protocol1_replay_ledger (
            receiver_scope TEXT NOT NULL,
            installation TEXT NOT NULL,
            runtime TEXT NOT NULL,
            membership_epoch INTEGER NOT NULL,
            message_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            frame_digest TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            admitted_at_utc TEXT NOT NULL,
            keep_until_utc TEXT NOT NULL,
            PRIMARY KEY (receiver_scope, installation, runtime, membership_epoch, message_id)
        )"""
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_protocol1_replay_ledger_keep_until
        ON protocol1_replay_ledger(receiver_scope, keep_until_utc)"""
    )


def lookup_replay(
    conn: Any,
    dialect: SqlDialect,
    *,
    receiver_scope: str,
    key: ReplayKey,
) -> Optional[str]:
    """Return the stored ``frame_digest`` for ``(receiver_scope, key)``, or ``None`` if unseen."""

    p = dialect.bind
    row = conn.execute(
        f"""SELECT frame_digest
            FROM protocol1_replay_ledger
            WHERE receiver_scope = {p}
              AND installation = {p}
              AND runtime = {p}
              AND membership_epoch = {p}
              AND message_id = {p}""",
        (receiver_scope, key.installation, key.runtime, int(key.membership_epoch), key.message_id),
    ).fetchone()
    if row is None:
        return None
    return str(row["frame_digest"] if isinstance(row, sqlite3.Row) or hasattr(row, "keys") else row[0])


def record_replay(
    conn: Any,
    dialect: SqlDialect,
    admission: ReplayAdmission,
) -> ReplayStatus:
    """Atomically check and insert ``admission`` on ``conn`` inside the caller's write transaction.

    Never commits ``conn``: callers commit or roll back both domain state and this row together.
    Returns ``ReplayStatus.NEW`` when inserted, ``ReplayStatus.DUPLICATE`` when the exact same
    ``frame_digest`` was already admitted, or ``ReplayStatus.CONFLICT`` when a different digest
    was already recorded under the same ``ReplayKey``.
    """

    p = dialect.bind
    cursor = conn.execute(
        f"""INSERT INTO protocol1_replay_ledger (
                receiver_scope,
                installation,
                runtime,
                membership_epoch,
                message_id,
                kind,
                frame_digest,
                idempotency_key,
                admitted_at_utc,
                keep_until_utc
            ) VALUES (
                {", ".join([p] * 10)}
            )
            ON CONFLICT (receiver_scope, installation, runtime, membership_epoch, message_id)
            DO NOTHING""",
        (
            admission.receiver_scope,
            admission.installation,
            admission.runtime,
            int(admission.membership_epoch),
            admission.message_id,
            admission.kind,
            admission.frame_digest,
            admission.idempotency_key,
            _iso_utc(admission.admitted_at_utc),
            _iso_utc(admission.keep_until_utc),
        ),
    )
    if int(cursor.rowcount or 0) == 1:
        return ReplayStatus.NEW
    existing_digest = lookup_replay(
        conn,
        dialect,
        receiver_scope=admission.receiver_scope,
        key=admission.replay_key,
    )
    if existing_digest == admission.frame_digest:
        return ReplayStatus.DUPLICATE
    return ReplayStatus.CONFLICT


def admit_once(
    conn: Any,
    dialect: SqlDialect,
    admission: ReplayAdmission,
    apply: Callable[[Any], Any],
) -> ReplayStatus:
    """Record ``admission`` first and run ``apply(conn)`` only when the frame is ``NEW`` (C20).

    Executes on ``conn`` inside the caller's open write transaction without committing or
    rolling back. If ``record_replay`` returns ``DUPLICATE`` or ``CONFLICT``, ``apply`` is
    never called, preventing duplicate side effects on redelivery.
    """

    status = record_replay(conn, dialect, admission)
    if status is ReplayStatus.NEW:
        apply(conn)
    return status


def prune_replay_ledger(
    conn: Any,
    dialect: SqlDialect,
    *,
    receiver_scope: str,
    now_utc: datetime,
) -> int:
    """Delete entries for ``receiver_scope`` whose ``keep_until_utc <= now_utc`` without committing."""

    p = dialect.bind
    cursor = conn.execute(
        f"""DELETE FROM protocol1_replay_ledger
            WHERE receiver_scope = {p}
              AND keep_until_utc <= {p}""",
        (receiver_scope, _iso_utc(now_utc)),
    )
    return int(cursor.rowcount or 0)


def prune_replay_ledger_prefix(
    conn: Any,
    dialect: SqlDialect,
    *,
    scope_prefix: str,
    now_utc: datetime,
) -> int:
    """Delete expired entries whose ``receiver_scope`` begins with ``scope_prefix`` without committing (F14 / C77)."""

    if not scope_prefix or not scope_prefix.strip():
        raise ValueError("scope_prefix must be a non-empty string")
    p = dialect.bind
    escaped = scope_prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    pattern = f"{escaped}%"
    cursor = conn.execute(
        f"""DELETE FROM protocol1_replay_ledger
            WHERE receiver_scope LIKE {p} ESCAPE '\\'
              AND keep_until_utc <= {p}""",
        (pattern, _iso_utc(now_utc)),
    )
    return int(cursor.rowcount or 0)


class Protocol1ReplayLedger:
    """Read-only lookup, pruning, and optional standalone admission over ``protocol1_replay_ledger``.

    Domain stores that persist state on delivery (``RuntimeStateRepository``,
    ``GatewayStateRepository``, ``ConversationRepository``) should call ``record_replay``
    directly on their own write connection inside the same transaction as domain admission.
    This wrapper supplies the read-only ``lookup`` callback for ``verify_frame`` and periodic
    pruning over the same table.
    """

    def __init__(self, settings: StorageSettings, *, receiver_scope: str) -> None:
        if not receiver_scope or not receiver_scope.strip():
            raise ValueError("receiver_scope must be a non-empty string")
        self.settings = settings
        self.receiver_scope = receiver_scope
        self.dialect = POSTGRES if settings.postgres_dsn else SQLITE
        if not settings.postgres_dsn and not settings.sqlite_path:
            raise ValueError("The protocol 1 replay ledger requires configured storage.")
        ensure_storage_parent_dir(settings.sqlite_path)
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            ensure_replay_ledger_table(conn, self.dialect)
            conn.commit()

    def _connect(self) -> Any:
        if self.settings.postgres_dsn:
            return connect_postgres(
                self.settings.postgres_dsn,
                write_lock_key=PROTOCOL1_OUTBOX_WRITE_LOCK_KEY,
            )
        return connect_sqlite(str(self.settings.sqlite_path), row_factory=sqlite3.Row)

    def lookup(self, key: ReplayKey) -> Optional[str]:
        """Read-only lookup for ``verify_frame(..., replay=ledger.lookup)``."""

        with self._connect() as conn:
            return lookup_replay(conn, self.dialect, receiver_scope=self.receiver_scope, key=key)

    def record_standalone(self, admission: ReplayAdmission) -> ReplayStatus:
        """Record an admission in its own transaction (only for handlers with no local DB write)."""

        with self._connect() as conn:
            conn.begin_write()
            status = record_replay(conn, self.dialect, admission)
            conn.commit()
        return status

    def prune(self, *, now_utc: datetime) -> int:
        """Prune expired replay entries for ``self.receiver_scope``."""

        with self._connect() as conn:
            conn.begin_write()
            deleted = prune_replay_ledger(
                conn,
                self.dialect,
                receiver_scope=self.receiver_scope,
                now_utc=now_utc,
            )
            conn.commit()
        return deleted

    def prune_scope_prefix(self, scope_prefix: str, *, now_utc: datetime) -> int:
        """Prune expired replay entries across all scopes starting with ``scope_prefix`` (F14 / C77)."""

        with self._connect() as conn:
            conn.begin_write()
            deleted = prune_replay_ledger_prefix(
                conn,
                self.dialect,
                scope_prefix=scope_prefix,
                now_utc=now_utc,
            )
            conn.commit()
        return deleted


__all__ = [
    "Protocol1ReplayLedger",
    "ReplayAdmission",
    "ReplayStatus",
    "admit_once",
    "ensure_replay_ledger_table",
    "lookup_replay",
    "prune_replay_ledger",
    "prune_replay_ledger_prefix",
    "record_replay",
]
