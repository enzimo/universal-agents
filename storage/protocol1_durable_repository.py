"""Persistent SQLite and PostgreSQL store for the protocol 1 durable outbox.

Every durable protocol 1 frame (``task.request``, ``task.result``, ``task.question``,
``task.answer``, ``person.notify``, ``delivery.receipt``, ``delivery.refused``) is signed
once at enqueue and stored as exact UTF-8 JSON text with its headers and subject before
any JetStream publish attempt (``contracts/messages/v1/README.md`` "Task dispatch and
retries" and "Durable copies"):

- Retries publish the exact saved bytes unchanged, keeping the same ``message_id``,
  ``idempotency_key``, and signature across NATS's 120 s duplicate window and across host
  certificate or agent session renewals, without needing a signing key in the drainer.
- For kinds with a durable copy (``copy_to: [work.team]``), the separate copy frame is
  stored on the same row and tracked independently (``copy_published_at_utc``) so the
  outbox always publishes and acknowledges the copy before the primary frame.
- Rows are scoped by ``owner_scope`` (for example ``gateway:<team>:<runtime>`` or
  ``host:<team>:<runtime>``) so multiple processes sharing one database never compete for
  each other's rows, while a restarted process for the same scope picks up unsent entries.
- Expiry transitions mark ``status = 'expired'`` and track ``failure_reported_at_utc`` so
  a crash between expiry and notifying the caller still reports the failure on restart.

Both SQLite (``BEGIN IMMEDIATE``) and PostgreSQL (``PROTOCOL1_OUTBOX_WRITE_LOCK_KEY``
transaction advisory lock) serialize writes identically through ``conn.begin_write()``.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Optional, Sequence

from storage.config import StorageSettings
from storage.postgres_connection import (
    PROTOCOL1_OUTBOX_WRITE_LOCK_KEY,
    connect_postgres,
    ensure_storage_parent_dir,
)
from storage.protocol1_replay_ledger import (
    ReplayAdmission,
    ReplayStatus,
    admit_once,
    ensure_replay_ledger_table,
)
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite
from storage.table_columns import ensure_column

OutboxStatus = Literal["pending", "pending_sign", "retry_scheduled", "published", "expired"]

STATUS_PENDING: OutboxStatus = "pending"
STATUS_PENDING_SIGN: OutboxStatus = "pending_sign"
STATUS_RETRY_SCHEDULED: OutboxStatus = "retry_scheduled"
STATUS_PUBLISHED: OutboxStatus = "published"
STATUS_EXPIRED: OutboxStatus = "expired"

_SIGNED_ACTIVE_STATUSES = (STATUS_PENDING, STATUS_RETRY_SCHEDULED)
_ACTIVE_STATUSES = (STATUS_PENDING, STATUS_PENDING_SIGN, STATUS_RETRY_SCHEDULED)


def _in_placeholders(bind: str, count: int) -> str:
    return ", ".join([bind] * count)


_SELECT_COLUMNS = """
    message_id,
    owner_scope,
    team_id,
    kind,
    task_id,
    root_task_id,
    correlation_json,
    primary_subject,
    primary_headers_json,
    primary_frame_text,
    primary_idempotency_key,
    primary_published_at_utc,
    copy_message_id,
    copy_subject,
    copy_headers_json,
    copy_frame_text,
    copy_idempotency_key,
    copy_published_at_utc,
    pending_sign_payload_json,
    status,
    attempt_count,
    next_attempt_at_utc,
    created_at_utc,
    expires_at_utc,
    authority_expires_at_utc,
    effective_expires_at_utc,
    last_error_code,
    last_error,
    last_logged_reason,
    last_logged_at_utc,
    expired_at_utc,
    failure_reported_at_utc,
    report_attempt_count,
    next_report_at_utc,
    updated_at_utc
"""


@dataclass(frozen=True)
class OutboxBacklog:
    """Unsent backlog summary for one ``owner_scope`` (Status page / observability, C16)."""

    pending_count: int
    oldest_created_at_utc: Optional[datetime]


@dataclass(frozen=True)
class DurableOutboxEntry:
    """One persisted protocol 1 durable outbox entry (signed primary frame plus optional durable copy)."""

    message_id: str
    owner_scope: str
    team_id: str
    kind: str
    task_id: Optional[str]
    root_task_id: Optional[str]
    correlation: Mapping[str, Any]
    primary_subject: str
    primary_headers: Mapping[str, str]
    primary_frame_text: str
    primary_idempotency_key: str
    primary_published_at_utc: Optional[datetime]
    copy_message_id: Optional[str]
    copy_subject: Optional[str]
    copy_headers: Optional[Mapping[str, str]]
    copy_frame_text: Optional[str]
    copy_idempotency_key: Optional[str]
    copy_published_at_utc: Optional[datetime]
    status: OutboxStatus
    attempt_count: int
    next_attempt_at_utc: datetime
    created_at_utc: datetime
    expires_at_utc: datetime
    authority_expires_at_utc: Optional[datetime]
    effective_expires_at_utc: datetime
    last_error_code: Optional[str]
    last_error: Optional[str]
    last_logged_reason: Optional[str]
    last_logged_at_utc: Optional[datetime]
    expired_at_utc: Optional[datetime]
    failure_reported_at_utc: Optional[datetime]
    report_attempt_count: int
    next_report_at_utc: Optional[datetime]
    updated_at_utc: datetime
    pending_sign_payload: Optional[Mapping[str, Any]] = None

    @property
    def is_pending_sign(self) -> bool:
        return self.status == STATUS_PENDING_SIGN

    def body_dict(self) -> Optional[Mapping[str, Any]]:
        """Return the protocol 1 message body whether the entry was signed or expired while ``pending_sign`` (C20)."""

        if self.primary_frame_text:
            try:
                parsed = json.loads(self.primary_frame_text)
            except ValueError:
                return None
            if isinstance(parsed, Mapping):
                body = parsed.get("body")
                if isinstance(body, Mapping):
                    return body
            return None
        if isinstance(self.pending_sign_payload, Mapping):
            body = self.pending_sign_payload.get("body")
            if isinstance(body, Mapping):
                return body
        return None

    def authority_dict(self) -> Optional[Mapping[str, Any]]:
        """Return the protocol 1 authority block whether the entry was signed or expired while ``pending_sign`` (C20)."""

        if self.primary_frame_text:
            try:
                parsed = json.loads(self.primary_frame_text)
            except ValueError:
                return None
            if isinstance(parsed, Mapping):
                authority = parsed.get("authority")
                if isinstance(authority, Mapping):
                    return authority
            return None
        if isinstance(self.pending_sign_payload, Mapping):
            authority = self.pending_sign_payload.get("authority")
            if isinstance(authority, Mapping):
                return authority
        return None

    @property
    def primary_frame_bytes(self) -> bytes:
        return self.primary_frame_text.encode("utf-8")

    @property
    def has_copy(self) -> bool:
        return self.copy_message_id is not None

    @property
    def copy_frame_bytes(self) -> Optional[bytes]:
        if self.copy_frame_text is None:
            return None
        return self.copy_frame_text.encode("utf-8")

    @property
    def copy_pending(self) -> bool:
        return self.has_copy and self.copy_published_at_utc is None


@dataclass(frozen=True)
class NewDurableOutboxEntry:
    """Input payload for persisting a newly signed (or pending-sign) durable outbox entry before publication."""

    message_id: str
    owner_scope: str
    team_id: str
    kind: str
    primary_subject: str
    primary_headers: Mapping[str, str]
    primary_frame_text: str
    primary_idempotency_key: str
    created_at_utc: datetime
    expires_at_utc: datetime
    effective_expires_at_utc: datetime
    task_id: Optional[str] = None
    root_task_id: Optional[str] = None
    correlation: Mapping[str, Any] = field(default_factory=dict)
    authority_expires_at_utc: Optional[datetime] = None
    copy_message_id: Optional[str] = None
    copy_subject: Optional[str] = None
    copy_headers: Optional[Mapping[str, str]] = None
    copy_frame_text: Optional[str] = None
    copy_idempotency_key: Optional[str] = None
    next_attempt_at_utc: Optional[datetime] = None
    status: OutboxStatus = STATUS_PENDING
    pending_sign_payload: Optional[Mapping[str, Any]] = None


def _iso_utc(moment: datetime) -> str:
    """Fixed-width UTC ISO-8601 timestamp so SQL string comparisons match chronological order."""

    utc = moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)
    return utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _opt_iso(moment: Optional[datetime]) -> Optional[str]:
    return None if moment is None else _iso_utc(moment)


def _parse_utc(raw: str) -> datetime:
    return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).astimezone(timezone.utc)


def _opt_parse_utc(raw: Any) -> Optional[datetime]:
    return None if raw is None else _parse_utc(str(raw))


def _decode_str_dict(raw: Any) -> dict[str, str]:
    loaded = json.loads(str(raw))
    return {str(k): str(v) for k, v in loaded.items()}


def _row_to_entry(row: Any) -> DurableOutboxEntry:
    copy_headers_raw = row["copy_headers_json"]
    pending_sign_raw = row["pending_sign_payload_json"]
    return DurableOutboxEntry(
        message_id=str(row["message_id"]),
        owner_scope=str(row["owner_scope"]),
        team_id=str(row["team_id"]),
        kind=str(row["kind"]),
        task_id=None if row["task_id"] is None else str(row["task_id"]),
        root_task_id=None if row["root_task_id"] is None else str(row["root_task_id"]),
        correlation=json.loads(str(row["correlation_json"] or "{}")),
        primary_subject=str(row["primary_subject"]),
        primary_headers=_decode_str_dict(row["primary_headers_json"]),
        primary_frame_text=str(row["primary_frame_text"]),
        primary_idempotency_key=str(row["primary_idempotency_key"]),
        primary_published_at_utc=_opt_parse_utc(row["primary_published_at_utc"]),
        copy_message_id=None if row["copy_message_id"] is None else str(row["copy_message_id"]),
        copy_subject=None if row["copy_subject"] is None else str(row["copy_subject"]),
        copy_headers=None if copy_headers_raw is None else _decode_str_dict(copy_headers_raw),
        copy_frame_text=None if row["copy_frame_text"] is None else str(row["copy_frame_text"]),
        copy_idempotency_key=None if row["copy_idempotency_key"] is None else str(row["copy_idempotency_key"]),
        copy_published_at_utc=_opt_parse_utc(row["copy_published_at_utc"]),
        status=row["status"],
        attempt_count=int(row["attempt_count"]),
        next_attempt_at_utc=_parse_utc(row["next_attempt_at_utc"]),
        created_at_utc=_parse_utc(row["created_at_utc"]),
        expires_at_utc=_parse_utc(row["expires_at_utc"]),
        authority_expires_at_utc=_opt_parse_utc(row["authority_expires_at_utc"]),
        effective_expires_at_utc=_parse_utc(row["effective_expires_at_utc"]),
        last_error_code=None if row["last_error_code"] is None else str(row["last_error_code"]),
        last_error=None if row["last_error"] is None else str(row["last_error"]),
        last_logged_reason=None if row["last_logged_reason"] is None else str(row["last_logged_reason"]),
        last_logged_at_utc=_opt_parse_utc(row["last_logged_at_utc"]),
        expired_at_utc=_opt_parse_utc(row["expired_at_utc"]),
        failure_reported_at_utc=_opt_parse_utc(row["failure_reported_at_utc"]),
        report_attempt_count=int(row["report_attempt_count"] or 0),
        next_report_at_utc=_opt_parse_utc(row["next_report_at_utc"]),
        updated_at_utc=_parse_utc(row["updated_at_utc"]),
        pending_sign_payload=None if pending_sign_raw is None else json.loads(str(pending_sign_raw)),
    )


def ensure_outbox_table(conn: Any, dialect: SqlDialect) -> None:
    """Create ``protocol1_durable_outbox`` and its indexes on ``conn`` without committing."""

    _ = dialect
    begin_schema_setup(conn, __name__)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS protocol1_durable_outbox (
        message_id TEXT PRIMARY KEY,
        owner_scope TEXT NOT NULL,
        team_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        task_id TEXT,
        root_task_id TEXT,
        correlation_json TEXT NOT NULL,
        primary_subject TEXT NOT NULL,
        primary_headers_json TEXT NOT NULL,
        primary_frame_text TEXT NOT NULL,
        primary_idempotency_key TEXT NOT NULL,
        primary_published_at_utc TEXT,
        copy_message_id TEXT,
        copy_subject TEXT,
        copy_headers_json TEXT,
        copy_frame_text TEXT,
        copy_idempotency_key TEXT,
        copy_published_at_utc TEXT,
        pending_sign_payload_json TEXT,
        status TEXT NOT NULL,
        attempt_count INTEGER NOT NULL DEFAULT 0,
        next_attempt_at_utc TEXT NOT NULL,
        created_at_utc TEXT NOT NULL,
        expires_at_utc TEXT NOT NULL,
        authority_expires_at_utc TEXT,
        effective_expires_at_utc TEXT NOT NULL,
        last_error_code TEXT,
        last_error TEXT,
        last_logged_reason TEXT,
        last_logged_at_utc TEXT,
        expired_at_utc TEXT,
        failure_reported_at_utc TEXT,
        report_attempt_count INTEGER NOT NULL DEFAULT 0,
        next_report_at_utc TEXT,
        updated_at_utc TEXT NOT NULL
    )"""
    )
    ensure_column(conn, "protocol1_durable_outbox", "pending_sign_payload_json", "TEXT")
    ensure_column(conn, "protocol1_durable_outbox", "last_logged_at_utc", "TEXT")
    ensure_column(conn, "protocol1_durable_outbox", "report_attempt_count", "INTEGER NOT NULL DEFAULT 0")
    ensure_column(conn, "protocol1_durable_outbox", "next_report_at_utc", "TEXT")
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_protocol1_durable_outbox_due
        ON protocol1_durable_outbox(owner_scope, status, next_attempt_at_utc)"""
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_protocol1_durable_outbox_unreported
        ON protocol1_durable_outbox(owner_scope, status, failure_reported_at_utc, next_report_at_utc)"""
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_protocol1_durable_outbox_cleanup
        ON protocol1_durable_outbox(status, updated_at_utc)"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS protocol1_pending_unsigned_receipts (
        owner_scope TEXT NOT NULL,
        receipt_id TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at_utc TEXT NOT NULL,
        PRIMARY KEY (owner_scope, receipt_id)
    )"""
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_protocol1_durable_outbox_idem
        ON protocol1_durable_outbox(owner_scope, primary_idempotency_key, status)"""
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_protocol1_durable_outbox_task
        ON protocol1_durable_outbox(owner_scope, task_id, status)"""
    )


def insert_outbox_entry_in_tx(
    conn: Any,
    dialect: SqlDialect,
    entry: NewDurableOutboxEntry,
) -> DurableOutboxEntry:
    """Insert ``entry`` into ``protocol1_durable_outbox`` on ``conn`` inside the caller's write transaction."""

    if entry.status == STATUS_PENDING_SIGN:
        if entry.pending_sign_payload is None:
            raise ValueError("Pending-sign outbox entries require pending_sign_payload.")
    else:
        copy_fields = (
            entry.copy_message_id,
            entry.copy_subject,
            entry.copy_headers,
            entry.copy_frame_text,
            entry.copy_idempotency_key,
        )
        if any(field is not None for field in copy_fields) and not all(field is not None for field in copy_fields):
            raise ValueError("Copy frame fields must all be provided together or all omitted.")

    p = dialect.bind
    created_text = _iso_utc(entry.created_at_utc)
    next_attempt_text = (
        _iso_utc(entry.next_attempt_at_utc)
        if entry.next_attempt_at_utc is not None
        else created_text
    )
    correlation_dict = dict(entry.correlation) if entry.correlation else {}
    primary_headers_json = json.dumps(dict(entry.primary_headers), sort_keys=True, separators=(",", ":"))
    copy_headers_json = (
        None
        if entry.copy_headers is None
        else json.dumps(dict(entry.copy_headers), sort_keys=True, separators=(",", ":"))
    )
    pending_sign_payload_json = (
        None
        if entry.pending_sign_payload is None
        else json.dumps(dict(entry.pending_sign_payload), sort_keys=True, separators=(",", ":"))
    )

    conn.execute(
        f"""INSERT INTO protocol1_durable_outbox (
            message_id,
            owner_scope,
            team_id,
            kind,
            task_id,
            root_task_id,
            correlation_json,
            primary_subject,
            primary_headers_json,
            primary_frame_text,
            primary_idempotency_key,
            primary_published_at_utc,
            copy_message_id,
            copy_subject,
            copy_headers_json,
            copy_frame_text,
            copy_idempotency_key,
            copy_published_at_utc,
            pending_sign_payload_json,
            status,
            attempt_count,
            next_attempt_at_utc,
            created_at_utc,
            expires_at_utc,
            authority_expires_at_utc,
            effective_expires_at_utc,
            last_error_code,
            last_error,
            last_logged_reason,
            last_logged_at_utc,
            expired_at_utc,
            failure_reported_at_utc,
            report_attempt_count,
            next_report_at_utc,
            updated_at_utc
        ) VALUES (
            {", ".join([p] * 35)}
        )""",
        (
            entry.message_id,
            entry.owner_scope,
            entry.team_id,
            entry.kind,
            entry.task_id,
            entry.root_task_id,
            json.dumps(correlation_dict, sort_keys=True, separators=(",", ":")),
            entry.primary_subject,
            primary_headers_json,
            entry.primary_frame_text,
            entry.primary_idempotency_key,
            None,
            entry.copy_message_id,
            entry.copy_subject,
            copy_headers_json,
            entry.copy_frame_text,
            entry.copy_idempotency_key,
            None,
            pending_sign_payload_json,
            entry.status,
            0,
            next_attempt_text,
            created_text,
            _iso_utc(entry.expires_at_utc),
            _opt_iso(entry.authority_expires_at_utc),
            _iso_utc(entry.effective_expires_at_utc),
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            None,
            created_text,
        ),
    )
    row = conn.execute(
        f"SELECT {_SELECT_COLUMNS} FROM protocol1_durable_outbox WHERE message_id = {p}",
        (entry.message_id,),
    ).fetchone()
    assert row is not None
    return _row_to_entry(row)


class Protocol1DurableOutboxRepository:
    """SQLite and PostgreSQL storage for ``protocol1_durable_outbox``."""

    def __init__(self, settings: StorageSettings) -> None:
        self.settings = settings
        self.dialect = POSTGRES if settings.postgres_dsn else SQLITE
        if not settings.postgres_dsn and not settings.sqlite_path:
            raise ValueError("The protocol 1 durable outbox requires configured storage.")
        ensure_storage_parent_dir(settings.sqlite_path)
        with self._connect() as conn:
            ensure_outbox_table(conn, self.dialect)
            ensure_replay_ledger_table(conn, self.dialect)
            conn.commit()

    def _connect(self) -> Any:
        if self.settings.postgres_dsn:
            return connect_postgres(
                self.settings.postgres_dsn,
                write_lock_key=PROTOCOL1_OUTBOX_WRITE_LOCK_KEY,
            )
        return connect_sqlite(str(self.settings.sqlite_path), row_factory=sqlite3.Row)

    def close(self) -> None:
        """No persistent connection is held open; provided for repository lifecycle symmetry."""

    def _insert_entry_on_conn(self, conn: Any, entry: NewDurableOutboxEntry) -> DurableOutboxEntry:
        return insert_outbox_entry_in_tx(conn, self.dialect, entry)

    def enqueue_in_tx(self, conn: Any, entry: NewDurableOutboxEntry) -> DurableOutboxEntry:
        """Insert ``entry`` into ``protocol1_durable_outbox`` inside the caller's open transaction."""

        return insert_outbox_entry_in_tx(conn, self.dialect, entry)

    def enqueue(
        self,
        entry: NewDurableOutboxEntry,
        *,
        deduplicate_unsent: bool = False,
        deduplicate_published: bool = False,
    ) -> DurableOutboxEntry:
        """Persist a newly signed outbox entry before any publish attempt.

        When ``deduplicate_unsent`` is ``True`` and an unsent entry (``pending`` or
        ``retry_scheduled``) with the same ``(owner_scope, primary_idempotency_key)`` already
        exists, return that existing entry unchanged instead of creating a second row with a
        distinct ``message_id`` (F17 / F26). When ``deduplicate_published`` is also ``True``,
        transactionally deduplicate against ``published`` entries as well (preferring a
        published row over active rows) to eliminate check-then-enqueue races (CON-5).
        """

        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            if deduplicate_unsent or deduplicate_published:
                active_in = _in_placeholders(p, len(_ACTIVE_STATUSES))
                if deduplicate_published:
                    existing = conn.execute(
                        f"""SELECT {_SELECT_COLUMNS}
                            FROM protocol1_durable_outbox
                            WHERE owner_scope = {p}
                              AND primary_idempotency_key = {p}
                              AND status IN ({p}, {active_in})
                              AND kind = {p}
                            ORDER BY CASE WHEN status = {p} THEN 0 ELSE 1 END ASC,
                                     created_at_utc ASC,
                                     message_id ASC
                            LIMIT 1""",
                        (
                            entry.owner_scope,
                            entry.primary_idempotency_key,
                            STATUS_PUBLISHED,
                            *_ACTIVE_STATUSES,
                            entry.kind,
                            STATUS_PUBLISHED,
                        ),
                    ).fetchone()
                else:
                    existing = conn.execute(
                        f"""SELECT {_SELECT_COLUMNS}
                            FROM protocol1_durable_outbox
                            WHERE owner_scope = {p}
                              AND primary_idempotency_key = {p}
                              AND status IN ({active_in})
                            ORDER BY created_at_utc ASC, message_id ASC
                            LIMIT 1""",
                        (
                            entry.owner_scope,
                            entry.primary_idempotency_key,
                            *_ACTIVE_STATUSES,
                        ),
                    ).fetchone()
                if existing is not None:
                    conn.commit()
                    return _row_to_entry(existing)
            stored = self._insert_entry_on_conn(conn, entry)
            conn.commit()
        return stored

    def enqueue_many(
        self,
        entries: Sequence[NewDurableOutboxEntry],
        *,
        deduplicate_unsent: bool = False,
    ) -> list[DurableOutboxEntry]:
        """Atomically persist multiple outbox entries in a single transaction (C07, C34)."""

        if not entries:
            return []
        p = self.dialect.bind
        active_in = _in_placeholders(p, len(_ACTIVE_STATUSES))
        stored: list[DurableOutboxEntry] = []
        with self._connect() as conn:
            conn.begin_write()
            for item in entries:
                if deduplicate_unsent:
                    existing = conn.execute(
                        f"""SELECT {_SELECT_COLUMNS}
                            FROM protocol1_durable_outbox
                            WHERE owner_scope = {p} AND team_id = {p} AND kind = {p}
                              AND primary_idempotency_key = {p}
                              AND status IN ({active_in})
                            ORDER BY created_at_utc ASC, message_id ASC
                            LIMIT 1""",
                        (
                            item.owner_scope,
                            item.team_id,
                            item.kind,
                            item.primary_idempotency_key,
                            *_ACTIVE_STATUSES,
                        ),
                    ).fetchone()
                    if existing is not None:
                        stored.append(_row_to_entry(existing))
                        continue
                stored.append(self._insert_entry_on_conn(conn, item))
            conn.commit()
        return stored

    def enqueue_with_replay(
        self,
        entry: NewDurableOutboxEntry,
        admission: ReplayAdmission,
        *,
        extra_entries: Sequence[NewDurableOutboxEntry] = (),
    ) -> tuple[ReplayStatus, Optional[DurableOutboxEntry]]:
        """Atomically record ``admission`` and persist ``entry`` (plus any ``extra_entries``) in one transaction (C24, C07).

        When ``admission`` is already present as a duplicate or conflict, no outbox row is
        written and ``None`` is returned alongside the ``ReplayStatus`` so a refusal retry
        cannot emit a second ``delivery.refused`` frame.
        """

        stored: Optional[DurableOutboxEntry] = None

        def _apply(conn: Any) -> None:
            nonlocal stored
            stored = self._insert_entry_on_conn(conn, entry)
            for extra_entry in extra_entries:
                self._insert_entry_on_conn(conn, extra_entry)

        with self._connect() as conn:
            conn.begin_write()
            status = admit_once(conn, self.dialect, admission, _apply)
            conn.commit()
        return status, stored

    def get(self, message_id: str) -> Optional[DurableOutboxEntry]:
        """Load one outbox entry by primary ``message_id``, or ``None`` if absent."""

        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM protocol1_durable_outbox WHERE message_id = {p}",
                (message_id,),
            ).fetchone()
        return None if row is None else _row_to_entry(row)

    def find_existing_by_idempotency_key(
        self,
        owner_scope: str,
        *,
        kind: str,
        idempotency_key: str,
    ) -> Optional[DurableOutboxEntry]:
        """Return a published or unsent (``pending``/``retry_scheduled``) entry in one query, preferring published."""

        p = self.dialect.bind
        active_in = _in_placeholders(p, len(_ACTIVE_STATUSES))
        with self._connect() as conn:
            row = conn.execute(
                f"""SELECT {_SELECT_COLUMNS}
                    FROM protocol1_durable_outbox
                    WHERE owner_scope = {p}
                      AND primary_idempotency_key = {p}
                      AND status IN ({p}, {active_in})
                      AND kind = {p}
                    ORDER BY CASE WHEN status = {p} THEN 0 ELSE 1 END ASC,
                             created_at_utc ASC,
                             message_id ASC
                    LIMIT 1""",
                (
                    owner_scope,
                    idempotency_key,
                    STATUS_PUBLISHED,
                    *_ACTIVE_STATUSES,
                    kind,
                    STATUS_PUBLISHED,
                ),
            ).fetchone()
        return None if row is None else _row_to_entry(row)

    def find_published_by_idempotency_key(
        self,
        owner_scope: str,
        *,
        kind: str,
        idempotency_key: str,
    ) -> Optional[DurableOutboxEntry]:
        """Return a previously published entry matching ``(owner_scope, kind, idempotency_key)``, or ``None``."""

        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""SELECT {_SELECT_COLUMNS}
                    FROM protocol1_durable_outbox
                    WHERE owner_scope = {p}
                      AND primary_idempotency_key = {p}
                      AND status = {p}
                      AND kind = {p}
                    ORDER BY created_at_utc DESC, message_id DESC
                    LIMIT 1""",
                (owner_scope, idempotency_key, STATUS_PUBLISHED, kind),
            ).fetchone()
        return None if row is None else _row_to_entry(row)

    def find_active_by_idempotency_key(
        self,
        owner_scope: str,
        *,
        kind: str,
        idempotency_key: str,
    ) -> Optional[DurableOutboxEntry]:
        """Return an unsent (``pending``, ``pending_sign``, or ``retry_scheduled``) entry matching ``(owner_scope, kind, idempotency_key)``."""

        p = self.dialect.bind
        active_in = _in_placeholders(p, len(_ACTIVE_STATUSES))
        with self._connect() as conn:
            row = conn.execute(
                f"""SELECT {_SELECT_COLUMNS}
                    FROM protocol1_durable_outbox
                    WHERE owner_scope = {p}
                      AND primary_idempotency_key = {p}
                      AND status IN ({active_in})
                      AND kind = {p}
                    ORDER BY created_at_utc ASC, message_id ASC
                    LIMIT 1""",
                (owner_scope, idempotency_key, *_ACTIVE_STATUSES, kind),
            ).fetchone()
        return None if row is None else _row_to_entry(row)

    def list_due(
        self,
        owner_scope: str,
        *,
        now_utc: datetime,
        limit: int = 100,
        include_pending_sign: bool = True,
    ) -> list[DurableOutboxEntry]:
        """Return unsent entries for ``owner_scope`` due at or before ``now_utc``, ordered by retry deadline first.

        Drain-only drainers (``identity_provider=None``) pass ``include_pending_sign=False`` so
        unsigned pending-sign entries are skipped cleanly until a host with signing identity runs.
        """

        p = self.dialect.bind
        statuses = _ACTIVE_STATUSES if include_pending_sign else _SIGNED_ACTIVE_STATUSES
        status_in = _in_placeholders(p, len(statuses))
        now_text = _iso_utc(now_utc)
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS}
                    FROM protocol1_durable_outbox
                    WHERE owner_scope = {p}
                      AND status IN ({status_in})
                      AND next_attempt_at_utc <= {p}
                    ORDER BY next_attempt_at_utc ASC, created_at_utc ASC, message_id ASC
                    LIMIT {p}""",
                (owner_scope, *statuses, now_text, max(1, int(limit))),
            ).fetchall()
        return [_row_to_entry(row) for row in rows]

    def list_unreported_expired(
        self,
        owner_scope: str,
        *,
        now_utc: Optional[datetime] = None,
        limit: int = 100,
    ) -> list[DurableOutboxEntry]:
        """Return expired entries for ``owner_scope`` whose expiry report is due (at or before ``now_utc``)."""

        p = self.dialect.bind
        if now_utc is None:
            sql = f"""SELECT {_SELECT_COLUMNS}
                    FROM protocol1_durable_outbox
                    WHERE owner_scope = {p}
                      AND status = {p}
                      AND failure_reported_at_utc IS NULL
                    ORDER BY COALESCE(next_report_at_utc, expired_at_utc) ASC, message_id ASC
                    LIMIT {p}"""
            params: tuple[Any, ...] = (owner_scope, STATUS_EXPIRED, max(1, int(limit)))
        else:
            now_text = _iso_utc(now_utc)
            sql = f"""SELECT {_SELECT_COLUMNS}
                    FROM protocol1_durable_outbox
                    WHERE owner_scope = {p}
                      AND status = {p}
                      AND failure_reported_at_utc IS NULL
                      AND (next_report_at_utc IS NULL OR next_report_at_utc <= {p})
                    ORDER BY COALESCE(next_report_at_utc, expired_at_utc) ASC, message_id ASC
                    LIMIT {p}"""
            params = (owner_scope, STATUS_EXPIRED, now_text, max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_entry(row) for row in rows]

    def count_pending(self, owner_scope: str) -> int:
        """How many unsent entries remain for ``owner_scope``."""

        return self.pending_backlog(owner_scope).pending_count

    def pending_backlog(self, owner_scope: str) -> OutboxBacklog:
        """Count unsent entries and the oldest unsent ``created_at_utc`` for ``owner_scope`` (C16)."""

        p = self.dialect.bind
        active_in = _in_placeholders(p, len(_ACTIVE_STATUSES))
        with self._connect() as conn:
            row = conn.execute(
                f"""SELECT COUNT(*) AS cnt, MIN(created_at_utc) AS oldest_created_at_utc
                    FROM protocol1_durable_outbox
                    WHERE owner_scope = {p} AND status IN ({active_in})""",
                (owner_scope, *_ACTIVE_STATUSES),
            ).fetchone()
        if row is None:
            return OutboxBacklog(pending_count=0, oldest_created_at_utc=None)
        return OutboxBacklog(
            pending_count=int(row["cnt"] or 0),
            oldest_created_at_utc=_opt_parse_utc(row["oldest_created_at_utc"]),
        )

    def list_active_for_task(
        self,
        owner_scope: str,
        task_id: str,
        *,
        limit: int = 100,
    ) -> list[DurableOutboxEntry]:
        """Return active unsent outbox entries (``pending`` and ``pending_sign``) for ``task_id``."""

        p = self.dialect.bind
        active_in = _in_placeholders(p, len(_ACTIVE_STATUSES))
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS}
                    FROM protocol1_durable_outbox
                    WHERE owner_scope = {p}
                      AND task_id = {p}
                      AND status IN ({active_in})
                    ORDER BY created_at_utc ASC
                    LIMIT {p}""",
                (owner_scope, task_id, *_ACTIVE_STATUSES, max(1, int(limit))),
            ).fetchall()
        return [_row_to_entry(row) for row in rows]

    def finalize_pending_sign(
        self,
        message_id: str,
        *,
        primary_subject: str,
        primary_headers: Mapping[str, str],
        primary_frame_text: str,
        primary_idempotency_key: str,
        expires_at_utc: datetime,
        effective_expires_at_utc: datetime,
        signed_at_utc: datetime,
        copy_message_id: Optional[str] = None,
        copy_subject: Optional[str] = None,
        copy_headers: Optional[Mapping[str, str]] = None,
        copy_frame_text: Optional[str] = None,
        copy_idempotency_key: Optional[str] = None,
    ) -> Optional[DurableOutboxEntry]:
        """Atomically persist signed primary + optional copy frames for a ``pending_sign`` row (Lead ruling C01).

        Transitions ``status`` from ``pending_sign`` to ``pending`` and clears
        ``pending_sign_payload_json`` inside one write transaction BEFORE any publish attempt.
        Because ``WHERE status = 'pending_sign'`` guards the update, an already-signed entry is
        never overwritten or re-signed.
        """

        copy_fields = (copy_message_id, copy_subject, copy_headers, copy_frame_text, copy_idempotency_key)
        if any(field is not None for field in copy_fields) and not all(field is not None for field in copy_fields):
            raise ValueError("Copy frame fields must all be provided together or all omitted.")

        p = self.dialect.bind
        ts = _iso_utc(signed_at_utc)
        primary_headers_json = json.dumps(dict(primary_headers), sort_keys=True, separators=(",", ":"))
        copy_headers_json = (
            None
            if copy_headers is None
            else json.dumps(dict(copy_headers), sort_keys=True, separators=(",", ":"))
        )
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""UPDATE protocol1_durable_outbox
                    SET primary_subject = {p},
                        primary_headers_json = {p},
                        primary_frame_text = {p},
                        primary_idempotency_key = {p},
                        copy_message_id = {p},
                        copy_subject = {p},
                        copy_headers_json = {p},
                        copy_frame_text = {p},
                        copy_idempotency_key = {p},
                        pending_sign_payload_json = NULL,
                        status = {p},
                        expires_at_utc = {p},
                        effective_expires_at_utc = {p},
                        next_attempt_at_utc = {p},
                        last_error_code = NULL,
                        last_error = NULL,
                        updated_at_utc = {p}
                    WHERE message_id = {p}
                      AND status = {p}""",
                (
                    primary_subject,
                    primary_headers_json,
                    primary_frame_text,
                    primary_idempotency_key,
                    copy_message_id,
                    copy_subject,
                    copy_headers_json,
                    copy_frame_text,
                    copy_idempotency_key,
                    STATUS_PENDING,
                    _iso_utc(expires_at_utc),
                    _iso_utc(effective_expires_at_utc),
                    ts,
                    ts,
                    message_id,
                    STATUS_PENDING_SIGN,
                ),
            )
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM protocol1_durable_outbox WHERE message_id = {p}",
                (message_id,),
            ).fetchone()
            conn.commit()
        return None if row is None else _row_to_entry(row)

    def wake_pending_sign(self, owner_scope: str, *, now_utc: datetime) -> int:
        """Make all ``pending_sign`` rows for ``owner_scope`` immediately due after cert/session renewal."""

        p = self.dialect.bind
        ts = _iso_utc(now_utc)
        with self._connect() as conn:
            conn.begin_write()
            cursor = conn.execute(
                f"""UPDATE protocol1_durable_outbox
                    SET next_attempt_at_utc = {p},
                        updated_at_utc = {p}
                    WHERE owner_scope = {p}
                      AND status = {p}
                      AND next_attempt_at_utc > {p}""",
                (ts, ts, owner_scope, STATUS_PENDING_SIGN, ts),
            )
            conn.commit()
        return int(cursor.rowcount or 0)

    def mark_copy_published(self, message_id: str, *, published_at_utc: datetime) -> Optional[DurableOutboxEntry]:
        """Record that the durable copy frame was acknowledged by JetStream (before primary publish)."""

        p = self.dialect.bind
        signed_in = _in_placeholders(p, len(_SIGNED_ACTIVE_STATUSES))
        ts = _iso_utc(published_at_utc)
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""UPDATE protocol1_durable_outbox
                    SET copy_published_at_utc = COALESCE(copy_published_at_utc, {p}),
                        updated_at_utc = {p}
                    WHERE message_id = {p}
                      AND copy_message_id IS NOT NULL
                      AND status IN ({signed_in})""",
                (ts, ts, message_id, *_SIGNED_ACTIVE_STATUSES),
            )
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM protocol1_durable_outbox WHERE message_id = {p}",
                (message_id,),
            ).fetchone()
            conn.commit()
        return None if row is None else _row_to_entry(row)

    def mark_published(self, message_id: str, *, published_at_utc: datetime) -> Optional[DurableOutboxEntry]:
        """Record that the primary frame was acknowledged by JetStream."""

        p = self.dialect.bind
        signed_in = _in_placeholders(p, len(_SIGNED_ACTIVE_STATUSES))
        ts = _iso_utc(published_at_utc)
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""UPDATE protocol1_durable_outbox
                    SET primary_published_at_utc = {p},
                        status = {p},
                        last_error_code = NULL,
                        last_error = NULL,
                        updated_at_utc = {p}
                    WHERE message_id = {p}
                      AND status IN ({signed_in})""",
                (ts, STATUS_PUBLISHED, ts, message_id, *_SIGNED_ACTIVE_STATUSES),
            )
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM protocol1_durable_outbox WHERE message_id = {p}",
                (message_id,),
            ).fetchone()
            conn.commit()
        return None if row is None else _row_to_entry(row)

    def schedule_retry(
        self,
        message_id: str,
        *,
        attempt_count: int,
        next_attempt_at_utc: datetime,
        error_code: str,
        error_message: str,
        logged_reason: Optional[str],
        updated_at_utc: datetime,
        last_logged_at_utc: Optional[datetime] = None,
        keep_pending_sign: bool = False,
    ) -> Optional[DurableOutboxEntry]:
        """Mark an active entry ``retry_scheduled`` (or keep ``pending_sign``) with the next backoff deadline."""

        p = self.dialect.bind
        target_status = STATUS_PENDING_SIGN if keep_pending_sign else STATUS_RETRY_SCHEDULED
        match_statuses: tuple[OutboxStatus, ...] = (
            (STATUS_PENDING_SIGN,) if keep_pending_sign else _SIGNED_ACTIVE_STATUSES
        )
        match_in = _in_placeholders(p, len(match_statuses))
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""UPDATE protocol1_durable_outbox
                    SET status = {p},
                        attempt_count = {p},
                        next_attempt_at_utc = {p},
                        last_error_code = {p},
                        last_error = {p},
                        last_logged_reason = {p},
                        last_logged_at_utc = {p},
                        updated_at_utc = {p}
                    WHERE message_id = {p}
                      AND status IN ({match_in})""",
                (
                    target_status,
                    int(attempt_count),
                    _iso_utc(next_attempt_at_utc),
                    error_code,
                    error_message[:500],
                    logged_reason,
                    _opt_iso(last_logged_at_utc),
                    _iso_utc(updated_at_utc),
                    message_id,
                    *match_statuses,
                ),
            )
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM protocol1_durable_outbox WHERE message_id = {p}",
                (message_id,),
            ).fetchone()
            conn.commit()
        return None if row is None else _row_to_entry(row)

    def schedule_report_retry(
        self,
        message_id: str,
        *,
        report_attempt_count: int,
        next_report_at_utc: datetime,
        error_message: str,
        updated_at_utc: datetime,
    ) -> Optional[DurableOutboxEntry]:
        """Record a failed expiry-report attempt and its next backoff deadline (C15)."""

        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""UPDATE protocol1_durable_outbox
                    SET report_attempt_count = {p},
                        next_report_at_utc = {p},
                        last_error = {p},
                        updated_at_utc = {p}
                    WHERE message_id = {p}
                      AND status = {p}
                      AND failure_reported_at_utc IS NULL""",
                (
                    int(report_attempt_count),
                    _iso_utc(next_report_at_utc),
                    error_message[:500],
                    _iso_utc(updated_at_utc),
                    message_id,
                    STATUS_EXPIRED,
                ),
            )
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM protocol1_durable_outbox WHERE message_id = {p}",
                (message_id,),
            ).fetchone()
            conn.commit()
        return None if row is None else _row_to_entry(row)

    def mark_expired(
        self,
        message_id: str,
        *,
        expired_at_utc: datetime,
        reason: str,
        error_code: str = "expired",
    ) -> Optional[DurableOutboxEntry]:
        """Mark an active entry ``expired`` without re-signing; caller reports failure afterwards."""

        p = self.dialect.bind
        active_in = _in_placeholders(p, len(_ACTIVE_STATUSES))
        ts = _iso_utc(expired_at_utc)
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""UPDATE protocol1_durable_outbox
                    SET status = {p},
                        last_error_code = {p},
                        last_error = {p},
                        expired_at_utc = {p},
                        updated_at_utc = {p}
                    WHERE message_id = {p}
                      AND status IN ({active_in})""",
                (
                    STATUS_EXPIRED,
                    error_code,
                    reason[:500],
                    ts,
                    ts,
                    message_id,
                    *_ACTIVE_STATUSES,
                ),
            )
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM protocol1_durable_outbox WHERE message_id = {p}",
                (message_id,),
            ).fetchone()
            conn.commit()
        return None if row is None else _row_to_entry(row)

    def mark_failure_reported(
        self,
        message_id: str,
        *,
        reported_at_utc: datetime,
    ) -> Optional[DurableOutboxEntry]:
        """Record that an expired entry's failure callback succeeded."""

        p = self.dialect.bind
        ts = _iso_utc(reported_at_utc)
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""UPDATE protocol1_durable_outbox
                    SET failure_reported_at_utc = COALESCE(failure_reported_at_utc, {p}),
                        updated_at_utc = {p}
                    WHERE message_id = {p}
                      AND status = {p}""",
                (ts, ts, message_id, STATUS_EXPIRED),
            )
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM protocol1_durable_outbox WHERE message_id = {p}",
                (message_id,),
            ).fetchone()
            conn.commit()
        return None if row is None else _row_to_entry(row)

    def list_pending_owner_scopes(
        self,
        scope_prefix: str,
        *,
        limit: int = 100,
        include_pending_sign: bool = True,
    ) -> list[str]:
        """Return distinct ``owner_scope`` values starting with ``scope_prefix`` that still have unsent or unreported-expired entries."""

        p = self.dialect.bind
        statuses = _ACTIVE_STATUSES if include_pending_sign else _SIGNED_ACTIVE_STATUSES
        status_in = _in_placeholders(p, len(statuses))
        escaped = scope_prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"{escaped}%"
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT DISTINCT owner_scope
                    FROM protocol1_durable_outbox
                    WHERE owner_scope LIKE {p} ESCAPE '\\'
                      AND (
                          status IN ({status_in})
                          OR (status = {p} AND failure_reported_at_utc IS NULL)
                      )
                    ORDER BY owner_scope ASC
                    LIMIT {p}""",
                (pattern, *statuses, STATUS_EXPIRED, max(1, int(limit))),
            ).fetchall()
        return [str(row["owner_scope"]) for row in rows]

    def cancel_unsent_for_task(
        self,
        owner_scope: str,
        *,
        team_id: str,
        kind: str,
        task_id: str,
    ) -> int:
        """Delete unsent outbox rows for ``(owner_scope, team_id, kind, task_id)`` (F12).

        Used when a confirmation-timeout handback supersedes a backed-off ``task.claimed``
        entry so the stale claim cannot be published after the task has been dropped.
        """

        p = self.dialect.bind
        active_in = _in_placeholders(p, len(_ACTIVE_STATUSES))
        with self._connect() as conn:
            conn.begin_write()
            cursor = conn.execute(
                f"""DELETE FROM protocol1_durable_outbox
                    WHERE owner_scope = {p}
                      AND team_id = {p}
                      AND kind = {p}
                      AND task_id = {p}
                      AND status IN ({active_in})""",
                (owner_scope, team_id, kind, task_id, *_ACTIVE_STATUSES),
            )
            conn.commit()
        return int(cursor.rowcount or 0)

    def prune_completed(self, *, older_than_utc: datetime) -> int:
        """Delete published entries and reported expired entries last updated before ``older_than_utc``."""

        p = self.dialect.bind
        cutoff = _iso_utc(older_than_utc)
        with self._connect() as conn:
            conn.begin_write()
            cursor = conn.execute(
                f"""DELETE FROM protocol1_durable_outbox
                    WHERE updated_at_utc < {p}
                      AND (
                          status = {p}
                          OR (status = {p} AND failure_reported_at_utc IS NOT NULL)
                      )""",
                (cutoff, STATUS_PUBLISHED, STATUS_EXPIRED),
            )
            deleted = int(cursor.rowcount or 0)
            conn.commit()
        return deleted

    def save_pending_unsigned_receipt(
        self,
        owner_scope: str,
        receipt_id: str,
        payload: Mapping[str, Any],
        *,
        now_utc: datetime,
    ) -> None:
        """Persist an unsigned ``delivery.receipt`` dispatch owed before the host joins (C26)."""

        p = self.dialect.bind
        encoded = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"))
        created_text = _iso_utc(now_utc)
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""INSERT INTO protocol1_pending_unsigned_receipts (
                        owner_scope, receipt_id, payload_json, created_at_utc
                    ) VALUES ({p}, {p}, {p}, {p})
                    ON CONFLICT (owner_scope, receipt_id) DO NOTHING""",
                (owner_scope, receipt_id, encoded, created_text),
            )
            conn.commit()

    def list_pending_unsigned_receipts(
        self,
        owner_scope: str,
        *,
        limit: int = 100,
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return unsigned ``delivery.receipt`` dispatches waiting for host join (C26)."""

        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT receipt_id, payload_json
                    FROM protocol1_pending_unsigned_receipts
                    WHERE owner_scope = {p}
                    ORDER BY created_at_utc ASC, receipt_id ASC
                    LIMIT {p}""",
                (owner_scope, max(1, int(limit))),
            ).fetchall()
        out: list[tuple[str, dict[str, Any]]] = []
        for row in rows:
            decoded = json.loads(str(row["payload_json"]))
            if isinstance(decoded, dict):
                out.append((str(row["receipt_id"]), decoded))
        return out

    def delete_pending_unsigned_receipt(self, owner_scope: str, receipt_id: str) -> None:
        """Remove one unsigned ``delivery.receipt`` dispatch once signed and enqueued (C26)."""

        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""DELETE FROM protocol1_pending_unsigned_receipts
                    WHERE owner_scope = {p} AND receipt_id = {p}""",
                (owner_scope, receipt_id),
            )
            conn.commit()


__all__ = [
    "DurableOutboxEntry",
    "NewDurableOutboxEntry",
    "OutboxBacklog",
    "OutboxStatus",
    "Protocol1DurableOutboxRepository",
    "STATUS_EXPIRED",
    "STATUS_PENDING",
    "STATUS_PENDING_SIGN",
    "STATUS_PUBLISHED",
    "STATUS_RETRY_SCHEDULED",
]
