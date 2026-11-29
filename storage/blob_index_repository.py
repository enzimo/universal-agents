"""Persistent SQLite and PostgreSQL index of protocol 1 ``UA1_BLOBS`` owners and pending deletes.

The team services own deletion for their team's objects in ``OBJ_UA1_BLOBS``
(``contracts/messages/v1/README.md`` "Blobs"). Because NATS object headers record only
the first writer, two requests or agents in the same team can share the same
``{team}~{sha256}`` bytes. This repository keeps every active owner of each blob and
durably queues pending deletes inside the same database transaction as removing the last
owner, so:

- a blob is deleted only when no owner remains (either its last owner's retention window
  expires, or its last owning person departs);
- crash recovery across restarts retries every pending delete before ``svc.team`` starts
  serving new ``blobs.register`` calls (C01);
- recording ``target_nuid`` on a pending delete lets retries and concurrent registrations
  purge the exact departed/deleted chunk subject without touching newer live metadata
  uploaded under a fresh ``nuid``.

Both SQLite (``BEGIN IMMEDIATE``) and PostgreSQL (``BLOB_INDEX_WRITE_LOCK_KEY``
transaction advisory lock) serialize writes identically through ``conn.begin_write()``.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from storage.config import StorageSettings
from storage.postgres_connection import (
    BLOB_INDEX_WRITE_LOCK_KEY,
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
from storage.sql_dialect import POSTGRES, SQLITE
from storage.sqlite_connection import connect_sqlite

BlobOwnerKind = Literal["request", "agent"]
PendingDeleteReason = Literal["expired", "person_departed"]
AllowedRequestHolderRole = Literal["lead", "any_agent"]
RequestTaskEndOutcome = Literal["updated", "unmapped", "unauthorized", "duplicate", "conflict"]

_VALID_OWNER_KINDS = frozenset({"request", "agent"})
_VALID_DELETE_REASONS = frozenset({"expired", "person_departed"})
_VALID_HOLDER_ROLES = frozenset({"lead", "any_agent"})


class BlobSizeMismatch(ValueError):
    """Raised when registering an owner with a byte size conflicting with indexed owners."""


class BlobOwnerConflict(ValueError):
    """Raised when reusing an existing owner key with a conflicting person reference."""


@dataclass(frozen=True)
class BlobOwnerRecord:
    """One active owner row in ``protocol1_blob_owners``."""

    team_id: str
    sha256: str
    owner_kind: BlobOwnerKind
    owner_id: str
    person_ref: Optional[str]
    size_bytes: int
    registered_at_utc: datetime
    expires_at_utc: datetime


@dataclass(frozen=True)
class PendingBlobDelete:
    """One durable pending NATS delete in ``protocol1_blob_pending_deletes``."""

    team_id: str
    sha256: str
    target_nuid: Optional[str]
    requested_at_utc: datetime
    reason: str
    person_ref: Optional[str] = None


@dataclass(frozen=True)
class PersonOwnerRemoval:
    """Outcome of atomically removing one departed person's blob ownership rows."""

    owners_removed: int
    unowned_sha256s: tuple[str, ...]
    kept_sha256s: tuple[str, ...]


@dataclass(frozen=True)
class RequestTaskEndResult:
    """Outcome of atomically ending a root task's blob retention mapping (C37)."""

    outcome: RequestTaskEndOutcome
    replay_status: ReplayStatus
    request_id: Optional[str] = None
    owners_updated: int = 0


def _iso_utc(moment: datetime) -> str:
    """Fixed-width UTC ISO-8601 timestamp so SQL string comparisons match chronological order."""

    utc = moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)
    return utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_utc(raw: str) -> datetime:
    return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).astimezone(timezone.utc)


def _row_to_owner(row: Any) -> BlobOwnerRecord:
    return BlobOwnerRecord(
        team_id=str(row["team_id"]),
        sha256=str(row["sha256"]),
        owner_kind=row["owner_kind"],
        owner_id=str(row["owner_id"]),
        person_ref=None if row["person_ref"] is None else str(row["person_ref"]),
        size_bytes=int(row["size_bytes"]),
        registered_at_utc=_parse_utc(row["registered_at_utc"]),
        expires_at_utc=_parse_utc(row["expires_at_utc"]),
    )


def _row_to_pending(row: Any) -> PendingBlobDelete:
    return PendingBlobDelete(
        team_id=str(row["team_id"]),
        sha256=str(row["sha256"]),
        target_nuid=None if row["target_nuid"] is None else str(row["target_nuid"]),
        requested_at_utc=_parse_utc(row["requested_at_utc"]),
        reason=str(row["reason"]),
        person_ref=None if row["person_ref"] is None else str(row["person_ref"]),
    )


class BlobIndexRepository:
    """SQLite and PostgreSQL storage for ``protocol1_blob_owners`` and ``protocol1_blob_pending_deletes``."""

    def __init__(self, settings: StorageSettings) -> None:
        self.settings = settings
        self.dialect = POSTGRES if settings.postgres_dsn else SQLITE
        if not settings.postgres_dsn and not settings.sqlite_path:
            raise ValueError("The blob index requires configured storage.")
        ensure_storage_parent_dir(settings.sqlite_path)
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            conn.execute(
                """CREATE TABLE IF NOT EXISTS protocol1_blob_owners (
                team_id TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                owner_kind TEXT NOT NULL,
                owner_id TEXT NOT NULL,
                person_ref TEXT,
                size_bytes BIGINT NOT NULL,
                registered_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL,
                PRIMARY KEY (team_id, sha256, owner_kind, owner_id)
            )"""
            )
            conn.execute(
                """CREATE INDEX IF NOT EXISTS idx_protocol1_blob_owners_expires
                ON protocol1_blob_owners(team_id, expires_at_utc)"""
            )
            conn.execute(
                """CREATE INDEX IF NOT EXISTS idx_protocol1_blob_owners_person
                ON protocol1_blob_owners(team_id, person_ref)"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS protocol1_blob_pending_deletes (
                team_id TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                target_nuid TEXT,
                requested_at_utc TEXT NOT NULL,
                reason TEXT NOT NULL,
                person_ref TEXT,
                PRIMARY KEY (team_id, sha256)
            )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS protocol1_blob_request_tasks (
                team_id TEXT NOT NULL,
                root_task_id TEXT NOT NULL,
                request_id TEXT NOT NULL,
                allowed_holder_role TEXT NOT NULL DEFAULT 'lead',
                recorded_at_utc TEXT NOT NULL,
                PRIMARY KEY (team_id, root_task_id)
            )"""
            )
            conn.execute(
                """CREATE INDEX IF NOT EXISTS idx_protocol1_blob_request_tasks_recorded
                ON protocol1_blob_request_tasks(team_id, recorded_at_utc)"""
            )
            ensure_replay_ledger_table(conn, self.dialect)
            conn.commit()

    def _connect(self) -> Any:
        if self.settings.postgres_dsn:
            return connect_postgres(self.settings.postgres_dsn, write_lock_key=BLOB_INDEX_WRITE_LOCK_KEY)
        return connect_sqlite(str(self.settings.sqlite_path), row_factory=sqlite3.Row)

    def shares_storage(self, other: StorageSettings) -> bool:
        """Whether this repository and ``other`` point to the same SQLite or PostgreSQL store."""

        mine = self.settings
        if mine.postgres_dsn or other.postgres_dsn:
            return bool(mine.postgres_dsn and other.postgres_dsn and mine.postgres_dsn == other.postgres_dsn)
        if not mine.sqlite_path or not other.sqlite_path:
            return False
        return Path(mine.sqlite_path).resolve() == Path(other.sqlite_path).resolve()

    def close(self) -> None:
        """No persistent connection is held open; provided for OperationFamily.close symmetry."""

    def register_owner(
        self,
        *,
        team_id: str,
        sha256: str,
        owner_kind: BlobOwnerKind,
        owner_id: str,
        person_ref: Optional[str],
        size_bytes: int,
        registered_at_utc: datetime,
        expires_at_utc: datetime,
        clear_pending_delete: bool = True,
    ) -> BlobOwnerRecord:
        """Upsert one owner row (keeping the later expiry) and optionally clear pending delete atomically."""

        if owner_kind not in _VALID_OWNER_KINDS:
            raise ValueError(f"invalid blob owner_kind: {owner_kind!r}")
        if owner_kind == "request" and person_ref is None:
            raise ValueError("request blob owners must carry person_ref")
        if owner_kind == "agent" and person_ref is not None:
            raise ValueError("system agent blob owners cannot carry person_ref")
        if size_bytes < 0:
            raise ValueError(f"size_bytes must be non-negative, got {size_bytes}")

        p = self.dialect.bind
        reg_text = _iso_utc(registered_at_utc)
        exp_text = _iso_utc(expires_at_utc)

        with self._connect() as conn:
            conn.begin_write()
            existing_size = conn.execute(
                f"SELECT size_bytes FROM protocol1_blob_owners WHERE team_id = {p} AND sha256 = {p} LIMIT 1",
                (team_id, sha256),
            ).fetchone()
            if existing_size is not None and int(existing_size["size_bytes"]) != size_bytes:
                raise BlobSizeMismatch(
                    f"Blob {team_id}~{sha256} is indexed with size {existing_size['size_bytes']}, not {size_bytes}."
                )
            existing_owner = conn.execute(
                f"""SELECT person_ref FROM protocol1_blob_owners
                    WHERE team_id = {p} AND sha256 = {p} AND owner_kind = {p} AND owner_id = {p}""",
                (team_id, sha256, owner_kind, owner_id),
            ).fetchone()
            if (
                existing_owner is not None
                and existing_owner["person_ref"] is not None
                and person_ref is not None
                and str(existing_owner["person_ref"]) != person_ref
            ):
                raise BlobOwnerConflict(
                    f"Blob owner ({owner_kind}, {owner_id}) for {team_id}~{sha256} already belongs to another person."
                )
            conn.execute(
                f"""INSERT INTO protocol1_blob_owners (
                    team_id, sha256, owner_kind, owner_id, person_ref, size_bytes, registered_at_utc, expires_at_utc
                ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT(team_id, sha256, owner_kind, owner_id) DO UPDATE SET
                    person_ref = COALESCE(protocol1_blob_owners.person_ref, excluded.person_ref),
                    expires_at_utc = CASE
                        WHEN excluded.expires_at_utc > protocol1_blob_owners.expires_at_utc
                        THEN excluded.expires_at_utc
                        ELSE protocol1_blob_owners.expires_at_utc
                    END""",
                (team_id, sha256, owner_kind, owner_id, person_ref, size_bytes, reg_text, exp_text),
            )
            if clear_pending_delete:
                conn.execute(
                    f"DELETE FROM protocol1_blob_pending_deletes WHERE team_id = {p} AND sha256 = {p}",
                    (team_id, sha256),
                )
            row = conn.execute(
                f"""SELECT team_id, sha256, owner_kind, owner_id, person_ref, size_bytes,
                           registered_at_utc, expires_at_utc
                    FROM protocol1_blob_owners
                    WHERE team_id = {p} AND sha256 = {p} AND owner_kind = {p} AND owner_id = {p}""",
                (team_id, sha256, owner_kind, owner_id),
            ).fetchone()
            conn.commit()
        assert row is not None
        return _row_to_owner(row)

    def _update_request_expiry_in_tx(
        self,
        conn: Any,
        team_id: str,
        request_id: str,
        expires_at_utc: datetime,
    ) -> int:
        p = self.dialect.bind
        cursor = conn.execute(
            f"""UPDATE protocol1_blob_owners
                SET expires_at_utc = {p}
                WHERE team_id = {p} AND owner_kind = 'request' AND owner_id = {p}""",
            (_iso_utc(expires_at_utc), team_id, request_id),
        )
        return int(cursor.rowcount or 0)

    def set_request_expiry(
        self,
        team_id: str,
        request_id: str,
        expires_at_utc: datetime,
    ) -> int:
        """Update ``expires_at_utc`` for every blob owner row belonging to ``request_id`` (A5)."""

        clean_request = str(request_id or "").strip()
        if not clean_request:
            return 0
        with self._connect() as conn:
            conn.begin_write()
            updated = self._update_request_expiry_in_tx(conn, team_id, clean_request, expires_at_utc)
            conn.commit()
            return updated

    def record_request_task(
        self,
        team_id: str,
        *,
        root_task_id: str,
        request_id: str,
        recorded_at_utc: datetime,
        allowed_holder_role: AllowedRequestHolderRole = "lead",
        replay_admission: Optional[ReplayAdmission] = None,
    ) -> ReplayStatus:
        """Persist ``root_task_id -> (request_id, allowed_holder_role)`` atomically with optional replay (C37)."""

        if allowed_holder_role not in _VALID_HOLDER_ROLES:
            raise ValueError(f"invalid allowed_holder_role: {allowed_holder_role!r}")
        clean_task = str(root_task_id or "").strip()
        clean_req = str(request_id or "").strip()
        p = self.dialect.bind

        def _apply(conn: Any) -> None:
            if not clean_task or not clean_req:
                return
            conn.execute(
                f"""INSERT INTO protocol1_blob_request_tasks (
                    team_id, root_task_id, request_id, allowed_holder_role, recorded_at_utc
                ) VALUES ({p}, {p}, {p}, {p}, {p})
                ON CONFLICT(team_id, root_task_id) DO UPDATE SET
                    request_id = excluded.request_id,
                    allowed_holder_role = excluded.allowed_holder_role,
                    recorded_at_utc = excluded.recorded_at_utc""",
                (team_id, clean_task, clean_req, allowed_holder_role, _iso_utc(recorded_at_utc)),
            )

        with self._connect() as conn:
            conn.begin_write()
            if replay_admission is not None:
                status = admit_once(conn, self.dialect, replay_admission, _apply)
                if status is ReplayStatus.NEW:
                    conn.commit()
                else:
                    conn.rollback()
                return status
            _apply(conn)
            conn.commit()
            return ReplayStatus.NEW

    def has_request_task(self, team_id: str, root_task_id: str) -> bool:
        """Whether a root-task-to-request mapping row currently exists for ``(team_id, root_task_id)``."""

        clean_task = str(root_task_id or "").strip()
        if not clean_task:
            return False
        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""SELECT 1 FROM protocol1_blob_request_tasks
                    WHERE team_id = {p} AND root_task_id = {p} LIMIT 1""",
                (team_id, clean_task),
            ).fetchone()
        return row is not None

    @staticmethod
    def _sender_authorized_for_holder_role(
        allowed_holder_role: str,
        *,
        sender_is_lead: bool,
        sender_is_team_services: bool,
        sender_is_agent: bool,
    ) -> bool:
        if sender_is_team_services:
            return True
        if allowed_holder_role == "lead":
            return sender_is_lead
        if allowed_holder_role == "any_agent":
            return sender_is_agent
        return False

    def end_request_for_task(
        self,
        team_id: str,
        *,
        root_task_id: str,
        expires_at_utc: datetime,
        sender_is_lead: bool,
        sender_is_team_services: bool,
        sender_is_agent: bool,
        replay_admission: Optional[ReplayAdmission] = None,
    ) -> RequestTaskEndResult:
        """Atomically look up mapping, verify sender role, update expiry, delete mapping, and record replay (C37)."""

        clean_task = str(root_task_id or "").strip()
        p = self.dialect.bind
        outcome: RequestTaskEndOutcome = "unmapped"
        matched_request_id: Optional[str] = None
        owners_updated = 0

        def _apply(conn: Any) -> None:
            nonlocal outcome, matched_request_id, owners_updated
            if not clean_task:
                return
            row = conn.execute(
                f"""SELECT request_id, allowed_holder_role FROM protocol1_blob_request_tasks
                    WHERE team_id = {p} AND root_task_id = {p}""",
                (team_id, clean_task),
            ).fetchone()
            if row is None:
                outcome = "unmapped"
                return
            req_id = str(row["request_id"])
            allowed_role = str(row["allowed_holder_role"])
            if not self._sender_authorized_for_holder_role(
                allowed_role,
                sender_is_lead=sender_is_lead,
                sender_is_team_services=sender_is_team_services,
                sender_is_agent=sender_is_agent,
            ):
                outcome = "unauthorized"
                matched_request_id = req_id
                return
            owners_updated = self._update_request_expiry_in_tx(conn, team_id, req_id, expires_at_utc)
            conn.execute(
                f"""DELETE FROM protocol1_blob_request_tasks
                    WHERE team_id = {p} AND root_task_id = {p}""",
                (team_id, clean_task),
            )
            matched_request_id = req_id
            outcome = "updated"

        with self._connect() as conn:
            conn.begin_write()
            if replay_admission is not None:
                status = admit_once(conn, self.dialect, replay_admission, _apply)
                if status is ReplayStatus.NEW:
                    conn.commit()
                    return RequestTaskEndResult(
                        outcome=outcome,
                        replay_status=status,
                        request_id=matched_request_id,
                        owners_updated=owners_updated,
                    )
                conn.rollback()
                return RequestTaskEndResult(
                    outcome="duplicate" if status is ReplayStatus.DUPLICATE else "conflict",
                    replay_status=status,
                )
            _apply(conn)
            conn.commit()
            return RequestTaskEndResult(
                outcome=outcome,
                replay_status=ReplayStatus.NEW,
                request_id=matched_request_id,
                owners_updated=owners_updated,
            )

    def prune_expired_request_tasks(self, team_id: str, before_utc: datetime) -> int:
        """Delete stale root-task mappings older than ``before_utc`` with no remaining request owners (C37)."""

        p = self.dialect.bind
        cutoff_text = _iso_utc(before_utc)
        with self._connect() as conn:
            conn.begin_write()
            cursor = conn.execute(
                f"""DELETE FROM protocol1_blob_request_tasks
                    WHERE team_id = {p}
                      AND recorded_at_utc <= {p}
                      AND NOT EXISTS (
                          SELECT 1 FROM protocol1_blob_owners
                          WHERE team_id = protocol1_blob_request_tasks.team_id
                            AND owner_kind = 'request'
                            AND owner_id = protocol1_blob_request_tasks.request_id
                      )""",
                (team_id, cutoff_text),
            )
            conn.commit()
            return int(cursor.rowcount or 0)

    def has_owners(self, team_id: str, sha256: str) -> bool:
        """Whether at least one owner row remains for ``(team_id, sha256)``."""

        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT 1 FROM protocol1_blob_owners WHERE team_id = {p} AND sha256 = {p} LIMIT 1",
                (team_id, sha256),
            ).fetchone()
        return row is not None

    def list_owners(self, team_id: str, sha256: str) -> tuple[BlobOwnerRecord, ...]:
        """All active owner rows for ``(team_id, sha256)`` ordered deterministically."""

        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT team_id, sha256, owner_kind, owner_id, person_ref, size_bytes,
                           registered_at_utc, expires_at_utc
                    FROM protocol1_blob_owners
                    WHERE team_id = {p} AND sha256 = {p}
                    ORDER BY owner_kind, owner_id""",
                (team_id, sha256),
            ).fetchall()
        return tuple(_row_to_owner(row) for row in rows)

    def list_indexed_person_refs(self, team_id: str) -> tuple[str, ...]:
        """All distinct ``person_ref`` values currently holding at least one blob owner row in ``team_id``."""

        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT DISTINCT person_ref
                    FROM protocol1_blob_owners
                    WHERE team_id = {p} AND person_ref IS NOT NULL
                    ORDER BY person_ref""",
                (team_id,),
            ).fetchall()
        return tuple(str(row["person_ref"]) for row in rows)

    def get_pending_delete(self, team_id: str, sha256: str) -> Optional[PendingBlobDelete]:
        """Read the pending delete row for ``(team_id, sha256)``, or ``None``."""

        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""SELECT team_id, sha256, target_nuid, requested_at_utc, reason, person_ref
                    FROM protocol1_blob_pending_deletes
                    WHERE team_id = {p} AND sha256 = {p}""",
                (team_id, sha256),
            ).fetchone()
        return None if row is None else _row_to_pending(row)

    def list_pending_deletes(
        self,
        team_id: str,
        *,
        person_ref: Optional[str] = None,
        include_unattributed: bool = False,
    ) -> tuple[PendingBlobDelete, ...]:
        """List pending delete rows for ``team_id`` (optionally filtered to one departed ``person_ref``).

        When ``include_unattributed=True`` with a ``person_ref``, also includes rows whose
        ``person_ref IS NULL`` (for example expired multi-owner blobs) so person-departure
        cleanup drains every already-unowned blob that could have belonged to the departed person.
        """

        p = self.dialect.bind
        with self._connect() as conn:
            if person_ref is None:
                rows = conn.execute(
                    f"""SELECT team_id, sha256, target_nuid, requested_at_utc, reason, person_ref
                        FROM protocol1_blob_pending_deletes
                        WHERE team_id = {p}
                        ORDER BY requested_at_utc, sha256""",
                    (team_id,),
                ).fetchall()
            elif include_unattributed:
                rows = conn.execute(
                    f"""SELECT team_id, sha256, target_nuid, requested_at_utc, reason, person_ref
                        FROM protocol1_blob_pending_deletes
                        WHERE team_id = {p} AND (person_ref = {p} OR person_ref IS NULL)
                        ORDER BY requested_at_utc, sha256""",
                    (team_id, person_ref),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""SELECT team_id, sha256, target_nuid, requested_at_utc, reason, person_ref
                        FROM protocol1_blob_pending_deletes
                        WHERE team_id = {p} AND person_ref = {p}
                        ORDER BY requested_at_utc, sha256""",
                    (team_id, person_ref),
                ).fetchall()
        return tuple(_row_to_pending(row) for row in rows)

    def queue_pending_delete(
        self,
        team_id: str,
        sha256: str,
        *,
        requested_at_utc: datetime,
        reason: PendingDeleteReason,
        target_nuid: Optional[str] = None,
        person_ref: Optional[str] = None,
    ) -> PendingBlobDelete:
        """Record a pending delete durably, keeping any previously captured ``target_nuid``."""

        if reason not in _VALID_DELETE_REASONS:
            raise ValueError(f"invalid pending delete reason: {reason!r}")
        p = self.dialect.bind
        req_text = _iso_utc(requested_at_utc)
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""INSERT INTO protocol1_blob_pending_deletes (
                    team_id, sha256, target_nuid, requested_at_utc, reason, person_ref
                ) VALUES ({p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT(team_id, sha256) DO UPDATE SET
                    target_nuid = COALESCE(protocol1_blob_pending_deletes.target_nuid, excluded.target_nuid),
                    reason = excluded.reason,
                    person_ref = COALESCE(excluded.person_ref, protocol1_blob_pending_deletes.person_ref)""",
                (team_id, sha256, target_nuid, req_text, reason, person_ref),
            )
            row = conn.execute(
                f"""SELECT team_id, sha256, target_nuid, requested_at_utc, reason, person_ref
                    FROM protocol1_blob_pending_deletes
                    WHERE team_id = {p} AND sha256 = {p}""",
                (team_id, sha256),
            ).fetchone()
            conn.commit()
        assert row is not None
        return _row_to_pending(row)

    def set_pending_delete_nuid(self, team_id: str, sha256: str, target_nuid: str) -> bool:
        """Persist the exact chunk ``nuid`` being deleted so retries never touch newer uploads."""

        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            cursor = conn.execute(
                f"""UPDATE protocol1_blob_pending_deletes
                    SET target_nuid = {p}
                    WHERE team_id = {p} AND sha256 = {p}""",
                (target_nuid, team_id, sha256),
            )
            conn.commit()
            return int(cursor.rowcount) > 0

    def complete_pending_delete(
        self, team_id: str, sha256: str, *, expected_nuid: Optional[str] = None
    ) -> bool:
        """Remove a finished pending delete row (optionally matching ``expected_nuid`` or NULL)."""

        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            if expected_nuid is None:
                cursor = conn.execute(
                    f"DELETE FROM protocol1_blob_pending_deletes WHERE team_id = {p} AND sha256 = {p}",
                    (team_id, sha256),
                )
            else:
                cursor = conn.execute(
                    f"""DELETE FROM protocol1_blob_pending_deletes
                        WHERE team_id = {p} AND sha256 = {p}
                          AND (target_nuid = {p} OR target_nuid IS NULL)""",
                    (team_id, sha256, expected_nuid),
                )
            conn.commit()
            return int(cursor.rowcount) > 0

    def remove_expired_owners(self, team_id: str, now_utc: datetime) -> tuple[int, tuple[str, ...]]:
        """Delete expired owner rows and atomically queue pending deletes for blobs left with 0 owners."""

        p = self.dialect.bind
        now_text = _iso_utc(now_utc)
        with self._connect() as conn:
            conn.begin_write()
            affected_rows = conn.execute(
                f"""SELECT DISTINCT sha256, person_ref
                    FROM protocol1_blob_owners
                    WHERE team_id = {p} AND expires_at_utc <= {p}
                    ORDER BY sha256""",
                (team_id, now_text),
            ).fetchall()
            if not affected_rows:
                conn.commit()
                return 0, ()

            persons_by_sha: dict[str, set[Optional[str]]] = {}
            for row in affected_rows:
                sha = str(row["sha256"])
                pref = None if row["person_ref"] is None else str(row["person_ref"])
                persons_by_sha.setdefault(sha, set()).add(pref)

            cursor = conn.execute(
                f"DELETE FROM protocol1_blob_owners WHERE team_id = {p} AND expires_at_utc <= {p}",
                (team_id, now_text),
            )
            owners_removed = int(cursor.rowcount)

            unowned: list[str] = []
            for sha256, prefs in persons_by_sha.items():
                remaining = conn.execute(
                    f"SELECT 1 FROM protocol1_blob_owners WHERE team_id = {p} AND sha256 = {p} LIMIT 1",
                    (team_id, sha256),
                ).fetchone()
                if remaining is None:
                    unowned.append(sha256)
                    only_person = next(iter(prefs)) if len(prefs) == 1 else None
                    conn.execute(
                        f"""INSERT INTO protocol1_blob_pending_deletes (
                            team_id, sha256, target_nuid, requested_at_utc, reason, person_ref
                        ) VALUES ({p}, {p}, NULL, {p}, {p}, {p})
                        ON CONFLICT(team_id, sha256) DO NOTHING""",
                        (team_id, sha256, now_text, "expired", only_person),
                    )
            conn.commit()
        return owners_removed, tuple(unowned)

    def remove_person_owners(
        self, team_id: str, person_ref: str, now_utc: datetime
    ) -> PersonOwnerRemoval:
        """Delete a departed person's owner rows and atomically queue pending deletes for unowned blobs."""

        p = self.dialect.bind
        now_text = _iso_utc(now_utc)
        with self._connect() as conn:
            conn.begin_write()
            affected_rows = conn.execute(
                f"""SELECT DISTINCT sha256
                    FROM protocol1_blob_owners
                    WHERE team_id = {p} AND person_ref = {p}
                    ORDER BY sha256""",
                (team_id, person_ref),
            ).fetchall()
            if not affected_rows:
                conn.commit()
                return PersonOwnerRemoval(owners_removed=0, unowned_sha256s=(), kept_sha256s=())

            affected = [str(row["sha256"]) for row in affected_rows]
            cursor = conn.execute(
                f"DELETE FROM protocol1_blob_owners WHERE team_id = {p} AND person_ref = {p}",
                (team_id, person_ref),
            )
            owners_removed = int(cursor.rowcount)

            unowned: list[str] = []
            kept: list[str] = []
            for sha256 in affected:
                remaining = conn.execute(
                    f"SELECT 1 FROM protocol1_blob_owners WHERE team_id = {p} AND sha256 = {p} LIMIT 1",
                    (team_id, sha256),
                ).fetchone()
                if remaining is None:
                    unowned.append(sha256)
                    conn.execute(
                        f"""INSERT INTO protocol1_blob_pending_deletes (
                            team_id, sha256, target_nuid, requested_at_utc, reason, person_ref
                        ) VALUES ({p}, {p}, NULL, {p}, {p}, {p})
                        ON CONFLICT(team_id, sha256) DO UPDATE SET
                            reason = 'person_departed',
                            person_ref = excluded.person_ref""",
                        (team_id, sha256, now_text, "person_departed", person_ref),
                    )
                else:
                    kept.append(sha256)
            conn.commit()
        return PersonOwnerRemoval(
            owners_removed=owners_removed,
            unowned_sha256s=tuple(unowned),
            kept_sha256s=tuple(kept),
        )


__all__ = [
    "AllowedRequestHolderRole",
    "BlobIndexRepository",
    "BlobOwnerConflict",
    "BlobOwnerKind",
    "BlobOwnerRecord",
    "BlobSizeMismatch",
    "PendingBlobDelete",
    "PendingDeleteReason",
    "PersonOwnerRemoval",
    "RequestTaskEndOutcome",
    "RequestTaskEndResult",
]
