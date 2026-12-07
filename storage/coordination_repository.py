"""Shared-work coordination storage (Phase 4 Step 8, Phases A-C).

Stores the running-request metadata extensions on ``change_requests`` alongside
the coordination tables ``coordination_team_locks``, ``work_claims``,
``work_claim_resources``, ``resource_notes``, ``work_waits``, and
``coordination_pending_wait_ends`` in the manager database (SQLite with
``synchronous=FULL`` and PostgreSQL 19).

Canonical lock order (C10):
1. Covered store locks (``pg_advisory_xact_lock`` or store row locks) and file
   locks (``custom_tools.file_change_ledger``) ALWAYS come first.
2. ``lock_team_coordination`` (SQLite ``BEGIN IMMEDIATE``; PostgreSQL
   ``SELECT wait_seq FROM coordination_team_locks WHERE team_id = %s FOR UPDATE``
   bounded by ``COORDINATION_LOCK_TIMEOUT_MS``) ALWAYS comes last.
3. Coordination code NEVER acquires any covered store write lock; startup
   reconciliation checks record existence with plain read-only ``SELECT``s.

Under PostgreSQL ``READ COMMITTED``, a covered write whose claim check ran just
before a concurrent ``shared_work.claim`` committed may still commit after the
claim is granted. That window is safe because change-ledger rule (b)
(``storage.change_ledger.check_change``) catches the claimer's later write
against the newer ledger position.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Any, Literal, Optional

from custom_messages.enums import ChangeRecordKind
from storage.backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.change_ledger import (
    CHANGE_REQUESTS_TABLE,
    RequestState,
    ensure_ledger_tables,
)
from storage.config import StorageSettings
from storage.operation_outcomes import (
    CommandOutcome,
    StoredOutcome,
    ensure_outcome_table,
    save_refusal,
    stored_outcome,
)
from storage.postgres_connection import connect_postgres, ensure_storage_parent_dir
from storage.read_only import repositories_are_read_only
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite
from storage.table_columns import ensure_column

logger = logging.getLogger(__name__)

# Table and column constants shared with departure, retention, and change_ledger.
COORDINATION_LOCKS_TABLE = "coordination_team_locks"
WORK_CLAIMS_TABLE = "work_claims"
WORK_CLAIM_RESOURCES_TABLE = "work_claim_resources"
RESOURCE_NOTES_TABLE = "resource_notes"
WORK_WAITS_TABLE = "work_waits"
PENDING_WAIT_ENDS_TABLE = "coordination_pending_wait_ends"

CHANGE_REQUESTS_KIND_COLUMN = "kind"
CHANGE_REQUESTS_TITLE_COLUMN = "title"
CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN = "last_activity"
CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN = "last_activity_at"

# Coordination timer and bound constants (concurrent_thread_coordination_plan §§7.3-7.6).
CLAIM_INITIAL_DURATION = timedelta(minutes=15)
CLAIM_EXTENSION_DURATION = timedelta(minutes=10)
CLAIM_MAX_EXTENSIONS = 2
WAIT_MAX_DURATION = timedelta(minutes=35)
NOTE_POST_REQUEST_TTL = timedelta(days=1)
NOTE_MAX_PER_KEY_PER_REQUEST = 3
NOTE_MAX_CHARS = 500
MAX_RESOURCES_PER_CALL = 8
MAX_LIST_ITEMS = 8
REQUEST_TITLE_MAX_CHARS = 200
LAST_ACTIVITY_MAX_CHARS = 500
COORDINATION_LOCK_TIMEOUT_MS = 5000

# Exact resource_key pattern from contracts/messages/v1/schemas/common.schema.json.
_RESOURCE_KEY_MAX_LEN = 1100
_PATH_PART = r"(?:[^/\\.\x00-\x1f\x7f][^/\\\x00-\x1f\x7f]*|\.[^/\\.\x00-\x1f\x7f][^/\\\x00-\x1f\x7f]*|\.\.[^/\\\x00-\x1f\x7f]+)"
_RESOURCE_KEY_RE = re.compile(
    rf"^(?:"
    rf"file:(?:team|agents|users/{_PATH_PART}|data/{_PATH_PART})(?:/|(?:/{_PATH_PART})+/?)"
    rf"|record:knowledge_page:(?:team|personal):[a-z0-9][a-z0-9-]{{0,79}}"
    rf"|record:memory_fact:(?:coremem|usermem):[1-9][0-9]{{0,15}}"
    rf"|record:(?:schedule|objective|heartbeat_item):[A-Za-z0-9][A-Za-z0-9._:@-]{{0,127}}"
    rf"|account:(?:fn|cli|http|mcp|procedure|code):[a-z0-9][a-z0-9_.-]{{0,95}}:(?:team|person)"
    rf")$"
)

ResourceRelation = Literal["exact", "above", "below"]


class ClaimState(StrEnum):
    ACTIVE = "active"
    RELEASED = "released"
    ENDED = "ended"


class WaitState(StrEnum):
    WAITING = "waiting"
    GRANTED = "granted"
    ENDED = "ended"


class NoteState(StrEnum):
    ACTIVE = "active"
    REMOVED = "removed"


class RequestKind(StrEnum):
    CHAT = "chat"
    PARALLEL_THREAD = "parallel_thread"
    SCHEDULED_RUN = "scheduled_run"
    OBJECTIVE_WORK = "objective_work"


@dataclass(frozen=True)
class ClaimRecord:
    team_id: str
    claim_id: str
    request_id: str
    root_task_id: str
    person_id: str
    agent_id: str
    task_id: str
    reason: str
    resources: tuple[str, ...]
    created_at_utc: str
    ends_at_utc: str
    extensions_used: int
    state: ClaimState
    ended_at_utc: str = ""

    @property
    def extensions_left(self) -> int:
        return max(0, CLAIM_MAX_EXTENSIONS - self.extensions_used)


@dataclass(frozen=True)
class OverlappingClaim:
    claim: ClaimRecord
    resource_key: str
    relation: ResourceRelation


@dataclass(frozen=True)
class ResourceNoteRecord:
    team_id: str
    note_id: str
    resource_key: str
    person_scope: str
    request_id: str
    root_task_id: str
    person_id: str
    agent_id: str
    task_id: str
    text: str
    written_at_utc: str
    expires_at_utc: str
    state: NoteState


@dataclass(frozen=True)
class WorkWaitRecord:
    team_id: str
    wait_id: str
    seq: int
    request_id: str
    root_task_id: str
    task_id: str
    person_id: str
    agent_id: str
    target_type: Literal["resource", "request"]
    resource_key: str
    person_scope: str
    target_root_task_id: str
    target_request_id: str
    reason: str
    created_at_utc: str
    ends_by_utc: str
    state: WaitState
    ended_why: str = ""
    granted_claim_id: str = ""
    ended_at_utc: str = ""


@dataclass(frozen=True)
class PendingWaitEndRecord:
    team_id: str
    wait_id: str
    root_task_id: str
    task_id: str
    agent_id: str
    ended: dict[str, Any]
    created_at_utc: str
    published_at_utc: str = ""


@dataclass(frozen=True)
class PersonWorkCount:
    other_requests: int
    scheduled_runs: int
    holding_claims: int
    waiting_in_this_request: int


@dataclass(frozen=True)
class BusyClaimInfo:
    claim_id: str
    resource: str
    ends_at_utc: str
    whose: Literal["same_person", "another_member", "team_maintenance"]
    notes_total: int


def _utc_iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def parse_utc(raw: str) -> datetime:
    parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def validate_resource_key(key: str) -> str:
    """Validate ``key`` against the frozen v1 ``resource_key`` grammar."""

    raw = str(key or "")
    if not raw or len(raw) > _RESOURCE_KEY_MAX_LEN or not _RESOURCE_KEY_RE.fullmatch(raw):
        raise ValueError(f"Invalid coordination resource key: {key!r}")
    return raw


def is_folder_key(key: str) -> bool:
    return key.startswith("file:") and key.endswith("/")


def is_file_key(key: str) -> bool:
    return key.startswith("file:") and not key.endswith("/")


def is_person_space_key(key: str) -> bool:
    """Whether ``key`` names a record in the asking person's private space (Revision 5)."""

    return (
        key.startswith("record:knowledge_page:personal:")
        or key.startswith("record:memory_fact:usermem:")
        or (key.startswith("account:") and key.endswith(":person"))
    )


def person_scope_for_key(key: str, person_id: str) -> str:
    """Return the index partition scope for ``key`` (``person_id`` for private keys, ``''`` for shared)."""

    validate_resource_key(key)
    if is_person_space_key(key):
        owner = str(person_id or "").strip()
        if not owner:
            raise ValueError("Team maintenance cannot access a resource in a person's private space.")
        return owner
    return ""


def ancestor_keys(key: str) -> tuple[str, ...]:
    """Return all valid folder keys strictly above ``key`` (nearest first)."""

    validate_resource_key(key)
    if not key.startswith("file:"):
        return ()
    path = key[len("file:") :]
    trimmed = path[:-1] if path.endswith("/") else path
    parts = trimmed.split("/")
    # Top valid folder depth: 1 for team/ and agents/, 2 for users/<folder>/ and data/<name>/.
    min_depth = 2 if parts[0] in {"users", "data"} else 1
    ancestors: list[str] = []
    for depth in range(len(parts) - 1, min_depth - 1, -1):
        ancestors.append("file:" + "/".join(parts[:depth]) + "/")
    return tuple(ancestors)


def prefix_upper_bound(folder_key: str) -> str:
    """Exclusive bytewise upper bound for all keys strictly under ``folder_key``."""

    if not is_folder_key(folder_key):
        raise ValueError(f"Expected a folder key ending with '/': {folder_key!r}")
    # ASCII '/' is 0x2F and '0' is 0x30: in C/BINARY collation every descendant sits in (folder_key, upper).
    return folder_key[:-1] + "0"


def resource_relation(query_key: str, existing_key: str) -> Optional[ResourceRelation]:
    """Return how ``existing_key`` relates to ``query_key`` (``exact``, ``above``, ``below``) or ``None``."""

    if query_key == existing_key:
        return "exact"
    if is_folder_key(existing_key) and query_key.startswith(existing_key):
        return "above"
    if is_folder_key(query_key) and existing_key.startswith(query_key):
        return "below"
    return None


def resources_overlap(a: str, b: str) -> bool:
    return resource_relation(a, b) is not None


def record_ref_to_resource_key(kind: ChangeRecordKind, key: str, *, person_id: str = "") -> Optional[tuple[str, str]]:
    """Map a change-ledger ``(ChangeRecordKind, key)`` to ``(resource_key, person_scope)``."""

    raw = str(key or "").strip()
    if not raw:
        return None
    if kind is ChangeRecordKind.FILE:
        candidate = raw if raw.startswith("file:") else f"file:{raw}"
        return validate_resource_key(candidate), ""
    if kind is ChangeRecordKind.KNOWLEDGE_PAGE:
        if raw.startswith("personal:"):
            parts = raw.split(":")
            slug = parts[-1] if len(parts) >= 2 else ""
            owner = parts[1] if len(parts) >= 3 else person_id
            candidate = f"record:knowledge_page:personal:{slug}"
            return validate_resource_key(candidate), person_scope_for_key(candidate, owner)
        if raw.startswith("team:"):
            slug = raw.split(":", 1)[1]
            candidate = f"record:knowledge_page:team:{slug}"
            return validate_resource_key(candidate), ""
        candidate = f"record:knowledge_page:personal:{raw}"
        return validate_resource_key(candidate), person_scope_for_key(candidate, person_id)
    if kind is ChangeRecordKind.MEMORY_FACT:
        if raw.startswith("usermem:"):
            parts = raw.split(":")
            fact_num = parts[-1]
            owner = parts[1] if len(parts) >= 3 else person_id
            candidate = f"record:memory_fact:usermem:{fact_num}"
            return validate_resource_key(candidate), person_scope_for_key(candidate, owner)
        if raw.startswith("coremem:"):
            fact_num = raw.split(":", 1)[1]
            candidate = f"record:memory_fact:coremem:{fact_num}"
            return validate_resource_key(candidate), ""
        return None
    if kind is ChangeRecordKind.SCHEDULE:
        candidate = f"record:schedule:{raw}"
        return validate_resource_key(candidate), ""
    if kind is ChangeRecordKind.OBJECTIVE:
        candidate = f"record:objective:{raw}"
        return validate_resource_key(candidate), ""
    if kind is ChangeRecordKind.HEARTBEAT_ITEM:
        candidate = f"record:heartbeat_item:{raw}"
        return validate_resource_key(candidate), ""
    return None


def coordination_table_statements(dialect: SqlDialect) -> list[str]:
    """DDL statements for coordination tables and indexes on SQLite and PostgreSQL 19."""

    integer = "BIGINT" if dialect is POSTGRES else "INTEGER"
    key_col = 'TEXT COLLATE "C"' if dialect is POSTGRES else "TEXT"
    return [
        f"""
        CREATE TABLE IF NOT EXISTS {COORDINATION_LOCKS_TABLE} (
            team_id TEXT PRIMARY KEY,
            wait_seq {integer} NOT NULL DEFAULT 0
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {WORK_CLAIMS_TABLE} (
            team_id TEXT NOT NULL,
            claim_id TEXT NOT NULL,
            request_id TEXT NOT NULL,
            root_task_id TEXT NOT NULL,
            person_id TEXT NOT NULL DEFAULT '',
            agent_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            reason TEXT NOT NULL,
            resources_json TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            ends_at_utc TEXT NOT NULL,
            extensions_used INTEGER NOT NULL DEFAULT 0,
            state TEXT NOT NULL,
            ended_at_utc TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (team_id, claim_id)
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_work_claims_active_end
        ON {WORK_CLAIMS_TABLE}(team_id, state, ends_at_utc)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_work_claims_request_state
        ON {WORK_CLAIMS_TABLE}(team_id, request_id, state)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_work_claims_person_state
        ON {WORK_CLAIMS_TABLE}(team_id, person_id, state)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {WORK_CLAIM_RESOURCES_TABLE} (
            team_id TEXT NOT NULL,
            claim_id TEXT NOT NULL,
            resource_key {key_col} NOT NULL,
            person_scope TEXT NOT NULL DEFAULT '',
            request_id TEXT NOT NULL,
            state TEXT NOT NULL,
            ends_at_utc TEXT NOT NULL,
            PRIMARY KEY (team_id, claim_id, resource_key)
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_work_claim_resources_lookup
        ON {WORK_CLAIM_RESOURCES_TABLE}(team_id, person_scope, state, resource_key)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_work_claim_resources_claim
        ON {WORK_CLAIM_RESOURCES_TABLE}(team_id, claim_id)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {RESOURCE_NOTES_TABLE} (
            team_id TEXT NOT NULL,
            note_id TEXT NOT NULL,
            resource_key {key_col} NOT NULL,
            person_scope TEXT NOT NULL DEFAULT '',
            request_id TEXT NOT NULL,
            root_task_id TEXT NOT NULL,
            person_id TEXT NOT NULL DEFAULT '',
            agent_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            text TEXT NOT NULL,
            written_at_utc TEXT NOT NULL,
            expires_at_utc TEXT NOT NULL DEFAULT '',
            state TEXT NOT NULL,
            PRIMARY KEY (team_id, note_id)
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_resource_notes_lookup
        ON {RESOURCE_NOTES_TABLE}(team_id, person_scope, state, resource_key, written_at_utc)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_resource_notes_request
        ON {RESOURCE_NOTES_TABLE}(team_id, request_id, state)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_resource_notes_person
        ON {RESOURCE_NOTES_TABLE}(team_id, person_id)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {WORK_WAITS_TABLE} (
            team_id TEXT NOT NULL,
            wait_id TEXT NOT NULL,
            seq {integer} NOT NULL,
            request_id TEXT NOT NULL,
            root_task_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            person_id TEXT NOT NULL DEFAULT '',
            agent_id TEXT NOT NULL,
            target_type TEXT NOT NULL,
            resource_key {key_col} NOT NULL DEFAULT '',
            person_scope TEXT NOT NULL DEFAULT '',
            target_root_task_id TEXT NOT NULL DEFAULT '',
            target_request_id TEXT NOT NULL DEFAULT '',
            reason TEXT NOT NULL DEFAULT '',
            created_at_utc TEXT NOT NULL,
            ends_by_utc TEXT NOT NULL,
            state TEXT NOT NULL,
            ended_why TEXT NOT NULL DEFAULT '',
            granted_claim_id TEXT NOT NULL DEFAULT '',
            ended_at_utc TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (team_id, wait_id)
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_work_waits_state_seq
        ON {WORK_WAITS_TABLE}(team_id, state, seq)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_work_waits_resource_lookup
        ON {WORK_WAITS_TABLE}(team_id, person_scope, state, resource_key, seq)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_work_waits_request_state
        ON {WORK_WAITS_TABLE}(team_id, request_id, state)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_work_waits_target_request
        ON {WORK_WAITS_TABLE}(team_id, target_request_id, state)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_work_waits_task_state
        ON {WORK_WAITS_TABLE}(team_id, task_id, state)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_work_waits_person
        ON {WORK_WAITS_TABLE}(team_id, person_id)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {PENDING_WAIT_ENDS_TABLE} (
            team_id TEXT NOT NULL,
            wait_id TEXT NOT NULL,
            root_task_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            agent_id TEXT NOT NULL DEFAULT '',
            ended_json TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            published_at_utc TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (team_id, wait_id)
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_coord_pending_wait_ends_unpublished
        ON {PENDING_WAIT_ENDS_TABLE}(team_id, published_at_utc, created_at_utc)
        """,
    ]


def ensure_coordination_tables(conn: Any, dialect: SqlDialect) -> None:
    """Create coordination tables and upgrade ``change_requests`` in place (caller commits)."""

    ensure_ledger_tables(conn, dialect)
    ensure_outcome_table(conn)
    begin_schema_setup(conn, __name__)
    ensure_column(conn, CHANGE_REQUESTS_TABLE, CHANGE_REQUESTS_KIND_COLUMN, "TEXT NOT NULL DEFAULT 'chat'", logger=logger)
    ensure_column(conn, CHANGE_REQUESTS_TABLE, CHANGE_REQUESTS_TITLE_COLUMN, "TEXT NOT NULL DEFAULT ''", logger=logger)
    ensure_column(conn, CHANGE_REQUESTS_TABLE, CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN, "TEXT NOT NULL DEFAULT ''", logger=logger)
    ensure_column(conn, CHANGE_REQUESTS_TABLE, CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN, "TEXT NOT NULL DEFAULT ''", logger=logger)
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_change_requests_person_state ON {CHANGE_REQUESTS_TABLE}(team_id, person_id, state)"
    )
    for statement in coordination_table_statements(dialect):
        conn.execute(statement)


def lock_team_coordination(conn: Any, dialect: SqlDialect, team_id: str) -> int:
    """Acquire the canonical per-team coordination lock and return current ``wait_seq``.

    Must be called inside an open write transaction (``conn.begin_write()``).
    Follows the canonical lock order (C10): store/file locks first, this lock last.
    """

    p = dialect.bind
    if dialect is POSTGRES:
        conn.execute(f"SET LOCAL lock_timeout = '{int(COORDINATION_LOCK_TIMEOUT_MS)}ms'")
    conn.execute(
        f"INSERT INTO {COORDINATION_LOCKS_TABLE} (team_id, wait_seq) VALUES ({p}, 0) ON CONFLICT (team_id) DO NOTHING",
        (team_id,),
    )
    lock_clause = " FOR UPDATE" if dialect is POSTGRES else ""
    row = conn.execute(
        f"SELECT wait_seq FROM {COORDINATION_LOCKS_TABLE} WHERE team_id = {p}{lock_clause}",
        (team_id,),
    ).fetchone()
    return int(row[0]) if row is not None else 0


def next_wait_seq(conn: Any, dialect: SqlDialect, team_id: str) -> int:
    """Allocate the next monotonic FIFO wait sequence number under the team lock."""

    p = dialect.bind
    current = lock_team_coordination(conn, dialect, team_id)
    nxt = current + 1
    conn.execute(
        f"UPDATE {COORDINATION_LOCKS_TABLE} SET wait_seq = {p} WHERE team_id = {p}",
        (nxt, team_id),
    )
    return nxt


def update_request_registry_metadata(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    request_id: str,
    kind: Optional[str] = None,
    title: Optional[str] = None,
    last_activity: Optional[str] = None,
    last_activity_at: Optional[datetime] = None,
) -> None:
    """Update non-empty coordination registry metadata fields on an existing ``change_requests`` row."""

    p = dialect.bind
    assignments: list[str] = []
    params: list[Any] = []
    if kind is not None and kind.strip():
        assignments.append(f"{CHANGE_REQUESTS_KIND_COLUMN} = {p}")
        params.append(kind.strip())
    if title is not None and title.strip():
        assignments.append(f"{CHANGE_REQUESTS_TITLE_COLUMN} = {p}")
        params.append(title.strip()[:REQUEST_TITLE_MAX_CHARS])
    if last_activity is not None and last_activity.strip():
        assignments.append(f"{CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN} = {p}")
        params.append(last_activity.strip()[:LAST_ACTIVITY_MAX_CHARS])
    if last_activity_at is not None:
        assignments.append(f"{CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN} = {p}")
        params.append(_utc_iso(last_activity_at))
    if not assignments:
        return
    params.extend((team_id, request_id))
    conn.execute(
        f"UPDATE {CHANGE_REQUESTS_TABLE} SET {', '.join(assignments)} WHERE team_id = {p} AND request_id = {p}",
        tuple(params),
    )


def _row_to_claim(row: Any) -> ClaimRecord:
    raw_resources = json.loads(str(row[8] or "[]"))
    return ClaimRecord(
        team_id=str(row[0]),
        claim_id=str(row[1]),
        request_id=str(row[2]),
        root_task_id=str(row[3]),
        person_id=str(row[4] or ""),
        agent_id=str(row[5]),
        task_id=str(row[6]),
        reason=str(row[7]),
        resources=tuple(str(item) for item in raw_resources),
        created_at_utc=str(row[9]),
        ends_at_utc=str(row[10]),
        extensions_used=int(row[11]),
        state=ClaimState(str(row[12])),
        ended_at_utc=str(row[13] or ""),
    )


def _row_to_note(row: Any) -> ResourceNoteRecord:
    return ResourceNoteRecord(
        team_id=str(row[0]),
        note_id=str(row[1]),
        resource_key=str(row[2]),
        person_scope=str(row[3] or ""),
        request_id=str(row[4]),
        root_task_id=str(row[5]),
        person_id=str(row[6] or ""),
        agent_id=str(row[7]),
        task_id=str(row[8]),
        text=str(row[9]),
        written_at_utc=str(row[10]),
        expires_at_utc=str(row[11] or ""),
        state=NoteState(str(row[12])),
    )


def _row_to_wait(row: Any) -> WorkWaitRecord:
    target_type: Literal["resource", "request"] = "request" if str(row[8]) == "request" else "resource"
    return WorkWaitRecord(
        team_id=str(row[0]),
        wait_id=str(row[1]),
        seq=int(row[2]),
        request_id=str(row[3]),
        root_task_id=str(row[4]),
        task_id=str(row[5]),
        person_id=str(row[6] or ""),
        agent_id=str(row[7]),
        target_type=target_type,
        resource_key=str(row[9] or ""),
        person_scope=str(row[10] or ""),
        target_root_task_id=str(row[11] or ""),
        target_request_id=str(row[12] or ""),
        reason=str(row[13] or ""),
        created_at_utc=str(row[14]),
        ends_by_utc=str(row[15]),
        state=WaitState(str(row[16])),
        ended_why=str(row[17] or ""),
        granted_claim_id=str(row[18] or ""),
        ended_at_utc=str(row[19] or ""),
    )


def find_overlapping_claims(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    resource_key: str,
    person_scope: str,
    now: datetime,
) -> list[OverlappingClaim]:
    """Indexed lookup of live claims on, above, or under ``resource_key``."""

    validate_resource_key(resource_key)
    p = dialect.bind
    now_iso = _utc_iso(now)
    exact_and_ancestors = (resource_key, *ancestor_keys(resource_key))
    placeholders = ", ".join(p for _ in exact_and_ancestors)
    matched: dict[tuple[str, str], str] = {}

    rows = conn.execute(
        f"""
        SELECT claim_id, resource_key FROM {WORK_CLAIM_RESOURCES_TABLE}
        WHERE team_id = {p} AND person_scope = {p} AND state = {p}
          AND resource_key IN ({placeholders}) AND ends_at_utc > {p}
        """,
        (team_id, person_scope, ClaimState.ACTIVE.value, *exact_and_ancestors, now_iso),
    ).fetchall()
    for row in rows:
        matched[(str(row[0]), str(row[1]))] = str(row[1])

    if is_folder_key(resource_key):
        upper = prefix_upper_bound(resource_key)
        desc_rows = conn.execute(
            f"""
            SELECT claim_id, resource_key FROM {WORK_CLAIM_RESOURCES_TABLE}
            WHERE team_id = {p} AND person_scope = {p} AND state = {p}
              AND resource_key > {p} AND resource_key < {p} AND ends_at_utc > {p}
            """,
            (team_id, person_scope, ClaimState.ACTIVE.value, resource_key, upper, now_iso),
        ).fetchall()
        for row in desc_rows:
            matched[(str(row[0]), str(row[1]))] = str(row[1])

    if not matched:
        return []
    claim_ids = sorted({cid for cid, _ in matched})
    cid_placeholders = ", ".join(p for _ in claim_ids)
    claim_rows = conn.execute(
        f"""
        SELECT team_id, claim_id, request_id, root_task_id, person_id, agent_id, task_id,
               reason, resources_json, created_at_utc, ends_at_utc, extensions_used, state, ended_at_utc
        FROM {WORK_CLAIMS_TABLE}
        WHERE team_id = {p} AND claim_id IN ({cid_placeholders})
          AND state = {p} AND ends_at_utc > {p}
        ORDER BY created_at_utc DESC, claim_id DESC
        """,
        (team_id, *claim_ids, ClaimState.ACTIVE.value, now_iso),
    ).fetchall()
    by_id = {rec.claim_id: rec for rec in (_row_to_claim(r) for r in claim_rows)}
    results: list[OverlappingClaim] = []
    for (cid, matched_key) in sorted(
        matched.keys(),
        key=lambda pair: (by_id[pair[0]].created_at_utc if pair[0] in by_id else "", pair[0], pair[1]),
        reverse=True,
    ):
        claim = by_id.get(cid)
        if claim is None:
            continue
        rel = resource_relation(resource_key, matched_key)
        if rel is not None:
            results.append(OverlappingClaim(claim=claim, resource_key=matched_key, relation=rel))
    return results


def find_overlapping_waits(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    resource_key: str,
    person_scope: str,
    now: datetime,
) -> list[WorkWaitRecord]:
    """Indexed lookup of active waits on, above, or under ``resource_key``, ordered by FIFO ``seq``."""

    validate_resource_key(resource_key)
    p = dialect.bind
    now_iso = _utc_iso(now)
    exact_and_ancestors = (resource_key, *ancestor_keys(resource_key))
    placeholders = ", ".join(p for _ in exact_and_ancestors)
    cols = (
        "team_id, wait_id, seq, request_id, root_task_id, task_id, person_id, agent_id, "
        "target_type, resource_key, person_scope, target_root_task_id, target_request_id, "
        "reason, created_at_utc, ends_by_utc, state, ended_why, granted_claim_id, ended_at_utc"
    )
    by_id: dict[str, WorkWaitRecord] = {}
    rows = conn.execute(
        f"""
        SELECT {cols} FROM {WORK_WAITS_TABLE}
        WHERE team_id = {p} AND person_scope = {p} AND state = {p}
          AND resource_key IN ({placeholders}) AND ends_by_utc > {p}
        """,
        (team_id, person_scope, WaitState.WAITING.value, *exact_and_ancestors, now_iso),
    ).fetchall()
    for row in rows:
        rec = _row_to_wait(row)
        by_id[rec.wait_id] = rec

    if is_folder_key(resource_key):
        upper = prefix_upper_bound(resource_key)
        desc_rows = conn.execute(
            f"""
            SELECT {cols} FROM {WORK_WAITS_TABLE}
            WHERE team_id = {p} AND person_scope = {p} AND state = {p}
              AND resource_key > {p} AND resource_key < {p} AND ends_by_utc > {p}
            """,
            (team_id, person_scope, WaitState.WAITING.value, resource_key, upper, now_iso),
        ).fetchall()
        for row in desc_rows:
            rec = _row_to_wait(row)
            by_id[rec.wait_id] = rec

    return sorted(by_id.values(), key=lambda w: w.seq)


def list_resource_notes(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    resource_key: str,
    person_scope: str,
    now: datetime,
    limit: int = MAX_LIST_ITEMS,
) -> tuple[list[ResourceNoteRecord], int]:
    """Indexed lookup of active, unexpired notes on ``resource_key``, newest first, with exact total."""

    validate_resource_key(resource_key)
    p = dialect.bind
    now_iso = _utc_iso(now)
    total_row = conn.execute(
        f"""
        SELECT COUNT(*) FROM {RESOURCE_NOTES_TABLE}
        WHERE team_id = {p} AND person_scope = {p} AND state = {p} AND resource_key = {p}
          AND (expires_at_utc = '' OR expires_at_utc > {p})
        """,
        (team_id, person_scope, NoteState.ACTIVE.value, resource_key, now_iso),
    ).fetchone()
    total = int(total_row[0]) if total_row is not None else 0
    if total == 0:
        return [], 0
    rows = conn.execute(
        f"""
        SELECT team_id, note_id, resource_key, person_scope, request_id, root_task_id, person_id,
               agent_id, task_id, text, written_at_utc, expires_at_utc, state
        FROM {RESOURCE_NOTES_TABLE}
        WHERE team_id = {p} AND person_scope = {p} AND state = {p} AND resource_key = {p}
          AND (expires_at_utc = '' OR expires_at_utc > {p})
        ORDER BY written_at_utc DESC, note_id DESC
        LIMIT {int(max(1, limit))}
        """,
        (team_id, person_scope, NoteState.ACTIVE.value, resource_key, now_iso),
    ).fetchall()
    return [_row_to_note(r) for r in rows], total


def count_person_work(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
    exclude_request_id: str,
    now: datetime,
) -> PersonWorkCount:
    """O(1) indexed count of a person's other open requests and this request's waiting tasks."""

    owner = str(person_id or "").strip()
    if not owner:
        # Team maintenance has no person and sees an empty count line (§7.7).
        return PersonWorkCount(0, 0, 0, 0)
    p = dialect.bind
    now_iso = _utc_iso(now)
    rows = conn.execute(
        f"""
        SELECT request_id, {CHANGE_REQUESTS_KIND_COLUMN}
        FROM {CHANGE_REQUESTS_TABLE}
        WHERE team_id = {p} AND person_id = {p} AND state = {p}
        """,
        (team_id, owner, RequestState.OPEN.value),
    ).fetchall()
    other_ids: list[str] = []
    scheduled_runs = 0
    for row in rows:
        req_id = str(row[0])
        if req_id == exclude_request_id:
            continue
        other_ids.append(req_id)
        if str(row[1] or "") == RequestKind.SCHEDULED_RUN.value:
            scheduled_runs += 1

    holding_claims = 0
    if other_ids:
        claim_rows = conn.execute(
            f"""
            SELECT DISTINCT request_id FROM {WORK_CLAIMS_TABLE}
            WHERE team_id = {p} AND person_id = {p} AND state = {p} AND ends_at_utc > {p}
            """,
            (team_id, owner, ClaimState.ACTIVE.value, now_iso),
        ).fetchall()
        other_set = set(other_ids)
        holding_claims = sum(1 for r in claim_rows if str(r[0]) in other_set)

    waiting_in_this_request = 0
    if exclude_request_id:
        wait_row = conn.execute(
            f"""
            SELECT COUNT(DISTINCT task_id) FROM {WORK_WAITS_TABLE}
            WHERE team_id = {p} AND request_id = {p} AND state = {p} AND ends_by_utc > {p}
            """,
            (team_id, exclude_request_id, WaitState.WAITING.value, now_iso),
        ).fetchone()
        waiting_in_this_request = int(wait_row[0]) if wait_row is not None else 0

    return PersonWorkCount(
        other_requests=len(other_ids),
        scheduled_runs=scheduled_runs,
        holding_claims=holding_claims,
        waiting_in_this_request=waiting_in_this_request,
    )


def check_live_claim_conflict(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    resource_key: str,
    person_scope: str,
    writer_request_id: str,
    writer_person_id: str,
    now: datetime,
) -> Optional[BusyClaimInfo]:
    """Return ``BusyClaimInfo`` if another request holds a live claim overlapping ``resource_key``.

    Never treats an empty ``writer_request_id`` as matching another empty request_id (C01).
    """

    overlaps = find_overlapping_claims(
        conn,
        dialect,
        team_id=team_id,
        resource_key=resource_key,
        person_scope=person_scope,
        now=now,
    )
    own_req = str(writer_request_id or "").strip()
    own_person = str(writer_person_id or "").strip()
    for match in overlaps:
        if own_req and match.claim.request_id == own_req:
            continue
        _, notes_total = list_resource_notes(
            conn,
            dialect,
            team_id=team_id,
            resource_key=match.resource_key,
            person_scope=person_scope,
            now=now,
            limit=1,
        )
        if not match.claim.person_id:
            whose: Literal["same_person", "another_member", "team_maintenance"] = "team_maintenance"
        elif own_person and match.claim.person_id == own_person:
            whose = "same_person"
        else:
            whose = "another_member"
        return BusyClaimInfo(
            claim_id=match.claim.claim_id,
            resource=match.resource_key,
            ends_at_utc=match.claim.ends_at_utc,
            whose=whose,
            notes_total=notes_total,
        )
    return None


class CoordinationRepository:
    """Manager-database repository for shared-work coordination tables (SQLite + PostgreSQL 19)."""

    def __init__(self, settings: StorageSettings) -> None:
        self.settings = settings
        self.dialect: SqlDialect = POSTGRES if settings.backend == STORAGE_BACKEND_POSTGRES else SQLITE
        if self.dialect is SQLITE:
            ensure_storage_parent_dir(settings.sqlite_path)
        if not repositories_are_read_only():
            with self.connect() as conn:
                ensure_coordination_tables(conn, self.dialect)
                conn.commit()

    def connect(self) -> Any:
        if self.dialect is POSTGRES:
            if not self.settings.postgres_dsn:
                raise ValueError("CoordinationRepository requires postgres_dsn for PostgreSQL backend.")
            return connect_postgres(self.settings.postgres_dsn)
        if not self.settings.sqlite_path:
            raise ValueError("CoordinationRepository requires sqlite_path for SQLite backend.")
        return connect_sqlite(str(self.settings.sqlite_path), row_factory=sqlite3.Row, logger=logger)

    # -- OutcomeStore interface for team_services.outcomes.CommandOnce (C05) -----------

    def stored_command_outcome(self, command_outcome: CommandOutcome) -> Optional[StoredOutcome]:
        with self.connect() as conn:
            return stored_outcome(
                conn,
                self.dialect,
                command_outcome.team_id,
                command_outcome.retry_key,
            )

    def save_command_refusal(self, command_outcome: CommandOutcome, reply: dict[str, Any]) -> Optional[StoredOutcome]:
        with self.connect() as conn:
            conn.begin_write()
            lock_team_coordination(conn, self.dialect, command_outcome.team_id)
            existing = save_refusal(conn, self.dialect, command_outcome, reply)
            conn.commit()
            return existing

    # -- Direct helpers used by storage tests & service layers -------------------------

    def count_person_work(
        self,
        *,
        team_id: str,
        person_id: str,
        exclude_request_id: str,
        now: datetime,
    ) -> PersonWorkCount:
        with self.connect() as conn:
            return count_person_work(
                conn,
                self.dialect,
                team_id=team_id,
                person_id=person_id,
                exclude_request_id=exclude_request_id,
                now=now,
            )

    def update_request_metadata(
        self,
        *,
        team_id: str,
        request_id: str,
        kind: Optional[str] = None,
        title: Optional[str] = None,
        last_activity: Optional[str] = None,
        last_activity_at: Optional[datetime] = None,
    ) -> None:
        with self.connect() as conn:
            conn.begin_write()
            update_request_registry_metadata(
                conn,
                self.dialect,
                team_id=team_id,
                request_id=request_id,
                kind=kind,
                title=title,
                last_activity=last_activity,
                last_activity_at=last_activity_at,
            )
            conn.commit()

    def next_wait_seq(self, team_id: str) -> int:
        with self.connect() as conn:
            conn.begin_write()
            seq = next_wait_seq(conn, self.dialect, team_id)
            conn.commit()
            return seq


def create_coordination_repository(settings: StorageSettings) -> CoordinationRepository:
    """Create a ``CoordinationRepository`` for SQLite or PostgreSQL."""

    if settings.backend not in (STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_POSTGRES):
        raise ValueError(f"Unsupported backend for CoordinationRepository: {settings.backend!r}")
    return CoordinationRepository(settings)


__all__ = [
    "BusyClaimInfo",
    "CHANGE_REQUESTS_KIND_COLUMN",
    "CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN",
    "CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN",
    "CHANGE_REQUESTS_TITLE_COLUMN",
    "CLAIM_EXTENSION_DURATION",
    "CLAIM_INITIAL_DURATION",
    "CLAIM_MAX_EXTENSIONS",
    "COORDINATION_LOCKS_TABLE",
    "COORDINATION_LOCK_TIMEOUT_MS",
    "ClaimRecord",
    "ClaimState",
    "CoordinationRepository",
    "LAST_ACTIVITY_MAX_CHARS",
    "MAX_LIST_ITEMS",
    "MAX_RESOURCES_PER_CALL",
    "NOTE_MAX_CHARS",
    "NOTE_MAX_PER_KEY_PER_REQUEST",
    "NOTE_POST_REQUEST_TTL",
    "NoteState",
    "OverlappingClaim",
    "PENDING_WAIT_ENDS_TABLE",
    "PendingWaitEndRecord",
    "PersonWorkCount",
    "REQUEST_TITLE_MAX_CHARS",
    "RESOURCE_NOTES_TABLE",
    "RequestKind",
    "ResourceNoteRecord",
    "ResourceRelation",
    "WAIT_MAX_DURATION",
    "WORK_CLAIMS_TABLE",
    "WORK_CLAIM_RESOURCES_TABLE",
    "WORK_WAITS_TABLE",
    "WaitState",
    "WorkWaitRecord",
    "ancestor_keys",
    "check_live_claim_conflict",
    "coordination_table_statements",
    "count_person_work",
    "create_coordination_repository",
    "ensure_coordination_tables",
    "find_overlapping_claims",
    "find_overlapping_waits",
    "is_file_key",
    "is_folder_key",
    "is_person_space_key",
    "list_resource_notes",
    "lock_team_coordination",
    "next_wait_seq",
    "parse_utc",
    "person_scope_for_key",
    "prefix_upper_bound",
    "record_ref_to_resource_key",
    "resource_relation",
    "resources_overlap",
    "update_request_registry_metadata",
    "validate_resource_key",
]
