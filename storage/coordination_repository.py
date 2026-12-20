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
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, get_args

from id_generation import new_id
from custom_messages.enums import ChangeRecordKind
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.change_ledger_schema import (
    CHANGE_REQUESTS_KIND_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN,
    CHANGE_REQUESTS_TABLE,
    CHANGE_REQUESTS_TITLE_COLUMN,
    LAST_ACTIVITY_MAX_CHARS,
    REQUEST_TITLE_MAX_CHARS,
    RequestState,
    ensure_ledger_tables,
)
from storage.config import StorageSettings
from storage.operation_outcomes import (
    CommandOutcome,
    StoredOutcome,
    ensure_outcome_table,
    purge_expired,
    save_refusal,
    stored_outcome,
)
from storage.postgres_connection import connect_postgres, ensure_storage_parent_dir
from storage.read_only import repositories_are_read_only
from storage.row_codecs import parse_utc as _parse_utc_codec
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
COORDINATION_LOCK_TIMEOUT_MS = 5000

@lru_cache(maxsize=1)
def _load_resource_key_contract() -> tuple[str, int, re.Pattern[str]]:
    """Load the frozen v1 ``resource_key`` pattern and maxLength directly from the contract (C14)."""

    schema_path = Path(__file__).resolve().parents[1] / "contracts/messages/v1/schemas/common.schema.json"
    if schema_path.is_file():
        doc = json.loads(schema_path.read_text(encoding="utf-8"))
        spec = doc["$defs"]["resource_key"]
        pattern = str(spec["pattern"])
        max_len = int(spec["maxLength"])
        return pattern, max_len, re.compile(pattern)
    from custom_messages.wire.models import ResourceKey

    for meta in get_args(ResourceKey)[1:]:
        meta_pattern = getattr(meta, "pattern", None)
        meta_max_len = getattr(meta, "max_length", None)
        if meta_pattern and meta_max_len:
            return str(meta_pattern), int(meta_max_len), re.compile(str(meta_pattern))
    raise RuntimeError("Could not load resource_key pattern from v1 contract.")


RESOURCE_KEY_PATTERN, RESOURCE_KEY_MAX_LEN, _RESOURCE_KEY_RE = _load_resource_key_contract()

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


def parse_utc(raw: datetime | str) -> datetime:
    return _parse_utc_codec(raw)


def format_storage_utc(value: datetime | str) -> str:
    """Fixed-width UTC ISO-8601 string with microseconds so SQL string comparisons always sort chronologically (C13)."""

    return parse_utc(value).isoformat(timespec="microseconds")


def format_wire_timestamp(value: datetime | str) -> str:
    """UTC RFC 3339 timestamp with three fractional digits, matching the v1 wire contract (C15).

    Uses only stdlib ``datetime`` so covered store transactions never trigger lazy wire
    module imports while holding a database write lock.
    """

    moment = parse_utc(value)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def _utc_iso(moment: datetime | str) -> str:
    return format_storage_utc(moment)


def validate_resource_key(key: str) -> str:
    """Validate ``key`` against the frozen v1 ``resource_key`` grammar."""

    raw = str(key or "")
    if not raw or len(raw) > RESOURCE_KEY_MAX_LEN or not _RESOURCE_KEY_RE.fullmatch(raw):
        raise ValueError(f"Invalid coordination resource key: {key!r}")
    return raw


def safe_validate_resource_key(key: str) -> Optional[str]:
    """Return validated ``key`` or ``None`` if it is outside the frozen v1 grammar (never raises)."""

    raw = str(key or "")
    if not raw or len(raw) > RESOURCE_KEY_MAX_LEN or not _RESOURCE_KEY_RE.fullmatch(raw):
        return None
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


def record_ref_to_resource_key(kind: ChangeRecordKind, key: str) -> Optional[tuple[str, str]]:
    """Fallback mapper for straightforward ledger kinds whose key IS the coordination id (C11).

    Knowledge pages (``page_id``) and memory facts (``fact_uuid``) do NOT reverse-parse
    from ledger keys; their stores populate ``PlannedChange.coordination_key`` directly.
    Never raises: returns ``None`` if the key falls outside the frozen v1 grammar.
    """

    raw = str(key or "").strip()
    if not raw:
        return None
    if kind is ChangeRecordKind.FILE:
        candidate = raw if raw.startswith("file:") else f"file:{raw}"
    elif kind is ChangeRecordKind.SCHEDULE:
        candidate = f"record:schedule:{raw}"
    elif kind is ChangeRecordKind.OBJECTIVE:
        candidate = f"record:objective:{raw}"
    elif kind is ChangeRecordKind.HEARTBEAT_ITEM:
        candidate = f"record:heartbeat_item:{raw}"
    else:
        return None
    validated = safe_validate_resource_key(candidate)
    if validated is None:
        return None
    return validated, ""


def _table_present(conn: Any, dialect: SqlDialect, table_name: str) -> bool:
    """Safe catalog check (never aborts a PostgreSQL transaction) for whether ``table_name`` exists."""

    if dialect is POSTGRES:
        row = conn.execute("SELECT to_regclass(%s)", (table_name,)).fetchone()
        return row is not None and row[0] is not None
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def coordination_tables_present(conn: Any, dialect: SqlDialect) -> bool:
    """Safe catalog check (never aborts a PostgreSQL transaction) for whether coordination tables exist."""

    return _table_present(conn, dialect, WORK_CLAIM_RESOURCES_TABLE)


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
        CREATE INDEX IF NOT EXISTS idx_work_claims_root_state
        ON {WORK_CLAIMS_TABLE}(team_id, root_task_id, state)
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
        CREATE INDEX IF NOT EXISTS idx_resource_notes_root
        ON {RESOURCE_NOTES_TABLE}(team_id, root_task_id, state)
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
        CREATE INDEX IF NOT EXISTS idx_work_waits_root_state
        ON {WORK_WAITS_TABLE}(team_id, root_task_id, state)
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


def extend_claim_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    claim_id: str,
    new_ends_at_utc: str,
    new_extensions_used: int,
) -> None:
    """Extend an active claim and its active resource rows in the caller's transaction."""

    p = dialect.bind
    conn.execute(
        f"""
        UPDATE {WORK_CLAIMS_TABLE}
        SET ends_at_utc = {p}, extensions_used = {p}
        WHERE team_id = {p} AND claim_id = {p}
        """,
        (new_ends_at_utc, new_extensions_used, team_id, claim_id),
    )
    conn.execute(
        f"""
        UPDATE {WORK_CLAIM_RESOURCES_TABLE}
        SET ends_at_utc = {p}
        WHERE team_id = {p} AND claim_id = {p} AND state = {p}
        """,
        (new_ends_at_utc, team_id, claim_id, ClaimState.ACTIVE.value),
    )


def end_claim_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    claim_id: str,
    state: ClaimState,
    ended_at_utc: str,
) -> None:
    """Transition a claim and all of its resource rows to a terminal state in the caller's transaction."""

    p = dialect.bind
    conn.execute(
        f"""
        UPDATE {WORK_CLAIMS_TABLE}
        SET state = {p}, ended_at_utc = {p}
        WHERE team_id = {p} AND claim_id = {p}
        """,
        (state.value, ended_at_utc, team_id, claim_id),
    )
    conn.execute(
        f"""
        UPDATE {WORK_CLAIM_RESOURCES_TABLE}
        SET state = {p}
        WHERE team_id = {p} AND claim_id = {p}
        """,
        (state.value, team_id, claim_id),
    )


def insert_resource_note_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    note_id: str,
    resource_key: str,
    person_scope: str,
    request_id: str,
    root_task_id: str,
    person_id: str,
    agent_id: str,
    task_id: str,
    text: str,
    written_at_utc: str,
) -> None:
    """Insert an active coordination note in the caller's transaction."""

    p = dialect.bind
    conn.execute(
        f"""
        INSERT INTO {RESOURCE_NOTES_TABLE} (
            team_id, note_id, resource_key, person_scope, request_id, root_task_id, person_id,
            agent_id, task_id, text, written_at_utc, expires_at_utc, state
        ) VALUES ({', '.join(p for _ in range(13))})
        """,
        (
            team_id,
            note_id,
            resource_key,
            person_scope,
            request_id,
            root_task_id,
            person_id,
            agent_id,
            task_id,
            text,
            written_at_utc,
            "",
            NoteState.ACTIVE.value,
        ),
    )


def end_work_wait_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    wait_id: str,
    ended_why: str,
    ended_at_utc: str,
) -> None:
    """Mark a work wait ended with ``ended_why`` in the caller's transaction."""

    p = dialect.bind
    conn.execute(
        f"""
        UPDATE {WORK_WAITS_TABLE}
        SET state = {p}, ended_why = {p}, ended_at_utc = {p}
        WHERE team_id = {p} AND wait_id = {p}
        """,
        (WaitState.ENDED.value, ended_why, ended_at_utc, team_id, wait_id),
    )


def enqueue_pending_wait_end_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    wait_id: str,
    root_task_id: str,
    task_id: str,
    agent_id: str,
    ended_json: str,
    created_at_utc: str,
) -> None:
    """Stage a ``wait.ended`` notification row in the caller's transaction (idempotent)."""

    p = dialect.bind
    conn.execute(
        f"""
        INSERT INTO {PENDING_WAIT_ENDS_TABLE} (
            team_id, wait_id, root_task_id, task_id, agent_id, ended_json, created_at_utc, published_at_utc
        ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, '')
        ON CONFLICT (team_id, wait_id) DO NOTHING
        """,
        (team_id, wait_id, root_task_id, task_id, agent_id, ended_json, created_at_utc),
    )


def delete_pending_wait_end_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    wait_id: str,
) -> None:
    """Delete a staged ``wait.ended`` row in the caller's transaction."""

    p = dialect.bind
    conn.execute(
        f"DELETE FROM {PENDING_WAIT_ENDS_TABLE} WHERE team_id = {p} AND wait_id = {p}",
        (team_id, wait_id),
    )


def mark_pending_wait_end_published_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    wait_id: str,
    published_at_utc: str,
) -> None:
    """Stamp ``published_at_utc`` on an unpublished ``wait.ended`` row in the caller's transaction."""

    p = dialect.bind
    conn.execute(
        f"UPDATE {PENDING_WAIT_ENDS_TABLE} SET published_at_utc = {p} "
        f"WHERE team_id = {p} AND wait_id = {p} AND published_at_utc = ''",
        (published_at_utc, team_id, wait_id),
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


claim_record_from_row = _row_to_claim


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


note_record_from_row = _row_to_note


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


wait_record_from_row = _row_to_wait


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


def insert_claim_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    claim_id: str,
    request_id: str,
    root_task_id: str,
    person_id: str,
    agent_id: str,
    task_id: str,
    reason: str,
    resources: Sequence[str],
    created_at: datetime | str,
    ends_at: datetime | str,
    extensions_used: int = 0,
) -> ClaimRecord:
    """Insert an active claim and its indexed resource rows inside an already-locked team transaction."""

    p = dialect.bind
    created_iso = format_storage_utc(created_at)
    ends_iso = format_storage_utc(ends_at)
    validated = tuple(validate_resource_key(r) for r in resources)
    conn.execute(
        f"""
        INSERT INTO {WORK_CLAIMS_TABLE} (
            team_id, claim_id, request_id, root_task_id, person_id, agent_id, task_id,
            reason, resources_json, created_at_utc, ends_at_utc, extensions_used, state, ended_at_utc
        ) VALUES ({', '.join([p] * 14)})
        """,
        (
            team_id,
            claim_id,
            request_id,
            root_task_id,
            person_id,
            agent_id,
            task_id,
            reason,
            json.dumps(list(validated)),
            created_iso,
            ends_iso,
            int(extensions_used),
            ClaimState.ACTIVE.value,
            "",
        ),
    )
    for key in validated:
        scope = person_scope_for_key(key, person_id)
        conn.execute(
            f"""
            INSERT INTO {WORK_CLAIM_RESOURCES_TABLE} (
                team_id, claim_id, resource_key, person_scope, request_id, state, ends_at_utc
            ) VALUES ({', '.join([p] * 7)})
            """,
            (team_id, claim_id, key, scope, request_id, ClaimState.ACTIVE.value, ends_iso),
        )
    return ClaimRecord(
        team_id=team_id,
        claim_id=claim_id,
        request_id=request_id,
        root_task_id=root_task_id,
        person_id=person_id,
        agent_id=agent_id,
        task_id=task_id,
        reason=reason,
        resources=validated,
        created_at_utc=created_iso,
        ends_at_utc=ends_iso,
        extensions_used=int(extensions_used),
        state=ClaimState.ACTIVE,
        ended_at_utc="",
    )


def insert_wait_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    wait_id: str,
    request_id: str,
    root_task_id: str,
    task_id: str,
    person_id: str,
    agent_id: str,
    target_type: Literal["resource", "request"],
    resource_key: str = "",
    target_root_task_id: str = "",
    target_request_id: str = "",
    reason: str = "",
    created_at: datetime | str,
    ends_by: datetime | str,
) -> WorkWaitRecord:
    """Allocate a FIFO ``wait_seq`` and insert a waiting row inside an already-locked team transaction."""

    p = dialect.bind
    created_iso = format_storage_utc(created_at)
    ends_iso = format_storage_utc(ends_by)
    scope = ""
    validated_key = ""
    if target_type == "resource":
        validated_key = validate_resource_key(resource_key)
        scope = person_scope_for_key(validated_key, person_id)
    seq = next_wait_seq(conn, dialect, team_id)
    conn.execute(
        f"""
        INSERT INTO {WORK_WAITS_TABLE} (
            team_id, wait_id, seq, request_id, root_task_id, task_id, person_id, agent_id,
            target_type, resource_key, person_scope, target_root_task_id, target_request_id,
            reason, created_at_utc, ends_by_utc, state, ended_why, granted_claim_id, ended_at_utc
        ) VALUES ({', '.join([p] * 20)})
        """,
        (
            team_id,
            wait_id,
            seq,
            request_id,
            root_task_id,
            task_id,
            person_id,
            agent_id,
            target_type,
            validated_key,
            scope,
            target_root_task_id,
            target_request_id,
            reason,
            created_iso,
            ends_iso,
            WaitState.WAITING.value,
            "",
            "",
            "",
        ),
    )
    return WorkWaitRecord(
        team_id=team_id,
        wait_id=wait_id,
        seq=seq,
        request_id=request_id,
        root_task_id=root_task_id,
        task_id=task_id,
        person_id=person_id,
        agent_id=agent_id,
        target_type=target_type,
        resource_key=validated_key,
        person_scope=scope,
        target_root_task_id=target_root_task_id,
        target_request_id=target_request_id,
        reason=reason,
        created_at_utc=created_iso,
        ends_by_utc=ends_iso,
        state=WaitState.WAITING,
    )


def on_record_removed(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    resource_key: str,
    person_scope: str,
    now: datetime | str,
) -> list[PendingWaitEndRecord]:
    """End claims, notes, and waits on a deleted or expired record inside the store's write transaction.

    Follows §7.3 (record keys have nothing under them; file keys name paths so
    file deletion ends no wait) and canonical lock order C10 (caller holds its
    store lock first; this acquires ``lock_team_coordination`` last).
    """

    validated = safe_validate_resource_key(resource_key)
    if validated is None or validated.startswith("file:"):
        return []
    if not coordination_tables_present(conn, dialect):
        return []
    p = dialect.bind
    now_iso = format_storage_utc(now)
    if team_id:
        lock_team_coordination(conn, dialect, team_id)
        team_ids = [team_id]
    else:
        # C30: when team_id is empty (e.g. usermem expiry prune or writer-less delete), lock every
        # team coordination row in deterministic ascending team_id order BEFORE reading any active
        # claims/notes/waits, so a concurrent claim/wait cannot commit on a deleted record.
        if dialect is POSTGRES:
            conn.execute(f"SET LOCAL lock_timeout = '{COORDINATION_LOCK_TIMEOUT_MS}ms'")
            lock_rows = conn.execute(
                f"SELECT team_id FROM {COORDINATION_LOCKS_TABLE} ORDER BY team_id ASC FOR UPDATE"
            ).fetchall()
        else:
            lock_rows = conn.execute(
                f"SELECT team_id FROM {COORDINATION_LOCKS_TABLE} ORDER BY team_id ASC"
            ).fetchall()
        found: set[str] = {str(r[0]) for r in lock_rows if r[0]}
        for table, active_state in (
            (WORK_CLAIM_RESOURCES_TABLE, ClaimState.ACTIVE.value),
            (RESOURCE_NOTES_TABLE, NoteState.ACTIVE.value),
            (WORK_WAITS_TABLE, WaitState.WAITING.value),
        ):
            rows = conn.execute(
                f"SELECT DISTINCT team_id FROM {table} WHERE person_scope = {p} AND state = {p} AND resource_key = {p}",
                (person_scope, active_state, validated),
            ).fetchall()
            for r in rows:
                if r[0]:
                    found.add(str(r[0]))
        team_ids = sorted(found)
        for tid in team_ids:
            lock_team_coordination(conn, dialect, tid)

    staged: list[PendingWaitEndRecord] = []
    for tid in team_ids:
        # 1. End active claim resource entries on this record and close any claim with zero active resources left.
        affected_claims = conn.execute(
            f"""
            SELECT DISTINCT claim_id FROM {WORK_CLAIM_RESOURCES_TABLE}
            WHERE team_id = {p} AND person_scope = {p} AND state = {p} AND resource_key = {p}
            """,
            (tid, person_scope, ClaimState.ACTIVE.value, validated),
        ).fetchall()
        if affected_claims:
            conn.execute(
                f"""
                UPDATE {WORK_CLAIM_RESOURCES_TABLE}
                SET state = {p}
                WHERE team_id = {p} AND person_scope = {p} AND state = {p} AND resource_key = {p}
                """,
                (ClaimState.ENDED.value, tid, person_scope, ClaimState.ACTIVE.value, validated),
            )
            for crow in affected_claims:
                cid = str(crow[0])
                rem_rows = conn.execute(
                    f"""
                    SELECT resource_key FROM {WORK_CLAIM_RESOURCES_TABLE}
                    WHERE team_id = {p} AND claim_id = {p} AND state = {p}
                    ORDER BY resource_key ASC
                    """,
                    (tid, cid, ClaimState.ACTIVE.value),
                ).fetchall()
                if not rem_rows:
                    conn.execute(
                        f"UPDATE {WORK_CLAIMS_TABLE} SET state = {p}, ended_at_utc = {p} WHERE team_id = {p} AND claim_id = {p} AND state = {p}",
                        (ClaimState.ENDED.value, now_iso, tid, cid, ClaimState.ACTIVE.value),
                    )
                else:
                    remaining_keys = [str(r[0]) for r in rem_rows if r[0]]
                    conn.execute(
                        f"UPDATE {WORK_CLAIMS_TABLE} SET resources_json = {p} WHERE team_id = {p} AND claim_id = {p} AND state = {p}",
                        (json.dumps(remaining_keys), tid, cid, ClaimState.ACTIVE.value),
                    )
        # 2. Mark active notes on this record removed.
        conn.execute(
            f"""
            UPDATE {RESOURCE_NOTES_TABLE}
            SET state = {p}, expires_at_utc = {p}
            WHERE team_id = {p} AND person_scope = {p} AND state = {p} AND resource_key = {p}
            """,
            (NoteState.REMOVED.value, now_iso, tid, person_scope, NoteState.ACTIVE.value, validated),
        )
        # 3. End waiting rows on this record without a grant and stage wait.ended(record_removed).
        wait_rows = conn.execute(
            f"""
            SELECT wait_id, root_task_id, task_id, agent_id FROM {WORK_WAITS_TABLE}
            WHERE team_id = {p} AND person_scope = {p} AND state = {p} AND resource_key = {p}
            ORDER BY seq ASC
            """,
            (tid, person_scope, WaitState.WAITING.value, validated),
        ).fetchall()
        if wait_rows:
            conn.execute(
                f"""
                UPDATE {WORK_WAITS_TABLE}
                SET state = {p}, ended_why = 'record_removed', ended_at_utc = {p}
                WHERE team_id = {p} AND person_scope = {p} AND state = {p} AND resource_key = {p}
                """,
                (WaitState.ENDED.value, now_iso, tid, person_scope, WaitState.WAITING.value, validated),
            )
            ended_payload = {"why": "record_removed"}
            ended_json = json.dumps(ended_payload, separators=(",", ":"), sort_keys=True)
            for wrow in wait_rows:
                wait_id, root_tid, tid_task, ag_id = str(wrow[0]), str(wrow[1]), str(wrow[2]), str(wrow[3] or "")
                conn.execute(
                    f"""
                    INSERT INTO {PENDING_WAIT_ENDS_TABLE} (
                        team_id, wait_id, root_task_id, task_id, agent_id, ended_json, created_at_utc, published_at_utc
                    ) VALUES ({', '.join([p] * 8)})
                    ON CONFLICT (team_id, wait_id) DO NOTHING
                    """,
                    (tid, wait_id, root_tid, tid_task, ag_id, ended_json, now_iso, ""),
                )
                staged.append(
                    PendingWaitEndRecord(
                        team_id=tid,
                        wait_id=wait_id,
                        root_task_id=root_tid,
                        task_id=tid_task,
                        agent_id=ag_id,
                        ended=ended_payload,
                        created_at_utc=now_iso,
                    )
                )
    return staged


def list_pending_wait_ends(conn: Any, dialect: SqlDialect, *, team_id: str) -> list[PendingWaitEndRecord]:
    """List unpublished ``wait.ended`` records staged for ``team_id`` in creation order."""

    p = dialect.bind
    rows = conn.execute(
        f"""
        SELECT team_id, wait_id, root_task_id, task_id, agent_id, ended_json, created_at_utc, published_at_utc
        FROM {PENDING_WAIT_ENDS_TABLE}
        WHERE team_id = {p} AND published_at_utc = ''
        ORDER BY created_at_utc ASC, wait_id ASC
        """,
        (team_id,),
    ).fetchall()
    return [
        PendingWaitEndRecord(
            team_id=str(r[0]),
            wait_id=str(r[1]),
            root_task_id=str(r[2]),
            task_id=str(r[3]),
            agent_id=str(r[4] or ""),
            ended=json.loads(str(r[5])),
            created_at_utc=str(r[6]),
            published_at_utc=str(r[7] or ""),
        )
        for r in rows
    ]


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

    # -- OutcomeStore interface for storage.command_outcomes.CommandOnce (C05) -----------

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

    def purge_command_outcomes(self, now: datetime) -> int:
        with self.connect() as conn:
            conn.begin_write()
            purged = purge_expired(conn, self.dialect, now)
            conn.commit()
            return purged

    def ensure_team_coordination_lock_row(self, team_id: str) -> None:
        """Ensure the team's lock row exists in ``coordination_team_locks`` before any first claim/wait (C33)."""

        if not team_id or repositories_are_read_only():
            return
        p = self.dialect.bind
        with self.connect() as conn:
            conn.begin_write()
            conn.execute(
                f"INSERT INTO {COORDINATION_LOCKS_TABLE} (team_id, wait_seq) VALUES ({p}, 0) "
                "ON CONFLICT (team_id) DO NOTHING",
                (team_id,),
            )
            conn.commit()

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

    def next_wait_seq(self, team_id: str) -> int:
        with self.connect() as conn:
            conn.begin_write()
            seq = next_wait_seq(conn, self.dialect, team_id)
            conn.commit()
            return seq

    def delete_person_records(self, person_id: str) -> dict[str, int]:
        with self.connect() as conn:
            conn.begin_write()
            deleted = delete_person_coordination_records(conn, self.dialect, person_id=person_id)
            conn.commit()
            return deleted

    def prune_batch(
        self,
        *,
        before: datetime,
        team_id: Optional[str] = None,
        batch_size: int = 500,
        dry_run: bool = False,
    ) -> CoordinationPruneBatch:
        with self.connect() as conn:
            if not dry_run:
                conn.begin_write()
            result = prune_coordination_batch(
                conn,
                self.dialect,
                before=before,
                team_id=team_id,
                batch_size=batch_size,
                dry_run=dry_run,
            )
            if not dry_run:
                conn.commit()
            return result


@dataclass(frozen=True)
class RootCoordinationSnapshot:
    """Live claims and earliest active wait for one root task in ``tasks.inventory.reply``."""

    claims: tuple[ClaimRecord, ...] = ()
    claims_total: int = 0
    earliest_wait: Optional[WorkWaitRecord] = None
    wait_target_title: str = ""


@dataclass(frozen=True)
class CoordinationPruneBatch:
    """Counts from one coordination retention batch (live delete or dry-run count)."""

    claims: int = 0
    claim_resources: int = 0
    waits: int = 0
    pending_wait_ends: int = 0
    notes: int = 0
    more_remaining: bool = False


def delete_person_coordination_records(
    conn: Any,
    dialect: SqlDialect,
    *,
    person_id: str,
    departed_request_ids: Sequence[tuple[str, str]] = (),
    now: Optional[datetime] = None,
    on_team_resources_freed: Optional[Any] = None,
) -> dict[str, int]:
    """Delete all coordination rows belonging to or scoped to a departed person (A1, C22, caller commits).

    Obeys the canonical lock order (C10): callers in ``PersonDepartureRepository.delete_person_records``
    delete covered-store rows first, then call this function which acquires ``lock_team_coordination``
    in deterministic sorted ``team_id`` order before deleting coordination rows.

    Also ends any other person's active ``target_type='request'`` waits targeting one of the departed
    person's requests (staging ``wait.ended(why='request_ended')``), and collects active team-space
    resource keys freed by the deletion so the CP6 FIFO granter can evaluate queued waiters in the
    same transaction via ``on_team_resources_freed``.
    """

    target_person = str(person_id or "").strip()
    if not target_person or not coordination_tables_present(conn, dialect):
        return {}
    p = dialect.bind
    now_dt = now or datetime.now(timezone.utc)
    now_iso = _utc_iso(now_dt)

    team_ids: set[str] = {str(t) for t, _ in departed_request_ids if t}
    for sql, params in (
        (f"SELECT DISTINCT team_id FROM {WORK_CLAIMS_TABLE} WHERE person_id = {p}", (target_person,)),
        (f"SELECT DISTINCT team_id FROM {WORK_CLAIM_RESOURCES_TABLE} WHERE person_scope = {p}", (target_person,)),
        (
            f"SELECT DISTINCT team_id FROM {WORK_WAITS_TABLE} WHERE person_id = {p} OR person_scope = {p}",
            (target_person, target_person),
        ),
        (
            f"SELECT DISTINCT team_id FROM {RESOURCE_NOTES_TABLE} WHERE person_id = {p} OR person_scope = {p}",
            (target_person, target_person),
        ),
    ):
        for row in conn.execute(sql, params).fetchall():
            if row[0]:
                team_ids.add(str(row[0]))

    for team_id in sorted(team_ids):
        lock_team_coordination(conn, dialect, team_id)

    deleted: dict[str, int] = {}

    claim_rows = conn.execute(
        f"""
        SELECT team_id, claim_id, request_id, state, ends_at_utc FROM {WORK_CLAIMS_TABLE} WHERE person_id = {p}
        """,
        (target_person,),
    ).fetchall()
    extra_claim_rows = conn.execute(
        f"SELECT DISTINCT team_id, claim_id FROM {WORK_CLAIM_RESOURCES_TABLE} WHERE person_scope = {p}",
        (target_person,),
    ).fetchall()
    claim_pairs_set: set[tuple[str, str]] = {(str(r[0]), str(r[1])) for r in claim_rows}
    for r in extra_claim_rows:
        claim_pairs_set.add((str(r[0]), str(r[1])))
    claim_pairs = sorted(claim_pairs_set)

    # Collect active team-space resource keys freed by deleting the departed person's live claims (C22).
    freed_by_team: dict[str, list[str]] = {}
    all_departed_reqs: dict[str, set[str]] = {}
    for t_id, req_id in departed_request_ids:
        if t_id and req_id:
            all_departed_reqs.setdefault(str(t_id), set()).add(str(req_id))
    for r in claim_rows:
        t_id, c_id, req_id, c_state, c_ends = str(r[0]), str(r[1]), str(r[2]), str(r[3]), str(r[4])
        if req_id:
            all_departed_reqs.setdefault(t_id, set()).add(req_id)
        if c_state == ClaimState.ACTIVE.value and c_ends > now_iso:
            r_rows = conn.execute(
                f"SELECT resource_key FROM {WORK_CLAIM_RESOURCES_TABLE} "
                f"WHERE team_id = {p} AND claim_id = {p} AND person_scope = ''",
                (t_id, c_id),
            ).fetchall()
            for rr in r_rows:
                freed_by_team.setdefault(t_id, []).append(str(rr[0]))

    res_deleted = 0
    for team_id, claim_id in claim_pairs:
        cur = conn.execute(
            f"DELETE FROM {WORK_CLAIM_RESOURCES_TABLE} WHERE team_id = {p} AND claim_id = {p}",
            (team_id, claim_id),
        )
        res_deleted += int(cur.rowcount or 0)
    cur = conn.execute(
        f"DELETE FROM {WORK_CLAIM_RESOURCES_TABLE} WHERE person_scope = {p}",
        (target_person,),
    )
    res_deleted += int(cur.rowcount or 0)
    if res_deleted:
        deleted[WORK_CLAIM_RESOURCES_TABLE] = res_deleted

    claims_deleted = 0
    for team_id, claim_id in claim_pairs:
        cur = conn.execute(
            f"DELETE FROM {WORK_CLAIMS_TABLE} WHERE team_id = {p} AND claim_id = {p}",
            (team_id, claim_id),
        )
        claims_deleted += int(cur.rowcount or 0)
    if claims_deleted:
        deleted[WORK_CLAIMS_TABLE] = claims_deleted

    wait_rows = conn.execute(
        f"""
        SELECT team_id, wait_id, request_id, state, target_type, resource_key, person_scope, ends_by_utc
        FROM {WORK_WAITS_TABLE}
        WHERE person_id = {p} OR person_scope = {p}
        """,
        (target_person, target_person),
    ).fetchall()
    wait_pairs = [(str(r[0]), str(r[1])) for r in wait_rows]
    for r in wait_rows:
        t_id, _w_id, w_req, w_state, w_ttype, w_rkey, w_scope, w_ends = (
            str(r[0]),
            str(r[1]),
            str(r[2]),
            str(r[3]),
            str(r[4]),
            str(r[5]),
            str(r[6]),
            str(r[7]),
        )
        if t_id and w_req:
            all_departed_reqs.setdefault(t_id, set()).add(w_req)
        if (
            t_id
            and w_state == WaitState.WAITING.value
            and w_ttype == "resource"
            and w_scope == ""
            and w_rkey
            and w_ends > now_iso
        ):
            freed_by_team.setdefault(t_id, []).append(w_rkey)

    pending_deleted = 0
    for team_id, wait_id in wait_pairs:
        cur = conn.execute(
            f"DELETE FROM {PENDING_WAIT_ENDS_TABLE} WHERE team_id = {p} AND wait_id = {p}",
            (team_id, wait_id),
        )
        pending_deleted += int(cur.rowcount or 0)
    if pending_deleted:
        deleted[PENDING_WAIT_ENDS_TABLE] = pending_deleted

    waits_deleted = 0
    for team_id, wait_id in wait_pairs:
        cur = conn.execute(
            f"DELETE FROM {WORK_WAITS_TABLE} WHERE team_id = {p} AND wait_id = {p}",
            (team_id, wait_id),
        )
        waits_deleted += int(cur.rowcount or 0)
    if waits_deleted:
        deleted[WORK_WAITS_TABLE] = waits_deleted

    cur = conn.execute(
        f"DELETE FROM {RESOURCE_NOTES_TABLE} WHERE person_id = {p} OR person_scope = {p}",
        (target_person, target_person),
    )
    notes_deleted = int(cur.rowcount or 0)
    if notes_deleted:
        deleted[RESOURCE_NOTES_TABLE] = notes_deleted

    # End any remaining active waits (e.g. another person's) whose target was one of the departed person's requests (C22).
    for team_id, req_ids in sorted(all_departed_reqs.items()):
        if not req_ids:
            continue
        sorted_reqs = sorted(req_ids)
        placeholders = ", ".join(p for _ in sorted_reqs)
        dep_waits = conn.execute(
            f"""
            SELECT wait_id, root_task_id, task_id, agent_id, target_root_task_id
            FROM {WORK_WAITS_TABLE}
            WHERE team_id = {p} AND target_type = 'request' AND state = {p}
              AND target_request_id IN ({placeholders})
            """,
            (team_id, WaitState.WAITING.value, *sorted_reqs),
        ).fetchall()
        for wrow in dep_waits:
            w_id, w_root, w_task, w_agent, target_root = (
                str(wrow[0]),
                str(wrow[1]),
                str(wrow[2]),
                str(wrow[3]),
                str(wrow[4]),
            )
            conn.execute(
                f"""
                UPDATE {WORK_WAITS_TABLE}
                SET state = {p}, ended_why = 'request_ended', ended_at_utc = {p}
                WHERE team_id = {p} AND wait_id = {p}
                """,
                (WaitState.ENDED.value, now_iso, team_id, w_id),
            )
            ended_payload = json.dumps(
                {"why": "request_ended", "other_root_task_id": target_root or w_root},
                sort_keys=True,
                separators=(",", ":"),
            )
            conn.execute(
                f"""
                INSERT INTO {PENDING_WAIT_ENDS_TABLE} (
                    team_id, wait_id, root_task_id, task_id, agent_id, ended_json, created_at_utc, published_at_utc
                ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, '')
                ON CONFLICT (team_id, wait_id) DO NOTHING
                """,
                (team_id, w_id, w_root, w_task, w_agent, ended_payload, now_iso),
            )

    if freed_by_team:
        logger.info(
            "Departed person's active team-resource claims were deleted; running FIFO granter in-transaction. "
            "event=shared_work_departure_freed person_id=%s teams=%s resource_count=%d",
            target_person,
            ",".join(sorted(freed_by_team)),
            sum(len(v) for v in freed_by_team.values()),
        )
        for team_id, keys in sorted(freed_by_team.items()):
            unique_keys = sorted(set(keys))
            lock_team_coordination(conn, dialect, team_id)
            grant_eligible_waits_tx(
                conn,
                dialect,
                team_id=team_id,
                freed_resources=[(k, "") for k in unique_keys],
                now=now_dt,
            )
            if on_team_resources_freed is not None:
                on_team_resources_freed(conn, dialect, team_id=team_id, resource_keys=unique_keys, now=now_dt)

    return deleted


def _clean_short_text(value: Any, *, max_len: int, fallback: str) -> str:
    cleaned = " ".join(str(value or "").split()).strip()
    if not cleaned:
        return fallback
    return cleaned[:max_len]


def record_exists_readonly(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    resource_key: str,
    person_scope: str,
    now: datetime,
) -> bool:
    """Read-only record-existence check under ``lock_team_coordination`` (C10, C19).

    Never acquires any covered store write lock, preserving canonical lock order
    (store locks first, ``lock_team_coordination`` last). Non-``record:`` keys always
    return True; if a store table has not been initialized in this database, returns True.
    """

    if not resource_key.startswith("record:"):
        return True
    p = dialect.bind
    now_iso = _utc_iso(now)

    if resource_key.startswith("record:memory_fact:"):
        if not _table_present(conn, dialect, "pinned_memory_facts_active"):
            return True
        parts = resource_key.split(":", 3)
        if len(parts) != 4 or not parts[3].isdigit():
            return False
        bank = parts[2]
        mem_id = int(parts[3])
        if bank == "usermem":
            row = conn.execute(
                f"""
                SELECT 1 FROM pinned_memory_facts_active
                WHERE bank = {p} AND canonical_user_id = {p} AND memory_id = {p}
                  AND (invalid_after_utc IS NULL OR invalid_after_utc = '' OR invalid_after_utc > {p})
                LIMIT 1
                """,
                (bank, person_scope, mem_id, now_iso),
            ).fetchone()
        else:
            row = conn.execute(
                f"""
                SELECT 1 FROM pinned_memory_facts_active
                WHERE bank = {p} AND team_id = {p} AND memory_id = {p}
                  AND (invalid_after_utc IS NULL OR invalid_after_utc = '' OR invalid_after_utc > {p})
                LIMIT 1
                """,
                (bank, team_id, mem_id, now_iso),
            ).fetchone()
        return row is not None

    if resource_key.startswith("record:schedule:"):
        if not _table_present(conn, dialect, "scheduled_messages"):
            return True
        sched_id = resource_key.removeprefix("record:schedule:")
        row = conn.execute(
            f"""
            SELECT 1 FROM scheduled_messages
            WHERE schedule_id = {p}
              AND (expires_at_utc IS NULL OR expires_at_utc = '' OR expires_at_utc > {p})
            LIMIT 1
            """,
            (sched_id, now_iso),
        ).fetchone()
        return row is not None

    if resource_key.startswith("record:objective:"):
        if not _table_present(conn, dialect, "objectives"):
            return True
        obj_id = resource_key.removeprefix("record:objective:")
        row = conn.execute(
            f"""
            SELECT 1 FROM objectives
            WHERE objective_id = {p}
              AND status <> 'deleted'
              AND (team_id IS NULL OR team_id = '' OR team_id = {p})
            LIMIT 1
            """,
            (obj_id, team_id),
        ).fetchone()
        return row is not None

    if resource_key.startswith("record:heartbeat_item:"):
        if not _table_present(conn, dialect, "heartbeat_items"):
            return True
        hb_id = resource_key.removeprefix("record:heartbeat_item:")
        row = conn.execute(
            f"SELECT 1 FROM heartbeat_items WHERE heartbeat_item_id = {p} LIMIT 1",
            (hb_id,),
        ).fetchone()
        return row is not None

    if resource_key.startswith("record:knowledge_page:"):
        if not _table_present(conn, dialect, "knowledge_pages"):
            return True
        parts = resource_key.split(":", 3)
        if len(parts) != 4:
            return False
        space, slug = parts[2], parts[3]
        if space == "personal":
            row = conn.execute(
                f"""
                SELECT status FROM knowledge_pages
                WHERE team_id = {p} AND space = {p} AND owner_person_id = {p} AND slug = {p}
                LIMIT 1
                """,
                (team_id, space, person_scope, slug),
            ).fetchone()
        else:
            row = conn.execute(
                f"""
                SELECT status FROM knowledge_pages
                WHERE team_id = {p} AND space = {p} AND slug = {p}
                LIMIT 1
                """,
                (team_id, space, slug),
            ).fetchone()
        if row is not None:
            return str(row[0]) == "active"
        if _table_present(conn, dialect, "knowledge_redirects"):
            if space == "personal":
                redir = conn.execute(
                    f"""
                    SELECT 1 FROM knowledge_redirects
                    WHERE team_id = {p} AND space = {p} AND owner_person_id = {p} AND from_slug = {p}
                    LIMIT 1
                    """,
                    (team_id, space, person_scope, slug),
                ).fetchone()
            else:
                redir = conn.execute(
                    f"""
                    SELECT 1 FROM knowledge_redirects
                    WHERE team_id = {p} AND space = {p} AND from_slug = {p}
                    LIMIT 1
                    """,
                    (team_id, space, slug),
                ).fetchone()
            if redir is not None:
                return False
        return True

    return True


def _stage_pending_wait_end_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    wait_id: str,
    root_task_id: str,
    task_id: str,
    agent_id: str,
    ended: dict[str, Any],
    now_iso: str,
) -> None:
    p = dialect.bind
    payload = json.dumps(ended, sort_keys=True, separators=(",", ":"))
    conn.execute(
        f"""
        INSERT INTO {PENDING_WAIT_ENDS_TABLE} (
            team_id, wait_id, root_task_id, task_id, agent_id, ended_json, created_at_utc, published_at_utc
        ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, '')
        ON CONFLICT (team_id, wait_id) DO NOTHING
        """,
        (team_id, wait_id, root_task_id, task_id, agent_id, payload, now_iso),
    )


def _format_notes_for_waiter_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    waiter: WorkWaitRecord,
    resource_key: str,
    person_scope: str,
    now: datetime,
) -> tuple[list[dict[str, Any]], int]:
    notes, total = list_resource_notes(
        conn,
        dialect,
        team_id=team_id,
        resource_key=resource_key,
        person_scope=person_scope,
        now=now,
        limit=MAX_LIST_ITEMS,
    )
    same_person_reqs = sorted(
        {
            n.request_id
            for n in notes
            if waiter.person_id and n.person_id == waiter.person_id and n.request_id != waiter.request_id
        }
    )
    titles: dict[str, str] = {}
    if same_person_reqs:
        p = dialect.bind
        placeholders = ", ".join(p for _ in same_person_reqs)
        trows = conn.execute(
            f"SELECT request_id, {CHANGE_REQUESTS_TITLE_COLUMN} FROM {CHANGE_REQUESTS_TABLE} "
            f"WHERE team_id = {p} AND request_id IN ({placeholders})",
            (team_id, *same_person_reqs),
        ).fetchall()
        titles = {
            str(r[0]): _clean_short_text(r[1], max_len=REQUEST_TITLE_MAX_CHARS, fallback="Request") for r in trows
        }

    formatted: list[dict[str, Any]] = []
    for n in notes:
        text = _clean_short_text(n.text, max_len=NOTE_MAX_CHARS, fallback="Note")
        written_ts = format_wire_timestamp(parse_utc(n.written_at_utc))
        if n.request_id == waiter.request_id:
            formatted.append({"whose": "this_request", "note_id": n.note_id, "text": text, "written_at": written_ts})
        elif not n.person_id:
            formatted.append({"whose": "team_maintenance", "note_id": n.note_id, "text": text, "written_at": written_ts})
        elif waiter.person_id and n.person_id == waiter.person_id:
            formatted.append(
                {
                    "whose": "same_person",
                    "note_id": n.note_id,
                    "root_task_id": n.root_task_id,
                    "title": titles.get(n.request_id, "Request"),
                    "text": text,
                    "written_at": written_ts,
                }
            )
        else:
            formatted.append({"whose": "another_member"})
    return formatted, total


def grant_eligible_waits_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    freed_resources: Sequence[tuple[str, str]],
    now: datetime,
) -> list[str]:
    """Grant eligible queued resource waits in strict FIFO order inside an active team coordination lock.

    Enforces Revision 5 + 2026-11-06 rules:
    - Holds back a wait while ANY live overlapping claim exists (including a claim made by the
      waiting request itself under its own pending wait: 2026-11-06 holdback rule).
    - Preserves FIFO waiter place: skips any wait if another request holds an earlier overlapping wait.
    - Checks read-only record existence (C10/C19): if a waited record was removed, ends the wait with
      ``record_removed`` instead of granting.
    - Grants a fresh 15-minute claim on ``wait.resource_key`` and ends the waiting request's other
      overlapping waits on or under ``wait.resource_key`` with the same grant, staging one
      ``wait.ended`` outbox row per ended wait.

    Returns the list of granted ``claim_id`` values.
    """

    if not freed_resources or not coordination_tables_present(conn, dialect):
        return []
    now_dt = parse_utc(now)
    now_iso = _utc_iso(now_dt)
    p = dialect.bind

    candidates_by_id: dict[str, WorkWaitRecord] = {}
    unique_freed = sorted({(str(k), str(s)) for k, s in freed_resources if k})
    for rkey, scope in unique_freed:
        for w in find_overlapping_waits(
            conn,
            dialect,
            team_id=team_id,
            resource_key=rkey,
            person_scope=scope,
            now=now_dt,
        ):
            candidates_by_id[w.wait_id] = w

    ordered = sorted(candidates_by_id.values(), key=lambda w: w.seq)
    handled_wait_ids: set[str] = set()
    granted_claim_ids: list[str] = []

    for w in ordered:
        if w.wait_id in handled_wait_ids:
            continue
        # Re-verify wait is still WAITING (in case an earlier sibling grant or record_removed ended it).
        still_row = conn.execute(
            f"SELECT state, ends_by_utc FROM {WORK_WAITS_TABLE} WHERE team_id = {p} AND wait_id = {p}",
            (team_id, w.wait_id),
        ).fetchone()
        if still_row is None or str(still_row[0]) != WaitState.WAITING.value or str(still_row[1]) <= now_iso:
            continue

        # F8/C10/C19: check record existence BEFORE live-claim short-circuit so an expired/removed
        # record shadowed by an unexpired claim immediately ends both the claim and waits with
        # record_removed instead of stranding them until claim expiry.
        if w.resource_key.startswith("record:") and not record_exists_readonly(
            conn,
            dialect,
            team_id=team_id,
            resource_key=w.resource_key,
            person_scope=w.person_scope,
            now=now_dt,
        ):
            staged_removed = on_record_removed(
                conn,
                dialect,
                team_id=team_id,
                resource_key=w.resource_key,
                person_scope=w.person_scope,
                now=now_dt,
            )
            for item in staged_removed:
                handled_wait_ids.add(item.wait_id)
            handled_wait_ids.add(w.wait_id)
            continue

        # 2026-11-06 holdback: ANY live overlapping claim (including w.request_id's own claim) blocks grant.
        live_claims = find_overlapping_claims(
            conn,
            dialect,
            team_id=team_id,
            resource_key=w.resource_key,
            person_scope=w.person_scope,
            now=now_dt,
        )
        if live_claims:
            continue

        # FIFO place protection: another request with an earlier overlapping wait keeps its place.
        overlapping_waits = find_overlapping_waits(
            conn,
            dialect,
            team_id=team_id,
            resource_key=w.resource_key,
            person_scope=w.person_scope,
            now=now_dt,
        )
        if any(other.request_id != w.request_id and other.seq < w.seq for other in overlapping_waits):
            continue

        claim_id = new_id("clm")
        ends_at = now_dt + CLAIM_INITIAL_DURATION
        reason = _clean_short_text(w.reason, max_len=500, fallback="Working on shared resource")
        claim = insert_claim_tx(
            conn,
            dialect,
            team_id=team_id,
            claim_id=claim_id,
            request_id=w.request_id,
            root_task_id=w.root_task_id,
            person_id=w.person_id,
            agent_id=w.agent_id,
            task_id=w.task_id,
            reason=reason,
            resources=[w.resource_key],
            created_at=now_dt,
            ends_at=ends_at,
        )
        claim_wire = {
            "claim_id": claim.claim_id,
            "resources": list(claim.resources),
            "reason": reason,
            "ends_at": format_wire_timestamp(ends_at),
            "extensions_left": CLAIM_MAX_EXTENSIONS,
        }

        # End w AND every other waiting wait of w.request_id on or under w.resource_key with the same grant.
        co_granted: list[WorkWaitRecord] = [w]
        for other in overlapping_waits:
            if other.wait_id == w.wait_id or other.request_id != w.request_id:
                continue
            if other.resource_key == w.resource_key or (
                is_folder_key(w.resource_key) and other.resource_key.startswith(w.resource_key)
            ):
                co_granted.append(other)

        for gw in co_granted:
            conn.execute(
                f"""
                UPDATE {WORK_WAITS_TABLE}
                SET state = {p}, ended_why = 'claim_granted', granted_claim_id = {p}, ended_at_utc = {p}
                WHERE team_id = {p} AND wait_id = {p}
                """,
                (WaitState.GRANTED.value, claim_id, now_iso, team_id, gw.wait_id),
            )
            notes_wire, notes_total = _format_notes_for_waiter_tx(
                conn,
                dialect,
                team_id=team_id,
                waiter=gw,
                resource_key=gw.resource_key,
                person_scope=gw.person_scope,
                now=now_dt,
            )
            _stage_pending_wait_end_tx(
                conn,
                dialect,
                team_id=team_id,
                wait_id=gw.wait_id,
                root_task_id=gw.root_task_id,
                task_id=gw.task_id,
                agent_id=gw.agent_id,
                ended={
                    "why": "claim_granted",
                    "claim": claim_wire,
                    "notes": notes_wire,
                    "notes_total": notes_total,
                },
                now_iso=now_iso,
            )
            handled_wait_ids.add(gw.wait_id)

        granted_claim_ids.append(claim_id)

    return granted_claim_ids


def end_request_coordination_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    request_id: str = "",
    root_task_id: str = "",
    now: datetime,
) -> dict[str, int]:
    """End a finished/stopped request's claims, start its notes' 1-day TTL, end its waits, and wake waiters (C27, C01).

    Runs in the same transaction as ``storage.change_ledger.close_request`` and terminal root-task
    custody transitions under ``lock_team_coordination``.
    """

    if not team_id or (not request_id and not root_task_id) or not coordination_tables_present(conn, dialect):
        return {
            "claims_ended": 0,
            "notes_timed": 0,
            "waits_cancelled": 0,
            "request_waiters_woken": 0,
            "grants_made": 0,
        }

    now_dt = parse_utc(now)
    now_iso = _utc_iso(now_dt)
    note_expires_iso = _utc_iso(now_dt + NOTE_POST_REQUEST_TTL)
    p = dialect.bind

    lock_team_coordination(conn, dialect, team_id)

    # Resolve both request_id and root_task_id from change_requests when one is omitted.
    req_ids: set[str] = {request_id} if request_id else set()
    root_ids: set[str] = {root_task_id} if root_task_id else set()
    if request_id and not root_task_id:
        rrow = conn.execute(
            f"SELECT root_task_id FROM {CHANGE_REQUESTS_TABLE} WHERE team_id = {p} AND request_id = {p}",
            (team_id, request_id),
        ).fetchone()
        if rrow is not None and rrow[0]:
            root_ids.add(str(rrow[0]))
    elif root_task_id and not request_id:
        rrows = conn.execute(
            f"SELECT request_id FROM {CHANGE_REQUESTS_TABLE} WHERE team_id = {p} AND root_task_id = {p}",
            (team_id, root_task_id),
        ).fetchall()
        for rrow in rrows:
            if rrow[0]:
                req_ids.add(str(rrow[0]))
    if root_task_id:
        req_ids.add(root_task_id)
    if request_id:
        root_ids.add(request_id)

    sorted_reqs = sorted(req_ids)
    sorted_roots = sorted(root_ids)
    req_ph = ", ".join(p for _ in sorted_reqs)
    root_ph = ", ".join(p for _ in sorted_roots)

    # 1. End all ACTIVE claims owned by this request (index-backed queries on request_id and root_task_id, C32).
    claim_ids_set: set[str] = set()
    for col, vals, ph in (("request_id", sorted_reqs, req_ph), ("root_task_id", sorted_roots, root_ph)):
        for crow in conn.execute(
            f"SELECT claim_id FROM {WORK_CLAIMS_TABLE} WHERE team_id = {p} AND {col} IN ({ph}) AND state = {p}",
            (team_id, *vals, ClaimState.ACTIVE.value),
        ).fetchall():
            claim_ids_set.add(str(crow[0]))
    freed_resources: list[tuple[str, str]] = []
    claims_ended = 0
    for cid in sorted(claim_ids_set):
        rrows = conn.execute(
            f"SELECT resource_key, person_scope FROM {WORK_CLAIM_RESOURCES_TABLE} WHERE team_id = {p} AND claim_id = {p}",
            (team_id, cid),
        ).fetchall()
        for rr in rrows:
            freed_resources.append((str(rr[0]), str(rr[1])))
        conn.execute(
            f"UPDATE {WORK_CLAIMS_TABLE} SET state = {p}, ended_at_utc = {p} WHERE team_id = {p} AND claim_id = {p}",
            (ClaimState.ENDED.value, now_iso, team_id, cid),
        )
        conn.execute(
            f"UPDATE {WORK_CLAIM_RESOURCES_TABLE} SET state = {p} WHERE team_id = {p} AND claim_id = {p}",
            (ClaimState.ENDED.value, team_id, cid),
        )
        claims_ended += 1

    # 2. Start the 1-day post-request TTL on this request's active notes (index-backed updates, C32).
    notes_timed = 0
    for col, vals, ph in (("request_id", sorted_reqs, req_ph), ("root_task_id", sorted_roots, root_ph)):
        cur_notes = conn.execute(
            f"""
            UPDATE {RESOURCE_NOTES_TABLE}
            SET expires_at_utc = {p}
            WHERE team_id = {p} AND {col} IN ({ph}) AND state = {p} AND expires_at_utc = ''
            """,
            (note_expires_iso, team_id, *vals, NoteState.ACTIVE.value),
        )
        notes_timed += int(cur_notes.rowcount or 0)

    # 3. End all WAITING waits owned BY this request silently (index-backed lookups, C32).
    own_waits_map: dict[str, tuple[str, str, str]] = {}
    for col, vals, ph in (("request_id", sorted_reqs, req_ph), ("root_task_id", sorted_roots, root_ph)):
        for wrow in conn.execute(
            f"""
            SELECT wait_id, target_type, resource_key, person_scope FROM {WORK_WAITS_TABLE}
            WHERE team_id = {p} AND {col} IN ({ph}) AND state = {p}
            """,
            (team_id, *vals, WaitState.WAITING.value),
        ).fetchall():
            own_waits_map[str(wrow[0])] = (str(wrow[1]), str(wrow[2]), str(wrow[3]))
    waits_cancelled = 0
    for wid, (ttype, rkey, pscope) in sorted(own_waits_map.items()):
        conn.execute(
            f"""
            UPDATE {WORK_WAITS_TABLE}
            SET state = {p}, ended_why = 'cancelled', ended_at_utc = {p}
            WHERE team_id = {p} AND wait_id = {p}
            """,
            (WaitState.ENDED.value, now_iso, team_id, wid),
        )
        if ttype == "resource" and rkey:
            freed_resources.append((rkey, pscope))
        waits_cancelled += 1

    # Remove any unsent pending wait.ended rows targeting this ended request's own tasks.
    conn.execute(
        f"""
        DELETE FROM {PENDING_WAIT_ENDS_TABLE}
        WHERE team_id = {p} AND published_at_utc = ''
          AND root_task_id IN ({root_ph})
        """,
        (team_id, *sorted_roots),
    )

    # 4. Wake other requests waiting specifically for THIS request (why='request_ended').
    other_root_label = root_task_id or (sorted_roots[0] if sorted_roots else request_id)
    req_waiters = conn.execute(
        f"""
        SELECT wait_id, root_task_id, task_id, agent_id, target_root_task_id
        FROM {WORK_WAITS_TABLE}
        WHERE team_id = {p} AND target_type = 'request' AND state = {p} AND ends_by_utc > {p}
          AND (target_request_id IN ({req_ph}) OR target_root_task_id IN ({root_ph}))
        """,
        (team_id, WaitState.WAITING.value, now_iso, *sorted_reqs, *sorted_roots),
    ).fetchall()
    request_waiters_woken = 0
    for rw in req_waiters:
        w_id, w_root, w_task, w_agent, target_root = (
            str(rw[0]),
            str(rw[1]),
            str(rw[2]),
            str(rw[3]),
            str(rw[4]),
        )
        conn.execute(
            f"""
            UPDATE {WORK_WAITS_TABLE}
            SET state = {p}, ended_why = 'request_ended', ended_at_utc = {p}
            WHERE team_id = {p} AND wait_id = {p}
            """,
            (WaitState.ENDED.value, now_iso, team_id, w_id),
        )
        _stage_pending_wait_end_tx(
            conn,
            dialect,
            team_id=team_id,
            wait_id=w_id,
            root_task_id=w_root,
            task_id=w_task,
            agent_id=w_agent,
            ended={"why": "request_ended", "other_root_task_id": target_root or other_root_label},
            now_iso=now_iso,
        )
        request_waiters_woken += 1

    # 5. Run FIFO claim granter for every freed resource in the same transaction.
    grants = grant_eligible_waits_tx(
        conn,
        dialect,
        team_id=team_id,
        freed_resources=freed_resources,
        now=now_dt,
    )
    return {
        "claims_ended": claims_ended,
        "notes_timed": notes_timed,
        "waits_cancelled": waits_cancelled,
        "request_waiters_woken": request_waiters_woken,
        "grants_made": len(grants),
    }


def cancel_task_waits_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
    now: datetime,
) -> dict[str, int]:
    """Cancel pending waits for a task that stopped, ended, moved, or was handed back (C02, README 3175).

    Also releases any un-delivered ``claim_granted`` wait whose ``wait.ended`` has not been
    published yet, re-running the FIFO granter in the same transaction so no orphaned claim lingers.
    Published claims remain owned by the request (§7.4); an agent whose task ended before using a
    late grant releases it via ``shared_work.release`` (C43).
    """

    if not team_id or not task_id or not coordination_tables_present(conn, dialect):
        return {"waits_cancelled": 0, "unheld_grants_released": 0, "grants_made": 0}

    now_dt = parse_utc(now)
    now_iso = _utc_iso(now_dt)
    p = dialect.bind

    lock_team_coordination(conn, dialect, team_id)

    freed_resources: list[tuple[str, str]] = []
    waits = conn.execute(
        f"""
        SELECT wait_id, target_type, resource_key, person_scope
        FROM {WORK_WAITS_TABLE}
        WHERE team_id = {p} AND task_id = {p} AND state = {p}
        """,
        (team_id, task_id, WaitState.WAITING.value),
    ).fetchall()
    waits_cancelled = 0
    for wrow in waits:
        wid, ttype, rkey, pscope = str(wrow[0]), str(wrow[1]), str(wrow[2]), str(wrow[3])
        conn.execute(
            f"""
            UPDATE {WORK_WAITS_TABLE}
            SET state = {p}, ended_why = 'cancelled', ended_at_utc = {p}
            WHERE team_id = {p} AND wait_id = {p}
            """,
            (WaitState.ENDED.value, now_iso, team_id, wid),
        )
        if ttype == "resource" and rkey:
            freed_resources.append((rkey, pscope))
        waits_cancelled += 1

    # C02: if an unpublished claim_granted wait.ended sits for this task, release its claim immediately.
    pending_rows = conn.execute(
        f"""
        SELECT wait_id, ended_json FROM {PENDING_WAIT_ENDS_TABLE}
        WHERE team_id = {p} AND task_id = {p} AND published_at_utc = ''
        """,
        (team_id, task_id),
    ).fetchall()
    unheld_grants_released = 0
    for prow in pending_rows:
        wid, ended_raw = str(prow[0]), str(prow[1])
        try:
            ended_obj = json.loads(ended_raw)
        except Exception:
            ended_obj = {}
        if isinstance(ended_obj, dict) and ended_obj.get("why") == "claim_granted":
            claim_id = str((ended_obj.get("claim") or {}).get("claim_id") or "")
            if claim_id:
                crow = conn.execute(
                    f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = {p} AND claim_id = {p}",
                    (team_id, claim_id),
                ).fetchone()
                if crow is not None and str(crow[0]) == ClaimState.ACTIVE.value:
                    rrows = conn.execute(
                        f"SELECT resource_key, person_scope FROM {WORK_CLAIM_RESOURCES_TABLE} "
                        f"WHERE team_id = {p} AND claim_id = {p}",
                        (team_id, claim_id),
                    ).fetchall()
                    for rr in rrows:
                        freed_resources.append((str(rr[0]), str(rr[1])))
                    conn.execute(
                        f"UPDATE {WORK_CLAIMS_TABLE} SET state = {p}, ended_at_utc = {p} "
                        f"WHERE team_id = {p} AND claim_id = {p}",
                        (ClaimState.ENDED.value, now_iso, team_id, claim_id),
                    )
                    conn.execute(
                        f"UPDATE {WORK_CLAIM_RESOURCES_TABLE} SET state = {p} "
                        f"WHERE team_id = {p} AND claim_id = {p}",
                        (ClaimState.ENDED.value, team_id, claim_id),
                    )
                    unheld_grants_released += 1
                    logger.info(
                        "Released un-delivered shared-work claim because waiting task ended or moved. "
                        "event=shared_work_grant_released_no_holder team=%s wait_id=%s task_id=%s claim_id=%s",
                        team_id,
                        wid,
                        task_id,
                        claim_id,
                    )
        conn.execute(
            f"DELETE FROM {PENDING_WAIT_ENDS_TABLE} WHERE team_id = {p} AND wait_id = {p}",
            (team_id, wid),
        )

    grants = grant_eligible_waits_tx(
        conn,
        dialect,
        team_id=team_id,
        freed_resources=freed_resources,
        now=now_dt,
    )
    return {
        "waits_cancelled": waits_cancelled,
        "unheld_grants_released": unheld_grants_released,
        "grants_made": len(grants),
    }


def prune_coordination_batch(
    conn: Any,
    dialect: SqlDialect,
    *,
    before: datetime,
    team_id: Optional[str] = None,
    batch_size: int = 500,
    dry_run: bool = False,
) -> CoordinationPruneBatch:
    """Prune (or dry-run count) ended coordination rows older than ``before`` (7-day ledger retention).

    Preserves all active claims, active waits, ended waits with unpublished ``wait.ended`` outbox
    rows, active/unexpired notes, and ended rows newer than ``before``. On PostgreSQL uses
    ``FOR UPDATE SKIP LOCKED`` so pruning never blocks or deadlocks active writers.
    """

    if not coordination_tables_present(conn, dialect):
        return CoordinationPruneBatch()
    p = dialect.bind
    cutoff_iso = _utc_iso(before)
    limit = max(1, int(batch_size))
    team_filter = f"team_id = {p} AND " if team_id else ""
    team_param: tuple[Any, ...] = (team_id,) if team_id else ()
    skip_locked = " FOR UPDATE SKIP LOCKED" if dialect is POSTGRES else ""

    # Prune both ended/released claims older than cutoff and stale 'active' claims whose
    # ends_at_utc passed before cutoff (no claim ever outlives 35 minutes; C23).
    claim_where = (
        f"{team_filter}("
        f"(state <> {p} AND (CASE WHEN ended_at_utc <> '' THEN ended_at_utc ELSE ends_at_utc END) < {p}) "
        f"OR (state = {p} AND ends_at_utc < {p})"
        f")"
    )
    claim_params = (*team_param, ClaimState.ACTIVE.value, cutoff_iso, ClaimState.ACTIVE.value, cutoff_iso)

    wait_where = (
        f"{team_filter}state <> {p} "
        f"AND (CASE WHEN ended_at_utc <> '' THEN ended_at_utc ELSE ends_by_utc END) < {p} "
        f"AND NOT EXISTS ("
        f"SELECT 1 FROM {PENDING_WAIT_ENDS_TABLE} pwe "
        f"WHERE pwe.team_id = {WORK_WAITS_TABLE}.team_id "
        f"AND pwe.wait_id = {WORK_WAITS_TABLE}.wait_id "
        f"AND pwe.published_at_utc = ''"
        f")"
    )
    wait_params = (*team_param, WaitState.WAITING.value, cutoff_iso)

    pending_where = f"{team_filter}published_at_utc <> '' AND published_at_utc < {p}"
    pending_params = (*team_param, cutoff_iso)

    note_where = (
        f"{team_filter}"
        f"((state <> {p} AND written_at_utc < {p}) "
        f"OR (expires_at_utc <> '' AND expires_at_utc < {p}))"
    )
    note_params = (*team_param, NoteState.ACTIVE.value, cutoff_iso, cutoff_iso)

    if dry_run:
        claims_count = int(
            (
                conn.execute(f"SELECT COUNT(*) FROM {WORK_CLAIMS_TABLE} WHERE {claim_where}", claim_params).fetchone()
                or [0]
            )[0]
        )
        res_count = int(
            (
                conn.execute(
                    f"""
                    SELECT COUNT(*) FROM {WORK_CLAIM_RESOURCES_TABLE} r
                    WHERE EXISTS (
                        SELECT 1 FROM {WORK_CLAIMS_TABLE} c
                        WHERE c.team_id = r.team_id AND c.claim_id = r.claim_id
                          AND (
                            (c.state <> {p} AND (CASE WHEN c.ended_at_utc <> '' THEN c.ended_at_utc ELSE c.ends_at_utc END) < {p})
                            OR (c.state = {p} AND c.ends_at_utc < {p})
                          )
                          {f'AND c.team_id = {p}' if team_id else ''}
                    )
                    """,
                    (ClaimState.ACTIVE.value, cutoff_iso, ClaimState.ACTIVE.value, cutoff_iso, *team_param),
                ).fetchone()
                or [0]
            )[0]
        )
        waits_count = int(
            (
                conn.execute(f"SELECT COUNT(*) FROM {WORK_WAITS_TABLE} WHERE {wait_where}", wait_params).fetchone()
                or [0]
            )[0]
        )
        pending_count = int(
            (
                conn.execute(
                    f"""
                    SELECT COUNT(*) FROM {PENDING_WAIT_ENDS_TABLE} pwe
                    WHERE {f'pwe.team_id = {p} AND ' if team_id else ''}
                      pwe.published_at_utc <> '' AND (
                        pwe.published_at_utc < {p}
                        OR EXISTS (
                            SELECT 1 FROM {WORK_WAITS_TABLE} w
                            WHERE w.team_id = pwe.team_id AND w.wait_id = pwe.wait_id
                              AND w.state <> {p}
                              AND (CASE WHEN w.ended_at_utc <> '' THEN w.ended_at_utc ELSE w.ends_by_utc END) < {p}
                        )
                      )
                    """,
                    (*team_param, cutoff_iso, WaitState.WAITING.value, cutoff_iso),
                ).fetchone()
                or [0]
            )[0]
        )
        notes_count = int(
            (
                conn.execute(f"SELECT COUNT(*) FROM {RESOURCE_NOTES_TABLE} WHERE {note_where}", note_params).fetchone()
                or [0]
            )[0]
        )
        return CoordinationPruneBatch(
            claims=claims_count,
            claim_resources=res_count,
            waits=waits_count,
            pending_wait_ends=pending_count,
            notes=notes_count,
            more_remaining=False,
        )

    claim_rows = conn.execute(
        f"""
        SELECT team_id, claim_id FROM {WORK_CLAIMS_TABLE}
        WHERE {claim_where}
        ORDER BY team_id, claim_id
        LIMIT {limit}{skip_locked}
        """,
        claim_params,
    ).fetchall()
    res_deleted = 0
    claims_deleted = 0
    for row in claim_rows:
        t_id, c_id = str(row[0]), str(row[1])
        cur_r = conn.execute(
            f"DELETE FROM {WORK_CLAIM_RESOURCES_TABLE} WHERE team_id = {p} AND claim_id = {p}",
            (t_id, c_id),
        )
        res_deleted += int(cur_r.rowcount or 0)
        cur_c = conn.execute(
            f"DELETE FROM {WORK_CLAIMS_TABLE} WHERE team_id = {p} AND claim_id = {p}",
            (t_id, c_id),
        )
        claims_deleted += int(cur_c.rowcount or 0)

    wait_rows = conn.execute(
        f"""
        SELECT team_id, wait_id FROM {WORK_WAITS_TABLE}
        WHERE {wait_where}
        ORDER BY team_id, wait_id
        LIMIT {limit}{skip_locked}
        """,
        wait_params,
    ).fetchall()
    pending_deleted = 0
    waits_deleted = 0
    for row in wait_rows:
        t_id, w_id = str(row[0]), str(row[1])
        cur_p = conn.execute(
            f"DELETE FROM {PENDING_WAIT_ENDS_TABLE} WHERE team_id = {p} AND wait_id = {p} AND published_at_utc <> ''",
            (t_id, w_id),
        )
        pending_deleted += int(cur_p.rowcount or 0)
        cur_w = conn.execute(
            f"DELETE FROM {WORK_WAITS_TABLE} WHERE team_id = {p} AND wait_id = {p}",
            (t_id, w_id),
        )
        waits_deleted += int(cur_w.rowcount or 0)

    extra_pending_rows = conn.execute(
        f"""
        SELECT team_id, wait_id FROM {PENDING_WAIT_ENDS_TABLE}
        WHERE {pending_where}
        ORDER BY team_id, wait_id
        LIMIT {limit}{skip_locked}
        """,
        pending_params,
    ).fetchall()
    for row in extra_pending_rows:
        cur_ep = conn.execute(
            f"DELETE FROM {PENDING_WAIT_ENDS_TABLE} WHERE team_id = {p} AND wait_id = {p}",
            (str(row[0]), str(row[1])),
        )
        pending_deleted += int(cur_ep.rowcount or 0)

    note_rows = conn.execute(
        f"""
        SELECT team_id, note_id FROM {RESOURCE_NOTES_TABLE}
        WHERE {note_where}
        ORDER BY team_id, note_id
        LIMIT {limit}{skip_locked}
        """,
        note_params,
    ).fetchall()
    notes_deleted = 0
    for row in note_rows:
        cur_n = conn.execute(
            f"DELETE FROM {RESOURCE_NOTES_TABLE} WHERE team_id = {p} AND note_id = {p}",
            (str(row[0]), str(row[1])),
        )
        notes_deleted += int(cur_n.rowcount or 0)

    more = (
        len(claim_rows) >= limit
        or len(wait_rows) >= limit
        or len(extra_pending_rows) >= limit
        or len(note_rows) >= limit
    )
    return CoordinationPruneBatch(
        claims=claims_deleted,
        claim_resources=res_deleted,
        waits=waits_deleted,
        pending_wait_ends=pending_deleted,
        notes=notes_deleted,
        more_remaining=more,
    )


def prune_coordination_records(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    before: datetime,
) -> dict[str, int]:
    """Prune ended coordination rows older than ``before`` for one team inside an open write transaction."""

    if not team_id or not coordination_tables_present(conn, dialect):
        return {}
    totals = {
        WORK_CLAIMS_TABLE: 0,
        WORK_CLAIM_RESOURCES_TABLE: 0,
        WORK_WAITS_TABLE: 0,
        PENDING_WAIT_ENDS_TABLE: 0,
        RESOURCE_NOTES_TABLE: 0,
    }
    while True:
        batch = prune_coordination_batch(
            conn,
            dialect,
            before=before,
            team_id=team_id,
            batch_size=500,
            dry_run=False,
        )
        totals[WORK_CLAIMS_TABLE] += batch.claims
        totals[WORK_CLAIM_RESOURCES_TABLE] += batch.claim_resources
        totals[WORK_WAITS_TABLE] += batch.waits
        totals[PENDING_WAIT_ENDS_TABLE] += batch.pending_wait_ends
        totals[RESOURCE_NOTES_TABLE] += batch.notes
        if not batch.more_remaining:
            break
    return {table: count for table, count in totals.items() if count > 0}


def read_roots_coordination_for_inventory(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    root_task_ids: Sequence[str],
    now: datetime,
) -> dict[str, RootCoordinationSnapshot]:
    """Batch-read live claims (newest first, up to 8) and earliest active wait per root for ``tasks.inventory.reply``."""

    unique_roots = sorted({str(rid).strip() for rid in root_task_ids if str(rid or "").strip()})
    if not team_id or not unique_roots or not coordination_tables_present(conn, dialect):
        return {}
    p = dialect.bind
    now_iso = _utc_iso(parse_utc(now))
    ph = ", ".join(p for _ in unique_roots)

    claims_by_root: dict[str, list[ClaimRecord]] = {}
    claim_rows = conn.execute(
        f"""
        SELECT team_id, claim_id, request_id, root_task_id, person_id, agent_id, task_id,
               reason, resources_json, created_at_utc, ends_at_utc, extensions_used, state, ended_at_utc
        FROM {WORK_CLAIMS_TABLE}
        WHERE team_id = {p} AND root_task_id IN ({ph}) AND state = {p} AND ends_at_utc > {p}
        ORDER BY created_at_utc DESC, claim_id DESC
        """,
        (team_id, *unique_roots, ClaimState.ACTIVE.value, now_iso),
    ).fetchall()
    for row in claim_rows:
        rec = _row_to_claim(row)
        claims_by_root.setdefault(rec.root_task_id, []).append(rec)

    wait_by_root: dict[str, WorkWaitRecord] = {}
    wait_rows = conn.execute(
        f"""
        SELECT team_id, wait_id, seq, request_id, root_task_id, task_id, person_id, agent_id,
               target_type, resource_key, person_scope, target_root_task_id, target_request_id,
               reason, created_at_utc, ends_by_utc, state, ended_why, granted_claim_id, ended_at_utc
        FROM {WORK_WAITS_TABLE}
        WHERE team_id = {p} AND root_task_id IN ({ph}) AND state = {p} AND ends_by_utc > {p}
        ORDER BY seq ASC
        """,
        (team_id, *unique_roots, WaitState.WAITING.value, now_iso),
    ).fetchall()
    target_req_ids: set[str] = set()
    for row in wait_rows:
        wrec = _row_to_wait(row)
        if wrec.root_task_id in wait_by_root:
            continue
        wait_by_root[wrec.root_task_id] = wrec
        if wrec.target_type == "request" and wrec.target_request_id:
            target_req_ids.add(wrec.target_request_id)

    titles: dict[str, str] = {}
    if target_req_ids:
        sorted_treqs = sorted(target_req_ids)
        tph = ", ".join(p for _ in sorted_treqs)
        trows = conn.execute(
            f"SELECT request_id, {CHANGE_REQUESTS_TITLE_COLUMN} FROM {CHANGE_REQUESTS_TABLE} "
            f"WHERE team_id = {p} AND request_id IN ({tph})",
            (team_id, *sorted_treqs),
        ).fetchall()
        titles = {
            str(r[0]): _clean_short_text(r[1], max_len=REQUEST_TITLE_MAX_CHARS, fallback="Running request")
            for r in trows
        }

    result: dict[str, RootCoordinationSnapshot] = {}
    for rid in unique_roots:
        r_claims = claims_by_root.get(rid, [])
        r_wait = wait_by_root.get(rid)
        if not r_claims and r_wait is None:
            continue
        title = ""
        if r_wait is not None and r_wait.target_type == "request":
            title = titles.get(r_wait.target_request_id, "Running request")
        result[rid] = RootCoordinationSnapshot(
            claims=tuple(r_claims[:MAX_LIST_ITEMS]),
            claims_total=len(r_claims),
            earliest_wait=r_wait,
            wait_target_title=title,
        )
    return result


def create_coordination_repository(settings: StorageSettings) -> CoordinationRepository:
    """Create a ``CoordinationRepository`` for SQLite or PostgreSQL."""

    if settings.backend not in (STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_POSTGRES):
        raise ValueError(f"Unsupported backend for CoordinationRepository: {settings.backend!r}")
    return CoordinationRepository(settings)


__all__ = [
    "BusyClaimInfo",
    "CLAIM_EXTENSION_DURATION",
    "CLAIM_INITIAL_DURATION",
    "CLAIM_MAX_EXTENSIONS",
    "COORDINATION_LOCKS_TABLE",
    "COORDINATION_LOCK_TIMEOUT_MS",
    "ClaimRecord",
    "ClaimState",
    "CoordinationPruneBatch",
    "CoordinationRepository",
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
    "RESOURCE_KEY_MAX_LEN",
    "RESOURCE_KEY_PATTERN",
    "RESOURCE_NOTES_TABLE",
    "RequestKind",
    "ResourceNoteRecord",
    "ResourceRelation",
    "RootCoordinationSnapshot",
    "WAIT_MAX_DURATION",
    "WORK_CLAIMS_TABLE",
    "WORK_CLAIM_RESOURCES_TABLE",
    "WORK_WAITS_TABLE",
    "WaitState",
    "WorkWaitRecord",
    "ancestor_keys",
    "cancel_task_waits_tx",
    "check_live_claim_conflict",
    "claim_record_from_row",
    "coordination_table_statements",
    "coordination_tables_present",
    "count_person_work",
    "create_coordination_repository",
    "delete_pending_wait_end_tx",
    "delete_person_coordination_records",
    "end_claim_tx",
    "end_request_coordination_tx",
    "end_work_wait_tx",
    "enqueue_pending_wait_end_tx",
    "ensure_coordination_tables",
    "extend_claim_tx",
    "find_overlapping_claims",
    "find_overlapping_waits",
    "format_storage_utc",
    "format_wire_timestamp",
    "grant_eligible_waits_tx",
    "insert_claim_tx",
    "insert_resource_note_tx",
    "insert_wait_tx",
    "is_file_key",
    "is_folder_key",
    "is_person_space_key",
    "list_pending_wait_ends",
    "list_resource_notes",
    "lock_team_coordination",
    "mark_pending_wait_end_published_tx",
    "next_wait_seq",
    "note_record_from_row",
    "on_record_removed",
    "parse_utc",
    "person_scope_for_key",
    "prefix_upper_bound",
    "prune_coordination_batch",
    "prune_coordination_records",
    "read_roots_coordination_for_inventory",
    "record_exists_readonly",
    "record_ref_to_resource_key",
    "resource_relation",
    "resources_overlap",
    "safe_validate_resource_key",
    "validate_resource_key",
    "wait_record_from_row",
]
