"""SQLite and PostgreSQL persistence helpers for per-task thread records (11A.1).

Three normalized tables keep thread routing metadata and open delegations/questions
consistent with ``active_task_runtime`` snapshots without JSON scanning:

- ``agent_task_thread_records``: PK ``(team_id, owner_agent_id, task_id)``
- ``agent_task_thread_delegations``: PK ``(team_id, owner_agent_id, child_task_id)``
- ``agent_task_thread_questions``: PK ``(team_id, owner_agent_id, question_id)``

Durability (Decision 82 / C13):
Thread-record writes run inside the same SQLite/PostgreSQL transaction as the
task runtime snapshot or replay-ledger commit via ``RuntimeStateRepository._connect()``.
When an agent process defers per-commit flushes (``storage.sqlite_connection.defer_flushes_until_sent``),
the transport send barrier (``custom_transport.send_barrier`` -> ``flush_unflushed_commits``)
and local-pause barrier (``flush_local_pause_commits``) flush the WAL to disk before any
NATS publish, delivery acknowledgement, message end, or local pause; processes without
deferred flushes commit with ``PRAGMA synchronous = FULL`` directly. Every thread record
and delegation/question link is therefore durable on disk before anything leaves the process
without re-introducing fsync-per-commit overhead on hot snapshot saves.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, List, Optional, Sequence

from storage.sql_dialect import SqlDialect

THREAD_STATUS_OPEN = "open"
THREAD_STATUS_CLOSED = "closed"
LINK_STATUS_OPEN = "open"
LINK_STATUS_CLOSED = "closed"


@dataclass(frozen=True)
class TaskThreadRecordRow:
    """Durable per-task routing and identity metadata recorded at admission (11A.1)."""

    team_id: str
    owner_agent_id: str
    task_id: str
    requester_target: str
    requester_id: str
    requester_role: str
    person_ref: Optional[str]
    delivery_ref: Optional[str]
    delivery_edge: Optional[str]
    root_task_id: str
    parent_task_id: Optional[str]
    origin: str
    authority_token_id: Optional[str]
    authority_bound_type: Optional[str]
    authority_bound_id: Optional[str]
    authority_schedule_id: Optional[str]
    topology: str
    intent_version: int
    conversation_id: Optional[str]
    status: str
    created_at: str
    updated_at: str
    root_request_ref_json: Optional[str] = None


@dataclass(frozen=True)
class TaskThreadDelegationRow:
    """Indexed open/closed delegated subtask link owned by a task's thread record (C01)."""

    team_id: str
    owner_agent_id: str
    child_task_id: str
    parent_task_id: str
    target_kind: str
    target_id: str
    holder_agent_id: Optional[str]
    status: str
    opened_at: str
    updated_at: str


@dataclass(frozen=True)
class TaskThreadQuestionRow:
    """Indexed open/closed question link owned by a task's thread record (C01)."""

    team_id: str
    owner_agent_id: str
    question_id: str
    task_id: str
    direction: str
    peer_target: str
    peer_id: str
    status: str
    opened_at: str
    updated_at: str


def _utc_now_iso(now: Optional[str] = None) -> str:
    return now or datetime.now(timezone.utc).isoformat()


def ensure_thread_record_schema(conn: Any) -> None:
    """Create the three thread-record tables and indexes (SQLite + PostgreSQL compatible)."""

    from storage.schema_setup import begin_schema_setup

    # Take the module-scoped schema setup lock so concurrent startups serialize DDL (C31).
    begin_schema_setup(conn, __name__)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_task_thread_records (
            team_id TEXT NOT NULL,
            owner_agent_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            requester_target TEXT NOT NULL,
            requester_id TEXT NOT NULL,
            requester_role TEXT NOT NULL,
            person_ref TEXT,
            delivery_ref TEXT,
            delivery_edge TEXT,
            root_task_id TEXT NOT NULL,
            parent_task_id TEXT,
            origin TEXT NOT NULL,
            authority_token_id TEXT,
            authority_bound_type TEXT,
            authority_bound_id TEXT,
            authority_schedule_id TEXT,
            topology TEXT NOT NULL DEFAULT 'hub_and_spoke',
            intent_version INTEGER NOT NULL DEFAULT 0,
            conversation_id TEXT,
            status TEXT NOT NULL DEFAULT 'open',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            root_request_ref_json TEXT,
            PRIMARY KEY (team_id, owner_agent_id, task_id)
        )
        """
    )
    from storage.table_columns import ensure_column

    ensure_column(conn, "agent_task_thread_records", "root_request_ref_json", "TEXT")
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_task_thread_records_root
        ON agent_task_thread_records(team_id, root_task_id)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_task_thread_records_owner_status
        ON agent_task_thread_records(team_id, owner_agent_id, status)
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_task_thread_delegations (
            team_id TEXT NOT NULL,
            owner_agent_id TEXT NOT NULL,
            child_task_id TEXT NOT NULL,
            parent_task_id TEXT NOT NULL,
            target_kind TEXT NOT NULL,
            target_id TEXT NOT NULL,
            holder_agent_id TEXT,
            status TEXT NOT NULL DEFAULT 'open',
            opened_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (team_id, owner_agent_id, child_task_id)
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_task_thread_delegations_parent
        ON agent_task_thread_delegations(team_id, owner_agent_id, parent_task_id, status)
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_task_thread_questions (
            team_id TEXT NOT NULL,
            owner_agent_id TEXT NOT NULL,
            question_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            direction TEXT NOT NULL,
            peer_target TEXT NOT NULL,
            peer_id TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            opened_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (team_id, owner_agent_id, question_id)
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_task_thread_questions_task
        ON agent_task_thread_questions(team_id, owner_agent_id, task_id, status)
        """
    )


def row_to_thread_record(raw: Sequence[Any]) -> TaskThreadRecordRow:
    return TaskThreadRecordRow(
        team_id=str(raw[0]),
        owner_agent_id=str(raw[1]),
        task_id=str(raw[2]),
        requester_target=str(raw[3]),
        requester_id=str(raw[4]),
        requester_role=str(raw[5]),
        person_ref=None if raw[6] is None else str(raw[6]),
        delivery_ref=None if raw[7] is None else str(raw[7]),
        delivery_edge=None if raw[8] is None else str(raw[8]),
        root_task_id=str(raw[9]),
        parent_task_id=None if raw[10] is None else str(raw[10]),
        origin=str(raw[11]),
        authority_token_id=None if raw[12] is None else str(raw[12]),
        authority_bound_type=None if raw[13] is None else str(raw[13]),
        authority_bound_id=None if raw[14] is None else str(raw[14]),
        authority_schedule_id=None if raw[15] is None else str(raw[15]),
        topology=str(raw[16]),
        intent_version=int(raw[17]),
        conversation_id=None if raw[18] is None else str(raw[18]),
        status=str(raw[19]),
        created_at=str(raw[20]),
        updated_at=str(raw[21]),
        root_request_ref_json=None if len(raw) <= 22 or raw[22] is None else str(raw[22]),
    )


def row_to_thread_delegation(raw: Sequence[Any]) -> TaskThreadDelegationRow:
    return TaskThreadDelegationRow(
        team_id=str(raw[0]),
        owner_agent_id=str(raw[1]),
        child_task_id=str(raw[2]),
        parent_task_id=str(raw[3]),
        target_kind=str(raw[4]),
        target_id=str(raw[5]),
        holder_agent_id=None if raw[6] is None else str(raw[6]),
        status=str(raw[7]),
        opened_at=str(raw[8]),
        updated_at=str(raw[9]),
    )


def row_to_thread_question(raw: Sequence[Any]) -> TaskThreadQuestionRow:
    return TaskThreadQuestionRow(
        team_id=str(raw[0]),
        owner_agent_id=str(raw[1]),
        question_id=str(raw[2]),
        task_id=str(raw[3]),
        direction=str(raw[4]),
        peer_target=str(raw[5]),
        peer_id=str(raw[6]),
        status=str(raw[7]),
        opened_at=str(raw[8]),
        updated_at=str(raw[9]),
    )


_THREAD_RECORD_COLS = (
    "team_id, owner_agent_id, task_id, requester_target, requester_id, requester_role, "
    "person_ref, delivery_ref, delivery_edge, root_task_id, parent_task_id, origin, "
    "authority_token_id, authority_bound_type, authority_bound_id, authority_schedule_id, "
    "topology, intent_version, conversation_id, status, created_at, updated_at, "
    "root_request_ref_json"
)

_DELEGATION_COLS = (
    "team_id, owner_agent_id, child_task_id, parent_task_id, target_kind, target_id, "
    "holder_agent_id, status, opened_at, updated_at"
)

_QUESTION_COLS = (
    "team_id, owner_agent_id, question_id, task_id, direction, peer_target, peer_id, "
    "status, opened_at, updated_at"
)


def upsert_thread_record_on_conn(
    conn: Any,
    dialect: SqlDialect,
    row: TaskThreadRecordRow,
) -> None:
    """Insert or update a thread record; topology is immutable once written for a task."""

    b = dialect.bind
    placeholders = ", ".join(b for _ in range(23))
    conn.execute(
        f"""
        INSERT INTO agent_task_thread_records ({_THREAD_RECORD_COLS})
        VALUES ({placeholders})
        ON CONFLICT (team_id, owner_agent_id, task_id) DO UPDATE SET
            requester_target = excluded.requester_target,
            requester_id = excluded.requester_id,
            requester_role = excluded.requester_role,
            person_ref = COALESCE(excluded.person_ref, agent_task_thread_records.person_ref),
            delivery_ref = COALESCE(excluded.delivery_ref, agent_task_thread_records.delivery_ref),
            delivery_edge = COALESCE(excluded.delivery_edge, agent_task_thread_records.delivery_edge),
            root_task_id = excluded.root_task_id,
            parent_task_id = excluded.parent_task_id,
            origin = excluded.origin,
            authority_token_id = COALESCE(excluded.authority_token_id, agent_task_thread_records.authority_token_id),
            authority_bound_type = COALESCE(excluded.authority_bound_type, agent_task_thread_records.authority_bound_type),
            authority_bound_id = COALESCE(excluded.authority_bound_id, agent_task_thread_records.authority_bound_id),
            authority_schedule_id = COALESCE(excluded.authority_schedule_id, agent_task_thread_records.authority_schedule_id),
            intent_version = CASE
                WHEN excluded.intent_version > agent_task_thread_records.intent_version
                THEN excluded.intent_version
                ELSE agent_task_thread_records.intent_version
            END,
            conversation_id = COALESCE(excluded.conversation_id, agent_task_thread_records.conversation_id),
            status = excluded.status,
            updated_at = excluded.updated_at,
            root_request_ref_json = COALESCE(
                excluded.root_request_ref_json,
                agent_task_thread_records.root_request_ref_json
            )
        """,
        (
            row.team_id,
            row.owner_agent_id,
            row.task_id,
            row.requester_target,
            row.requester_id,
            row.requester_role,
            row.person_ref,
            row.delivery_ref,
            row.delivery_edge,
            row.root_task_id,
            row.parent_task_id,
            row.origin,
            row.authority_token_id,
            row.authority_bound_type,
            row.authority_bound_id,
            row.authority_schedule_id,
            row.topology,
            int(row.intent_version),
            row.conversation_id,
            row.status,
            row.created_at,
            row.updated_at,
            row.root_request_ref_json,
        ),
    )


def set_thread_record_root_request_ref_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: str,
    root_request_ref_json: str,
    now: Optional[str] = None,
) -> bool:
    """Persist ``root_request_ref_json`` onto an existing thread record row (C26)."""

    b = dialect.bind
    ts = _utc_now_iso(now)
    cursor = conn.execute(
        f"""
        UPDATE agent_task_thread_records
        SET root_request_ref_json = COALESCE(root_request_ref_json, {b}),
            updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
        """,
        (root_request_ref_json, ts, team_id, owner_agent_id, task_id),
    )
    return bool(cursor.rowcount)


def get_thread_record_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: str,
) -> Optional[TaskThreadRecordRow]:
    b = dialect.bind
    raw = conn.execute(
        f"""
        SELECT {_THREAD_RECORD_COLS}
        FROM agent_task_thread_records
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
        """,
        (team_id, owner_agent_id, task_id),
    ).fetchone()
    return None if raw is None else row_to_thread_record(raw)


def list_thread_records_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    status: Optional[str] = None,
) -> List[TaskThreadRecordRow]:
    b = dialect.bind
    if status is not None:
        rows = conn.execute(
            f"""
            SELECT {_THREAD_RECORD_COLS}
            FROM agent_task_thread_records
            WHERE team_id = {b} AND owner_agent_id = {b} AND status = {b}
            ORDER BY created_at ASC, task_id ASC
            """,
            (team_id, owner_agent_id, status),
        ).fetchall()
    else:
        rows = conn.execute(
            f"""
            SELECT {_THREAD_RECORD_COLS}
            FROM agent_task_thread_records
            WHERE team_id = {b} AND owner_agent_id = {b}
            ORDER BY created_at ASC, task_id ASC
            """,
            (team_id, owner_agent_id),
        ).fetchall()
    return [row_to_thread_record(r) for r in rows]


def close_thread_record_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: str,
    now: Optional[str] = None,
) -> bool:
    b = dialect.bind
    ts = _utc_now_iso(now)
    cursor = conn.execute(
        f"""
        UPDATE agent_task_thread_records
        SET status = {b}, updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
        """,
        (THREAD_STATUS_CLOSED, ts, team_id, owner_agent_id, task_id),
    )
    return bool(getattr(cursor, "rowcount", 0))


def delete_thread_record_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: str,
) -> None:
    """Remove a task's thread record and its child delegation/question rows on archival (C01)."""

    b = dialect.bind
    conn.execute(
        f"""
        DELETE FROM agent_task_thread_delegations
        WHERE team_id = {b} AND owner_agent_id = {b} AND parent_task_id = {b}
        """,
        (team_id, owner_agent_id, task_id),
    )
    conn.execute(
        f"""
        DELETE FROM agent_task_thread_questions
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
        """,
        (team_id, owner_agent_id, task_id),
    )
    conn.execute(
        f"""
        DELETE FROM agent_task_thread_records
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
        """,
        (team_id, owner_agent_id, task_id),
    )


def upsert_thread_delegation_on_conn(
    conn: Any,
    dialect: SqlDialect,
    row: TaskThreadDelegationRow,
) -> None:
    b = dialect.bind
    placeholders = ", ".join(b for _ in range(10))
    conn.execute(
        f"""
        INSERT INTO agent_task_thread_delegations ({_DELEGATION_COLS})
        VALUES ({placeholders})
        ON CONFLICT (team_id, owner_agent_id, child_task_id) DO UPDATE SET
            parent_task_id = excluded.parent_task_id,
            target_kind = excluded.target_kind,
            target_id = excluded.target_id,
            holder_agent_id = COALESCE(excluded.holder_agent_id, agent_task_thread_delegations.holder_agent_id),
            status = excluded.status,
            updated_at = excluded.updated_at
        """,
        (
            row.team_id,
            row.owner_agent_id,
            row.child_task_id,
            row.parent_task_id,
            row.target_kind,
            row.target_id,
            row.holder_agent_id,
            row.status,
            row.opened_at,
            row.updated_at,
        ),
    )


def get_thread_delegation_by_child_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    child_task_id: str,
) -> Optional[TaskThreadDelegationRow]:
    b = dialect.bind
    raw = conn.execute(
        f"""
        SELECT {_DELEGATION_COLS}
        FROM agent_task_thread_delegations
        WHERE team_id = {b} AND owner_agent_id = {b} AND child_task_id = {b}
        """,
        (team_id, owner_agent_id, child_task_id),
    ).fetchone()
    return None if raw is None else row_to_thread_delegation(raw)


def list_thread_delegations_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    parent_task_id: str,
    status: Optional[str] = None,
) -> List[TaskThreadDelegationRow]:
    b = dialect.bind
    if status is not None:
        rows = conn.execute(
            f"""
            SELECT {_DELEGATION_COLS}
            FROM agent_task_thread_delegations
            WHERE team_id = {b} AND owner_agent_id = {b} AND parent_task_id = {b} AND status = {b}
            ORDER BY opened_at ASC, child_task_id ASC
            """,
            (team_id, owner_agent_id, parent_task_id, status),
        ).fetchall()
    else:
        rows = conn.execute(
            f"""
            SELECT {_DELEGATION_COLS}
            FROM agent_task_thread_delegations
            WHERE team_id = {b} AND owner_agent_id = {b} AND parent_task_id = {b}
            ORDER BY opened_at ASC, child_task_id ASC
            """,
            (team_id, owner_agent_id, parent_task_id),
        ).fetchall()
    return [row_to_thread_delegation(r) for r in rows]


def update_thread_delegation_holder_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    child_task_id: str,
    holder_agent_id: Optional[str],
    expected_holder_agent_id: Optional[str] = None,
    now: Optional[str] = None,
) -> bool:
    b = dialect.bind
    ts = _utc_now_iso(now)
    if expected_holder_agent_id is not None:
        cursor = conn.execute(
            f"""
            UPDATE agent_task_thread_delegations
            SET holder_agent_id = {b}, updated_at = {b}
            WHERE team_id = {b} AND owner_agent_id = {b} AND child_task_id = {b}
              AND holder_agent_id = {b}
            """,
            (holder_agent_id, ts, team_id, owner_agent_id, child_task_id, expected_holder_agent_id),
        )
    else:
        cursor = conn.execute(
            f"""
            UPDATE agent_task_thread_delegations
            SET holder_agent_id = {b}, updated_at = {b}
            WHERE team_id = {b} AND owner_agent_id = {b} AND child_task_id = {b}
            """,
            (holder_agent_id, ts, team_id, owner_agent_id, child_task_id),
        )
    return bool(getattr(cursor, "rowcount", 0))


def close_thread_delegation_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    child_task_id: str,
    now: Optional[str] = None,
) -> bool:
    b = dialect.bind
    ts = _utc_now_iso(now)
    cursor = conn.execute(
        f"""
        UPDATE agent_task_thread_delegations
        SET status = {b}, updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b} AND child_task_id = {b}
        """,
        (LINK_STATUS_CLOSED, ts, team_id, owner_agent_id, child_task_id),
    )
    return bool(getattr(cursor, "rowcount", 0))


def upsert_thread_question_on_conn(
    conn: Any,
    dialect: SqlDialect,
    row: TaskThreadQuestionRow,
) -> None:
    b = dialect.bind
    placeholders = ", ".join(b for _ in range(10))
    conn.execute(
        f"""
        INSERT INTO agent_task_thread_questions ({_QUESTION_COLS})
        VALUES ({placeholders})
        ON CONFLICT (team_id, owner_agent_id, question_id) DO UPDATE SET
            task_id = excluded.task_id,
            direction = excluded.direction,
            peer_target = excluded.peer_target,
            peer_id = excluded.peer_id,
            status = excluded.status,
            updated_at = excluded.updated_at
        """,
        (
            row.team_id,
            row.owner_agent_id,
            row.question_id,
            row.task_id,
            row.direction,
            row.peer_target,
            row.peer_id,
            row.status,
            row.opened_at,
            row.updated_at,
        ),
    )


def get_thread_question_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    question_id: str,
) -> Optional[TaskThreadQuestionRow]:
    b = dialect.bind
    raw = conn.execute(
        f"""
        SELECT {_QUESTION_COLS}
        FROM agent_task_thread_questions
        WHERE team_id = {b} AND owner_agent_id = {b} AND question_id = {b}
        """,
        (team_id, owner_agent_id, question_id),
    ).fetchone()
    return None if raw is None else row_to_thread_question(raw)


def list_thread_questions_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: str,
    status: Optional[str] = None,
) -> List[TaskThreadQuestionRow]:
    b = dialect.bind
    if status is not None:
        rows = conn.execute(
            f"""
            SELECT {_QUESTION_COLS}
            FROM agent_task_thread_questions
            WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b} AND status = {b}
            ORDER BY opened_at ASC, question_id ASC
            """,
            (team_id, owner_agent_id, task_id, status),
        ).fetchall()
    else:
        rows = conn.execute(
            f"""
            SELECT {_QUESTION_COLS}
            FROM agent_task_thread_questions
            WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
            ORDER BY opened_at ASC, question_id ASC
            """,
            (team_id, owner_agent_id, task_id),
        ).fetchall()
    return [row_to_thread_question(r) for r in rows]


def close_thread_question_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    question_id: str,
    now: Optional[str] = None,
) -> bool:
    b = dialect.bind
    ts = _utc_now_iso(now)
    cursor = conn.execute(
        f"""
        UPDATE agent_task_thread_questions
        SET status = {b}, updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b} AND question_id = {b}
        """,
        (LINK_STATUS_CLOSED, ts, team_id, owner_agent_id, question_id),
    )
    return bool(getattr(cursor, "rowcount", 0))


def transfer_thread_records_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    sources: Sequence[str],
    replacement_agent_id: str,
    team_id: Optional[str],
    task_ids: Sequence[str],
) -> None:
    """Atomically transfer thread records and child delegation/question rows on recovery/adoption (C01)."""

    if not team_id or not sources or not task_ids:
        return
    clean_sources = sorted({str(s) for s in sources if s and str(s) != replacement_agent_id})
    clean_tasks = sorted({str(t) for t in task_ids if t})
    if not clean_sources or not clean_tasks:
        return
    b = dialect.bind
    src_placeholders = ",".join(b for _ in clean_sources)
    task_placeholders = ",".join(b for _ in clean_tasks)
    ts = _utc_now_iso()

    # Delete any conflicting destination rows first (idempotent re-adoption), then re-own source rows.
    conn.execute(
        f"""
        DELETE FROM agent_task_thread_records
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id IN ({task_placeholders})
          AND EXISTS (
              SELECT 1 FROM agent_task_thread_records src
              WHERE src.team_id = agent_task_thread_records.team_id
                AND src.owner_agent_id IN ({src_placeholders})
                AND src.task_id = agent_task_thread_records.task_id
          )
        """,
        (team_id, replacement_agent_id, *clean_tasks, *clean_sources),
    )
    conn.execute(
        f"""
        UPDATE agent_task_thread_records
        SET owner_agent_id = {b}, updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id IN ({src_placeholders}) AND task_id IN ({task_placeholders})
        """,
        (replacement_agent_id, ts, team_id, *clean_sources, *clean_tasks),
    )

    conn.execute(
        f"""
        DELETE FROM agent_task_thread_delegations
        WHERE team_id = {b} AND owner_agent_id = {b} AND parent_task_id IN ({task_placeholders})
          AND EXISTS (
              SELECT 1 FROM agent_task_thread_delegations src
              WHERE src.team_id = agent_task_thread_delegations.team_id
                AND src.owner_agent_id IN ({src_placeholders})
                AND src.child_task_id = agent_task_thread_delegations.child_task_id
          )
        """,
        (team_id, replacement_agent_id, *clean_tasks, *clean_sources),
    )
    conn.execute(
        f"""
        UPDATE agent_task_thread_delegations
        SET owner_agent_id = {b}, updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id IN ({src_placeholders}) AND parent_task_id IN ({task_placeholders})
        """,
        (replacement_agent_id, ts, team_id, *clean_sources, *clean_tasks),
    )

    conn.execute(
        f"""
        DELETE FROM agent_task_thread_questions
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id IN ({task_placeholders})
          AND EXISTS (
              SELECT 1 FROM agent_task_thread_questions src
              WHERE src.team_id = agent_task_thread_questions.team_id
                AND src.owner_agent_id IN ({src_placeholders})
                AND src.question_id = agent_task_thread_questions.question_id
          )
        """,
        (team_id, replacement_agent_id, *clean_tasks, *clean_sources),
    )
    conn.execute(
        f"""
        UPDATE agent_task_thread_questions
        SET owner_agent_id = {b}, updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id IN ({src_placeholders}) AND task_id IN ({task_placeholders})
        """,
        (replacement_agent_id, ts, team_id, *clean_sources, *clean_tasks),
    )


@dataclass(frozen=True)
class ThreadDelegationHolderUpdate:
    """Transactional holder update for a delegated child task (C01 / C12 / C16)."""

    child_task_id: str
    holder_agent_id: Optional[str]
    expected_holder_agent_id: Optional[str] = None
    updated_at: Optional[str] = None


@dataclass(frozen=True)
class ThreadAuthorityUpdate:
    """Transactional authority-binding enrichment after ``custody.confirmed`` (Decision 43)."""

    task_id: str
    authority_token_id: Optional[str]
    authority_bound_type: Optional[str]
    authority_bound_id: Optional[str]
    authority_schedule_id: Optional[str]
    person_ref: Optional[str] = None
    updated_at: Optional[str] = None


@dataclass(frozen=True)
class ThreadIntentVersionUpdate:
    """Monotonic ``intent_version`` bump for all local thread records belonging to ``root_task_id`` (C06)."""

    root_task_id: str
    intent_version: int
    updated_at: Optional[str] = None


@dataclass(frozen=True)
class ThreadRecordChanges:
    """Batched thread-record mutations applied atomically inside a snapshot or replay transaction (C12)."""

    upsert_records: tuple[TaskThreadRecordRow, ...] = ()
    authority_updates: tuple[ThreadAuthorityUpdate, ...] = ()
    intent_version_updates: tuple[ThreadIntentVersionUpdate, ...] = ()
    upsert_delegations: tuple[TaskThreadDelegationRow, ...] = ()
    holder_updates: tuple[ThreadDelegationHolderUpdate, ...] = ()
    close_delegations: tuple[tuple[str, Optional[str]], ...] = ()
    upsert_questions: tuple[TaskThreadQuestionRow, ...] = ()
    close_questions: tuple[tuple[str, Optional[str]], ...] = ()
    close_records: tuple[tuple[str, Optional[str]], ...] = ()
    delete_task_ids: tuple[str, ...] = ()

    def is_empty(self) -> bool:
        return not (
            self.upsert_records
            or self.authority_updates
            or self.intent_version_updates
            or self.upsert_delegations
            or self.holder_updates
            or self.close_delegations
            or self.upsert_questions
            or self.close_questions
            or self.close_records
            or self.delete_task_ids
        )


def update_thread_record_intent_version_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    update: ThreadIntentVersionUpdate,
) -> int:
    """Monotonically advance ``intent_version`` on all local thread records for ``root_task_id`` (C06)."""

    b = dialect.bind
    ts = _utc_now_iso(update.updated_at)
    new_ver = max(0, int(update.intent_version))
    cursor = conn.execute(
        f"""
        UPDATE agent_task_thread_records
        SET intent_version = CASE
                WHEN {b} > intent_version THEN {b}
                ELSE intent_version
            END,
            updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b}
          AND (task_id = {b} OR root_task_id = {b})
        """,
        (
            new_ver,
            new_ver,
            ts,
            team_id,
            owner_agent_id,
            update.root_task_id,
            update.root_task_id,
        ),
    )
    return int(getattr(cursor, "rowcount", 0) or 0)


def update_thread_record_authority_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    update: ThreadAuthorityUpdate,
) -> bool:
    """Enrich a pool task's thread record with verified authority metadata once ``custody.confirmed`` arrives."""

    b = dialect.bind
    ts = _utc_now_iso(update.updated_at)
    cursor = conn.execute(
        f"""
        UPDATE agent_task_thread_records
        SET authority_token_id = COALESCE({b}, authority_token_id),
            authority_bound_type = COALESCE({b}, authority_bound_type),
            authority_bound_id = COALESCE({b}, authority_bound_id),
            authority_schedule_id = COALESCE({b}, authority_schedule_id),
            person_ref = COALESCE({b}, person_ref),
            updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
        """,
        (
            update.authority_token_id,
            update.authority_bound_type,
            update.authority_bound_id,
            update.authority_schedule_id,
            update.person_ref,
            ts,
            team_id,
            owner_agent_id,
            update.task_id,
        ),
    )
    return bool(getattr(cursor, "rowcount", 0))


def delete_thread_records_for_tasks_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_ids: Sequence[str],
) -> None:
    """Delete thread records and child delegation/question rows for tasks removed from a snapshot (C12)."""

    clean_ids = sorted({str(tid) for tid in task_ids if tid})
    if not clean_ids or not team_id or not owner_agent_id:
        return
    b = dialect.bind
    placeholders = ",".join(b for _ in clean_ids)
    conn.execute(
        f"""
        DELETE FROM agent_task_thread_questions
        WHERE team_id = {b} AND owner_agent_id = {b}
          AND (task_id IN ({placeholders}) OR question_id IN ({placeholders}))
        """,
        (team_id, owner_agent_id, *clean_ids, *clean_ids),
    )
    conn.execute(
        f"""
        DELETE FROM agent_task_thread_delegations
        WHERE team_id = {b} AND owner_agent_id = {b}
          AND (parent_task_id IN ({placeholders}) OR child_task_id IN ({placeholders}))
        """,
        (team_id, owner_agent_id, *clean_ids, *clean_ids),
    )
    conn.execute(
        f"""
        DELETE FROM agent_task_thread_records
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id IN ({placeholders})
        """,
        (team_id, owner_agent_id, *clean_ids),
    )


def delete_thread_records_for_owners_on_conn(
    conn: Any,
    dialect: SqlDialect,
    owner_agent_ids: Sequence[str],
) -> None:
    """Delete every thread record and child row owned by ``owner_agent_ids`` (clear / owner retirement, C12)."""

    clean_owners = [owner_id for owner_id in dict.fromkeys(owner_agent_ids) if owner_id]
    if not clean_owners:
        return
    b = dialect.bind
    placeholders = ",".join(b for _ in clean_owners)
    for table in (
        "agent_task_thread_questions",
        "agent_task_thread_delegations",
        "agent_task_thread_records",
    ):
        conn.execute(
            f"DELETE FROM {table} WHERE owner_agent_id IN ({placeholders})",
            clean_owners,
        )


def apply_thread_record_changes_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: Optional[str],
    owner_agent_id: str,
    changes: Optional[ThreadRecordChanges],
) -> None:
    """Apply a batch of thread-record mutations inside the caller's active transaction (C12)."""

    if changes is None or changes.is_empty():
        return
    for record in changes.upsert_records:
        upsert_thread_record_on_conn(conn, dialect, record)
    if team_id:
        for auth_update in changes.authority_updates:
            update_thread_record_authority_on_conn(
                conn,
                dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                update=auth_update,
            )
        for iv_update in changes.intent_version_updates:
            update_thread_record_intent_version_on_conn(
                conn,
                dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                update=iv_update,
            )
    for delegation in changes.upsert_delegations:
        upsert_thread_delegation_on_conn(conn, dialect, delegation)
    if team_id:
        for holder_update in changes.holder_updates:
            update_thread_delegation_holder_on_conn(
                conn,
                dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                child_task_id=holder_update.child_task_id,
                holder_agent_id=holder_update.holder_agent_id,
                expected_holder_agent_id=holder_update.expected_holder_agent_id,
                now=holder_update.updated_at,
            )
        for child_task_id, ts in changes.close_delegations:
            close_thread_delegation_on_conn(
                conn,
                dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                child_task_id=child_task_id,
                now=ts,
            )
    for question in changes.upsert_questions:
        upsert_thread_question_on_conn(conn, dialect, question)
    if team_id:
        for question_id, ts in changes.close_questions:
            close_thread_question_on_conn(
                conn,
                dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                question_id=question_id,
                now=ts,
            )
        for task_id, ts in changes.close_records:
            close_thread_record_on_conn(
                conn,
                dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_id=task_id,
                now=ts,
            )
        if changes.delete_task_ids:
            delete_thread_records_for_tasks_on_conn(
                conn,
                dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_ids=changes.delete_task_ids,
            )


@dataclass(frozen=True)
class ThreadRoutingContext:
    """Single-connection snapshot of thread-record rows needed by Layer 2/3 topology checks (C22)."""

    record: Optional[TaskThreadRecordRow] = None
    delegation: Optional[TaskThreadDelegationRow] = None
    question: Optional[TaskThreadQuestionRow] = None
    parent_topology: Optional[str] = None


def get_thread_routing_context_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: Optional[str] = None,
    question_id: Optional[str] = None,
) -> ThreadRoutingContext:
    """Fetch record, child delegation, question, and (only if needed) parent topology in one connection (C22)."""

    record: Optional[TaskThreadRecordRow] = None
    delegation: Optional[TaskThreadDelegationRow] = None
    question: Optional[TaskThreadQuestionRow] = None
    parent_topology: Optional[str] = None

    if task_id:
        record = get_thread_record_on_conn(
            conn,
            dialect,
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            task_id=task_id,
        )
        delegation = get_thread_delegation_by_child_on_conn(
            conn,
            dialect,
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            child_task_id=task_id,
        )
    if question_id:
        question = get_thread_question_on_conn(
            conn,
            dialect,
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            question_id=question_id,
        )
    if record is None and delegation is not None:
        b = dialect.bind
        row = conn.execute(
            f"SELECT topology FROM agent_task_thread_records "
            f"WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}",
            (team_id, owner_agent_id, delegation.parent_task_id),
        ).fetchone()
        if row is not None and row[0] is not None:
            parent_topology = str(row[0])

    return ThreadRoutingContext(
        record=record,
        delegation=delegation,
        question=question,
        parent_topology=parent_topology,
    )
