"""SQLite and PostgreSQL persistence helpers for per-agent durable WorkLedger and labels (11A.7, 11A.8).

Five normalized tables persist an agent's unified work ledger and monotonic crash-safe
``T`` / ``S`` / ``Q`` / ``A`` / ``R`` labels transactionally alongside ``active_task_runtime``
snapshots and ``protocol1_replay_ledger`` admissions:

- ``agent_work_ledger_counters``: PK ``(team_id, owner_agent_id)`` — monotonic per-agent
  ``next_task_number`` (``T1, T2, ...``) and ``last_event_seq``.
- ``agent_work_ledger_tasks``: PK ``(team_id, owner_agent_id, task_id)`` — one row per task
  with its immutable ``task_number`` (``T<n>``), per-task ``digest_cursor_seq`` (C01: isolated
  per task/lane so parallel lead lanes and WAITING turns never drop or repeat each other's
  digests), ``person_ref`` (C02: strict person scoping), monotonic per-task counters
  (``subtask_counter``, ``question_counter``, ``attachment_counter``, ``report_counter``),
  and ``ledger_snapshot`` fields (plan, checkpoint, history_summary, assumptions, held_actions,
  decisions_ahead).
- ``agent_work_ledger_labels``: PK ``(team_id, owner_agent_id, task_id, label_kind, label_number)`` —
  durable ``S`` / ``Q`` / ``A`` / ``R`` label assignments keyed by ``record_id`` and optional
  ``idempotency_key`` (partial unique index ``WHERE idempotency_key IS NOT NULL``) so retried
  actions return the exact same label and closed labels are never reused.
- ``agent_work_ledger_waits``: PK ``(team_id, owner_agent_id, wait_id)`` — open/closed bounded
  waits (question, access, form, setup, coordination, change_conflict, delegation) with deadlines.
- ``agent_work_ledger_events``: PK ``(team_id, owner_agent_id, event_seq)`` — idempotent
  (unique ``event_id``), person- and task-scoped change log driving the every-turn ``Your Work``
  digest and ``inspect_work_ledger``.

Durability (Decision 82):
All writes execute on ``RuntimeStateRepository._connect()`` inside the same SQLite/PostgreSQL
transaction as the snapshot/outbox/replay commit. Processes without deferred flushes commit
with ``PRAGMA synchronous = FULL`` directly; agent processes using Decision 82 deferred-flush
batching flush the WAL through ``custom_transport.send_barrier`` / ``flush_local_pause_commits``
before anything leaves the process.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from typing import Any, Mapping, Optional, Sequence

from storage.row_codecs import (
    json_dumps_compact_unicode as _json_dumps,
    json_loads_dict as _json_loads_dict,
)
from storage.sql_dialect import POSTGRES, SqlDialect
from storage.table_columns import ensure_column

_LOGGER = logging.getLogger(__name__)

LABEL_KIND_SUBTASK = "subtask"
LABEL_KIND_QUESTION = "question"
LABEL_KIND_ATTACHMENT = "attachment"
LABEL_KIND_REPORT = "report"

VALID_LABEL_KINDS = frozenset(
    {
        LABEL_KIND_SUBTASK,
        LABEL_KIND_QUESTION,
        LABEL_KIND_ATTACHMENT,
        LABEL_KIND_REPORT,
    }
)

LABEL_PREFIX_BY_KIND: Mapping[str, str] = {
    LABEL_KIND_SUBTASK: "S",
    LABEL_KIND_QUESTION: "Q",
    LABEL_KIND_ATTACHMENT: "A",
    LABEL_KIND_REPORT: "R",
}

LABEL_KIND_BY_PREFIX: Mapping[str, str] = {
    prefix: kind for kind, prefix in LABEL_PREFIX_BY_KIND.items()
}

_COUNTER_COLUMN_BY_KIND: Mapping[str, str] = {
    LABEL_KIND_SUBTASK: "subtask_counter",
    LABEL_KIND_QUESTION: "question_counter",
    LABEL_KIND_ATTACHMENT: "attachment_counter",
    LABEL_KIND_REPORT: "report_counter",
}

TASK_OPEN_STATES = frozenset({"open", "waiting", "paused", "holding", "working"})
TASK_CLOSED_STATES = frozenset(
    {"completed", "partial", "failed", "cancelled", "handed_back", "custody_lost", "abandoned"}
)
LABEL_OPEN_STATES = frozenset({"open", "standin", "waiting"})
LABEL_CLOSED_STATES = frozenset(
    {
        "resolved",
        "answered",
        "closed",
        "cancelled",
        "late_work",
        "refused",
        "handed_back",
        "failed",
        "expired",
        "superseded",
        "abandoned",
    }
)
WAIT_OPEN_STATES = frozenset({"open"})

_EVENT_PRUNE_TAIL_KEEP = 200
_EVENT_PRUNE_HARD_CAP = 2000
# C19: Keep at most this many recently closed tasks (plus their labels and waits) per owner
# so long-lived leads stay bounded while agent_work_ledger_counters stays monotonic forever.
CLOSED_TASK_PRUNE_KEEP = 200
_TASK_OPEN_STATES_SQL = "('open', 'waiting', 'paused', 'holding', 'working')"
_LABEL_OPEN_STATES_SQL = "('open', 'standin', 'waiting')"


def _utc_now_iso(now: Optional[str] = None) -> str:
    return now or datetime.now(timezone.utc).isoformat()


def _json_loads_list(raw: Any) -> list[dict[str, Any]]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, Mapping)]
    try:
        parsed = json.loads(str(raw))
        if isinstance(parsed, list):
            return [dict(item) for item in parsed if isinstance(item, Mapping)]
        return []
    except (ValueError, TypeError):
        return []


def format_short_label(label_kind: str, label_number: int) -> str:
    prefix = LABEL_PREFIX_BY_KIND[label_kind]
    return f"{prefix}{int(label_number)}"


def format_task_label(task_number: int) -> str:
    return f"T{int(task_number)}"


@dataclass(frozen=True)
class WorkLedgerTaskRow:
    team_id: str
    owner_agent_id: str
    task_id: str
    task_number: int
    root_task_id: str
    parent_task_id: Optional[str]
    requester_target: Optional[str]
    requester_id: Optional[str]
    requester_role: Optional[str]
    person_ref: Optional[str]
    state: str
    intent_version: int
    intent_text: Optional[str]
    deadline_at: Optional[str]
    deadline_rule: Optional[str]
    plan_ref: Optional[dict[str, Any]]
    checkpoint_ref: Optional[dict[str, Any]]
    history_summary: Optional[str]
    subtask_counter: int
    question_counter: int
    attachment_counter: int
    report_counter: int
    assumptions: tuple[dict[str, Any], ...]
    held_actions: tuple[dict[str, Any], ...]
    decisions_ahead: tuple[dict[str, Any], ...]
    digest_cursor_seq: int
    created_at: str
    updated_at: str
    last_event_seq: int
    progress_sequence: int = 0
    progress_custody_token: int = 0
    last_progress_at: Optional[str] = None

    @property
    def label(self) -> str:
        return format_task_label(self.task_number)

    @property
    def is_open(self) -> bool:
        return self.state in TASK_OPEN_STATES


@dataclass(frozen=True)
class WorkLedgerLabelRow:
    team_id: str
    owner_agent_id: str
    task_id: str
    label_kind: str
    label_number: int
    record_id: str
    idempotency_key: Optional[str]
    state: str
    summary: str
    metadata: dict[str, Any]
    created_at: str
    updated_at: str
    last_event_seq: int

    @property
    def label(self) -> str:
        return format_short_label(self.label_kind, self.label_number)

    @property
    def is_open(self) -> bool:
        return self.state in LABEL_OPEN_STATES


@dataclass(frozen=True)
class WorkLedgerWaitRow:
    team_id: str
    owner_agent_id: str
    wait_id: str
    task_id: str
    wait_kind: str
    target_id: Optional[str]
    state: str
    since_at: str
    deadline_at: Optional[str]
    summary: str
    metadata: dict[str, Any]
    updated_at: str
    last_event_seq: int

    @property
    def is_open(self) -> bool:
        return self.state in WAIT_OPEN_STATES


@dataclass(frozen=True)
class WorkLedgerEventRow:
    team_id: str
    owner_agent_id: str
    event_seq: int
    event_id: str
    task_id: Optional[str]
    root_task_id: Optional[str]
    person_ref: Optional[str]
    kind: str
    effect: str
    summary: str
    details: dict[str, Any]
    created_at: str


@dataclass(frozen=True)
class ScopedLedgerEventsPage:
    """SQL-filtered page of WorkLedger events plus exact total count and highest seq (C30)."""

    events: tuple[WorkLedgerEventRow, ...] = ()
    total_count: int = 0
    max_event_seq: int = 0


# -- Mutation specifications applied atomically inside a transaction ----------------


@dataclass(frozen=True)
class WorkLedgerTaskUpsert:
    task_id: str
    root_task_id: str
    parent_task_id: Optional[str] = None
    requester_target: Optional[str] = None
    requester_id: Optional[str] = None
    requester_role: Optional[str] = None
    person_ref: Optional[str] = None
    state: Optional[str] = None
    intent_version: Optional[int] = None
    intent_text: Optional[str] = None
    deadline_at: Optional[str] = None
    deadline_rule: Optional[str] = None
    plan_ref: Optional[Mapping[str, Any]] = None
    checkpoint_ref: Optional[Mapping[str, Any]] = None
    history_summary: Optional[str] = None
    assumptions: Optional[Sequence[Mapping[str, Any]]] = None
    held_actions: Optional[Sequence[Mapping[str, Any]]] = None
    decisions_ahead: Optional[Sequence[Mapping[str, Any]]] = None
    now: Optional[str] = None


@dataclass(frozen=True)
class WorkLedgerLabelAllocation:
    task_id: str
    label_kind: str
    record_id: str
    idempotency_key: Optional[str] = None
    state: str = "open"
    summary: str = ""
    metadata: Optional[Mapping[str, Any]] = None
    explicit_number: Optional[int] = None
    reopen_if_closed: bool = False
    now: Optional[str] = None


@dataclass(frozen=True)
class WorkLedgerLabelStateUpdate:
    task_id: Optional[str]
    label_kind: str
    record_id: str
    state: Optional[str] = None
    summary: Optional[str] = None
    metadata_patch: Optional[Mapping[str, Any]] = None
    monotonic_int_field: Optional[str] = None
    monotonic_tuple_fields: Optional[tuple[str, ...]] = None
    list_merge_patches: Optional[Mapping[str, tuple[Optional[str], Sequence[Any]]]] = None
    list_merge_only_when_pending: frozenset[str] = frozenset()
    now: Optional[str] = None


@dataclass(frozen=True)
class WorkLedgerWaitUpsert:
    wait_id: str
    task_id: str
    wait_kind: str
    target_id: Optional[str] = None
    state: str = "open"
    since_at: Optional[str] = None
    deadline_at: Optional[str] = None
    summary: str = ""
    metadata: Optional[Mapping[str, Any]] = None
    now: Optional[str] = None


@dataclass(frozen=True)
class WorkLedgerWaitClose:
    wait_id: Optional[str] = None
    state: str = "resolved"
    summary: Optional[str] = None
    metadata_patch: Optional[Mapping[str, Any]] = None
    wait_kind: Optional[str] = None
    child_task_id: Optional[str] = None
    now: Optional[str] = None


@dataclass(frozen=True)
class WorkLedgerEventAppend:
    event_id: str
    kind: str
    effect: str
    summary: str
    task_id: Optional[str] = None
    root_task_id: Optional[str] = None
    person_ref: Optional[str] = None
    details: Optional[Mapping[str, Any]] = None
    now: Optional[str] = None


@dataclass(frozen=True)
class WorkLedgerDigestCursorUpdate:
    task_id: str
    cursor_seq: int
    now: Optional[str] = None


@dataclass(frozen=True)
class WorkLedgerTaskClosure:
    task_id: str
    terminal_state: str
    close_open_labels_as: str = "closed"
    close_open_waits_as: str = "cancelled"
    now: Optional[str] = None


@dataclass(frozen=True)
class WorkLedgerSnapshotRestore:
    task_id: str
    snapshot: Mapping[str, Any]
    now: Optional[str] = None


@dataclass(frozen=True)
class WorkLedgerIntentUpdate:
    """Monotonic ``intent_version`` / ``intent_text`` update for all local tasks of ``root_task_id`` (C41)."""

    root_task_id: str
    intent_version: int
    intent_text: Optional[str] = None
    now: Optional[str] = None


@dataclass(frozen=True)
class WorkLedgerChanges:
    """Bundled durable WorkLedger mutations applied in one SQLite/PostgreSQL transaction."""

    task_upserts: tuple[WorkLedgerTaskUpsert, ...] = ()
    intent_updates: tuple[WorkLedgerIntentUpdate, ...] = ()
    pre_restore_label_allocations: tuple[WorkLedgerLabelAllocation, ...] = ()
    snapshot_restores: tuple[WorkLedgerSnapshotRestore, ...] = ()
    label_allocations: tuple[WorkLedgerLabelAllocation, ...] = ()
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    wait_upserts: tuple[WorkLedgerWaitUpsert, ...] = ()
    wait_closes: tuple[WorkLedgerWaitClose, ...] = ()
    events: tuple[WorkLedgerEventAppend, ...] = ()
    digest_cursor_updates: tuple[WorkLedgerDigestCursorUpdate, ...] = ()
    task_closures: tuple[WorkLedgerTaskClosure, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.task_upserts
            or self.intent_updates
            or self.pre_restore_label_allocations
            or self.snapshot_restores
            or self.label_allocations
            or self.label_updates
            or self.wait_upserts
            or self.wait_closes
            or self.events
            or self.digest_cursor_updates
            or self.task_closures
        )


@dataclass(frozen=True)
class WorkLedgerApplyResult:
    """Committed outputs returned by ``apply_work_ledger_changes_on_conn``."""

    allocated_labels: tuple[WorkLedgerLabelRow, ...] = ()
    appended_event_seqs: tuple[int, ...] = ()


# -- Schema setup ------------------------------------------------------------------


def ensure_work_ledger_schema(conn: Any) -> None:
    """Create the 5 durable WorkLedger tables and indexes (SQLite + PostgreSQL compatible)."""

    from storage.schema_setup import begin_schema_setup

    begin_schema_setup(conn, __name__)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_work_ledger_counters (
            team_id TEXT NOT NULL,
            owner_agent_id TEXT NOT NULL,
            next_task_number INTEGER NOT NULL DEFAULT 0,
            last_event_seq INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (team_id, owner_agent_id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_work_ledger_tasks (
            team_id TEXT NOT NULL,
            owner_agent_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            task_number INTEGER NOT NULL,
            root_task_id TEXT NOT NULL,
            parent_task_id TEXT,
            requester_target TEXT,
            requester_id TEXT,
            requester_role TEXT,
            person_ref TEXT,
            state TEXT NOT NULL DEFAULT 'open',
            intent_version INTEGER NOT NULL DEFAULT 0,
            intent_text TEXT,
            deadline_at TEXT,
            deadline_rule TEXT,
            plan_ref_json TEXT,
            checkpoint_ref_json TEXT,
            history_summary TEXT,
            subtask_counter INTEGER NOT NULL DEFAULT 0,
            question_counter INTEGER NOT NULL DEFAULT 0,
            attachment_counter INTEGER NOT NULL DEFAULT 0,
            report_counter INTEGER NOT NULL DEFAULT 0,
            assumptions_json TEXT NOT NULL DEFAULT '[]',
            held_actions_json TEXT NOT NULL DEFAULT '[]',
            decisions_ahead_json TEXT NOT NULL DEFAULT '[]',
            digest_cursor_seq INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_event_seq INTEGER NOT NULL DEFAULT 0,
            progress_sequence INTEGER NOT NULL DEFAULT 0,
            progress_custody_token INTEGER NOT NULL DEFAULT 0,
            last_progress_at TEXT,
            PRIMARY KEY (team_id, owner_agent_id, task_id)
        )
        """
    )
    ensure_column(conn, "agent_work_ledger_tasks", "progress_sequence", "INTEGER NOT NULL DEFAULT 0")
    ensure_column(conn, "agent_work_ledger_tasks", "progress_custody_token", "INTEGER NOT NULL DEFAULT 0")
    ensure_column(conn, "agent_work_ledger_tasks", "last_progress_at", "TEXT")
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_work_ledger_tasks_number
        ON agent_work_ledger_tasks(team_id, owner_agent_id, task_number)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_work_ledger_tasks_owner_person_state
        ON agent_work_ledger_tasks(team_id, owner_agent_id, person_ref, state)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_work_ledger_tasks_root
        ON agent_work_ledger_tasks(team_id, owner_agent_id, root_task_id)
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_work_ledger_labels (
            team_id TEXT NOT NULL,
            owner_agent_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            label_kind TEXT NOT NULL,
            label_number INTEGER NOT NULL,
            record_id TEXT NOT NULL,
            idempotency_key TEXT,
            state TEXT NOT NULL DEFAULT 'open',
            summary TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_event_seq INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (team_id, owner_agent_id, task_id, label_kind, label_number)
        )
        """
    )
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_work_ledger_labels_record
        ON agent_work_ledger_labels(team_id, owner_agent_id, task_id, label_kind, record_id)
        """
    )
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_work_ledger_labels_idempotency
        ON agent_work_ledger_labels(team_id, owner_agent_id, task_id, label_kind, idempotency_key)
        WHERE idempotency_key IS NOT NULL
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_work_ledger_labels_record_lookup
        ON agent_work_ledger_labels(team_id, owner_agent_id, label_kind, record_id)
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_work_ledger_waits (
            team_id TEXT NOT NULL,
            owner_agent_id TEXT NOT NULL,
            wait_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            wait_kind TEXT NOT NULL,
            target_id TEXT,
            state TEXT NOT NULL DEFAULT 'open',
            since_at TEXT NOT NULL,
            deadline_at TEXT,
            summary TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL,
            last_event_seq INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (team_id, owner_agent_id, wait_id)
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_work_ledger_waits_task_state
        ON agent_work_ledger_waits(team_id, owner_agent_id, task_id, state)
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_work_ledger_events (
            team_id TEXT NOT NULL,
            owner_agent_id TEXT NOT NULL,
            event_seq INTEGER NOT NULL,
            event_id TEXT NOT NULL,
            task_id TEXT,
            root_task_id TEXT,
            person_ref TEXT,
            kind TEXT NOT NULL,
            effect TEXT NOT NULL,
            summary TEXT NOT NULL,
            details_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            PRIMARY KEY (team_id, owner_agent_id, event_seq)
        )
        """
    )
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_work_ledger_events_id
        ON agent_work_ledger_events(team_id, owner_agent_id, event_id)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_work_ledger_events_scope
        ON agent_work_ledger_events(team_id, owner_agent_id, person_ref, event_seq)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_work_ledger_tasks_state_updated
        ON agent_work_ledger_tasks(team_id, owner_agent_id, state, updated_at)
        """
    )


# -- Row deserializers -------------------------------------------------------------


_TASK_COLS = (
    "team_id, owner_agent_id, task_id, task_number, root_task_id, parent_task_id, "
    "requester_target, requester_id, requester_role, person_ref, state, intent_version, "
    "intent_text, deadline_at, deadline_rule, plan_ref_json, checkpoint_ref_json, "
    "history_summary, subtask_counter, question_counter, attachment_counter, report_counter, "
    "assumptions_json, held_actions_json, decisions_ahead_json, digest_cursor_seq, "
    "created_at, updated_at, last_event_seq, progress_sequence, progress_custody_token, last_progress_at"
)

_LABEL_COLS = (
    "team_id, owner_agent_id, task_id, label_kind, label_number, record_id, "
    "idempotency_key, state, summary, metadata_json, created_at, updated_at, last_event_seq"
)

_WAIT_COLS = (
    "team_id, owner_agent_id, wait_id, task_id, wait_kind, target_id, state, "
    "since_at, deadline_at, summary, metadata_json, updated_at, last_event_seq"
)

_EVENT_COLS = (
    "team_id, owner_agent_id, event_seq, event_id, task_id, root_task_id, person_ref, "
    "kind, effect, summary, details_json, created_at"
)


def _row_to_task(raw: Sequence[Any]) -> WorkLedgerTaskRow:
    return WorkLedgerTaskRow(
        team_id=str(raw[0]),
        owner_agent_id=str(raw[1]),
        task_id=str(raw[2]),
        task_number=int(raw[3]),
        root_task_id=str(raw[4]),
        parent_task_id=None if raw[5] is None else str(raw[5]),
        requester_target=None if raw[6] is None else str(raw[6]),
        requester_id=None if raw[7] is None else str(raw[7]),
        requester_role=None if raw[8] is None else str(raw[8]),
        person_ref=None if raw[9] is None else str(raw[9]),
        state=str(raw[10]),
        intent_version=int(raw[11]),
        intent_text=None if raw[12] is None else str(raw[12]),
        deadline_at=None if raw[13] is None else str(raw[13]),
        deadline_rule=None if raw[14] is None else str(raw[14]),
        plan_ref=_json_loads_dict(raw[15]) if raw[15] else None,
        checkpoint_ref=_json_loads_dict(raw[16]) if raw[16] else None,
        history_summary=None if raw[17] is None else str(raw[17]),
        subtask_counter=int(raw[18]),
        question_counter=int(raw[19]),
        attachment_counter=int(raw[20]),
        report_counter=int(raw[21]),
        assumptions=tuple(_json_loads_list(raw[22])),
        held_actions=tuple(_json_loads_list(raw[23])),
        decisions_ahead=tuple(_json_loads_list(raw[24])),
        digest_cursor_seq=int(raw[25]),
        created_at=str(raw[26]),
        updated_at=str(raw[27]),
        last_event_seq=int(raw[28]),
        progress_sequence=int(raw[29] or 0) if len(raw) > 29 else 0,
        progress_custody_token=int(raw[30] or 0) if len(raw) > 30 else 0,
        last_progress_at=None if (len(raw) <= 31 or raw[31] is None) else str(raw[31]),
    )


def _row_to_label(raw: Sequence[Any]) -> WorkLedgerLabelRow:
    return WorkLedgerLabelRow(
        team_id=str(raw[0]),
        owner_agent_id=str(raw[1]),
        task_id=str(raw[2]),
        label_kind=str(raw[3]),
        label_number=int(raw[4]),
        record_id=str(raw[5]),
        idempotency_key=None if raw[6] is None else str(raw[6]),
        state=str(raw[7]),
        summary=str(raw[8] or ""),
        metadata=_json_loads_dict(raw[9]),
        created_at=str(raw[10]),
        updated_at=str(raw[11]),
        last_event_seq=int(raw[12]),
    )


def _row_to_wait(raw: Sequence[Any]) -> WorkLedgerWaitRow:
    return WorkLedgerWaitRow(
        team_id=str(raw[0]),
        owner_agent_id=str(raw[1]),
        wait_id=str(raw[2]),
        task_id=str(raw[3]),
        wait_kind=str(raw[4]),
        target_id=None if raw[5] is None else str(raw[5]),
        state=str(raw[6]),
        since_at=str(raw[7]),
        deadline_at=None if raw[8] is None else str(raw[8]),
        summary=str(raw[9] or ""),
        metadata=_json_loads_dict(raw[10]),
        updated_at=str(raw[11]),
        last_event_seq=int(raw[12]),
    )


def _row_to_event(raw: Sequence[Any]) -> WorkLedgerEventRow:
    return WorkLedgerEventRow(
        team_id=str(raw[0]),
        owner_agent_id=str(raw[1]),
        event_seq=int(raw[2]),
        event_id=str(raw[3]),
        task_id=None if raw[4] is None else str(raw[4]),
        root_task_id=None if raw[5] is None else str(raw[5]),
        person_ref=None if raw[6] is None else str(raw[6]),
        kind=str(raw[7]),
        effect=str(raw[8]),
        summary=str(raw[9]),
        details=_json_loads_dict(raw[10]),
        created_at=str(raw[11]),
    )


# -- Internal monotonic counter helpers --------------------------------------------


def _ensure_agent_counter_row(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    ts: str,
) -> tuple[int, int]:
    b = dialect.bind
    conn.execute(
        f"""
        INSERT INTO agent_work_ledger_counters
            (team_id, owner_agent_id, next_task_number, last_event_seq, updated_at)
        VALUES ({b}, {b}, 0, 0, {b})
        ON CONFLICT (team_id, owner_agent_id) DO NOTHING
        """,
        (team_id, owner_agent_id, ts),
    )
    suffix = " FOR UPDATE" if dialect == POSTGRES else ""
    row = conn.execute(
        f"""
        SELECT next_task_number, last_event_seq
        FROM agent_work_ledger_counters
        WHERE team_id = {b} AND owner_agent_id = {b}{suffix}
        """,
        (team_id, owner_agent_id),
    ).fetchone()
    assert row is not None
    return int(row[0]), int(row[1])


def _bump_task_number(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    ts: str,
) -> int:
    current, _event_seq = _ensure_agent_counter_row(
        conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, ts=ts
    )
    next_number = current + 1
    b = dialect.bind
    conn.execute(
        f"""
        UPDATE agent_work_ledger_counters
        SET next_task_number = {b}, updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b}
        """,
        (next_number, ts, team_id, owner_agent_id),
    )
    return next_number


def _bump_event_seq(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    ts: str,
) -> int:
    _task_num, current_seq = _ensure_agent_counter_row(
        conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, ts=ts
    )
    next_seq = current_seq + 1
    b = dialect.bind
    conn.execute(
        f"""
        UPDATE agent_work_ledger_counters
        SET last_event_seq = {b}, updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b}
        """,
        (next_seq, ts, team_id, owner_agent_id),
    )
    return next_seq


# -- Read helpers ------------------------------------------------------------------


def get_ledger_task_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: str,
) -> Optional[WorkLedgerTaskRow]:
    b = dialect.bind
    raw = conn.execute(
        f"""
        SELECT {_TASK_COLS}
        FROM agent_work_ledger_tasks
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
        """,
        (team_id, owner_agent_id, task_id),
    ).fetchone()
    return None if raw is None else _row_to_task(raw)


def get_ledger_task_by_number_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_number: int,
) -> Optional[WorkLedgerTaskRow]:
    b = dialect.bind
    raw = conn.execute(
        f"""
        SELECT {_TASK_COLS}
        FROM agent_work_ledger_tasks
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_number = {b}
        """,
        (team_id, owner_agent_id, int(task_number)),
    ).fetchone()
    return None if raw is None else _row_to_task(raw)


def subtask_target_agent_type(metadata: Optional[Mapping[str, Any]]) -> str:
    """Return the delegated worker type recorded on a subtask ledger label (``target`` first)."""

    if not isinstance(metadata, Mapping):
        return ""
    for key in ("target", "target_agent_type", "agent_type", "named_agent_type"):
        raw = metadata.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


@dataclass(frozen=True)
class PersonSubtaskLedgerRecord:
    """Bounded person-scoped delegated subtask entry joined with its parent task number."""

    task_number: int
    task_id: str
    label: WorkLedgerLabelRow

    @property
    def qualified_label(self) -> str:
        return f"{format_task_label(self.task_number)}.{self.label.label}"


def list_ledger_tasks_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    open_only: bool = False,
) -> list[WorkLedgerTaskRow]:
    b = dialect.bind
    state_clause = f" AND state IN {_TASK_OPEN_STATES_SQL}" if open_only else ""
    rows = conn.execute(
        f"""
        SELECT {_TASK_COLS}
        FROM agent_work_ledger_tasks
        WHERE team_id = {b} AND owner_agent_id = {b}{state_clause}
        ORDER BY task_number ASC
        """,
        (team_id, owner_agent_id),
    ).fetchall()
    return [_row_to_task(r) for r in rows]


def list_ledger_tasks_for_person_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    person_ref: str,
    completed_since_utc: Optional[str] = None,
    limit: int = 12,
) -> list[WorkLedgerTaskRow]:
    """Return active or recently updated WorkLedger tasks for one verified person, bounded in SQL."""

    clean_person = str(person_ref or "").strip()
    if not clean_person:
        return []
    safe_limit = max(1, min(int(limit or 12), 50))
    b = dialect.bind
    if completed_since_utc:
        activity_sql = f"(state IN {_TASK_OPEN_STATES_SQL} OR updated_at >= {b})"
        params: tuple[Any, ...] = (team_id, owner_agent_id, clean_person, completed_since_utc, safe_limit)
    else:
        activity_sql = f"state IN {_TASK_OPEN_STATES_SQL}"
        params = (team_id, owner_agent_id, clean_person, safe_limit)
    rows = conn.execute(
        f"""
        SELECT {_TASK_COLS}
        FROM agent_work_ledger_tasks
        WHERE team_id = {b}
          AND owner_agent_id = {b}
          AND person_ref = {b}
          AND {activity_sql}
        ORDER BY CASE WHEN state IN {_TASK_OPEN_STATES_SQL} THEN 0 ELSE 1 END ASC,
                 updated_at DESC,
                 task_number DESC
        LIMIT {b}
        """,
        params,
    ).fetchall()
    return [_row_to_task(r) for r in rows]


def list_ledger_subtask_labels_for_person_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    person_ref: str,
    completed_since_utc: Optional[str] = None,
    limit: int = 12,
) -> list[PersonSubtaskLedgerRecord]:
    """Return active or recently updated delegated subtask labels for one verified person, bounded in SQL."""

    clean_person = str(person_ref or "").strip()
    if not clean_person:
        return []
    safe_limit = max(1, min(int(limit or 12), 50))
    b = dialect.bind
    if completed_since_utc:
        activity_sql = f"(l.state IN {_LABEL_OPEN_STATES_SQL} OR l.updated_at >= {b})"
        params: tuple[Any, ...] = (
            team_id,
            owner_agent_id,
            LABEL_KIND_SUBTASK,
            clean_person,
            completed_since_utc,
            safe_limit,
        )
    else:
        activity_sql = f"l.state IN {_LABEL_OPEN_STATES_SQL}"
        params = (team_id, owner_agent_id, LABEL_KIND_SUBTASK, clean_person, safe_limit)
    rows = conn.execute(
        f"""
        SELECT t.task_number,
               l.team_id, l.owner_agent_id, l.task_id, l.label_kind, l.label_number,
               l.record_id, l.idempotency_key, l.state, l.summary, l.metadata_json,
               l.created_at, l.updated_at, l.last_event_seq
        FROM agent_work_ledger_labels l
        INNER JOIN agent_work_ledger_tasks t
          ON t.team_id = l.team_id
         AND t.owner_agent_id = l.owner_agent_id
         AND t.task_id = l.task_id
        WHERE l.team_id = {b}
          AND l.owner_agent_id = {b}
          AND l.label_kind = {b}
          AND t.person_ref = {b}
          AND {activity_sql}
        ORDER BY CASE WHEN l.state IN {_LABEL_OPEN_STATES_SQL} THEN 0 ELSE 1 END ASC,
                 l.updated_at DESC,
                 l.label_number DESC
        LIMIT {b}
        """,
        params,
    ).fetchall()
    return [
        PersonSubtaskLedgerRecord(
            task_number=int(r[0]),
            task_id=str(r[3]),
            label=_row_to_label(
                (r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13])
            ),
        )
        for r in rows
    ]


def list_visible_ledger_task_ids_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    person_ref: Optional[str],
    root_task_id: Optional[str] = None,
    task_id: Optional[str] = None,
) -> frozenset[str]:
    """Return task_ids visible to one person/request scope directly via SQL (C19)."""

    b = dialect.bind
    clauses = [f"team_id = {b}", f"owner_agent_id = {b}"]
    params: list[Any] = [team_id, owner_agent_id]
    if person_ref is None:
        clauses.append("person_ref IS NULL")
    else:
        clauses.append(f"person_ref = {b}")
        params.append(person_ref)
    if root_task_id is not None:
        clauses.append(f"root_task_id = {b}")
        params.append(root_task_id)
    elif task_id is not None:
        clauses.append(f"task_id = {b}")
        params.append(task_id)
    rows = conn.execute(
        f"""
        SELECT task_id
        FROM agent_work_ledger_tasks
        WHERE {' AND '.join(clauses)}
        """,
        tuple(params),
    ).fetchall()
    return frozenset(str(r[0]) for r in rows)


def get_ledger_label_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: str,
    label_kind: str,
    label_number: int,
) -> Optional[WorkLedgerLabelRow]:
    b = dialect.bind
    raw = conn.execute(
        f"""
        SELECT {_LABEL_COLS}
        FROM agent_work_ledger_labels
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
          AND label_kind = {b} AND label_number = {b}
        """,
        (team_id, owner_agent_id, task_id, label_kind, int(label_number)),
    ).fetchone()
    return None if raw is None else _row_to_label(raw)


def get_ledger_label_by_record_id_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    label_kind: str,
    record_id: str,
    task_id: Optional[str] = None,
) -> Optional[WorkLedgerLabelRow]:
    b = dialect.bind
    if task_id is not None:
        raw = conn.execute(
            f"""
            SELECT {_LABEL_COLS}
            FROM agent_work_ledger_labels
            WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
              AND label_kind = {b} AND record_id = {b}
            """,
            (team_id, owner_agent_id, task_id, label_kind, record_id),
        ).fetchone()
    else:
        raw = conn.execute(
            f"""
            SELECT {_LABEL_COLS}
            FROM agent_work_ledger_labels
            WHERE team_id = {b} AND owner_agent_id = {b}
              AND label_kind = {b} AND record_id = {b}
            ORDER BY label_number ASC
            LIMIT 1
            """,
            (team_id, owner_agent_id, label_kind, record_id),
        ).fetchone()
    return None if raw is None else _row_to_label(raw)


def get_ledger_label_by_idempotency_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: str,
    label_kind: str,
    idempotency_key: str,
) -> Optional[WorkLedgerLabelRow]:
    b = dialect.bind
    raw = conn.execute(
        f"""
        SELECT {_LABEL_COLS}
        FROM agent_work_ledger_labels
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
          AND label_kind = {b} AND idempotency_key = {b}
        """,
        (team_id, owner_agent_id, task_id, label_kind, idempotency_key),
    ).fetchone()
    return None if raw is None else _row_to_label(raw)


def list_ledger_labels_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: Optional[str] = None,
    label_kind: Optional[str] = None,
    open_only: bool = False,
    include_closed_with_pending_wakes: bool = False,
) -> list[WorkLedgerLabelRow]:
    b = dialect.bind
    clauses = [f"team_id = {b}", f"owner_agent_id = {b}"]
    params: list[Any] = [team_id, owner_agent_id]
    if task_id is not None:
        clauses.append(f"task_id = {b}")
        params.append(task_id)
    if label_kind is not None:
        clauses.append(f"label_kind = {b}")
        params.append(label_kind)
    if open_only:
        if include_closed_with_pending_wakes:
            # C15: Scan open labels plus only those closed labels that still owe a wake or have
            # pending late work, avoiding full-history scans on every 15s watchdog tick.
            clauses.append(
                f"(state IN {_LABEL_OPEN_STATES_SQL} "
                f"OR metadata_json LIKE {b} "
                f"OR metadata_json LIKE {b})"
            )
            params.extend(['%"wake_owed_reason":"%', '%"status":"pending"%'])
        else:
            clauses.append(f"state IN {_LABEL_OPEN_STATES_SQL}")
    rows = conn.execute(
        f"""
        SELECT {_LABEL_COLS}
        FROM agent_work_ledger_labels
        WHERE {' AND '.join(clauses)}
        ORDER BY task_id ASC, label_kind ASC, label_number ASC
        """,
        tuple(params),
    ).fetchall()
    return [_row_to_label(r) for r in rows]


def list_ledger_waits_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: Optional[str] = None,
    open_only: bool = False,
) -> list[WorkLedgerWaitRow]:
    b = dialect.bind
    clauses = [f"team_id = {b}", f"owner_agent_id = {b}"]
    params: list[Any] = [team_id, owner_agent_id]
    if task_id is not None:
        clauses.append(f"task_id = {b}")
        params.append(task_id)
    if open_only:
        clauses.append("state = 'open'")
    rows = conn.execute(
        f"""
        SELECT {_WAIT_COLS}
        FROM agent_work_ledger_waits
        WHERE {' AND '.join(clauses)}
        ORDER BY since_at ASC, wait_id ASC
        """,
        tuple(params),
    ).fetchall()
    return [_row_to_wait(r) for r in rows]


def list_ledger_events_since_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    after_seq: int = 0,
    limit: int = 50,
) -> list[WorkLedgerEventRow]:
    b = dialect.bind
    rows = conn.execute(
        f"""
        SELECT {_EVENT_COLS}
        FROM agent_work_ledger_events
        WHERE team_id = {b} AND owner_agent_id = {b} AND event_seq > {b}
        ORDER BY event_seq ASC
        LIMIT {b}
        """,
        (team_id, owner_agent_id, int(after_seq), max(1, int(limit))),
    ).fetchall()
    return [_row_to_event(r) for r in rows]


def query_scoped_ledger_events_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    after_seq: int = 0,
    limit: int = 50,
    newest_first: bool = False,
    filter_scope: bool = False,
    person_ref: Optional[str] = None,
    is_team_lead: bool = False,
    current_root_task_id: Optional[str] = None,
    current_task_id: Optional[str] = None,
    task_id: Optional[str] = None,
) -> ScopedLedgerEventsPage:
    """Query WorkLedger events with visibility filtering pushed into SQL (C30).

    Never scans an unbounded prefix of another person's events before applying ``LIMIT``.
    When ``newest_first=True``, reads ``ORDER BY event_seq DESC LIMIT ?`` and reverses to
    chronological order while returning the exact ``total_count`` and ``max_event_seq``
    across all matching rows after ``after_seq``.
    """

    b = dialect.bind
    clauses: list[str] = [f"team_id = {b}", f"owner_agent_id = {b}", f"event_seq > {b}"]
    params: list[Any] = [team_id, owner_agent_id, int(after_seq)]

    if filter_scope:
        if person_ref is not None:
            clauses.append(f"person_ref = {b}")
            params.append(person_ref)
        else:
            clauses.append("person_ref IS NULL")

    if task_id is not None:
        clauses.append(f"task_id = {b}")
        params.append(task_id)
    if filter_scope:
        if is_team_lead:
            sub_clauses: list[str] = ["task_id IS NULL"]
            if current_root_task_id:
                sub_clauses.append(f"root_task_id = {b}")
                params.append(current_root_task_id)
            if current_task_id:
                sub_clauses.append(f"task_id = {b}")
                params.append(current_task_id)
            if person_ref is not None:
                sub_clauses.append(
                    f"task_id IN (SELECT task_id FROM agent_work_ledger_tasks "
                    f"WHERE team_id = {b} AND owner_agent_id = {b} AND person_ref = {b})"
                )
                params.extend([team_id, owner_agent_id, person_ref])
            else:
                sub_clauses.append(
                    f"task_id IN (SELECT task_id FROM agent_work_ledger_tasks "
                    f"WHERE team_id = {b} AND owner_agent_id = {b} AND person_ref IS NULL)"
                )
                params.extend([team_id, owner_agent_id])
            clauses.append("(" + " OR ".join(sub_clauses) + ")")
        else:
            worker_clauses: list[str] = []
            if current_root_task_id:
                worker_clauses.append(f"root_task_id = {b}")
                params.append(current_root_task_id)
            if current_task_id:
                worker_clauses.append(f"task_id = {b}")
                params.append(current_task_id)
            if worker_clauses:
                clauses.append("task_id IS NOT NULL")
                clauses.append("(" + " OR ".join(worker_clauses) + ")")
            else:
                clauses.append("1 = 0")

    where_sql = " AND ".join(clauses)
    stats_row = conn.execute(
        f"""
        SELECT COUNT(*), COALESCE(MAX(event_seq), 0)
        FROM agent_work_ledger_events
        WHERE {where_sql}
        """,
        tuple(params),
    ).fetchone()
    total_count = int(stats_row[0] or 0) if stats_row is not None else 0
    max_event_seq = int(stats_row[1] or 0) if stats_row is not None else 0
    if total_count == 0:
        return ScopedLedgerEventsPage(events=(), total_count=0, max_event_seq=0)

    order_dir = "DESC" if newest_first else "ASC"
    rows = conn.execute(
        f"""
        SELECT {_EVENT_COLS}
        FROM agent_work_ledger_events
        WHERE {where_sql}
        ORDER BY event_seq {order_dir}
        LIMIT {b}
        """,
        tuple(params) + (max(1, int(limit)),),
    ).fetchall()
    events = [_row_to_event(r) for r in rows]
    if newest_first:
        events.reverse()
    return ScopedLedgerEventsPage(
        events=tuple(events),
        total_count=total_count,
        max_event_seq=max_event_seq,
    )


# -- Transactional write helpers ---------------------------------------------------


def upsert_ledger_task_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    spec: WorkLedgerTaskUpsert,
) -> WorkLedgerTaskRow:
    ts = _utc_now_iso(spec.now)
    existing = get_ledger_task_on_conn(
        conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, task_id=spec.task_id
    )
    b = dialect.bind
    if existing is None:
        # C30: Anchor a newly inserted task's digest_cursor_seq to the agent's current event
        # sequence so older events from prior finished requests are not surfaced as fresh changes.
        # Events appended in the same transaction get seq > initial_cursor_seq and stay visible.
        _curr_t_num, initial_cursor_seq = _ensure_agent_counter_row(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, ts=ts
        )
        task_number = _bump_task_number(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, ts=ts
        )
        placeholders = ", ".join(b for _ in range(32))
        conn.execute(
            f"""
            INSERT INTO agent_work_ledger_tasks ({_TASK_COLS})
            VALUES ({placeholders})
            """,
            (
                team_id,
                owner_agent_id,
                spec.task_id,
                task_number,
                spec.root_task_id,
                spec.parent_task_id,
                spec.requester_target,
                spec.requester_id,
                spec.requester_role,
                spec.person_ref,
                spec.state or "open",
                int(spec.intent_version or 0),
                spec.intent_text,
                spec.deadline_at,
                spec.deadline_rule,
                _json_dumps(dict(spec.plan_ref)) if spec.plan_ref is not None else None,
                _json_dumps(dict(spec.checkpoint_ref)) if spec.checkpoint_ref is not None else None,
                spec.history_summary,
                0,
                0,
                0,
                0,
                _json_dumps([dict(x) for x in spec.assumptions]) if spec.assumptions is not None else "[]",
                _json_dumps([dict(x) for x in spec.held_actions]) if spec.held_actions is not None else "[]",
                _json_dumps([dict(x) for x in spec.decisions_ahead]) if spec.decisions_ahead is not None else "[]",
                initial_cursor_seq,
                ts,
                ts,
                initial_cursor_seq,
                0,
                0,
                None,
            ),
        )
    else:
        intent_version = (
            max(existing.intent_version, int(spec.intent_version))
            if spec.intent_version is not None
            else existing.intent_version
        )
        # Never regress intent_text if an out-of-order older intent_version arrives.
        effective_intent_text = (
            None
            if (
                spec.intent_version is not None
                and int(spec.intent_version) < existing.intent_version
            )
            else spec.intent_text
        )
        reopening_closed_task = (
            not existing.is_open
            and spec.state is not None
            and spec.state in TASK_OPEN_STATES
        )
        conn.execute(
            f"""
            UPDATE agent_work_ledger_tasks
            SET root_task_id = {b},
                parent_task_id = COALESCE({b}, parent_task_id),
                requester_target = COALESCE({b}, requester_target),
                requester_id = COALESCE({b}, requester_id),
                requester_role = COALESCE({b}, requester_role),
                person_ref = COALESCE({b}, person_ref),
                state = COALESCE({b}, state),
                intent_version = {b},
                intent_text = COALESCE({b}, intent_text),
                deadline_at = COALESCE({b}, deadline_at),
                deadline_rule = COALESCE({b}, deadline_rule),
                plan_ref_json = COALESCE({b}, plan_ref_json),
                checkpoint_ref_json = COALESCE({b}, checkpoint_ref_json),
                history_summary = COALESCE({b}, history_summary),
                assumptions_json = COALESCE({b}, assumptions_json),
                held_actions_json = COALESCE({b}, held_actions_json),
                decisions_ahead_json = COALESCE({b}, decisions_ahead_json),
                updated_at = {b}
            WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
            """,
            (
                spec.root_task_id or existing.root_task_id,
                spec.parent_task_id,
                spec.requester_target,
                spec.requester_id,
                spec.requester_role,
                spec.person_ref,
                spec.state,
                intent_version,
                effective_intent_text,
                spec.deadline_at,
                spec.deadline_rule,
                _json_dumps(dict(spec.plan_ref)) if spec.plan_ref is not None else None,
                _json_dumps(dict(spec.checkpoint_ref)) if spec.checkpoint_ref is not None else None,
                spec.history_summary,
                _json_dumps([dict(x) for x in spec.assumptions]) if spec.assumptions is not None else None,
                _json_dumps([dict(x) for x in spec.held_actions]) if spec.held_actions is not None else None,
                _json_dumps([dict(x) for x in spec.decisions_ahead]) if spec.decisions_ahead is not None else None,
                ts,
                team_id,
                owner_agent_id,
                spec.task_id,
            ),
        )
        if reopening_closed_task:
            # C14: Reopening a closed task starts a fresh holding; close any leftover open
            # labels/waits so only labels re-allocated by attachments or listed open in the
            # incoming snapshot become open.
            conn.execute(
                f"""
                UPDATE agent_work_ledger_labels
                SET state = 'closed', updated_at = {b}
                WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
                  AND state IN ('open', 'standin', 'waiting')
                """,
                (ts, team_id, owner_agent_id, spec.task_id),
            )
            conn.execute(
                f"""
                UPDATE agent_work_ledger_waits
                SET state = 'cancelled', updated_at = {b}
                WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
                  AND state = 'open'
                """,
                (ts, team_id, owner_agent_id, spec.task_id),
            )
    updated = get_ledger_task_on_conn(
        conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, task_id=spec.task_id
    )
    assert updated is not None
    return updated


def _maybe_reopen_existing_label(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    existing: WorkLedgerLabelRow,
    spec: WorkLedgerLabelAllocation,
    ts: str,
) -> WorkLedgerLabelRow:
    """Reopen or refresh an existing label row when ``reopen_if_closed`` is requested (C14)."""

    if not spec.reopen_if_closed:
        return existing
    merged_meta = dict(existing.metadata)
    if spec.metadata:
        merged_meta.update(spec.metadata)
    new_summary = spec.summary if spec.summary else existing.summary
    if (
        existing.state == spec.state
        and new_summary == existing.summary
        and merged_meta == existing.metadata
    ):
        return existing
    b = dialect.bind
    conn.execute(
        f"""
        UPDATE agent_work_ledger_labels
        SET state = {b}, summary = {b}, metadata_json = {b}, updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
          AND label_kind = {b} AND label_number = {b}
        """,
        (
            spec.state,
            new_summary,
            _json_dumps(merged_meta),
            ts,
            team_id,
            owner_agent_id,
            existing.task_id,
            existing.label_kind,
            existing.label_number,
        ),
    )
    updated = get_ledger_label_on_conn(
        conn,
        dialect,
        team_id=team_id,
        owner_agent_id=owner_agent_id,
        task_id=existing.task_id,
        label_kind=existing.label_kind,
        label_number=existing.label_number,
    )
    assert updated is not None
    return updated


def allocate_ledger_label_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    spec: WorkLedgerLabelAllocation,
) -> WorkLedgerLabelRow:
    """Idempotently allocate a monotonic S/Q/A/R label within ``spec.task_id`` (11A.7, C14, C18).

    Takes the parent task row lock (``FOR UPDATE`` on PostgreSQL) BEFORE idempotency and
    record lookups so concurrent same-key retries serialize cleanly without hitting unique
    violations (C18). Deduplicates first by ``idempotency_key``, then by ``record_id``.
    Never reuses a closed or cancelled label number for a new record, and refuses explicit
    snapshot number collisions against a different ``record_id`` with a warning log (C14).
    """

    if spec.label_kind not in VALID_LABEL_KINDS:
        raise ValueError(f"Unsupported label_kind: {spec.label_kind!r}")
    ts = _utc_now_iso(spec.now)
    task = get_ledger_task_on_conn(
        conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, task_id=spec.task_id
    )
    if task is None:
        task = upsert_ledger_task_on_conn(
            conn,
            dialect,
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            spec=WorkLedgerTaskUpsert(task_id=spec.task_id, root_task_id=spec.task_id, now=ts),
        )

    # C18: Serialize concurrent allocations for this task BEFORE idempotency/record lookups.
    counter_col = _COUNTER_COLUMN_BY_KIND[spec.label_kind]
    b = dialect.bind
    suffix = " FOR UPDATE" if dialect == POSTGRES else ""
    counter_row = conn.execute(
        f"""
        SELECT {counter_col}
        FROM agent_work_ledger_tasks
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}{suffix}
        """,
        (team_id, owner_agent_id, spec.task_id),
    ).fetchone()
    assert counter_row is not None
    current_counter = int(counter_row[0])

    if spec.idempotency_key:
        existing_idem = get_ledger_label_by_idempotency_on_conn(
            conn,
            dialect,
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            task_id=spec.task_id,
            label_kind=spec.label_kind,
            idempotency_key=spec.idempotency_key,
        )
        if existing_idem is not None:
            return _maybe_reopen_existing_label(
                conn,
                dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                existing=existing_idem,
                spec=spec,
                ts=ts,
            )
    existing_rec = get_ledger_label_by_record_id_on_conn(
        conn,
        dialect,
        team_id=team_id,
        owner_agent_id=owner_agent_id,
        task_id=spec.task_id,
        label_kind=spec.label_kind,
        record_id=spec.record_id,
    )
    if existing_rec is not None:
        return _maybe_reopen_existing_label(
            conn,
            dialect,
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            existing=existing_rec,
            spec=spec,
            ts=ts,
        )

    if spec.explicit_number is not None and int(spec.explicit_number) >= 1:
        assigned_number = int(spec.explicit_number)
        new_counter = max(current_counter, assigned_number)
        # C14: Guard against silently overwriting a different record_id already at assigned_number.
        existing_at_num = get_ledger_label_on_conn(
            conn,
            dialect,
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            task_id=spec.task_id,
            label_kind=spec.label_kind,
            label_number=assigned_number,
        )
        if existing_at_num is not None and existing_at_num.record_id != spec.record_id:
            if new_counter > current_counter:
                conn.execute(
                    f"""
                    UPDATE agent_work_ledger_tasks
                    SET {counter_col} = {b}, updated_at = {b}
                    WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
                    """,
                    (new_counter, ts, team_id, owner_agent_id, spec.task_id),
                )
            _LOGGER.warning(
                "Refused explicit WorkLedger snapshot label number collision against an existing record. "
                "event=work_ledger_snapshot_number_collision team_id=%s owner_agent_id=%s "
                "task_id=%s label_kind=%s label_number=%d existing_record_id=%s incoming_record_id=%s",
                team_id,
                owner_agent_id,
                spec.task_id,
                spec.label_kind,
                assigned_number,
                existing_at_num.record_id,
                spec.record_id,
            )
            return existing_at_num
    else:
        assigned_number = current_counter + 1
        new_counter = assigned_number
    conn.execute(
        f"""
        UPDATE agent_work_ledger_tasks
        SET {counter_col} = {b}, updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
        """,
        (new_counter, ts, team_id, owner_agent_id, spec.task_id),
    )
    placeholders = ", ".join(b for _ in range(13))
    conn.execute(
        f"""
        INSERT INTO agent_work_ledger_labels ({_LABEL_COLS})
        VALUES ({placeholders})
        ON CONFLICT (team_id, owner_agent_id, task_id, label_kind, label_number) DO UPDATE SET
            state = excluded.state,
            summary = CASE WHEN excluded.summary != '' THEN excluded.summary ELSE agent_work_ledger_labels.summary END,
            metadata_json = excluded.metadata_json,
            updated_at = excluded.updated_at
        """,
        (
            team_id,
            owner_agent_id,
            spec.task_id,
            spec.label_kind,
            assigned_number,
            spec.record_id,
            spec.idempotency_key,
            spec.state,
            spec.summary,
            _json_dumps(dict(spec.metadata)) if spec.metadata is not None else "{}",
            ts,
            ts,
            0,
        ),
    )
    allocated = get_ledger_label_on_conn(
        conn,
        dialect,
        team_id=team_id,
        owner_agent_id=owner_agent_id,
        task_id=spec.task_id,
        label_kind=spec.label_kind,
        label_number=assigned_number,
    )
    assert allocated is not None
    return allocated


def update_ledger_label_state_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    spec: WorkLedgerLabelStateUpdate,
) -> Optional[WorkLedgerLabelRow]:
    existing = get_ledger_label_by_record_id_on_conn(
        conn,
        dialect,
        team_id=team_id,
        owner_agent_id=owner_agent_id,
        label_kind=spec.label_kind,
        record_id=spec.record_id,
        task_id=spec.task_id,
    )
    if existing is None:
        return None
    # C23: Monotonic integer metadata guard (e.g. ignore stale custody_confirmed with older custody_token).
    if spec.monotonic_int_field and spec.metadata_patch and spec.monotonic_int_field in spec.metadata_patch:
        incoming_val = spec.metadata_patch.get(spec.monotonic_int_field)
        stored_val = existing.metadata.get(spec.monotonic_int_field)
        if (
            isinstance(incoming_val, int)
            and not isinstance(incoming_val, bool)
            and isinstance(stored_val, int)
            and not isinstance(stored_val, bool)
            and incoming_val < stored_val
        ):
            _LOGGER.warning(
                "Ignored stale WorkLedger label update with older %s (%d < %d). "
                "event=work_ledger_stale_label_update_ignored team_id=%s owner_agent_id=%s "
                "task_id=%s label=%s record_id=%s",
                spec.monotonic_int_field,
                incoming_val,
                stored_val,
                team_id,
                owner_agent_id,
                existing.task_id,
                existing.label,
                existing.record_id,
            )
            return existing
    if spec.monotonic_tuple_fields and spec.metadata_patch:
        inc_tuple: list[int] = []
        stored_tuple: list[int] = []
        comparable = True
        for field_name in spec.monotonic_tuple_fields:
            inc_v = spec.metadata_patch.get(field_name)
            cur_v = existing.metadata.get(field_name)
            if (
                isinstance(inc_v, int)
                and not isinstance(inc_v, bool)
                and isinstance(cur_v, int)
                and not isinstance(cur_v, bool)
            ):
                inc_tuple.append(inc_v)
                stored_tuple.append(cur_v)
            else:
                comparable = False
                break
        if comparable and tuple(inc_tuple) < tuple(stored_tuple):
            _LOGGER.warning(
                "Ignored stale WorkLedger label update with older %s (%s < %s). "
                "event=work_ledger_stale_label_update_ignored team_id=%s owner_agent_id=%s "
                "task_id=%s label=%s record_id=%s",
                spec.monotonic_tuple_fields,
                tuple(inc_tuple),
                tuple(stored_tuple),
                team_id,
                owner_agent_id,
                existing.task_id,
                existing.label,
                existing.record_id,
            )
            return existing
        # C18: Under equal custody_token, ignore progress from a sender other than the stored holder
        # so a former holder cannot overwrite a newly claimed holder before custody_confirmed arrives.
        if (
            spec.monotonic_tuple_fields == ("custody_token", "progress_sequence")
            and isinstance(spec.metadata_patch.get("custody_token"), int)
            and spec.metadata_patch.get("custody_token") == existing.metadata.get("custody_token")
        ):
            stored_holder = str(existing.metadata.get("holder") or "").strip()
            inc_holder = str(spec.metadata_patch.get("holder") or "").strip()
            if stored_holder and inc_holder and inc_holder != stored_holder:
                _LOGGER.warning(
                    "Ignored WorkLedger progress update from non-holder %s under equal custody_token %s (holder=%s). "
                    "event=work_ledger_non_holder_progress_ignored team_id=%s owner_agent_id=%s "
                    "task_id=%s label=%s record_id=%s",
                    inc_holder,
                    existing.metadata.get("custody_token"),
                    stored_holder,
                    team_id,
                    owner_agent_id,
                    existing.task_id,
                    existing.label,
                    existing.record_id,
                )
                return existing
    target_state = existing.state
    if spec.state is not None and spec.state != existing.state:
        # C23: Never transition a label out of LABEL_CLOSED_STATES (answered, resolved, closed,
        # expired, cancelled, etc.) except through the explicit C14 re-admission reopen path.
        if not existing.is_open:
            _LOGGER.warning(
                "Refused WorkLedger state transition on already-closed label (%s -> %s). "
                "event=work_ledger_closed_label_transition_refused team_id=%s owner_agent_id=%s "
                "task_id=%s label=%s record_id=%s",
                existing.state,
                spec.state,
                team_id,
                owner_agent_id,
                existing.task_id,
                existing.label,
                existing.record_id,
            )
        else:
            target_state = spec.state
    ts = _utc_now_iso(spec.now)
    merged_meta = dict(existing.metadata)
    if spec.metadata_patch:
        old_token = existing.metadata.get("custody_token")
        new_token = spec.metadata_patch.get("custody_token")
        token_advanced = (
            isinstance(new_token, int)
            and not isinstance(new_token, bool)
            and (
                not isinstance(old_token, int)
                or isinstance(old_token, bool)
                or new_token > old_token
            )
        )
        merged_meta.update(spec.metadata_patch)
        # C13 / C18: Whenever custody_token strictly advances, reset progress_sequence to 0
        # (unless explicitly set) so the new holder's seq=1 is accepted while older tokens stay rejected.
        # Do not reset on holder change alone without a token advance.
        if token_advanced and "progress_sequence" not in spec.metadata_patch:
            merged_meta["progress_sequence"] = 0
    if spec.list_merge_patches:
        for list_field, (key_field, incoming_items) in spec.list_merge_patches.items():
            raw_cur = merged_meta.get(list_field)
            cur_list: list[Any] = list(raw_cur) if isinstance(raw_cur, list) else []
            only_when_pending = list_field in spec.list_merge_only_when_pending
            for inc_item in incoming_items:
                if key_field and isinstance(inc_item, Mapping):
                    inc_key = inc_item.get(key_field)
                    matched_idx = next(
                        (
                            idx
                            for idx, cur_el in enumerate(cur_list)
                            if isinstance(cur_el, Mapping) and cur_el.get(key_field) == inc_key
                        ),
                        None,
                    )
                    if matched_idx is not None:
                        existing_el = cur_list[matched_idx]
                        if only_when_pending:
                            cur_status = str(existing_el.get("status") or "pending").strip().lower()
                            if cur_status != "pending":
                                # C12: Already-decided entries (adopted/merged/dropped) must never revert to pending.
                                continue
                            updated_el = dict(existing_el)
                            for k, v in inc_item.items():
                                if k == "status":
                                    continue
                                if k == "received_at" and updated_el.get("received_at"):
                                    continue
                                updated_el[k] = v
                            cur_list[matched_idx] = updated_el
                        else:
                            updated_el = dict(existing_el)
                            updated_el.update(dict(inc_item))
                            cur_list[matched_idx] = updated_el
                    else:
                        cur_list.append(dict(inc_item))
                elif inc_item not in cur_list:
                    cur_list.append(inc_item)
            merged_meta[list_field] = cur_list
    summary = existing.summary if spec.summary is None else spec.summary
    if target_state == existing.state and summary == existing.summary and merged_meta == existing.metadata:
        return existing
    b = dialect.bind
    conn.execute(
        f"""
        UPDATE agent_work_ledger_labels
        SET state = {b}, summary = {b}, metadata_json = {b}, updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
          AND label_kind = {b} AND label_number = {b}
        """,
        (
            target_state,
            summary,
            _json_dumps(merged_meta),
            ts,
            team_id,
            owner_agent_id,
            existing.task_id,
            existing.label_kind,
            existing.label_number,
        ),
    )
    return get_ledger_label_on_conn(
        conn,
        dialect,
        team_id=team_id,
        owner_agent_id=owner_agent_id,
        task_id=existing.task_id,
        label_kind=existing.label_kind,
        label_number=existing.label_number,
    )


def resolve_ledger_owner_task_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: Optional[str],
) -> Optional[WorkLedgerTaskRow]:
    """Return the owning ``WorkLedgerTaskRow`` for ``task_id`` or its parent via subtask label (F1, F4)."""

    cleaned = str(task_id or "").strip()
    if not cleaned:
        return None
    direct = get_ledger_task_on_conn(
        conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, task_id=cleaned
    )
    if direct is not None:
        return direct
    sub_label = get_ledger_label_by_record_id_on_conn(
        conn,
        dialect,
        team_id=team_id,
        owner_agent_id=owner_agent_id,
        label_kind=LABEL_KIND_SUBTASK,
        record_id=cleaned,
        task_id=None,
    )
    if sub_label is not None and sub_label.task_id:
        return get_ledger_task_on_conn(
            conn,
            dialect,
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            task_id=sub_label.task_id,
        )
    return None


def upsert_ledger_wait_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    spec: WorkLedgerWaitUpsert,
) -> None:
    ts = _utc_now_iso(spec.now)
    since = spec.since_at or ts
    b = dialect.bind
    wait_task_id = spec.task_id
    meta = dict(spec.metadata) if spec.metadata is not None else {}
    if wait_task_id:
        owner_task = resolve_ledger_owner_task_on_conn(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, task_id=wait_task_id
        )
        if owner_task is not None and owner_task.task_id != wait_task_id:
            meta.setdefault("child_task_id", wait_task_id)
            wait_task_id = owner_task.task_id
    placeholders = ", ".join(b for _ in range(13))
    conn.execute(
        f"""
        INSERT INTO agent_work_ledger_waits ({_WAIT_COLS})
        VALUES ({placeholders})
        ON CONFLICT (team_id, owner_agent_id, wait_id) DO UPDATE SET
            task_id = excluded.task_id,
            wait_kind = excluded.wait_kind,
            target_id = COALESCE(excluded.target_id, agent_work_ledger_waits.target_id),
            state = excluded.state,
            deadline_at = COALESCE(excluded.deadline_at, agent_work_ledger_waits.deadline_at),
            summary = CASE WHEN excluded.summary != '' THEN excluded.summary ELSE agent_work_ledger_waits.summary END,
            metadata_json = excluded.metadata_json,
            updated_at = excluded.updated_at
        """,
        (
            team_id,
            owner_agent_id,
            spec.wait_id,
            wait_task_id,
            spec.wait_kind,
            spec.target_id,
            spec.state,
            since,
            spec.deadline_at,
            spec.summary,
            _json_dumps(meta),
            ts,
            0,
        ),
    )


def close_ledger_wait_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    spec: WorkLedgerWaitClose,
) -> bool:
    b = dialect.bind
    ts = _utc_now_iso(spec.now)
    if spec.wait_id is not None:
        existing = conn.execute(
            f"""
            SELECT {_WAIT_COLS}
            FROM agent_work_ledger_waits
            WHERE team_id = {b} AND owner_agent_id = {b} AND wait_id = {b}
            """,
            (team_id, owner_agent_id, spec.wait_id),
        ).fetchone()
        if existing is None:
            return False
        row = _row_to_wait(existing)
        if not row.is_open:
            return False
        merged_meta = dict(row.metadata)
        if spec.metadata_patch:
            merged_meta.update(spec.metadata_patch)
        summary = row.summary if spec.summary is None else spec.summary
        conn.execute(
            f"""
            UPDATE agent_work_ledger_waits
            SET state = {b}, summary = {b}, metadata_json = {b}, updated_at = {b}
            WHERE team_id = {b} AND owner_agent_id = {b} AND wait_id = {b}
            """,
            (spec.state, summary, _json_dumps(merged_meta), ts, team_id, owner_agent_id, spec.wait_id),
        )
        return True
    # C31: Close all open waits of ``wait_kind`` belonging to a finished/cancelled child subtask.
    if spec.wait_kind and spec.child_task_id:
        rows = conn.execute(
            f"""
            SELECT {_WAIT_COLS}
            FROM agent_work_ledger_waits
            WHERE team_id = {b} AND owner_agent_id = {b} AND wait_kind = {b} AND state = 'open'
            """,
            (team_id, owner_agent_id, spec.wait_kind),
        ).fetchall()
        closed_any = False
        for raw_row in rows:
            row = _row_to_wait(raw_row)
            meta_child = str(row.metadata.get("child_task_id") or "").strip()
            if meta_child != spec.child_task_id and row.task_id != spec.child_task_id:
                continue
            merged_meta = dict(row.metadata)
            if spec.metadata_patch:
                merged_meta.update(spec.metadata_patch)
            summary = row.summary if spec.summary is None else spec.summary
            conn.execute(
                f"""
                UPDATE agent_work_ledger_waits
                SET state = {b}, summary = {b}, metadata_json = {b}, updated_at = {b}
                WHERE team_id = {b} AND owner_agent_id = {b} AND wait_id = {b}
                """,
                (spec.state, summary, _json_dumps(merged_meta), ts, team_id, owner_agent_id, row.wait_id),
            )
            if spec.wait_kind == "owed_question" and row.target_id:
                # F6: Keep the lead's inbound Q<n> label closed in lockstep with owed_question closure.
                update_ledger_label_state_on_conn(
                    conn,
                    dialect,
                    team_id=team_id,
                    owner_agent_id=owner_agent_id,
                    spec=WorkLedgerLabelStateUpdate(
                        task_id=row.task_id,
                        label_kind=LABEL_KIND_QUESTION,
                        record_id=str(row.target_id),
                        state="closed",
                        metadata_patch={"close_reason": spec.state},
                        now=spec.now,
                    ),
                )
            closed_any = True
        return closed_any
    return False


def append_ledger_event_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    spec: WorkLedgerEventAppend,
) -> Optional[int]:
    """Append an idempotent ledger change event; returns ``event_seq`` or ``None`` if duplicate."""

    b = dialect.bind
    existing = conn.execute(
        f"""
        SELECT event_seq
        FROM agent_work_ledger_events
        WHERE team_id = {b} AND owner_agent_id = {b} AND event_id = {b}
        """,
        (team_id, owner_agent_id, spec.event_id),
    ).fetchone()
    if existing is not None:
        return None
    ts = _utc_now_iso(spec.now)
    event_task_id = spec.task_id
    root_task_id = spec.root_task_id
    person_ref = spec.person_ref
    details_map = dict(spec.details) if spec.details is not None else {}
    if event_task_id:
        owner_task = resolve_ledger_owner_task_on_conn(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, task_id=event_task_id
        )
        if owner_task is not None:
            if owner_task.task_id != event_task_id:
                details_map.setdefault("child_task_id", event_task_id)
                event_task_id = owner_task.task_id
            if root_task_id is None:
                root_task_id = owner_task.root_task_id
            if person_ref is None:
                person_ref = owner_task.person_ref
    event_seq = _bump_event_seq(
        conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, ts=ts
    )
    placeholders = ", ".join(b for _ in range(12))
    conn.execute(
        f"""
        INSERT INTO agent_work_ledger_events ({_EVENT_COLS})
        VALUES ({placeholders})
        ON CONFLICT (team_id, owner_agent_id, event_id) DO NOTHING
        """,
        (
            team_id,
            owner_agent_id,
            event_seq,
            spec.event_id,
            event_task_id,
            root_task_id,
            person_ref,
            spec.kind,
            spec.effect,
            spec.summary,
            _json_dumps(details_map),
            ts,
        ),
    )
    if event_task_id:
        conn.execute(
            f"""
            UPDATE agent_work_ledger_tasks
            SET last_event_seq = CASE WHEN last_event_seq < {b} THEN {b} ELSE last_event_seq END,
                updated_at = {b}
            WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
            """,
            (event_seq, event_seq, ts, team_id, owner_agent_id, event_task_id),
        )
    _prune_committed_events_on_conn(
        conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, latest_seq=event_seq
    )
    return event_seq


def _prune_committed_events_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    latest_seq: int,
) -> None:
    """Keep unseen events for every open task plus a bounded tail window."""

    if latest_seq <= _EVENT_PRUNE_TAIL_KEEP:
        return
    b = dialect.bind
    min_open_row = conn.execute(
        f"""
        SELECT MIN(digest_cursor_seq)
        FROM agent_work_ledger_tasks
        WHERE team_id = {b} AND owner_agent_id = {b}
          AND state IN ('open', 'waiting', 'paused', 'holding', 'working')
        """,
        (team_id, owner_agent_id),
    ).fetchone()
    min_open_cursor = (
        int(min_open_row[0])
        if min_open_row is not None and min_open_row[0] is not None
        else latest_seq
    )
    safe_cutoff = min(min_open_cursor, latest_seq) - _EVENT_PRUNE_TAIL_KEEP
    hard_cutoff = latest_seq - _EVENT_PRUNE_HARD_CAP
    cutoff = max(safe_cutoff, hard_cutoff)
    if cutoff <= 0:
        return
    conn.execute(
        f"""
        DELETE FROM agent_work_ledger_events
        WHERE team_id = {b} AND owner_agent_id = {b} AND event_seq <= {b}
        """,
        (team_id, owner_agent_id, cutoff),
    )


def advance_digest_cursor_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    spec: WorkLedgerDigestCursorUpdate,
) -> None:
    """Monotonically advance ``digest_cursor_seq`` for one task (C01: isolated per task/lane)."""

    ts = _utc_now_iso(spec.now)
    b = dialect.bind
    conn.execute(
        f"""
        UPDATE agent_work_ledger_tasks
        SET digest_cursor_seq = CASE
                WHEN digest_cursor_seq < {b} THEN {b}
                ELSE digest_cursor_seq
            END,
            updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
        """,
        (int(spec.cursor_seq), int(spec.cursor_seq), ts, team_id, owner_agent_id, spec.task_id),
    )


def restore_ledger_snapshot_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    spec: WorkLedgerSnapshotRestore,
) -> WorkLedgerTaskRow:
    """Restore ``common.$defs.ledger_snapshot`` into ``spec.task_id`` without counter regression."""

    ts = _utc_now_iso(spec.now)
    snapshot = spec.snapshot
    task = get_ledger_task_on_conn(
        conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, task_id=spec.task_id
    )
    if task is None:
        task = upsert_ledger_task_on_conn(
            conn,
            dialect,
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            spec=WorkLedgerTaskUpsert(task_id=spec.task_id, root_task_id=spec.task_id, now=ts),
        )
    raw_counters = snapshot.get("counters")
    counters: Mapping[str, Any] = raw_counters if isinstance(raw_counters, Mapping) else {}
    subtask_ctr = max(task.subtask_counter, int(counters.get("subtask", 0) or 0))
    question_ctr = max(task.question_counter, int(counters.get("question", 0) or 0))
    attachment_ctr = max(task.attachment_counter, int(counters.get("attachment", 0) or 0))
    report_ctr = max(task.report_counter, int(counters.get("report", 0) or 0))

    raw_plan = snapshot.get("plan")
    raw_checkpoint = snapshot.get("checkpoint")
    raw_summary = snapshot.get("history_summary")
    raw_assumptions = snapshot.get("assumptions")
    raw_held_actions = snapshot.get("held_actions")

    b = dialect.bind
    conn.execute(
        f"""
        UPDATE agent_work_ledger_tasks
        SET subtask_counter = {b},
            question_counter = {b},
            attachment_counter = {b},
            report_counter = {b},
            plan_ref_json = COALESCE({b}, plan_ref_json),
            checkpoint_ref_json = COALESCE({b}, checkpoint_ref_json),
            history_summary = COALESCE({b}, history_summary),
            assumptions_json = {b},
            held_actions_json = {b},
            updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
        """,
        (
            subtask_ctr,
            question_ctr,
            attachment_ctr,
            report_ctr,
            _json_dumps(dict(raw_plan)) if isinstance(raw_plan, Mapping) else None,
            _json_dumps(dict(raw_checkpoint)) if isinstance(raw_checkpoint, Mapping) else None,
            str(raw_summary)[:4000] if isinstance(raw_summary, str) and raw_summary.strip() else None,
            _json_dumps([dict(x) for x in raw_assumptions if isinstance(x, Mapping)])
            if isinstance(raw_assumptions, Sequence)
            else _json_dumps(list(task.assumptions)),
            _json_dumps([dict(x) for x in raw_held_actions if isinstance(x, Mapping)])
            if isinstance(raw_held_actions, Sequence)
            else _json_dumps(list(task.held_actions)),
            ts,
            team_id,
            owner_agent_id,
            spec.task_id,
        ),
    )

    raw_delegations = snapshot.get("delegations")
    if isinstance(raw_delegations, Sequence):
        for item in raw_delegations:
            if not isinstance(item, Mapping):
                continue
            child_task_id = str(item.get("task_id") or "").strip()
            number = item.get("number")
            state = str(item.get("state") or "open").strip()
            if not child_task_id or not isinstance(number, int) or isinstance(number, bool) or number < 1:
                continue
            meta: dict[str, Any] = {}
            holder = item.get("holder")
            if isinstance(holder, str) and holder.strip():
                meta["holder"] = holder.strip()
            allocate_ledger_label_on_conn(
                conn,
                dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                spec=WorkLedgerLabelAllocation(
                    task_id=spec.task_id,
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id=child_task_id,
                    state=state,
                    metadata=meta,
                    explicit_number=number,
                    reopen_if_closed=True,
                    now=ts,
                ),
            )

    raw_questions = snapshot.get("questions")
    if isinstance(raw_questions, Sequence):
        for item in raw_questions:
            if not isinstance(item, Mapping):
                continue
            question_id = str(item.get("question_id") or "").strip()
            number = item.get("number")
            purpose = str(item.get("purpose") or "input").strip()
            if not question_id or not isinstance(number, int) or isinstance(number, bool) or number < 1:
                continue
            allocate_ledger_label_on_conn(
                conn,
                dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                spec=WorkLedgerLabelAllocation(
                    task_id=spec.task_id,
                    label_kind=LABEL_KIND_QUESTION,
                    record_id=question_id,
                    state="open",
                    metadata={"purpose": purpose},
                    explicit_number=number,
                    reopen_if_closed=True,
                    now=ts,
                ),
            )

    restored = get_ledger_task_on_conn(
        conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, task_id=spec.task_id
    )
    assert restored is not None
    return restored


def prune_closed_work_ledger_tasks_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    owner_agent_ids: Sequence[str],
    team_id: Optional[str] = None,
    keep: int = CLOSED_TASK_PRUNE_KEEP,
) -> int:
    """Prune closed task rows (and their labels/waits) past ``keep`` per owner while preserving counters (C19).

    ``agent_work_ledger_counters`` is never deleted here, so ``T`` numbers and ``event_seq`` remain
    strictly monotonic and pruned old ``T`` labels cleanly refuse as ``unknown_label``.
    """

    cleaned = [str(o).strip() for o in owner_agent_ids if str(o or "").strip()]
    if not cleaned:
        return 0
    keep_limit = max(0, int(keep))
    b = dialect.bind
    pruned_total = 0
    for owner_id in cleaned:
        if team_id is not None:
            team_ids = [team_id]
        else:
            team_rows = conn.execute(
                f"""
                SELECT DISTINCT team_id
                FROM agent_work_ledger_tasks
                WHERE owner_agent_id = {b}
                  AND state NOT IN {_TASK_OPEN_STATES_SQL}
                """,
                (owner_id,),
            ).fetchall()
            team_ids = [str(r[0]) for r in team_rows]
        for tid_team in team_ids:
            stale_rows = conn.execute(
                f"""
                SELECT task_id
                FROM agent_work_ledger_tasks
                WHERE team_id = {b} AND owner_agent_id = {b}
                  AND state NOT IN {_TASK_OPEN_STATES_SQL}
                ORDER BY updated_at DESC, task_number DESC
                LIMIT -1 OFFSET {b}
                """
                if dialect != POSTGRES
                else f"""
                SELECT task_id
                FROM agent_work_ledger_tasks
                WHERE team_id = {b} AND owner_agent_id = {b}
                  AND state NOT IN {_TASK_OPEN_STATES_SQL}
                ORDER BY updated_at DESC, task_number DESC
                OFFSET {b}
                """,
                (tid_team, owner_id, keep_limit),
            ).fetchall()
            stale_ids = [str(r[0]) for r in stale_rows]
            if not stale_ids:
                continue
            chunk_size = 200
            for idx in range(0, len(stale_ids), chunk_size):
                batch = stale_ids[idx : idx + chunk_size]
                ph = ", ".join(b for _ in batch)
                params = (tid_team, owner_id, *batch)
                conn.execute(
                    f"""
                    DELETE FROM agent_work_ledger_waits
                    WHERE team_id = {b} AND owner_agent_id = {b} AND task_id IN ({ph})
                    """,
                    params,
                )
                conn.execute(
                    f"""
                    DELETE FROM agent_work_ledger_labels
                    WHERE team_id = {b} AND owner_agent_id = {b} AND task_id IN ({ph})
                    """,
                    params,
                )
                conn.execute(
                    f"""
                    DELETE FROM agent_work_ledger_tasks
                    WHERE team_id = {b} AND owner_agent_id = {b} AND task_id IN ({ph})
                    """,
                    params,
                )
            pruned_total += len(stale_ids)
    return pruned_total


def close_work_ledger_tasks_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_ids: Sequence[str],
    terminal_state: str = "completed",
    close_open_labels_as: str = "closed",
    close_open_waits_as: str = "cancelled",
    now: Optional[str] = None,
) -> int:
    """Close open ledger task rows and their open S/Q/A/R labels and waits atomically (C08)."""

    cleaned = sorted({str(tid).strip() for tid in task_ids if str(tid or "").strip()})
    if not cleaned:
        return 0
    ts = _utc_now_iso(now)
    b = dialect.bind
    closed_count = 0
    for task_id in cleaned:
        cursor = conn.execute(
            f"""
            UPDATE agent_work_ledger_tasks
            SET state = {b}, updated_at = {b}
            WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
              AND state IN {_TASK_OPEN_STATES_SQL}
            """,
            (terminal_state, ts, team_id, owner_agent_id, task_id),
        )
        if getattr(cursor, "rowcount", 0):
            closed_count += 1
        conn.execute(
            f"""
            UPDATE agent_work_ledger_labels
            SET state = {b}, updated_at = {b}
            WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
              AND state IN {_LABEL_OPEN_STATES_SQL}
            """,
            (close_open_labels_as, ts, team_id, owner_agent_id, task_id),
        )
        conn.execute(
            f"""
            UPDATE agent_work_ledger_waits
            SET state = {b}, updated_at = {b}
            WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
              AND state = 'open'
            """,
            (close_open_waits_as, ts, team_id, owner_agent_id, task_id),
        )
    if closed_count:
        prune_closed_work_ledger_tasks_on_conn(
            conn, dialect, team_id=team_id, owner_agent_ids=(owner_agent_id,)
        )
    return closed_count


def transfer_work_ledger_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    source_owner_agent_ids: Sequence[str],
    target_owner_agent_id: str,
    task_ids: Optional[Sequence[str]] = None,
    now: Optional[str] = None,
) -> int:
    """Move tasks' ledger rows, labels, and waits onto ``target_owner_agent_id`` during takeover.

    Assigns fresh monotonic ``T<n>`` numbers on the target agent so task numbers never collide,
    while preserving per-task ``S`` / ``Q`` / ``A`` / ``R`` numbers and counters verbatim.
    """

    sources = [str(s).strip() for s in source_owner_agent_ids if str(s or "").strip() and s != target_owner_agent_id]
    if not sources:
        return 0
    ts = _utc_now_iso(now)
    b = dialect.bind
    wanted_ids = {str(tid).strip() for tid in (task_ids or ()) if str(tid or "").strip()}
    # C17: Anchor transferred tasks' digest cursors to the target owner's current event sequence
    # (never carry over the source owner's independent event sequence space).
    _target_task_num, target_event_seq = _ensure_agent_counter_row(
        conn, dialect, team_id=team_id, owner_agent_id=target_owner_agent_id, ts=ts
    )
    transferred = 0
    for source_id in sources:
        src_tasks = list_ledger_tasks_on_conn(conn, dialect, team_id=team_id, owner_agent_id=source_id)
        for task in src_tasks:
            if task_ids is not None and task.task_id not in wanted_ids:
                continue
            existing_target = get_ledger_task_on_conn(
                conn, dialect, team_id=team_id, owner_agent_id=target_owner_agent_id, task_id=task.task_id
            )
            if existing_target is None:
                new_t_num = _bump_task_number(
                    conn, dialect, team_id=team_id, owner_agent_id=target_owner_agent_id, ts=ts
                )
                conn.execute(
                    f"""
                    UPDATE agent_work_ledger_tasks
                    SET owner_agent_id = {b},
                        task_number = {b},
                        digest_cursor_seq = {b},
                        last_event_seq = {b},
                        updated_at = {b}
                    WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
                    """,
                    (
                        target_owner_agent_id,
                        new_t_num,
                        target_event_seq,
                        target_event_seq,
                        ts,
                        team_id,
                        source_id,
                        task.task_id,
                    ),
                )
                append_ledger_event_on_conn(
                    conn,
                    dialect,
                    team_id=team_id,
                    owner_agent_id=target_owner_agent_id,
                    spec=WorkLedgerEventAppend(
                        event_id=f"task_adopted:{task.task_id}:{target_owner_agent_id}",
                        task_id=task.task_id,
                        root_task_id=task.root_task_id,
                        person_ref=task.person_ref,
                        kind="custody.confirmed",
                        effect="custody_confirmed",
                        summary=f"Adopted task {format_task_label(new_t_num)} from {source_id}",
                        details={"prior_owner": source_id},
                        now=ts,
                    ),
                )
            else:
                conn.execute(
                    f"""
                    DELETE FROM agent_work_ledger_tasks
                    WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
                    """,
                    (team_id, source_id, task.task_id),
                )
            src_labels = list_ledger_labels_on_conn(
                conn, dialect, team_id=team_id, owner_agent_id=source_id, task_id=task.task_id
            )
            for label in src_labels:
                if (
                    get_ledger_label_on_conn(
                        conn,
                        dialect,
                        team_id=team_id,
                        owner_agent_id=target_owner_agent_id,
                        task_id=task.task_id,
                        label_kind=label.label_kind,
                        label_number=label.label_number,
                    )
                    is None
                    and get_ledger_label_by_record_id_on_conn(
                        conn,
                        dialect,
                        team_id=team_id,
                        owner_agent_id=target_owner_agent_id,
                        task_id=task.task_id,
                        label_kind=label.label_kind,
                        record_id=label.record_id,
                    )
                    is None
                    and (
                        label.idempotency_key is None
                        or get_ledger_label_by_idempotency_on_conn(
                            conn,
                            dialect,
                            team_id=team_id,
                            owner_agent_id=target_owner_agent_id,
                            task_id=task.task_id,
                            label_kind=label.label_kind,
                            idempotency_key=label.idempotency_key,
                        )
                        is None
                    )
                ):
                    conn.execute(
                        f"""
                        UPDATE agent_work_ledger_labels
                        SET owner_agent_id = {b}, updated_at = {b}
                        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
                          AND label_kind = {b} AND label_number = {b}
                        """,
                        (
                            target_owner_agent_id,
                            ts,
                            team_id,
                            source_id,
                            task.task_id,
                            label.label_kind,
                            label.label_number,
                        ),
                    )
                else:
                    conn.execute(
                        f"""
                        DELETE FROM agent_work_ledger_labels
                        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
                          AND label_kind = {b} AND label_number = {b}
                        """,
                        (team_id, source_id, task.task_id, label.label_kind, label.label_number),
                    )
            src_waits = list_ledger_waits_on_conn(
                conn, dialect, team_id=team_id, owner_agent_id=source_id, task_id=task.task_id
            )
            for wait in src_waits:
                conn.execute(
                    f"""
                    DELETE FROM agent_work_ledger_waits
                    WHERE team_id = {b} AND owner_agent_id = {b} AND wait_id = {b}
                    """,
                    (team_id, source_id, wait.wait_id),
                )
                upsert_ledger_wait_on_conn(
                    conn,
                    dialect,
                    team_id=team_id,
                    owner_agent_id=target_owner_agent_id,
                    spec=WorkLedgerWaitUpsert(
                        wait_id=wait.wait_id,
                        task_id=wait.task_id,
                        wait_kind=wait.wait_kind,
                        target_id=wait.target_id,
                        state=wait.state,
                        since_at=wait.since_at,
                        deadline_at=wait.deadline_at,
                        summary=wait.summary,
                        metadata=wait.metadata,
                        now=ts,
                    ),
                )
            transferred += 1
    return transferred


def delete_work_ledger_for_owners_on_conn(
    conn: Any,
    dialect: SqlDialect,
    owner_agent_ids: Sequence[str],
    *,
    delete_counters: bool = False,
    now: Optional[str] = None,
) -> None:
    """Clean up ledger rows for owners (C12: preserve counters unless the agent identity retired).

    When ``delete_counters=False`` (e.g. ``clear_task_runtime`` when an active agent goes idle),
    ``agent_work_ledger_counters`` and closed ``T`` task history are preserved while open tasks,
    labels, and waits are closed so ``T`` numbers and ``event_seq`` never restart at 1.
    When ``delete_counters=True`` (retired agent identity after takeover), all 5 tables are purged.
    """

    cleaned = [str(o).strip() for o in owner_agent_ids if str(o or "").strip()]
    if not cleaned:
        return
    b = dialect.bind
    placeholders = ", ".join(b for _ in cleaned)
    if delete_counters:
        for table in (
            "agent_work_ledger_events",
            "agent_work_ledger_waits",
            "agent_work_ledger_labels",
            "agent_work_ledger_tasks",
            "agent_work_ledger_counters",
        ):
            conn.execute(
                f"DELETE FROM {table} WHERE owner_agent_id IN ({placeholders})",
                tuple(cleaned),
            )
        return
    ts = _utc_now_iso(now)
    conn.execute(
        f"""
        UPDATE agent_work_ledger_tasks
        SET state = 'completed', updated_at = {b}
        WHERE owner_agent_id IN ({placeholders})
          AND state IN ('open', 'waiting', 'paused', 'holding', 'working')
        """,
        (ts, *cleaned),
    )
    conn.execute(
        f"""
        UPDATE agent_work_ledger_labels
        SET state = 'closed', updated_at = {b}
        WHERE owner_agent_id IN ({placeholders})
          AND state IN ('open', 'standin', 'waiting')
        """,
        (ts, *cleaned),
    )
    conn.execute(
        f"""
        UPDATE agent_work_ledger_waits
        SET state = 'cancelled', updated_at = {b}
        WHERE owner_agent_id IN ({placeholders})
          AND state = 'open'
        """,
        (ts, *cleaned),
    )
    prune_closed_work_ledger_tasks_on_conn(conn, dialect, owner_agent_ids=cleaned)


def update_ledger_intent_for_root_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    spec: WorkLedgerIntentUpdate,
) -> int:
    """Monotonically update ``intent_version`` and ``intent_text`` for all local tasks of ``root_task_id`` (C41)."""

    b = dialect.bind
    ts = _utc_now_iso(spec.now)
    new_ver = max(0, int(spec.intent_version))
    cleaned_text = (
        str(spec.intent_text).strip()[:2000]
        if isinstance(spec.intent_text, str) and spec.intent_text.strip()
        else None
    )
    cursor = conn.execute(
        f"""
        UPDATE agent_work_ledger_tasks
        SET intent_text = CASE
                WHEN {b} >= intent_version THEN COALESCE({b}, intent_text)
                ELSE intent_text
            END,
            intent_version = CASE
                WHEN {b} > intent_version THEN {b}
                ELSE intent_version
            END,
            updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b}
          AND (task_id = {b} OR root_task_id = {b})
        """,
        (
            new_ver,
            cleaned_text,
            new_ver,
            new_ver,
            ts,
            team_id,
            owner_agent_id,
            spec.root_task_id,
            spec.root_task_id,
        ),
    )
    return int(getattr(cursor, "rowcount", 0) or 0)


def apply_work_ledger_changes_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: Optional[str],
    owner_agent_id: str,
    changes: Optional[WorkLedgerChanges],
) -> WorkLedgerApplyResult:
    """Apply all ``WorkLedgerChanges`` in deterministic order inside the caller's transaction."""

    if changes is None or changes.is_empty or not team_id:
        return WorkLedgerApplyResult()
    allocated: list[WorkLedgerLabelRow] = []
    appended_seqs: list[int] = []
    for task_upsert in changes.task_upserts:
        upsert_ledger_task_on_conn(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, spec=task_upsert
        )
    for intent_update in changes.intent_updates:
        update_ledger_intent_for_root_on_conn(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, spec=intent_update
        )
    # C13: Allocate incoming request attachments BEFORE snapshot_restores so reassigned tasks
    # keep the exact same A1..An numbers while restore retains the higher counter for later files.
    for allocation in changes.pre_restore_label_allocations:
        allocated.append(
            allocate_ledger_label_on_conn(
                conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, spec=allocation
            )
        )
    for restore in changes.snapshot_restores:
        restore_ledger_snapshot_on_conn(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, spec=restore
        )
    for allocation in changes.label_allocations:
        allocated.append(
            allocate_ledger_label_on_conn(
                conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, spec=allocation
            )
        )
    for label_update in changes.label_updates:
        update_ledger_label_state_on_conn(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, spec=label_update
        )
    for wait_upsert in changes.wait_upserts:
        upsert_ledger_wait_on_conn(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, spec=wait_upsert
        )
    for wait_close in changes.wait_closes:
        close_ledger_wait_on_conn(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, spec=wait_close
        )
    for event in changes.events:
        seq = append_ledger_event_on_conn(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, spec=event
        )
        if seq is not None:
            appended_seqs.append(seq)
    for cursor_update in changes.digest_cursor_updates:
        advance_digest_cursor_on_conn(
            conn, dialect, team_id=team_id, owner_agent_id=owner_agent_id, spec=cursor_update
        )
    for closure in changes.task_closures:
        close_work_ledger_tasks_on_conn(
            conn,
            dialect,
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            task_ids=(closure.task_id,),
            terminal_state=closure.terminal_state,
            close_open_labels_as=closure.close_open_labels_as,
            close_open_waits_as=closure.close_open_waits_as,
            now=closure.now,
        )
    return WorkLedgerApplyResult(
        allocated_labels=tuple(allocated),
        appended_event_seqs=tuple(appended_seqs),
    )


def get_ledger_event_by_id_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    event_id: str,
) -> Optional[WorkLedgerEventRow]:
    """Indexed O(1) lookup of one ``WorkLedger`` event by ``event_id`` (C31)."""

    b = dialect.bind
    row = conn.execute(
        f"""
        SELECT {_EVENT_COLS}
        FROM agent_work_ledger_events
        WHERE team_id = {b} AND owner_agent_id = {b} AND event_id = {b}
        """,
        (team_id, owner_agent_id, event_id),
    ).fetchone()
    return None if row is None else _row_to_event(row)


def allocate_work_ledger_progress_sequence_on_conn(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_agent_id: str,
    task_id: str,
    custody_token: int,
    emitted_at: Optional[str] = None,
    bump_sequence: bool = True,
) -> int:
    """Atomically allocate the single durable holder message sequence for ``task_id`` (C25, C29).

    When ``bump_sequence=True``, resets to 1 when ``custody_token`` advances past
    ``progress_custody_token`` and otherwise increments ``progress_sequence`` monotonically.
    When ``bump_sequence=False``, refreshes ``last_progress_at`` without consuming a new
    sequence (used when coalescing periodic progress while an unsent frame is already queued).
    Uses ``FOR UPDATE`` on PostgreSQL.
    """

    b = dialect.bind
    lock_clause = " FOR UPDATE" if dialect == POSTGRES else ""
    row = conn.execute(
        f"""
        SELECT progress_sequence, progress_custody_token, last_progress_at
        FROM agent_work_ledger_tasks
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}{lock_clause}
        """,
        (team_id, owner_agent_id, task_id),
    ).fetchone()
    if row is None:
        raise KeyError(f"Task {task_id!r} not found in agent_work_ledger_tasks.")
    cur_seq = int(row[0] or 0)
    cur_token = int(row[1] or 0)
    token = max(1, int(custody_token))
    if not bump_sequence:
        next_seq = cur_seq
        next_token = max(cur_token, token)
    elif token > cur_token:
        next_seq = 1
        next_token = token
    else:
        next_seq = cur_seq + 1
        next_token = max(cur_token, token)
    now_iso = emitted_at or _utc_now_iso()
    conn.execute(
        f"""
        UPDATE agent_work_ledger_tasks
        SET progress_sequence = {b},
            progress_custody_token = {b},
            last_progress_at = COALESCE({b}, last_progress_at),
            updated_at = {b}
        WHERE team_id = {b} AND owner_agent_id = {b} AND task_id = {b}
        """,
        (next_seq, next_token, emitted_at, now_iso, team_id, owner_agent_id, task_id),
    )
    return next_seq


__all__ = [
    "CLOSED_TASK_PRUNE_KEEP",
    "LABEL_CLOSED_STATES",
    "LABEL_KIND_ATTACHMENT",
    "LABEL_KIND_BY_PREFIX",
    "LABEL_KIND_QUESTION",
    "LABEL_KIND_REPORT",
    "LABEL_KIND_SUBTASK",
    "LABEL_OPEN_STATES",
    "LABEL_PREFIX_BY_KIND",
    "ScopedLedgerEventsPage",
    "TASK_CLOSED_STATES",
    "TASK_OPEN_STATES",
    "VALID_LABEL_KINDS",
    "WAIT_OPEN_STATES",
    "WorkLedgerApplyResult",
    "WorkLedgerChanges",
    "WorkLedgerDigestCursorUpdate",
    "WorkLedgerEventAppend",
    "WorkLedgerEventRow",
    "WorkLedgerLabelAllocation",
    "WorkLedgerLabelRow",
    "WorkLedgerLabelStateUpdate",
    "WorkLedgerSnapshotRestore",
    "WorkLedgerTaskClosure",
    "WorkLedgerTaskRow",
    "WorkLedgerTaskUpsert",
    "WorkLedgerWaitClose",
    "WorkLedgerWaitRow",
    "WorkLedgerWaitUpsert",
    "advance_digest_cursor_on_conn",
    "allocate_ledger_label_on_conn",
    "allocate_work_ledger_progress_sequence_on_conn",
    "append_ledger_event_on_conn",
    "apply_work_ledger_changes_on_conn",
    "close_ledger_wait_on_conn",
    "close_work_ledger_tasks_on_conn",
    "delete_work_ledger_for_owners_on_conn",
    "ensure_work_ledger_schema",
    "format_short_label",
    "format_task_label",
    "get_ledger_event_by_id_on_conn",
    "get_ledger_label_by_idempotency_on_conn",
    "get_ledger_label_by_record_id_on_conn",
    "get_ledger_label_on_conn",
    "get_ledger_task_by_number_on_conn",
    "get_ledger_task_on_conn",
    "list_ledger_events_since_on_conn",
    "list_ledger_labels_on_conn",
    "list_ledger_tasks_on_conn",
    "list_ledger_waits_on_conn",
    "list_visible_ledger_task_ids_on_conn",
    "prune_closed_work_ledger_tasks_on_conn",
    "query_scoped_ledger_events_on_conn",
    "restore_ledger_snapshot_on_conn",
    "subtask_target_agent_type",
    "transfer_work_ledger_on_conn",
    "update_ledger_label_state_on_conn",
    "upsert_ledger_task_on_conn",
    "upsert_ledger_wait_on_conn",
]
