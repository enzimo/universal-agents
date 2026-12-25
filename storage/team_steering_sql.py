"""SQLite (synchronous=FULL) and PostgreSQL storage for Phase 4 Step 5 steering holds and request intents.

Keeps ``storage/team_custody_repository.py`` focused by isolating the SQL schema,
row mappers, and atomic transactional operations for:

- ``team_services_steering_sessions``: one durable row per accepted ``tasks.steer``
  session (verbatim text, attachments, replied_message, knowledge_view,
  hold/account-wait deadlines, single-extension flag, and terminal state).
- ``team_services_steering_targets``: per-direct-subtask tracking for holds,
  ``decisions_ahead.forward_steering_to_holders`` dispatches, unreachable workers,
  all historical ``hold_steer_ids`` (supporting pre- and post-extension ``task.account``
  matching per C04), immediate/safe-point accounts, decision dispatch, and ``steering_seen``.
- ``team_services_request_intents``: per-root-task request intent record with implicit
  version 0 when no row exists (C06) and optimistic concurrency via ``seen_version``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Mapping, Optional, Sequence

from custom_messages.contracts.routing_v1 import (
    INTENT_TEXT_MAX_CHARS,
    normalize_intent_text,
)
from storage.operation_outcomes import CommandOutcome
from storage.protocol1_durable_repository import (
    DurableOutboxEntry,
    NewDurableOutboxEntry,
    insert_outbox_entry_in_tx,
)
from storage.schema_setup import begin_schema_setup
from storage.row_codecs import (
    iso_utc_fixed as _iso_utc,
    json_dumps_compact_unicode,
    opt_iso_utc_fixed as _opt_iso,
    parse_utc as _parse_utc,
)
from storage.sql_dialect import POSTGRES, SqlDialect
from storage.table_columns import ensure_column

_LOGGER = logging.getLogger(__name__)

TEAM_STEERING_SESSIONS_TABLE = "team_services_steering_sessions"
TEAM_STEERING_TARGETS_TABLE = "team_services_steering_targets"
TEAM_REQUEST_INTENTS_TABLE = "team_services_request_intents"

# Canonical PostgreSQL row-lock acquisition order across all steering transactions (C14):
#   1. team_services_task_custody rows (ORDER BY task_id ASC)
#   2. team_services_steering_sessions rows (ORDER BY person_steering_id ASC)
#   3. team_services_steering_targets rows (ORDER BY task_id ASC)
#   4. team_services_request_intents rows (ORDER BY root_task_id ASC)
# Plain SELECTs take no row locks; every FOR UPDATE / UPDATE / DELETE follows this order.

STEERING_STATE_COLLECTING = "collecting"
STEERING_STATE_WITH_LEAD = "with_lead"
STEERING_STATE_DECIDED = "decided"
STEERING_STATE_PASSED_ON = "passed_on"
STEERING_STATE_TIMED_OUT = "timed_out"

ACTIVE_HOLD_SESSION_STATES = frozenset({STEERING_STATE_COLLECTING, STEERING_STATE_WITH_LEAD})
TERMINAL_STEERING_SESSION_STATES = (
    STEERING_STATE_DECIDED,
    STEERING_STATE_PASSED_ON,
    STEERING_STATE_TIMED_OUT,
)

TARGET_MODE_HELD = "held"
TARGET_MODE_DIRECT_DECISION_AHEAD = "direct_decision_ahead"
TARGET_MODE_UNREACHABLE = "unreachable"

_SESSION_COLUMNS = (
    "team_id, person_steering_id, root_task_id, request_id, lead_agent_id, person_ref, "
    "text, attachments_json, replied_message_json, state, holds_sent, direct_forwarded_count, "
    "account_wait_until, hold_until, extension_used, lead_notified_at, lead_message_id, "
    "decided_at, decided_note, timed_out_at, created_at, updated_at, knowledge_view_json, "
    "referenced_conversations_json"
)

_TARGET_COLUMNS = (
    "team_id, person_steering_id, task_id, holder_agent_id, hold_steer_id, hold_steer_ids_json, "
    "hold_message_id, delivery_mode, reachable, immediate_account_json, immediate_account_at, "
    "safe_point_account_json, safe_point_account_at, decision_action, decision_steer_id, "
    "decision_message_id, steering_seen_at, updated_at"
)

_INTENT_COLUMNS = (
    "team_id, root_task_id, request_id, person_ref, version, text, updated_by_agent_id, updated_at"
)


def _opt_parse_utc(raw: Any) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
    return _parse_utc(raw)


def _json_dumps(value: Any) -> Optional[str]:
    if value is None:
        return None
    return json_dumps_compact_unicode(value)


def _json_loads(raw: Optional[str]) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _lock_clause(dialect: SqlDialect) -> str:
    return " FOR UPDATE" if dialect == POSTGRES else ""


class SteeringDecisionRefused(Exception):
    """Refusal returned by ``steering.decide`` inside an atomic DB check."""

    def __init__(
        self,
        outcome: str,
        message: str,
        *,
        task_ids: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.outcome = outcome
        self.message = message
        self.task_ids = tuple(task_ids)


class IntentSetRefused(Exception):
    """Refusal returned by ``intent.set`` inside an atomic DB check."""

    def __init__(
        self,
        outcome: str,
        message: str,
        *,
        current_version: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.outcome = outcome
        self.message = message
        self.current_version = current_version


@dataclass(frozen=True)
class SteeringSessionRecord:
    team_id: str
    person_steering_id: str
    root_task_id: str
    request_id: Optional[str]
    lead_agent_id: str
    person_ref: Optional[str]
    text: str
    attachments_json: Optional[str]
    replied_message_json: Optional[str]
    state: str
    holds_sent: int
    direct_forwarded_count: int
    account_wait_until: Optional[datetime]
    hold_until: Optional[datetime]
    extension_used: bool
    lead_notified_at: Optional[datetime]
    lead_message_id: Optional[str]
    decided_at: Optional[datetime]
    decided_note: Optional[str]
    timed_out_at: Optional[datetime]
    created_at: datetime
    updated_at: datetime
    knowledge_view_json: Optional[str] = None
    referenced_conversations_json: Optional[str] = None

    @property
    def attachments(self) -> tuple[dict[str, Any], ...]:
        parsed = _json_loads(self.attachments_json)
        if not isinstance(parsed, list):
            return ()
        return tuple(dict(item) for item in parsed if isinstance(item, Mapping))

    @property
    def replied_message(self) -> Optional[dict[str, Any]]:
        parsed = _json_loads(self.replied_message_json)
        return dict(parsed) if isinstance(parsed, Mapping) else None

    @property
    def knowledge_view(self) -> Optional[dict[str, Any]]:
        parsed = _json_loads(self.knowledge_view_json)
        return dict(parsed) if isinstance(parsed, Mapping) else None

    @property
    def referenced_conversations(self) -> tuple[dict[str, Any], ...]:
        parsed = _json_loads(self.referenced_conversations_json)
        if not isinstance(parsed, list):
            return ()
        return tuple(dict(item) for item in parsed if isinstance(item, Mapping))

    @property
    def has_active_hold(self) -> bool:
        return self.state in ACTIVE_HOLD_SESSION_STATES and self.holds_sent > 0


@dataclass(frozen=True)
class SteeringTargetRecord:
    team_id: str
    person_steering_id: str
    task_id: str
    holder_agent_id: Optional[str]
    hold_steer_id: Optional[str]
    hold_steer_ids_json: Optional[str]
    hold_message_id: Optional[str]
    delivery_mode: str
    reachable: bool
    immediate_account_json: Optional[str]
    immediate_account_at: Optional[datetime]
    safe_point_account_json: Optional[str]
    safe_point_account_at: Optional[datetime]
    decision_action: Optional[str]
    decision_steer_id: Optional[str]
    decision_message_id: Optional[str]
    steering_seen_at: Optional[datetime]
    updated_at: datetime

    @property
    def hold_steer_ids(self) -> tuple[str, ...]:
        parsed = _json_loads(self.hold_steer_ids_json)
        if isinstance(parsed, list):
            return tuple(str(x) for x in parsed if isinstance(x, str) and x)
        return (self.hold_steer_id,) if self.hold_steer_id else ()

    @property
    def immediate_account(self) -> Optional[dict[str, Any]]:
        parsed = _json_loads(self.immediate_account_json)
        return dict(parsed) if isinstance(parsed, Mapping) else None

    @property
    def safe_point_account(self) -> Optional[dict[str, Any]]:
        parsed = _json_loads(self.safe_point_account_json)
        return dict(parsed) if isinstance(parsed, Mapping) else None


@dataclass(frozen=True)
class RequestIntentRecord:
    team_id: str
    root_task_id: str
    request_id: Optional[str]
    person_ref: Optional[str]
    version: int
    text: str
    updated_by_agent_id: Optional[str]
    updated_at: datetime


@dataclass(frozen=True)
class SteeringTargetInsert:
    """Target row specification inserted atomically when accepting ``tasks.steer``."""

    task_id: str
    holder_agent_id: Optional[str]
    delivery_mode: str
    reachable: bool
    hold_steer_id: Optional[str] = None
    hold_outbox: Optional[NewDurableOutboxEntry] = None
    direct_steer_id: Optional[str] = None
    direct_outbox: Optional[NewDurableOutboxEntry] = None
    extra_outbox: tuple[NewDurableOutboxEntry, ...] = ()


@dataclass(frozen=True)
class SteeringSessionPlan:
    """Transaction plan produced by ``PersonSteeringService`` inside ``accept_steering_session``."""

    create_session: bool
    state: str
    holds_sent: int
    direct_forwarded_count: int
    account_wait_until: Optional[datetime]
    hold_until: Optional[datetime]
    lead_outbox: Optional[NewDurableOutboxEntry]
    targets: tuple[SteeringTargetInsert, ...] = ()


@dataclass(frozen=True)
class SteeringAccountIngestResult:
    """Result of recording a ``task.account`` copy against active steering targets."""

    matched: bool
    person_steering_id: Optional[str] = None
    root_task_id: Optional[str] = None
    lead_triggered: bool = False
    lead_outbox_entry: Optional[DurableOutboxEntry] = None


@dataclass(frozen=True)
class SteeringExpiryBatch:
    """Committed outputs of one durable expiry sweep."""

    expired_sessions: tuple[SteeringSessionRecord, ...]
    outbox_entries: tuple[DurableOutboxEntry, ...]


@dataclass(frozen=True)
class SteeringDecisionDispatch:
    """Per-target dispatch specification for ``steering.decide(decided)``."""

    task_id: str
    action_type: str  # "guidance" | "person_as_is" | "release" | "stop"
    holder_agent_id: Optional[str]
    reachable: bool
    dispatch_steer_id: Optional[str] = None
    outbox_entry: Optional[NewDurableOutboxEntry] = None
    stop_outbox_builder: Optional[Callable[[Any], NewDurableOutboxEntry]] = None


def _row_to_session(row: Any) -> SteeringSessionRecord:
    return SteeringSessionRecord(
        team_id=str(row[0]),
        person_steering_id=str(row[1]),
        root_task_id=str(row[2]),
        request_id=row[3],
        lead_agent_id=str(row[4]),
        person_ref=row[5],
        text=str(row[6]),
        attachments_json=row[7],
        replied_message_json=row[8],
        state=str(row[9]),
        holds_sent=int(row[10] or 0),
        direct_forwarded_count=int(row[11] or 0),
        account_wait_until=_opt_parse_utc(row[12]),
        hold_until=_opt_parse_utc(row[13]),
        extension_used=bool(row[14]),
        lead_notified_at=_opt_parse_utc(row[15]),
        lead_message_id=row[16],
        decided_at=_opt_parse_utc(row[17]),
        decided_note=row[18],
        timed_out_at=_opt_parse_utc(row[19]),
        created_at=_parse_utc(str(row[20])),
        updated_at=_parse_utc(str(row[21])),
        knowledge_view_json=row[22],
        referenced_conversations_json=row[23] if len(row) > 23 else None,
    )


def _row_to_target(row: Any) -> SteeringTargetRecord:
    return SteeringTargetRecord(
        team_id=str(row[0]),
        person_steering_id=str(row[1]),
        task_id=str(row[2]),
        holder_agent_id=row[3],
        hold_steer_id=row[4],
        hold_steer_ids_json=row[5],
        hold_message_id=row[6],
        delivery_mode=str(row[7]),
        reachable=bool(row[8]),
        immediate_account_json=row[9],
        immediate_account_at=_opt_parse_utc(row[10]),
        safe_point_account_json=row[11],
        safe_point_account_at=_opt_parse_utc(row[12]),
        decision_action=row[13],
        decision_steer_id=row[14],
        decision_message_id=row[15],
        steering_seen_at=_opt_parse_utc(row[16]),
        updated_at=_parse_utc(str(row[17])),
    )


def _row_to_intent(row: Any) -> RequestIntentRecord:
    return RequestIntentRecord(
        team_id=str(row[0]),
        root_task_id=str(row[1]),
        request_id=row[2],
        person_ref=row[3],
        version=int(row[4] or 0),
        text=str(row[5]),
        updated_by_agent_id=row[6],
        updated_at=_parse_utc(str(row[7])),
    )


def ensure_team_steering_schema(conn: Any, dialect: SqlDialect) -> None:
    """Create the SQLite + PostgreSQL steering-hold and request-intent tables and indexes."""

    _ = dialect
    begin_schema_setup(conn, __name__)
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {TEAM_STEERING_SESSIONS_TABLE} (
            team_id TEXT NOT NULL,
            person_steering_id TEXT NOT NULL,
            root_task_id TEXT NOT NULL,
            request_id TEXT,
            lead_agent_id TEXT NOT NULL,
            person_ref TEXT,
            text TEXT NOT NULL,
            attachments_json TEXT,
            replied_message_json TEXT,
            state TEXT NOT NULL,
            holds_sent INTEGER NOT NULL DEFAULT 0,
            direct_forwarded_count INTEGER NOT NULL DEFAULT 0,
            account_wait_until TEXT,
            hold_until TEXT,
            extension_used INTEGER NOT NULL DEFAULT 0,
            lead_notified_at TEXT,
            lead_message_id TEXT,
            decided_at TEXT,
            decided_note TEXT,
            timed_out_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            knowledge_view_json TEXT,
            referenced_conversations_json TEXT,
            PRIMARY KEY (team_id, person_steering_id)
        )"""
    )
    ensure_column(conn, TEAM_STEERING_SESSIONS_TABLE, "knowledge_view_json", "TEXT", logger=_LOGGER)
    ensure_column(
        conn, TEAM_STEERING_SESSIONS_TABLE, "referenced_conversations_json", "TEXT", logger=_LOGGER
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_STEERING_SESSIONS_TABLE}_root "
        f"ON {TEAM_STEERING_SESSIONS_TABLE}(team_id, root_task_id, created_at)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_STEERING_SESSIONS_TABLE}_timers "
        f"ON {TEAM_STEERING_SESSIONS_TABLE}(team_id, state, account_wait_until, hold_until)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_STEERING_SESSIONS_TABLE}_person "
        f"ON {TEAM_STEERING_SESSIONS_TABLE}(team_id, person_ref)"
    )

    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {TEAM_STEERING_TARGETS_TABLE} (
            team_id TEXT NOT NULL,
            person_steering_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            holder_agent_id TEXT,
            hold_steer_id TEXT,
            hold_steer_ids_json TEXT,
            hold_message_id TEXT,
            delivery_mode TEXT NOT NULL,
            reachable INTEGER NOT NULL DEFAULT 1,
            immediate_account_json TEXT,
            immediate_account_at TEXT,
            safe_point_account_json TEXT,
            safe_point_account_at TEXT,
            decision_action TEXT,
            decision_steer_id TEXT,
            decision_message_id TEXT,
            steering_seen_at TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (team_id, person_steering_id, task_id)
        )"""
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_STEERING_TARGETS_TABLE}_task "
        f"ON {TEAM_STEERING_TARGETS_TABLE}(team_id, task_id, decision_steer_id)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_STEERING_TARGETS_TABLE}_hold "
        f"ON {TEAM_STEERING_TARGETS_TABLE}(team_id, task_id, hold_steer_id)"
    )

    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {TEAM_REQUEST_INTENTS_TABLE} (
            team_id TEXT NOT NULL,
            root_task_id TEXT NOT NULL,
            request_id TEXT,
            person_ref TEXT,
            version INTEGER NOT NULL DEFAULT 0,
            text TEXT NOT NULL,
            updated_by_agent_id TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (team_id, root_task_id)
        )"""
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_REQUEST_INTENTS_TABLE}_person "
        f"ON {TEAM_REQUEST_INTENTS_TABLE}(team_id, person_ref)"
    )


def delete_person_steering_state_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_ref: str,
) -> None:
    """Purge a departed person's steering sessions, targets, and intent records in-tx (C14 lock order)."""

    p = dialect.bind
    lock = _lock_clause(dialect)
    # C14 canonical PostgreSQL lock order: sessions (ASC person_steering_id) -> targets -> sessions -> intents.
    session_rows = conn.execute(
        f"""SELECT person_steering_id FROM {TEAM_STEERING_SESSIONS_TABLE}
            WHERE team_id = {p} AND person_ref = {p}
            ORDER BY person_steering_id ASC{lock}""",
        (team_id, person_ref),
    ).fetchall()
    session_ids = [str(row[0]) for row in session_rows if row and row[0]]
    for ps_id in session_ids:
        conn.execute(
            f"""DELETE FROM {TEAM_STEERING_TARGETS_TABLE}
                WHERE team_id = {p} AND person_steering_id = {p}""",
            (team_id, ps_id),
        )
    if session_ids:
        conn.execute(
            f"DELETE FROM {TEAM_STEERING_SESSIONS_TABLE} WHERE team_id = {p} AND person_ref = {p}",
            (team_id, person_ref),
        )
    conn.execute(
        f"DELETE FROM {TEAM_REQUEST_INTENTS_TABLE} WHERE team_id = {p} AND person_ref = {p}",
        (team_id, person_ref),
    )


def purge_expired_steering_state_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    older_than: datetime,
    open_custody_states: Sequence[str],
    custody_table: str = "team_services_task_custody",
) -> tuple[int, int]:
    """Purge terminal steering sessions/targets and terminal request intents past retention (C15, C19, C23).

    Open steering sessions (``collecting`` / ``with_lead``) and intents for open root tasks
    are never purged. Uses ``FOR UPDATE SKIP LOCKED`` on PostgreSQL so pruning never blocks
    or deadlocks against active transactions.
    """

    open_states = tuple(str(state) for state in open_custody_states if str(state))
    if not open_states:
        raise ValueError("open_custody_states must be non-empty (pass OPEN_CUSTODY_STATES)")
    p = dialect.bind
    cutoff = _iso_utc(older_than)
    skip_lock = " FOR UPDATE SKIP LOCKED" if dialect == POSTGRES else ""
    stale_sessions = conn.execute(
        f"""SELECT person_steering_id FROM {TEAM_STEERING_SESSIONS_TABLE}
            WHERE team_id = {p}
              AND state IN ({p}, {p}, {p})
              AND updated_at < {p}
            ORDER BY person_steering_id ASC{skip_lock}""",
        (team_id, *TERMINAL_STEERING_SESSION_STATES, cutoff),
    ).fetchall()
    purged_sessions = 0
    for row in stale_sessions:
        ps_id = str(row[0])
        conn.execute(
            f"DELETE FROM {TEAM_STEERING_TARGETS_TABLE} WHERE team_id = {p} AND person_steering_id = {p}",
            (team_id, ps_id),
        )
        conn.execute(
            f"DELETE FROM {TEAM_STEERING_SESSIONS_TABLE} WHERE team_id = {p} AND person_steering_id = {p}",
            (team_id, ps_id),
        )
        purged_sessions += 1

    open_placeholders = ", ".join(p for _ in open_states)
    stale_intents = conn.execute(
        f"""SELECT i.root_task_id FROM {TEAM_REQUEST_INTENTS_TABLE} i
            WHERE i.team_id = {p}
              AND i.updated_at < {p}
              AND NOT EXISTS (
                  SELECT 1 FROM {custody_table} c
                  WHERE c.team_id = i.team_id
                    AND c.task_id = i.root_task_id
                    AND c.state IN ({open_placeholders})
              )
            ORDER BY i.root_task_id ASC{skip_lock}""",
        (team_id, cutoff, *open_states),
    ).fetchall()
    purged_intents = 0
    for row in stale_intents:
        root_tid = str(row[0])
        conn.execute(
            f"DELETE FROM {TEAM_REQUEST_INTENTS_TABLE} WHERE team_id = {p} AND root_task_id = {p}",
            (team_id, root_tid),
        )
        purged_intents += 1
    return purged_sessions, purged_intents


# -- Queries ------------------------------------------------------------------------


def select_steering_session(
    conn: Any,
    dialect: SqlDialect,
    team_id: str,
    person_steering_id: str,
    *,
    for_update: bool = False,
) -> Optional[SteeringSessionRecord]:
    p = dialect.bind
    lock = _lock_clause(dialect) if for_update else ""
    row = conn.execute(
        f"SELECT {_SESSION_COLUMNS} FROM {TEAM_STEERING_SESSIONS_TABLE} "
        f"WHERE team_id = {p} AND person_steering_id = {p}{lock}",
        (team_id, person_steering_id),
    ).fetchone()
    return None if row is None else _row_to_session(row)


def select_steering_targets(
    conn: Any,
    dialect: SqlDialect,
    team_id: str,
    person_steering_id: str,
    *,
    for_update: bool = False,
) -> list[SteeringTargetRecord]:
    p = dialect.bind
    lock = _lock_clause(dialect) if for_update else ""
    rows = conn.execute(
        f"SELECT {_TARGET_COLUMNS} FROM {TEAM_STEERING_TARGETS_TABLE} "
        f"WHERE team_id = {p} AND person_steering_id = {p} "
        f"ORDER BY task_id ASC{lock}",
        (team_id, person_steering_id),
    ).fetchall()
    return [_row_to_target(row) for row in rows]


def select_latest_steering_session_for_root(
    conn: Any,
    dialect: SqlDialect,
    team_id: str,
    root_task_id: str,
) -> Optional[SteeringSessionRecord]:
    p = dialect.bind
    row = conn.execute(
        f"SELECT {_SESSION_COLUMNS} FROM {TEAM_STEERING_SESSIONS_TABLE} "
        f"WHERE team_id = {p} AND root_task_id = {p} "
        f"ORDER BY created_at DESC, person_steering_id DESC LIMIT 1",
        (team_id, root_task_id),
    ).fetchone()
    return None if row is None else _row_to_session(row)


def select_open_steering_sessions_for_root(
    conn: Any,
    dialect: SqlDialect,
    team_id: str,
    root_task_id: str,
) -> list[SteeringSessionRecord]:
    p = dialect.bind
    rows = conn.execute(
        f"SELECT {_SESSION_COLUMNS} FROM {TEAM_STEERING_SESSIONS_TABLE} "
        f"WHERE team_id = {p} AND root_task_id = {p} "
        f"AND state IN ({p}, {p}) "
        f"ORDER BY created_at ASC, person_steering_id ASC",
        (team_id, root_task_id, STEERING_STATE_COLLECTING, STEERING_STATE_WITH_LEAD),
    ).fetchall()
    return [_row_to_session(row) for row in rows]


def select_next_steering_deadlines(
    conn: Any,
    dialect: SqlDialect,
    team_id: str,
) -> tuple[Optional[datetime], Optional[datetime]]:
    """Read-only lookup of earliest pending ``(account_wait_until, hold_until)`` via ``idx_..._timers`` (C17)."""

    p = dialect.bind
    wait_row = conn.execute(
        f"""SELECT MIN(account_wait_until) FROM {TEAM_STEERING_SESSIONS_TABLE}
            WHERE team_id = {p}
              AND state = {p}
              AND lead_notified_at IS NULL
              AND account_wait_until IS NOT NULL""",
        (team_id, STEERING_STATE_COLLECTING),
    ).fetchone()
    hold_row = conn.execute(
        f"""SELECT MIN(hold_until) FROM {TEAM_STEERING_SESSIONS_TABLE}
            WHERE team_id = {p}
              AND state IN ({p}, {p})
              AND hold_until IS NOT NULL""",
        (team_id, STEERING_STATE_COLLECTING, STEERING_STATE_WITH_LEAD),
    ).fetchone()
    next_wait = _opt_parse_utc(wait_row[0]) if wait_row is not None else None
    next_hold = _opt_parse_utc(hold_row[0]) if hold_row is not None else None
    return next_wait, next_hold


def select_active_hold_roots(
    conn: Any,
    dialect: SqlDialect,
    team_id: str,
) -> frozenset[str]:
    p = dialect.bind
    rows = conn.execute(
        f"SELECT DISTINCT root_task_id FROM {TEAM_STEERING_SESSIONS_TABLE} "
        f"WHERE team_id = {p} AND state IN ({p}, {p}) AND holds_sent > 0",
        (team_id, STEERING_STATE_COLLECTING, STEERING_STATE_WITH_LEAD),
    ).fetchall()
    return frozenset(str(row[0]) for row in rows if row and row[0])


def select_request_intent(
    conn: Any,
    dialect: SqlDialect,
    team_id: str,
    root_task_id: str,
    *,
    for_update: bool = False,
) -> Optional[RequestIntentRecord]:
    p = dialect.bind
    lock = _lock_clause(dialect) if for_update else ""
    row = conn.execute(
        f"SELECT {_INTENT_COLUMNS} FROM {TEAM_REQUEST_INTENTS_TABLE} "
        f"WHERE team_id = {p} AND root_task_id = {p}{lock}",
        (team_id, root_task_id),
    ).fetchone()
    return None if row is None else _row_to_intent(row)


def select_all_request_intent_versions(
    conn: Any,
    dialect: SqlDialect,
    team_id: str,
) -> dict[str, int]:
    """Return ``{root_task_id: version}`` for every persisted request intent in ``team_id``."""

    p = dialect.bind
    rows = conn.execute(
        f"SELECT root_task_id, version FROM {TEAM_REQUEST_INTENTS_TABLE} WHERE team_id = {p}",
        (team_id,),
    ).fetchall()
    return {str(row[0]): int(row[1] or 0) for row in rows if row and row[0]}


# -- Transactional mutations --------------------------------------------------------


def insert_steering_session_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_steering_id: str,
    root_task_id: str,
    request_id: Optional[str],
    lead_agent_id: str,
    person_ref: Optional[str],
    text: str,
    attachments: Sequence[Mapping[str, Any]],
    replied_message: Optional[Mapping[str, Any]],
    knowledge_view: Optional[Mapping[str, Any]] = None,
    referenced_conversations: Sequence[Mapping[str, Any]] = (),
    plan: SteeringSessionPlan,
    now: datetime,
) -> tuple[Optional[DurableOutboxEntry], list[DurableOutboxEntry]]:
    """Insert steering session, target rows, and all outbox entries in the caller's write tx."""

    p = dialect.bind
    now_text = _iso_utc(now)
    committed_entries: list[DurableOutboxEntry] = []
    lead_entry: Optional[DurableOutboxEntry] = None
    if plan.lead_outbox is not None:
        lead_entry = insert_outbox_entry_in_tx(conn, dialect, plan.lead_outbox)
        committed_entries.append(lead_entry)

    if not plan.create_session:
        return lead_entry, committed_entries

    attachments_json = _json_dumps([dict(item) for item in attachments]) if attachments else None
    replied_json = _json_dumps(dict(replied_message)) if replied_message is not None else None
    knowledge_view_json = _json_dumps(dict(knowledge_view)) if knowledge_view is not None else None
    referenced_conversations_json = (
        _json_dumps([dict(item) for item in referenced_conversations])
        if referenced_conversations
        else None
    )
    lead_notified_text = now_text if lead_entry is not None else None
    lead_msg_id = lead_entry.message_id if lead_entry is not None else None

    conn.execute(
        f"""INSERT INTO {TEAM_STEERING_SESSIONS_TABLE} ({_SESSION_COLUMNS})
            VALUES (
                {p}, {p}, {p}, {p}, {p}, {p},
                {p}, {p}, {p}, {p}, {p}, {p},
                {p}, {p}, 0, {p}, {p},
                NULL, NULL, NULL, {p}, {p}, {p}, {p}
            )""",
        (
            team_id,
            person_steering_id,
            root_task_id,
            request_id,
            lead_agent_id,
            person_ref,
            text,
            attachments_json,
            replied_json,
            plan.state,
            int(plan.holds_sent),
            int(plan.direct_forwarded_count),
            _opt_iso(plan.account_wait_until),
            _opt_iso(plan.hold_until),
            lead_notified_text,
            lead_msg_id,
            now_text,
            now_text,
            knowledge_view_json,
            referenced_conversations_json,
        ),
    )

    for target in plan.targets:
        hold_msg_id: Optional[str] = None
        if target.hold_outbox is not None:
            hold_entry = insert_outbox_entry_in_tx(conn, dialect, target.hold_outbox)
            committed_entries.append(hold_entry)
            hold_msg_id = hold_entry.message_id
        decision_action: Optional[str] = None
        decision_steer_id: Optional[str] = None
        decision_msg_id: Optional[str] = None
        if target.direct_outbox is not None:
            direct_entry = insert_outbox_entry_in_tx(conn, dialect, target.direct_outbox)
            committed_entries.append(direct_entry)
            decision_action = TARGET_MODE_DIRECT_DECISION_AHEAD
            decision_steer_id = target.direct_steer_id
            decision_msg_id = direct_entry.message_id
        for extra in target.extra_outbox:
            committed_entries.append(insert_outbox_entry_in_tx(conn, dialect, extra))
        hold_ids_json = _json_dumps([target.hold_steer_id]) if target.hold_steer_id else None
        conn.execute(
            f"""INSERT INTO {TEAM_STEERING_TARGETS_TABLE} ({_TARGET_COLUMNS})
                VALUES (
                    {p}, {p}, {p}, {p}, {p}, {p},
                    {p}, {p}, {p}, NULL, NULL,
                    NULL, NULL, {p}, {p},
                    {p}, NULL, {p}
                )""",
            (
                team_id,
                person_steering_id,
                target.task_id,
                target.holder_agent_id,
                target.hold_steer_id,
                hold_ids_json,
                hold_msg_id,
                target.delivery_mode,
                1 if target.reachable else 0,
                decision_action,
                decision_steer_id,
                decision_msg_id,
                now_text,
            ),
        )

    return lead_entry, committed_entries


def record_steering_account_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
    steer_id: str,
    stage_type: str,
    account_body: Mapping[str, Any],
    now: datetime,
    is_task_open: Callable[[Any, str], bool],
    build_lead_steer_outbox: Callable[[SteeringSessionRecord], NewDurableOutboxEntry],
    record_person_steer_message: Optional[Callable[[Any, str, str, str], None]] = None,
) -> SteeringAccountIngestResult:
    """Persist ``task.account`` (immediate or safe_point) and wake lead once all reachable held targets report.

    Follows canonical lock order (C14): unlocked discovery -> lock session -> lock targets (ASC task_id).
    """

    p = dialect.bind
    now_text = _iso_utc(now)
    # Step 1 (unlocked): discover candidate person_steering_id without locking target rows first.
    rows = conn.execute(
        f"SELECT {_TARGET_COLUMNS} FROM {TEAM_STEERING_TARGETS_TABLE} "
        f"WHERE team_id = {p} AND task_id = {p} "
        f"ORDER BY updated_at DESC",
        (team_id, task_id),
    ).fetchall()
    candidate_ps_id: Optional[str] = None
    for raw in rows:
        candidate = _row_to_target(raw)
        if steer_id in candidate.hold_steer_ids or steer_id == candidate.person_steering_id:
            candidate_ps_id = candidate.person_steering_id
            break
    if candidate_ps_id is None:
        return SteeringAccountIngestResult(matched=False)

    # Step 2: lock session first, then lock all targets of that session in ASC task_id order (C14).
    session = select_steering_session(
        conn,
        dialect,
        team_id,
        candidate_ps_id,
        for_update=True,
    )
    if session is None:
        return SteeringAccountIngestResult(matched=False)

    locked_targets = select_steering_targets(
        conn,
        dialect,
        team_id,
        candidate_ps_id,
        for_update=True,
    )
    matched_target = next(
        (
            t
            for t in locked_targets
            if t.task_id == task_id and (steer_id in t.hold_steer_ids or steer_id == t.person_steering_id)
        ),
        None,
    )
    if matched_target is None:
        return SteeringAccountIngestResult(matched=False)

    payload_json = _json_dumps(dict(account_body))
    if stage_type == "immediate":
        conn.execute(
            f"""UPDATE {TEAM_STEERING_TARGETS_TABLE}
                SET immediate_account_json = {p},
                    immediate_account_at = COALESCE(immediate_account_at, {p}),
                    updated_at = {p}
                WHERE team_id = {p} AND person_steering_id = {p} AND task_id = {p}""",
            (payload_json, now_text, now_text, team_id, matched_target.person_steering_id, task_id),
        )
    elif stage_type == "safe_point":
        conn.execute(
            f"""UPDATE {TEAM_STEERING_TARGETS_TABLE}
                SET safe_point_account_json = {p},
                    safe_point_account_at = COALESCE(safe_point_account_at, {p}),
                    updated_at = {p}
                WHERE team_id = {p} AND person_steering_id = {p} AND task_id = {p}""",
            (payload_json, now_text, now_text, team_id, matched_target.person_steering_id, task_id),
        )
    else:
        return SteeringAccountIngestResult(
            matched=True,
            person_steering_id=session.person_steering_id,
            root_task_id=session.root_task_id,
        )

    if session.state != STEERING_STATE_COLLECTING or session.lead_notified_at is not None:
        return SteeringAccountIngestResult(
            matched=True,
            person_steering_id=session.person_steering_id,
            root_task_id=session.root_task_id,
        )

    all_targets = select_steering_targets(conn, dialect, team_id, session.person_steering_id)
    reachable_held = [
        t for t in all_targets
        if t.delivery_mode == TARGET_MODE_HELD and t.reachable and is_task_open(conn, t.task_id)
    ]
    all_reported = all(t.safe_point_account_at is not None for t in reachable_held)
    if not all_reported:
        return SteeringAccountIngestResult(
            matched=True,
            person_steering_id=session.person_steering_id,
            root_task_id=session.root_task_id,
        )

    lead_entry = insert_outbox_entry_in_tx(conn, dialect, build_lead_steer_outbox(session))
    conn.execute(
        f"""UPDATE {TEAM_STEERING_SESSIONS_TABLE}
            SET state = {p},
                lead_notified_at = {p},
                lead_message_id = {p},
                updated_at = {p}
            WHERE team_id = {p} AND person_steering_id = {p}""",
        (
            STEERING_STATE_WITH_LEAD,
            now_text,
            lead_entry.message_id,
            now_text,
            team_id,
            session.person_steering_id,
        ),
    )
    if record_person_steer_message is not None:
        record_person_steer_message(conn, team_id, session.person_steering_id, lead_entry.message_id)
    return SteeringAccountIngestResult(
        matched=True,
        person_steering_id=session.person_steering_id,
        root_task_id=session.root_task_id,
        lead_triggered=True,
        lead_outbox_entry=lead_entry,
    )


def record_steering_seen_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
    root_task_id: str,
    steering_seen: str,
    sender_agent_id: str,
    now: datetime,
    build_steering_seen_fact: Optional[Callable[[str, str], Optional[NewDurableOutboxEntry]]] = None,
) -> list[DurableOutboxEntry]:
    """Mark ``steering_seen_at`` on matching target (or close 0-hold session per C07) and emit ``ledger.fact``.

    Caller already holds the custody lock on ``task_id``; this acquires locks strictly in
    canonical order (C14): session (ASC person_steering_id) -> targets (ASC task_id).
    """

    p = dialect.bind
    now_text = _iso_utc(now)
    committed: list[DurableOutboxEntry] = []

    if task_id == root_task_id:
        # C07 / F2: Lead acknowledging steering on a 0-hold session moves it from with_lead -> passed_on
        # ONLY when no undecided unreachable subtask targets still require steering.decide.
        session = select_steering_session(conn, dialect, team_id, steering_seen, for_update=True)
        if (
            session is not None
            and session.root_task_id == root_task_id
            and session.state == STEERING_STATE_WITH_LEAD
            and session.holds_sent == 0
        ):
            locked_targets = select_steering_targets(
                conn, dialect, team_id, session.person_steering_id, for_update=True
            )
            has_undecided_unreachable = any(
                target.delivery_mode == TARGET_MODE_UNREACHABLE and target.decision_action is None
                for target in locked_targets
            )
            if not has_undecided_unreachable:
                conn.execute(
                    f"""UPDATE {TEAM_STEERING_SESSIONS_TABLE}
                        SET state = {p},
                            decided_at = COALESCE(decided_at, {p}),
                            updated_at = {p}
                        WHERE team_id = {p} AND person_steering_id = {p}""",
                    (STEERING_STATE_PASSED_ON, now_text, now_text, team_id, session.person_steering_id),
                )
        return committed

    # Unlocked discovery of candidate sessions, then lock session -> targets in canonical order (C14).
    candidate_rows = conn.execute(
        f"""SELECT DISTINCT person_steering_id FROM {TEAM_STEERING_TARGETS_TABLE}
            WHERE team_id = {p} AND task_id = {p}
              AND (decision_steer_id = {p} OR person_steering_id = {p})
            ORDER BY person_steering_id ASC""",
        (team_id, task_id, steering_seen, steering_seen),
    ).fetchall()
    candidate_ps_ids = [str(r[0]) for r in candidate_rows if r and r[0]]
    marked_any = False
    found_any = False
    for ps_id in candidate_ps_ids:
        session = select_steering_session(conn, dialect, team_id, ps_id, for_update=True)
        if session is None:
            continue
        locked_targets = select_steering_targets(conn, dialect, team_id, ps_id, for_update=True)
        for target in locked_targets:
            if target.task_id != task_id:
                continue
            if target.decision_steer_id != steering_seen and target.person_steering_id != steering_seen:
                continue
            found_any = True
            if target.steering_seen_at is not None:
                continue
            conn.execute(
                f"""UPDATE {TEAM_STEERING_TARGETS_TABLE}
                    SET steering_seen_at = {p}, updated_at = {p}
                    WHERE team_id = {p} AND person_steering_id = {p} AND task_id = {p}""",
                (now_text, now_text, team_id, ps_id, task_id),
            )
            marked_any = True

    if build_steering_seen_fact is not None and (marked_any or not found_any):
        # Emit ledger.fact(steering_seen) to lead on every newly confirmed receipt (even if
        # steering came from direct lead guidance outside a team_services hold session).
        fact_spec = build_steering_seen_fact(steering_seen, sender_agent_id)
        if fact_spec is not None:
            committed.append(insert_outbox_entry_in_tx(conn, dialect, fact_spec))
    return committed


def trigger_due_account_waits_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    now: datetime,
    build_lead_steer_outbox: Callable[[SteeringSessionRecord], NewDurableOutboxEntry],
    record_person_steer_message: Optional[Callable[[Any, str, str, str], None]] = None,
) -> list[DurableOutboxEntry]:
    """Wake the lead steering turn for every collecting session whose ``account_wait_until <= now``."""

    p = dialect.bind
    lock = _lock_clause(dialect)
    now_text = _iso_utc(now)
    rows = conn.execute(
        f"""SELECT {_SESSION_COLUMNS} FROM {TEAM_STEERING_SESSIONS_TABLE}
            WHERE team_id = {p}
              AND state = {p}
              AND lead_notified_at IS NULL
              AND account_wait_until IS NOT NULL
              AND account_wait_until <= {p}
            ORDER BY person_steering_id ASC{lock}""",
        (team_id, STEERING_STATE_COLLECTING, now_text),
    ).fetchall()
    committed: list[DurableOutboxEntry] = []
    for raw in rows:
        session = _row_to_session(raw)
        entry = insert_outbox_entry_in_tx(conn, dialect, build_lead_steer_outbox(session))
        committed.append(entry)
        conn.execute(
            f"""UPDATE {TEAM_STEERING_SESSIONS_TABLE}
                SET state = {p},
                    lead_notified_at = {p},
                    lead_message_id = {p},
                    updated_at = {p}
                WHERE team_id = {p} AND person_steering_id = {p}""",
            (STEERING_STATE_WITH_LEAD, now_text, entry.message_id, now_text, team_id, session.person_steering_id),
        )
        if record_person_steer_message is not None:
            record_person_steer_message(conn, team_id, session.person_steering_id, entry.message_id)
    return committed


def expire_due_steering_holds_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    now: datetime,
    resolve_open_holder: Callable[[Any, str], Optional[str]],
    build_timeout_release_outbox: Callable[
        [SteeringSessionRecord, SteeringTargetRecord, str], tuple[str, NewDurableOutboxEntry]
    ],
    build_hold_timed_out_fact: Callable[[SteeringSessionRecord], Optional[NewDurableOutboxEntry]],
) -> SteeringExpiryBatch:
    """Expire due steering holds: release held/unreachable targets with ``person_after_timeout`` + ``ledger.fact``."""

    p = dialect.bind
    lock = _lock_clause(dialect)
    now_text = _iso_utc(now)
    rows = conn.execute(
        f"""SELECT {_SESSION_COLUMNS} FROM {TEAM_STEERING_SESSIONS_TABLE}
            WHERE team_id = {p}
              AND state IN ({p}, {p})
              AND hold_until IS NOT NULL
              AND hold_until <= {p}
            ORDER BY person_steering_id ASC{lock}""",
        (team_id, STEERING_STATE_COLLECTING, STEERING_STATE_WITH_LEAD, now_text),
    ).fetchall()
    expired_sessions: list[SteeringSessionRecord] = []
    committed: list[DurableOutboxEntry] = []
    for raw in rows:
        session = _row_to_session(raw)
        targets = select_steering_targets(conn, dialect, team_id, session.person_steering_id, for_update=True)
        for target in targets:
            if target.decision_action is not None:
                continue
            current_holder = resolve_open_holder(conn, target.task_id)
            if not current_holder:
                continue
            timeout_steer_id, outbox_spec = build_timeout_release_outbox(session, target, current_holder)
            entry = insert_outbox_entry_in_tx(conn, dialect, outbox_spec)
            committed.append(entry)
            conn.execute(
                f"""UPDATE {TEAM_STEERING_TARGETS_TABLE}
                    SET holder_agent_id = {p},
                        decision_action = 'person_after_timeout',
                        decision_steer_id = {p},
                        decision_message_id = {p},
                        updated_at = {p}
                    WHERE team_id = {p} AND person_steering_id = {p} AND task_id = {p}""",
                (
                    current_holder,
                    timeout_steer_id,
                    entry.message_id,
                    now_text,
                    team_id,
                    session.person_steering_id,
                    target.task_id,
                ),
            )
        fact_spec = build_hold_timed_out_fact(session)
        if fact_spec is not None:
            committed.append(insert_outbox_entry_in_tx(conn, dialect, fact_spec))
        conn.execute(
            f"""UPDATE {TEAM_STEERING_SESSIONS_TABLE}
                SET state = {p},
                    lead_notified_at = COALESCE(lead_notified_at, {p}),
                    timed_out_at = {p},
                    updated_at = {p}
                WHERE team_id = {p} AND person_steering_id = {p}""",
            (STEERING_STATE_TIMED_OUT, now_text, now_text, now_text, team_id, session.person_steering_id),
        )
        updated = select_steering_session(conn, dialect, team_id, session.person_steering_id)
        if updated is not None:
            expired_sessions.append(updated)
    return SteeringExpiryBatch(
        expired_sessions=tuple(expired_sessions),
        outbox_entries=tuple(committed),
    )


def extend_steering_hold_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_steering_id: str,
    root_task_id: str,
    requested_until: datetime,
    max_hold_until: datetime,
    now: datetime,
    command_outcome: CommandOutcome,
    resolve_open_holder: Callable[[Any, str], tuple[Optional[str], bool]],
    build_refresh_hold_outbox: Callable[
        [SteeringSessionRecord, SteeringTargetRecord, str, datetime], tuple[str, NewDurableOutboxEntry]
    ],
) -> tuple[dict[str, Any], list[DurableOutboxEntry], Optional[str]]:
    """Extend a steering hold once (C03 clamp + CG-1 fresh ``task.steer(hold)`` re-send)."""

    p = dialect.bind
    now_text = _iso_utc(now)
    session = select_steering_session(conn, dialect, team_id, person_steering_id, for_update=True)
    command_outcome.raise_if_stored(conn, dialect)
    if session is None:
        raise SteeringDecisionRefused("not_found", f"Steering session {person_steering_id!r} was not found.")
    if session.root_task_id != root_task_id:
        raise SteeringDecisionRefused(
            "not_own_request",
            "A lead may extend a steering hold only for its own request.",
        )
    if session.state not in ACTIVE_HOLD_SESSION_STATES or session.hold_until is None:
        raise SteeringDecisionRefused("hold_expired", "This steering hold is no longer active.")
    if session.hold_until <= now:
        raise SteeringDecisionRefused("hold_expired", "This steering hold has already expired.")
    if session.extension_used:
        raise SteeringDecisionRefused("extension_used", "This steering hold has already been extended once.")
    if requested_until <= now:
        raise SteeringDecisionRefused("hold_expired", "The requested hold extension deadline is already in the past.")
    if requested_until <= session.hold_until:
        # C20: Never shorten an active hold or spend the single extension on an earlier/equal deadline.
        raise SteeringDecisionRefused(
            "not_own_request",
            "The requested hold extension deadline must be later than the current hold deadline.",
        )

    # C03 / C20 / F10: Clamp upper bound to <= now + steering_hold_seconds; refuse without
    # spending extension_used if clamping does not extend beyond the current hold_until.
    clamped_upper = requested_until if requested_until <= max_hold_until else max_hold_until
    if clamped_upper <= session.hold_until:
        raise SteeringDecisionRefused(
            "not_own_request",
            "The requested hold extension deadline cannot extend past the current hold deadline yet.",
        )
    effective_until = clamped_upper
    targets = select_steering_targets(conn, dialect, team_id, person_steering_id, for_update=True)
    sent: list[dict[str, str]] = []
    unreachable: list[str] = []
    committed: list[DurableOutboxEntry] = []

    for target in targets:
        if target.delivery_mode != TARGET_MODE_HELD:
            if target.delivery_mode == TARGET_MODE_UNREACHABLE:
                unreachable.append(target.task_id)
            continue
        current_holder, is_reachable = resolve_open_holder(conn, target.task_id)
        if not current_holder:
            continue
        if not is_reachable:
            unreachable.append(target.task_id)
        fresh_steer_id, hold_spec = build_refresh_hold_outbox(session, target, current_holder, effective_until)
        entry = insert_outbox_entry_in_tx(conn, dialect, hold_spec)
        committed.append(entry)
        # C04: Preserve all historical hold_steer_ids so late accounts carrying the old steer_id still match.
        existing_ids = list(target.hold_steer_ids)
        if fresh_steer_id not in existing_ids:
            existing_ids.append(fresh_steer_id)
        conn.execute(
            f"""UPDATE {TEAM_STEERING_TARGETS_TABLE}
                SET holder_agent_id = {p},
                    hold_steer_id = {p},
                    hold_steer_ids_json = {p},
                    hold_message_id = {p},
                    reachable = {p},
                    updated_at = {p}
                WHERE team_id = {p} AND person_steering_id = {p} AND task_id = {p}""",
            (
                current_holder,
                fresh_steer_id,
                _json_dumps(existing_ids),
                entry.message_id,
                1 if is_reachable else 0,
                now_text,
                team_id,
                person_steering_id,
                target.task_id,
            ),
        )
        sent.append({"task_id": target.task_id, "steer_id": fresh_steer_id})

    conn.execute(
        f"""UPDATE {TEAM_STEERING_SESSIONS_TABLE}
            SET hold_until = {p},
                extension_used = 1,
                updated_at = {p}
            WHERE team_id = {p} AND person_steering_id = {p}""",
        (_iso_utc(effective_until), now_text, team_id, person_steering_id),
    )
    from custom_messages.wire.encoding import format_timestamp

    reply: dict[str, Any] = {
        "outcome": "ok",
        "state": "hold_extended",
        "hold_until": format_timestamp(effective_until),
        "sent": sent,
        "unreachable": sorted(dict.fromkeys(unreachable)),
    }
    saved = command_outcome.save(conn, dialect, reply)
    return saved, committed, session.request_id


def decide_steering_session_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_steering_id: str,
    root_task_id: str,
    actions: Sequence[Mapping[str, Any]],
    note: Optional[str],
    now: datetime,
    command_outcome: CommandOutcome,
    lock_custody_rows_in_order: Callable[[Any, Sequence[str]], None],
    is_open_claimed_direct_subtask: Callable[[Any, str], bool],
    validate_and_build_dispatch: Callable[
        [Any, SteeringSessionRecord, Mapping[str, Any]], SteeringDecisionDispatch
    ],
    apply_stop_in_tx: Callable[[Any, str, Optional[Callable[[Any], NewDurableOutboxEntry]]], Optional[DurableOutboxEntry]],
) -> tuple[dict[str, Any], list[DurableOutboxEntry], Optional[str]]:
    """Atomically validate coverage, dispatch per-target guidance/person_as_is/release/stop, and close hold.

    Follows canonical lock order (C14): custody rows (ASC task_id) -> session -> targets (ASC task_id).
    """

    p = dialect.bind
    now_text = _iso_utc(now)

    seen_action_tasks: set[str] = set()
    for item in actions:
        tid = str(item.get("task_id") or "").strip()
        if not tid or tid in seen_action_tasks:
            raise SteeringDecisionRefused(
                "not_own_request",
                f"Duplicate or invalid task_id {tid!r} in steering decision actions.",
            )
        seen_action_tasks.add(tid)

    # Step 1 (C14): lock all named custody rows in ASC task_id order BEFORE locking session/targets.
    if seen_action_tasks:
        lock_custody_rows_in_order(conn, sorted(seen_action_tasks))

    # Step 2 (C14): lock steering session, then targets in ASC task_id order.
    session = select_steering_session(conn, dialect, team_id, person_steering_id, for_update=True)
    command_outcome.raise_if_stored(conn, dialect)
    if session is None:
        raise SteeringDecisionRefused("not_found", f"Steering session {person_steering_id!r} was not found.")
    if session.root_task_id != root_task_id:
        raise SteeringDecisionRefused(
            "not_own_request",
            "A lead may decide steering only for its own request.",
        )
    if session.state not in ACTIVE_HOLD_SESSION_STATES:
        raise SteeringDecisionRefused("hold_expired", "This steering hold is no longer active.")
    if session.hold_until is not None and session.hold_until <= now:
        raise SteeringDecisionRefused("hold_expired", "This steering hold has already expired.")

    targets = select_steering_targets(conn, dialect, team_id, person_steering_id, for_update=True)
    targets_by_task = {t.task_id: t for t in targets}

    # C08: Coverage required for every open claimed direct held subtask of this session.
    required_held = {
        t.task_id
        for t in targets
        if t.delivery_mode == TARGET_MODE_HELD and is_open_claimed_direct_subtask(conn, t.task_id)
    }
    missing = sorted(required_held - seen_action_tasks)
    if missing:
        raise SteeringDecisionRefused(
            "tasks_not_covered",
            f"Steering decision did not cover all held subtasks: {', '.join(missing)}.",
            task_ids=missing,
        )

    sent: list[dict[str, str]] = []
    unreachable: list[str] = []
    committed: list[DurableOutboxEntry] = []

    for item in actions:
        dispatch = validate_and_build_dispatch(conn, session, item)
        if not dispatch.reachable:
            unreachable.append(dispatch.task_id)
        decision_msg_id: Optional[str] = None
        if dispatch.action_type == "stop":
            stop_entry = apply_stop_in_tx(conn, dispatch.task_id, dispatch.stop_outbox_builder)
            if stop_entry is not None:
                committed.append(stop_entry)
                decision_msg_id = stop_entry.message_id
        elif dispatch.outbox_entry is not None:
            entry = insert_outbox_entry_in_tx(conn, dialect, dispatch.outbox_entry)
            committed.append(entry)
            decision_msg_id = entry.message_id

        if dispatch.dispatch_steer_id:
            sent.append({"task_id": dispatch.task_id, "steer_id": dispatch.dispatch_steer_id})

        if dispatch.task_id in targets_by_task:
            conn.execute(
                f"""UPDATE {TEAM_STEERING_TARGETS_TABLE}
                    SET holder_agent_id = COALESCE({p}, holder_agent_id),
                        reachable = {p},
                        decision_action = {p},
                        decision_steer_id = {p},
                        decision_message_id = {p},
                        updated_at = {p}
                    WHERE team_id = {p} AND person_steering_id = {p} AND task_id = {p}""",
                (
                    dispatch.holder_agent_id,
                    1 if dispatch.reachable else 0,
                    dispatch.action_type,
                    dispatch.dispatch_steer_id,
                    decision_msg_id,
                    now_text,
                    team_id,
                    person_steering_id,
                    dispatch.task_id,
                ),
            )
        else:
            # Lead explicitly included an open subtask that was not previously targeted (e.g., late claim).
            conn.execute(
                f"""INSERT INTO {TEAM_STEERING_TARGETS_TABLE} ({_TARGET_COLUMNS})
                    VALUES (
                        {p}, {p}, {p}, {p}, NULL, NULL,
                        NULL, {p}, {p}, NULL, NULL,
                        NULL, NULL, {p}, {p},
                        {p}, NULL, {p}
                    )""",
                (
                    team_id,
                    person_steering_id,
                    dispatch.task_id,
                    dispatch.holder_agent_id,
                    TARGET_MODE_HELD if dispatch.reachable else TARGET_MODE_UNREACHABLE,
                    1 if dispatch.reachable else 0,
                    dispatch.action_type,
                    dispatch.dispatch_steer_id,
                    decision_msg_id,
                    now_text,
                ),
            )

    cleaned_note = str(note).strip()[:2000] if isinstance(note, str) and note.strip() else None
    conn.execute(
        f"""UPDATE {TEAM_STEERING_SESSIONS_TABLE}
            SET state = {p},
                lead_notified_at = COALESCE(lead_notified_at, {p}),
                decided_at = {p},
                decided_note = {p},
                updated_at = {p}
            WHERE team_id = {p} AND person_steering_id = {p}""",
        (STEERING_STATE_DECIDED, now_text, now_text, cleaned_note, now_text, team_id, person_steering_id),
    )
    reply: dict[str, Any] = {
        "outcome": "ok",
        "state": "decided",
        "sent": sent,
        "unreachable": sorted(dict.fromkeys(unreachable)),
    }
    saved = command_outcome.save(conn, dialect, reply)
    return saved, committed, session.request_id


def set_request_intent_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    root_task_id: str,
    seen_version: int,
    text: str,
    updated_by_agent_id: str,
    now: datetime,
    command_outcome: CommandOutcome,
    load_root_and_holders: Callable[[Any], tuple[Optional[Any], Sequence[tuple[str, str]]]],
    build_intent_fact_outbox: Callable[[str, str, int, str], Optional[NewDurableOutboxEntry]],
) -> tuple[dict[str, Any], list[DurableOutboxEntry], Optional[str]]:
    """Atomically check ``seen_version`` (implicit v0 per C06), bump intent version, and broadcast ``ledger.fact``."""

    p = dialect.bind
    now_text = _iso_utc(now)
    root_row, active_holders = load_root_and_holders(conn)
    command_outcome.raise_if_stored(conn, dialect)
    if root_row is None:
        raise IntentSetRefused("not_found", f"Request root task {root_task_id!r} was not found.")
    if root_row.is_terminal or root_row.stop_requested:
        raise IntentSetRefused("request_closed", f"Request {root_task_id!r} is already closed.")

    current = select_request_intent(conn, dialect, team_id, root_task_id, for_update=True)
    current_version = current.version if current is not None else 0
    if int(seen_version) != current_version:
        raise IntentSetRefused(
            "changed_since_read",
            f"Request intent is at version {current_version}, not {seen_version}.",
            current_version=current_version,
        )

    normalized_text = normalize_intent_text(text)
    if not normalized_text:
        raise IntentSetRefused("not_own_request", "Intent text must be non-empty.")

    new_version = current_version + 1
    if current is None:
        conn.execute(
            f"""INSERT INTO {TEAM_REQUEST_INTENTS_TABLE} ({_INTENT_COLUMNS})
                VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})""",
            (
                team_id,
                root_task_id,
                root_row.request_id,
                root_row.person_ref,
                new_version,
                normalized_text,
                updated_by_agent_id,
                now_text,
            ),
        )
    else:
        conn.execute(
            f"""UPDATE {TEAM_REQUEST_INTENTS_TABLE}
                SET version = {p},
                    text = {p},
                    updated_by_agent_id = {p},
                    updated_at = {p}
                WHERE team_id = {p} AND root_task_id = {p}""",
            (new_version, normalized_text, updated_by_agent_id, now_text, team_id, root_task_id),
        )

    committed: list[DurableOutboxEntry] = []
    notified_pairs: set[tuple[str, str]] = set()
    recipients: list[tuple[str, str]] = []
    lead_holder = getattr(root_row, "holder_agent_id", None) or updated_by_agent_id
    if lead_holder:
        recipients.append((str(lead_holder), root_task_id))
    for holder_id, task_id in active_holders:
        if holder_id and task_id:
            recipients.append((str(holder_id), str(task_id)))

    for recipient_agent_id, target_task_id in recipients:
        pair = (recipient_agent_id, target_task_id)
        if pair in notified_pairs:
            continue
        notified_pairs.add(pair)
        fact_spec = build_intent_fact_outbox(recipient_agent_id, target_task_id, new_version, normalized_text)
        if fact_spec is not None:
            committed.append(insert_outbox_entry_in_tx(conn, dialect, fact_spec))

    reply: dict[str, Any] = {"outcome": "ok", "version": new_version}
    saved = command_outcome.save(conn, dialect, reply)
    return saved, committed, root_row.request_id


__all__ = [
    "ACTIVE_HOLD_SESSION_STATES",
    "INTENT_TEXT_MAX_CHARS",
    "IntentSetRefused",
    "RequestIntentRecord",
    "STEERING_STATE_COLLECTING",
    "STEERING_STATE_DECIDED",
    "STEERING_STATE_PASSED_ON",
    "STEERING_STATE_TIMED_OUT",
    "STEERING_STATE_WITH_LEAD",
    "SteeringAccountIngestResult",
    "SteeringDecisionDispatch",
    "SteeringDecisionRefused",
    "SteeringExpiryBatch",
    "SteeringSessionPlan",
    "SteeringSessionRecord",
    "SteeringTargetInsert",
    "SteeringTargetRecord",
    "TARGET_MODE_DIRECT_DECISION_AHEAD",
    "TARGET_MODE_HELD",
    "TARGET_MODE_UNREACHABLE",
    "TEAM_REQUEST_INTENTS_TABLE",
    "TEAM_STEERING_SESSIONS_TABLE",
    "TEAM_STEERING_TARGETS_TABLE",
    "TERMINAL_STEERING_SESSION_STATES",
    "decide_steering_session_in_tx",
    "delete_person_steering_state_in_tx",
    "ensure_team_steering_schema",
    "expire_due_steering_holds_in_tx",
    "extend_steering_hold_in_tx",
    "insert_steering_session_in_tx",
    "normalize_intent_text",
    "purge_expired_steering_state_in_tx",
    "record_steering_account_in_tx",
    "record_steering_seen_in_tx",
    "select_active_hold_roots",
    "select_all_request_intent_versions",
    "select_latest_steering_session_for_root",
    "select_next_steering_deadlines",
    "select_open_steering_sessions_for_root",
    "select_request_intent",
    "select_steering_session",
    "select_steering_targets",
    "set_request_intent_in_tx",
    "trigger_due_account_waits_in_tx",
]
