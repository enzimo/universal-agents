"""Team-services authoritative task custody store (``team_services_task_custody``).

Step 7a moves task custody onto ``team_services`` across SQLite (``BEGIN IMMEDIATE``)
and PostgreSQL (``SELECT ... FOR UPDATE``):

- Every ``task.request`` copy on ``work.team`` creates (or re-queues after handback)
  a custody row holding the task's routing target, requester, ``copy_expires_at``, and
  verified ``AuthorityToken`` JSON (required by Decision 43 for pool tasks whose primary
  frame carries no token).
- Racing ``task.claimed`` frames serialize on the task's row inside the same database
  transaction as replay admission (``protocol1_replay_ledger``) and outbound frame
  persistence (``protocol1_durable_outbox``), guaranteeing exactly one confirmed winner
  and ensuring no crash can commit a claim while losing its ``custody.confirmed`` or
  ``custody.moved`` reply.
- Every state change that affects ``UA1_TEAM_VIEW_<team>`` bumps ``team_view_sequence``
  and sets ``team_view_dirty = 1`` inside the SQL transaction; after the signed KV write
  or delete succeeds, compare-and-set clears ``team_view_dirty = 0`` so transient KV
  errors self-heal on upkeep or startup reconciliation.
- ``delivery.refused`` frames on ``work.team`` for ``task.request`` (``reason="edge_not_allowed"``)
  close open (``queued`` or ``claimed``) custody rows to ``rejected`` when sent by an eligible target
  or current holder (including gone-lead takeover and top-level agent-sent redispatch refusals), and
  atomically enqueue a failed ``task.result`` to ``work.edge.<edge>`` when ``requester_target == "edge"``.
  Early refusals arriving before the ``task.request`` copy commits are stored in
  ``team_services_early_refusals`` and applied atomically when the matching copy arrives.
- Forward migration from legacy ``runtime_task_custody`` runs idempotently during schema
  setup (``INSERT ... ON CONFLICT (team_id, task_id) DO NOTHING``) so 0.9 upgrades keep
  active holders visible to holder checks and ``RuntimeStateRepository.get_task_custody``.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Literal, Mapping, Optional, Sequence

from storage.config import StorageSettings
from storage.operation_outcomes import (
    CommandOutcome,
    StoredOutcome,
    ensure_outcome_table,
    purge_expired,
    save_outcome,
    stored_outcome,
)
from storage.postgres_connection import connect_postgres, ensure_storage_parent_dir
from storage.protocol1_durable_repository import (
    DurableOutboxEntry,
    NewDurableOutboxEntry,
    ensure_outbox_table,
    insert_outbox_entry_in_tx,
)
from storage.protocol1_replay_ledger import (
    ReplayAdmission,
    ReplayStatus,
    ensure_replay_ledger_table,
    lookup_replay,
    record_replay,
)
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite
from storage.table_columns import ensure_column
from storage.team_late_work_sql import (
    DEFAULT_FORMER_HOLDER_RETENTION_DAYS,
    DEFAULT_LATE_WORK_RETENTION_DAYS,
    FormerHolderRecord,
    LATE_WORK_STATUS_ADOPTED,
    LATE_WORK_STATUS_EXPIRED,
    LATE_WORK_STATUS_PENDING,
    LATE_WORK_STATUS_REJECTED,
    LateWorkRecord,
    TEAM_FORMER_HOLDERS_TABLE,
    TEAM_LATE_WORK_TABLE,
    ensure_team_late_work_schema,
    former_holder_lost_reason_in_tx,
    former_holder_match_in_tx,
    insert_late_work_in_tx,
    is_former_holder_in_tx,
    list_former_holders_in_tx,
    list_late_work_for_task_in_tx,
    mark_late_work_status_in_tx,
    purge_expired_former_holders_in_tx,
    purge_expired_late_work_rows_in_tx,
    record_former_holder_in_tx,
    select_late_work_in_tx,
)
from storage.team_steering_sql import (
    IntentSetRefused,
    RequestIntentRecord,
    SteeringAccountIngestResult,
    SteeringDecisionDispatch,
    SteeringDecisionRefused,
    SteeringExpiryBatch,
    SteeringSessionPlan,
    SteeringSessionRecord,
    SteeringTargetRecord,
    TEAM_REQUEST_INTENTS_TABLE,
    TEAM_STEERING_SESSIONS_TABLE,
    TEAM_STEERING_TARGETS_TABLE,
    decide_steering_session_in_tx,
    delete_person_steering_state_in_tx,
    ensure_team_steering_schema,
    expire_due_steering_holds_in_tx,
    extend_steering_hold_in_tx,
    insert_steering_session_in_tx,
    purge_expired_steering_state_in_tx,
    record_steering_account_in_tx,
    record_steering_seen_in_tx,
    select_active_hold_roots,
    select_all_request_intent_versions,
    select_latest_steering_session_for_root,
    select_next_steering_deadlines,
    select_open_steering_sessions_for_root,
    select_request_intent,
    select_steering_session,
    select_steering_targets,
    set_request_intent_in_tx,
    trigger_due_account_waits_in_tx,
)

_LOGGER = logging.getLogger(__name__)

TEAM_CUSTODY_TABLE = "team_services_task_custody"
TEAM_EARLY_STOPS_TABLE = "team_services_early_stops"
TEAM_EARLY_REFUSALS_TABLE = "team_services_early_refusals"
# A person's guidance that ``tasks.steer`` accepted and sent to the task's holder (Step 8 A3, C03):
# kept so a holder's ``delivery.refused`` for that ``task.steer`` turns into one notice for the
# person, with an excerpt of the guidance, instead of the guidance disappearing silently.
TEAM_PERSON_STEERS_TABLE = "team_services_person_steers"
TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE = "team_services_pending_access_withdrawals"
# Longer than a ``task.steer`` frame lives (registry ``expiry_seconds``: 7 days), so a refusal
# that arrives late still finds its record; older records are deleted when a new one is stored.
PERSON_STEER_RETENTION = timedelta(days=8)
LEGACY_CUSTODY_TABLE = "runtime_task_custody"
LEGACY_MIGRATION_REQUESTER = "legacy_migration"
SCHEDULE_OCCURRENCE_REQUESTER = "schedule_occurrence"
# Match the longest task.request frame lifetime (7 days; parity with
# custom_messages.wire.kinds.KINDS["task.request"].expiry_seconds is verified in
# tests/test_step7b_fix1_regressions.py so importing this module does not load wire models)
# so a delayed outbox retry never outlives its early-stop tombstone (F8 / C59).
EARLY_STOP_TTL_SECONDS = 7 * 24 * 60 * 60

STATE_QUEUED = "queued"
STATE_CLAIMED = "claimed"
STATE_HANDED_BACK = "handed_back"
STATE_COMPLETED = "completed"
STATE_PARTIAL = "partial"
STATE_FAILED = "failed"
STATE_CANCELLED = "cancelled"
STATE_REJECTED = "rejected"
STATE_EXPIRED_UNSENT = "expired_unsent"
STATE_WITHDRAWN = "withdrawn"

OPEN_CUSTODY_STATES = frozenset({STATE_QUEUED, STATE_CLAIMED, STATE_HANDED_BACK})
TERMINAL_CUSTODY_STATES = frozenset(
    {
        STATE_COMPLETED,
        STATE_PARTIAL,
        STATE_FAILED,
        STATE_CANCELLED,
        STATE_REJECTED,
        STATE_EXPIRED_UNSENT,
        STATE_WITHDRAWN,
    }
)
# Align terminal edge-bound team-view retention with UA1_EDGE_WORK_<team> (7 days);
# gateway delivery.receipt still deletes the entry immediately on receipt.
EDGE_TERMINAL_VIEW_TTL_SECONDS = 7 * 24 * 60 * 60


class CustodyRequestRefused(RuntimeError):
    """Raised when a ``task.request`` copy on ``work.team`` violates re-queue/authority invariants."""

    def __init__(self, code: CustodyRefusalCode, reason: str) -> None:
        super().__init__(reason)
        self.code: CustodyRefusalCode = code
        self.reason = reason


class CustodyDecideRefused(RuntimeError):
    """Raised inside ``decide_custody_reassign`` when a ``custody.decide`` command must be refused."""

    def __init__(
        self,
        outcome: str,
        message: str,
        *,
        current_custody_token: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.outcome = outcome
        self.message = message
        self.current_custody_token = current_custody_token


class CustodySequenceChanged(RuntimeError):
    """Raised when ``custody_sequence`` changed concurrently under ``FOR UPDATE`` (e.g. same-holder re-claim)."""

    def __init__(self, current_custody_sequence: int) -> None:
        super().__init__(f"custody_sequence changed concurrently to {current_custody_sequence}")
        self.current_custody_sequence = current_custody_sequence


class RequestControlRefused(RuntimeError):
    """Raised when ``requests.pause`` or ``requests.resume`` cannot transition the target root (A4)."""

    def __init__(self, outcome: str, message: str) -> None:
        super().__init__(message)
        self.outcome = outcome
        self.message = message


StopAuthorizationMode = Literal["work_team_copy", "team_services_command"]

StopAction = Literal[
    "withdrawn",
    "forwarded_to_holder",
    "early_stop_recorded",
    "already_terminal",
    "not_found",
    "noop_team_services",
    "duplicate",
    "conflict",
    "refused",
]

ClaimDecision = Literal[
    "confirmed",
    "already_holder",
    "claimed_elsewhere",
    "withdrawn",
    "missing",
    "invalid_claimant",
    "duplicate",
    "conflict",
]

CustodyRefusalCode = Literal[
    "edge_not_allowed",
    "not_holder",
    "stale_custody",
    "task_unknown",
    "task_closed",
]

_PROGRESS_FOR_OUTCOME: Mapping[str, str] = {
    "completed": "completed",
    "partial": "partial",
    "failed": "failed",
    "cancelled": "cancelled",
    "rejected": "abandoned",
    "paused": "paused",
}

_PROGRESS_FOR_TASK_PROGRESS: Mapping[str, str] = {
    "working": "in_progress",
    "waiting": "waiting",
    "blocked": "waiting",
    "holding": "paused",
}

_SELECT_COLUMNS = """
    team_id,
    task_id,
    root_task_id,
    parent_task_id,
    request_id,
    task_number,
    origin,
    requester_id,
    requester_target,
    target_kind,
    target_id,
    dispatch_message_id,
    state,
    progress_state,
    holder_agent_id,
    holder_runtime_id,
    holder_agent_type,
    holder_session_id,
    prior_holder_agent_id,
    last_handback_id,
    stop_requested_at,
    stopped_by_stop_id,
    custody_token,
    custody_sequence,
    custody_window_json,
    authority_token_json,
    person_ref,
    schedule_id,
    objective_id,
    delivery_ref,
    conversation_id,
    team_view_sequence,
    team_view_dirty,
    team_view_delete_after,
    copy_expires_at,
    created_at,
    claimed_at,
    updated_at,
    ended_at,
    request_paused,
    request_paused_at,
    request_pause_reason,
    decisions_ahead_json,
    decision_ahead_forwarded_at,
    from_checkpoint_json,
    access_list_sequence,
    last_access_list_digest
"""


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _iso_utc(moment: datetime) -> str:
    return _utc(moment).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _opt_iso(moment: Optional[datetime]) -> Optional[str]:
    return None if moment is None else _iso_utc(moment)


def _parse_utc(raw: str) -> datetime:
    return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).astimezone(timezone.utc)


def _opt_parse_utc(raw: Any) -> Optional[datetime]:
    return None if raw is None else _parse_utc(str(raw))


def _json_dumps(value: Optional[Mapping[str, Any]]) -> Optional[str]:
    if value is None:
        return None
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class TeamTaskCustodyRecord:
    """One authoritative custody row in ``team_services_task_custody``."""

    team_id: str
    task_id: str
    root_task_id: str
    parent_task_id: Optional[str]
    request_id: str
    task_number: int
    origin: str
    requester_id: str
    requester_target: str
    target_kind: str
    target_id: str
    dispatch_message_id: str
    state: str
    progress_state: str
    holder_agent_id: Optional[str]
    holder_runtime_id: Optional[str]
    holder_agent_type: Optional[str]
    prior_holder_agent_id: Optional[str]
    custody_token: int
    custody_sequence: int
    custody_window_json: Optional[str]
    authority_token_json: Optional[str]
    person_ref: Optional[str]
    schedule_id: Optional[str]
    objective_id: Optional[str]
    delivery_ref: Optional[str]
    conversation_id: Optional[str]
    team_view_sequence: int
    team_view_dirty: bool
    team_view_delete_after: Optional[datetime]
    copy_expires_at: Optional[datetime]
    created_at: datetime
    claimed_at: Optional[datetime]
    updated_at: datetime
    ended_at: Optional[datetime]
    last_handback_id: Optional[str] = None
    holder_session_id: Optional[str] = None
    stop_requested_at: Optional[datetime] = None
    stopped_by_stop_id: Optional[str] = None
    request_paused: bool = False
    request_paused_at: Optional[datetime] = None
    request_pause_reason: Optional[str] = None
    decisions_ahead_json: Optional[str] = None
    decision_ahead_forwarded_at: Optional[datetime] = None
    from_checkpoint_json: Optional[str] = None
    access_list_sequence: int = 0
    last_access_list_digest: Optional[str] = None

    @property
    def from_checkpoint(self) -> Optional[dict[str, Any]]:
        if not self.from_checkpoint_json:
            return None
        try:
            loaded = json.loads(self.from_checkpoint_json)
            return dict(loaded) if isinstance(loaded, Mapping) else None
        except (ValueError, TypeError):
            return None

    @property
    def decision_ahead_result_forwarded(self) -> bool:
        """True iff team_services atomically enqueued a forward_result_to_person frame for this task/root (F3)."""
        return self.decision_ahead_forwarded_at is not None

    @property
    def decisions_ahead(self) -> tuple[dict[str, Any], ...]:
        if not self.decisions_ahead_json:
            return ()
        try:
            loaded = json.loads(self.decisions_ahead_json)
            if isinstance(loaded, list):
                return tuple(dict(item) for item in loaded if isinstance(item, Mapping))
        except (ValueError, TypeError):
            pass
        return ()

    @property
    def stop_requested(self) -> bool:
        return self.stop_requested_at is not None

    @property
    def custody_window(self) -> Optional[dict[str, Any]]:
        if not self.custody_window_json:
            return None
        loaded = json.loads(self.custody_window_json)
        return dict(loaded) if isinstance(loaded, Mapping) else None

    @property
    def authority_token(self) -> Optional[dict[str, Any]]:
        if not self.authority_token_json:
            return None
        loaded = json.loads(self.authority_token_json)
        return dict(loaded) if isinstance(loaded, Mapping) else None

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_CUSTODY_STATES

    @property
    def is_open(self) -> bool:
        return self.state in OPEN_CUSTODY_STATES

    def should_delete_team_view(self, now: datetime) -> bool:
        """Whether this row's ``UA1_TEAM_VIEW_<team>`` entry should be deleted at ``now``."""

        if is_untransferred_legacy_migration(self):
            return True
        if self.state in (STATE_EXPIRED_UNSENT, STATE_WITHDRAWN):
            return True
        if not self.is_terminal:
            return False
        if self.requester_target != "edge":
            return True
        if self.team_view_delete_after is None:
            return True
        return self.team_view_delete_after <= _utc(now)


def is_untransferred_legacy_migration(row: TeamTaskCustodyRecord) -> bool:
    """True only for pre-0.10 migrated rows that have never been taken over in 0.10 (F18 / C58)."""

    return (
        row.requester_id == LEGACY_MIGRATION_REQUESTER
        and int(row.custody_token) == 1
        and row.holder_runtime_id is None
        and row.holder_session_id is None
    )


@dataclass(frozen=True)
class NewTaskCustodyRequest:
    """Data extracted from a verified ``task.request`` copy on ``work.team``."""

    team_id: str
    task_id: str
    root_task_id: str
    parent_task_id: Optional[str]
    request_id: str
    task_number: int
    origin: str
    requester_id: str
    requester_target: str
    target_kind: str
    target_id: str
    dispatch_message_id: str
    authority_token: Optional[Mapping[str, Any]]
    person_ref: Optional[str]
    schedule_id: Optional[str]
    objective_id: Optional[str]
    copy_expires_at: Optional[datetime]
    now: datetime
    delivery_ref: Optional[str] = None
    conversation_id: Optional[str] = None
    sender_roles: frozenset[str] = frozenset()
    sender_agent_id: Optional[str] = None
    sender_session_role: Optional[str] = None
    authority_issuer_roles: frozenset[str] = frozenset()
    authority_bound_type: Optional[str] = None
    has_reassignment: bool = False
    reassignment_prior_holder: Optional[str] = None
    reassignment_handback_id: Optional[str] = None
    decisions_ahead_json: Optional[str] = None


@dataclass(frozen=True)
class ScheduleOccurrenceHandbackSeed:
    """Seed metadata for a locally-claimed scheduled worker run handed back without a prior ``task.request`` copy (C02)."""

    schedule_id: str
    origin: str
    target_id: str
    person_ref: Optional[str]
    created_at: datetime


@dataclass(frozen=True)
class CustodyClaimOutcome:
    """Result of atomically resolving one ``task.claimed`` frame on ``team_services``."""

    decision: ClaimDecision
    record: Optional[TeamTaskCustodyRecord]
    outbox_entry: Optional[DurableOutboxEntry]
    replay_status: ReplayStatus
    reason: str = ""
    extra_outbox_entries: tuple[DurableOutboxEntry, ...] = ()


@dataclass(frozen=True)
class CustodyTransitionResult:
    """Result of atomically applying a holder-checked custody transition."""

    applied: bool
    record: Optional[TeamTaskCustodyRecord]
    outbox_entry: Optional[DurableOutboxEntry]
    replay_status: ReplayStatus
    refusal_code: Optional[CustodyRefusalCode] = None
    refusal_reason: str = ""
    extra_records: tuple[TeamTaskCustodyRecord, ...] = ()
    extra_outbox_entries: tuple[DurableOutboxEntry, ...] = ()
    steering_account_result: Optional[SteeringAccountIngestResult] = None
    late_work_recorded: Optional[LateWorkRecord] = None


@dataclass(frozen=True)
class CustodyStopResult:
    """Result of atomically applying a ``task.stop`` copy on ``work.team``."""

    action: StopAction
    record: Optional[TeamTaskCustodyRecord]
    outbox_entry: Optional[DurableOutboxEntry]
    replay_status: ReplayStatus
    refusal_code: Optional[CustodyRefusalCode] = None
    refusal_reason: str = ""


@dataclass(frozen=True)
class CustodyDecideResult:
    """Result of atomically applying a ``custody.decide`` reassignment on ``svc.team``."""

    reply: dict[str, Any]
    record: TeamTaskCustodyRecord
    outbox_entries: tuple[DurableOutboxEntry, ...]


def _row_to_record(row: Any) -> TeamTaskCustodyRecord:
    return TeamTaskCustodyRecord(
        team_id=str(row["team_id"]),
        task_id=str(row["task_id"]),
        root_task_id=str(row["root_task_id"]),
        parent_task_id=None if row["parent_task_id"] is None else str(row["parent_task_id"]),
        request_id=str(row["request_id"]),
        task_number=int(row["task_number"]),
        origin=str(row["origin"]),
        requester_id=str(row["requester_id"]),
        requester_target=str(row["requester_target"]),
        target_kind=str(row["target_kind"]),
        target_id=str(row["target_id"]),
        dispatch_message_id=str(row["dispatch_message_id"]),
        state=str(row["state"]),
        progress_state=str(row["progress_state"]),
        holder_agent_id=None if row["holder_agent_id"] is None else str(row["holder_agent_id"]),
        holder_runtime_id=None if row["holder_runtime_id"] is None else str(row["holder_runtime_id"]),
        holder_agent_type=None if row["holder_agent_type"] is None else str(row["holder_agent_type"]),
        prior_holder_agent_id=(
            None if row["prior_holder_agent_id"] is None else str(row["prior_holder_agent_id"])
        ),
        custody_token=int(row["custody_token"]),
        custody_sequence=int(row["custody_sequence"]),
        custody_window_json=(
            None if row["custody_window_json"] is None else str(row["custody_window_json"])
        ),
        authority_token_json=(
            None if row["authority_token_json"] is None else str(row["authority_token_json"])
        ),
        person_ref=None if row["person_ref"] is None else str(row["person_ref"]),
        schedule_id=None if row["schedule_id"] is None else str(row["schedule_id"]),
        objective_id=None if row["objective_id"] is None else str(row["objective_id"]),
        delivery_ref=None if row["delivery_ref"] is None else str(row["delivery_ref"]),
        conversation_id=None if row["conversation_id"] is None else str(row["conversation_id"]),
        team_view_sequence=int(row["team_view_sequence"]),
        team_view_dirty=bool(int(row["team_view_dirty"] or 0)),
        team_view_delete_after=_opt_parse_utc(row["team_view_delete_after"]),
        copy_expires_at=_opt_parse_utc(row["copy_expires_at"]),
        created_at=_parse_utc(row["created_at"]),
        claimed_at=_opt_parse_utc(row["claimed_at"]),
        updated_at=_parse_utc(row["updated_at"]),
        ended_at=_opt_parse_utc(row["ended_at"]),
        last_handback_id=None if row["last_handback_id"] is None else str(row["last_handback_id"]),
        holder_session_id=None if row["holder_session_id"] is None else str(row["holder_session_id"]),
        stop_requested_at=_opt_parse_utc(row["stop_requested_at"]),
        stopped_by_stop_id=None if row["stopped_by_stop_id"] is None else str(row["stopped_by_stop_id"]),
        request_paused=bool(int(row["request_paused"] or 0)),
        request_paused_at=_opt_parse_utc(row["request_paused_at"]),
        request_pause_reason=(
            None if row["request_pause_reason"] is None else str(row["request_pause_reason"])
        ),
        decisions_ahead_json=(
            None if row["decisions_ahead_json"] is None else str(row["decisions_ahead_json"])
        ),
        decision_ahead_forwarded_at=_opt_parse_utc(row["decision_ahead_forwarded_at"]),
        from_checkpoint_json=(
            None if row["from_checkpoint_json"] is None else str(row["from_checkpoint_json"])
        ),
        access_list_sequence=int(row["access_list_sequence"] or 0),
        last_access_list_digest=(
            None if row["last_access_list_digest"] is None else str(row["last_access_list_digest"])
        ),
    )


def _legacy_table_exists(conn: Any, dialect: SqlDialect) -> bool:
    if dialect == POSTGRES:
        row = conn.execute("SELECT to_regclass(%s)", (LEGACY_CUSTODY_TABLE,)).fetchone()
        return row is not None and row[0] is not None
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (LEGACY_CUSTODY_TABLE,),
    ).fetchone()
    return row is not None


def migrate_legacy_runtime_custody(conn: Any, dialect: SqlDialect) -> int:
    """Idempotently copy existing ``runtime_task_custody`` rows into ``team_services_task_custody``.

    Safe to re-run on every start (``ON CONFLICT (team_id, task_id) DO NOTHING``) without
    mutating already-tracked protocol 1 custody rows. When a 0.9 row has a NULL or blank
    ``holder_named_agent_type``, backfills it from ``active_task_runtime.owner_named_agent_type``
    when that table exists so worker self-takeover can verify the agent type.
    """

    if not _legacy_table_exists(conn, dialect):
        return 0
    has_active_runtime = TeamCustodyRepository._has_table(conn, dialect, "active_task_runtime")
    holder_type_expr = (
        """COALESCE(
                NULLIF(TRIM(rtc.holder_named_agent_type), ''),
                (SELECT NULLIF(TRIM(atr.owner_named_agent_type), '')
                   FROM active_task_runtime atr
                  WHERE atr.owner_agent_id = rtc.holder_agent_id
                  LIMIT 1)
            )"""
        if has_active_runtime
        else "NULLIF(TRIM(rtc.holder_named_agent_type), '')"
    )
    cursor = conn.execute(
        f"""INSERT INTO {TEAM_CUSTODY_TABLE} (
                team_id,
                task_id,
                root_task_id,
                parent_task_id,
                request_id,
                task_number,
                origin,
                requester_id,
                requester_target,
                target_kind,
                target_id,
                dispatch_message_id,
                state,
                progress_state,
                holder_agent_id,
                holder_runtime_id,
                holder_agent_type,
                prior_holder_agent_id,
                custody_token,
                custody_sequence,
                custody_window_json,
                authority_token_json,
                person_ref,
                schedule_id,
                objective_id,
                delivery_ref,
                conversation_id,
                team_view_sequence,
                team_view_dirty,
                team_view_delete_after,
                copy_expires_at,
                created_at,
                claimed_at,
                updated_at,
                ended_at
            )
            SELECT
                rtc.team_id,
                rtc.task_id,
                rtc.task_id,
                NULL,
                rtc.task_id,
                1,
                'person_request',
                '{LEGACY_MIGRATION_REQUESTER}',
                'edge',
                'agent',
                rtc.holder_agent_id,
                'legacy_' || rtc.task_id,
                '{STATE_CLAIMED}',
                'in_progress',
                rtc.holder_agent_id,
                NULL,
                {holder_type_expr},
                NULL,
                1,
                1,
                '{{"renewed_by":"host_record","seconds":300}}',
                NULL,
                NULL,
                NULL,
                NULL,
                NULL,
                NULL,
                0,
                0,
                NULL,
                NULL,
                rtc.claimed_at,
                rtc.claimed_at,
                rtc.claimed_at,
                NULL
            FROM {LEGACY_CUSTODY_TABLE} rtc
            WHERE 1=1
            ON CONFLICT (team_id, task_id) DO NOTHING"""
    )
    migrated = int(cursor.rowcount or 0)
    if migrated > 0:
        _LOGGER.info(
            "Migrated legacy runtime_task_custody rows into team_services_task_custody. "
            "event=team_custody_legacy_migrated count=%d",
            migrated,
        )
    return migrated


def migrate_and_drop_legacy_runtime_custody(conn: Any, dialect: SqlDialect) -> tuple[int, bool]:
    """Idempotently migrate remaining ``runtime_task_custody`` rows and drop the retired table (Step 7b, A4).

    Returns ``(migrated_rows, table_dropped)``. Safe to call repeatedly across SQLite and PostgreSQL
    even after ``runtime_task_custody`` has already been dropped.
    """

    if not _legacy_table_exists(conn, dialect):
        return 0, False
    migrated = migrate_legacy_runtime_custody(conn, dialect)
    conn.execute(f"DROP INDEX IF EXISTS idx_{LEGACY_CUSTODY_TABLE}_holder")
    conn.execute(f"DROP TABLE IF EXISTS {LEGACY_CUSTODY_TABLE}")
    _LOGGER.info(
        "Retired and dropped legacy runtime_task_custody table after migrating remaining rows. "
        "event=team_custody_legacy_table_dropped migrated=%d",
        migrated,
    )
    return migrated, True


def ensure_team_custody_schema(conn: Any, dialect: SqlDialect) -> None:
    """Create ``team_services_task_custody`` and indexes on ``conn`` and retire ``runtime_task_custody``."""

    begin_schema_setup(conn, __name__)
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {TEAM_CUSTODY_TABLE} (
            team_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            root_task_id TEXT NOT NULL,
            parent_task_id TEXT,
            request_id TEXT NOT NULL,
            task_number INTEGER NOT NULL DEFAULT 1,
            origin TEXT NOT NULL,
            requester_id TEXT NOT NULL,
            requester_target TEXT NOT NULL,
            target_kind TEXT NOT NULL,
            target_id TEXT NOT NULL,
            dispatch_message_id TEXT NOT NULL,
            state TEXT NOT NULL,
            progress_state TEXT NOT NULL DEFAULT 'not_started',
            holder_agent_id TEXT,
            holder_runtime_id TEXT,
            holder_agent_type TEXT,
            holder_session_id TEXT,
            prior_holder_agent_id TEXT,
            last_handback_id TEXT,
            stop_requested_at TEXT,
            stopped_by_stop_id TEXT,
            custody_token INTEGER NOT NULL DEFAULT 0,
            custody_sequence INTEGER NOT NULL DEFAULT 0,
            custody_window_json TEXT,
            authority_token_json TEXT,
            person_ref TEXT,
            schedule_id TEXT,
            objective_id TEXT,
            delivery_ref TEXT,
            conversation_id TEXT,
            team_view_sequence INTEGER NOT NULL DEFAULT 0,
            team_view_dirty INTEGER NOT NULL DEFAULT 0,
            team_view_delete_after TEXT,
            copy_expires_at TEXT,
            created_at TEXT NOT NULL,
            claimed_at TEXT,
            updated_at TEXT NOT NULL,
            ended_at TEXT,
            request_paused INTEGER NOT NULL DEFAULT 0,
            request_paused_at TEXT,
            request_pause_reason TEXT,
            decisions_ahead_json TEXT,
            decision_ahead_forwarded_at TEXT,
            from_checkpoint_json TEXT,
            access_list_sequence INTEGER NOT NULL DEFAULT 0,
            last_access_list_digest TEXT,
            PRIMARY KEY (team_id, task_id)
        )"""
    )
    ensure_column(conn, TEAM_CUSTODY_TABLE, "last_handback_id", "TEXT")
    ensure_column(conn, TEAM_CUSTODY_TABLE, "holder_session_id", "TEXT")
    ensure_column(conn, TEAM_CUSTODY_TABLE, "stop_requested_at", "TEXT")
    ensure_column(conn, TEAM_CUSTODY_TABLE, "stopped_by_stop_id", "TEXT")
    ensure_column(conn, TEAM_CUSTODY_TABLE, "request_paused", "INTEGER NOT NULL DEFAULT 0")
    ensure_column(conn, TEAM_CUSTODY_TABLE, "request_paused_at", "TEXT")
    ensure_column(conn, TEAM_CUSTODY_TABLE, "request_pause_reason", "TEXT")
    ensure_column(conn, TEAM_CUSTODY_TABLE, "decisions_ahead_json", "TEXT")
    ensure_column(conn, TEAM_CUSTODY_TABLE, "decision_ahead_forwarded_at", "TEXT")
    ensure_column(conn, TEAM_CUSTODY_TABLE, "from_checkpoint_json", "TEXT")
    ensure_column(conn, TEAM_CUSTODY_TABLE, "access_list_sequence", "INTEGER NOT NULL DEFAULT 0")
    ensure_column(conn, TEAM_CUSTODY_TABLE, "last_access_list_digest", "TEXT")
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_CUSTODY_TABLE}_holder "
        f"ON {TEAM_CUSTODY_TABLE}(team_id, holder_agent_id)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_CUSTODY_TABLE}_root "
        f"ON {TEAM_CUSTODY_TABLE}(team_id, root_task_id)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_CUSTODY_TABLE}_expiry "
        f"ON {TEAM_CUSTODY_TABLE}(team_id, state, copy_expires_at)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_CUSTODY_TABLE}_dirty "
        f"ON {TEAM_CUSTODY_TABLE}(team_id, team_view_dirty)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_CUSTODY_TABLE}_person "
        f"ON {TEAM_CUSTODY_TABLE}(team_id, person_ref)"
    )
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE} (
            team_id TEXT NOT NULL,
            access_request_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            lead_agent_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (team_id, access_request_id)
        )"""
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE}_task "
        f"ON {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE}(team_id, task_id)"
    )
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {TEAM_EARLY_STOPS_TABLE} (
            team_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            sender_key TEXT NOT NULL,
            sender_agent_id TEXT,
            sender_is_lead INTEGER NOT NULL DEFAULT 0,
            stopped_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            PRIMARY KEY (team_id, task_id, sender_key)
        )"""
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_EARLY_STOPS_TABLE}_expiry "
        f"ON {TEAM_EARLY_STOPS_TABLE}(team_id, expires_at)"
    )
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {TEAM_EARLY_REFUSALS_TABLE} (
            team_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            sender_agent_id TEXT NOT NULL,
            sender_roles_json TEXT NOT NULL,
            sender_agent_types_json TEXT NOT NULL,
            sender_agent_type TEXT,
            sender_session_role TEXT,
            reason TEXT NOT NULL,
            refused_message_id TEXT NOT NULL,
            refused_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            PRIMARY KEY (team_id, task_id, sender_agent_id, refused_message_id)
        )"""
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_EARLY_REFUSALS_TABLE}_expiry "
        f"ON {TEAM_EARLY_REFUSALS_TABLE}(team_id, expires_at)"
    )
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {TEAM_PERSON_STEERS_TABLE} (
            team_id TEXT NOT NULL,
            steer_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            person_ref TEXT,
            holder_agent_id TEXT NOT NULL,
            text_excerpt TEXT NOT NULL,
            accepted_at TEXT NOT NULL,
            refusal_notice_at TEXT,
            PRIMARY KEY (team_id, steer_id)
        )"""
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_PERSON_STEERS_TABLE}_message "
        f"ON {TEAM_PERSON_STEERS_TABLE}(team_id, message_id)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_PERSON_STEERS_TABLE}_person "
        f"ON {TEAM_PERSON_STEERS_TABLE}(team_id, person_ref)"
    )
    ensure_team_steering_schema(conn, dialect)
    ensure_team_late_work_schema(conn, dialect)
    migrate_and_drop_legacy_runtime_custody(conn, dialect)


def _claimant_matches_target(
    row: TeamTaskCustodyRecord,
    *,
    claimant_agent_id: str,
    claimant_agent_type: Optional[str],
    claimant_roles: frozenset[str],
    claimant_agent_types: frozenset[str],
    claimant_session_role: Optional[str],
) -> bool:
    """Claims rule 2: claimant must match the addressed agent or a pool its host runs."""

    if row.target_kind == "agent":
        if claimant_agent_id == row.target_id:
            return True
        # Gone-lead takeover for edge-bound root tasks (person_request, schedule_run, system_work):
        # a replacement lead session on lead_host may claim.
        return (
            row.parent_task_id is None
            and row.requester_target == "edge"
            and claimant_session_role == "lead"
            and "lead_host" in claimant_roles
        )
    if row.target_kind == "pool":
        return (
            bool(claimant_agent_type)
            and claimant_agent_type == row.target_id
            and row.target_id in claimant_agent_types
        )
    return False


def _authorize_requeue(
    existing: TeamTaskCustodyRecord,
    req: NewTaskCustodyRequest,
    auth_json: Optional[str],
) -> Optional[str]:
    """Validate requester/role, reassignment prior-holder, and authority continuity before re-queueing (F1, A3)."""

    sender_is_ts = "team_services" in req.sender_roles and req.sender_agent_id is None
    sender_is_edge_adapter = "edge_adapter" in req.sender_roles and not (
        {"gateway", "lead_host", "team_services", "scheduler"} & req.sender_roles
    )
    if sender_is_edge_adapter:
        raise CustodyRequestRefused(
            "edge_not_allowed",
            "edge_adapter may not re-queue or retarget internal custody tasks",
        )
    if is_untransferred_legacy_migration(existing):
        # Pre-upgrade legacy rows not yet taken over in 0.10 hold no authority token and may be
        # superseded once handed back (F18 / C58).
        if (
            req.has_reassignment
            and existing.prior_holder_agent_id
            and req.reassignment_prior_holder != existing.prior_holder_agent_id
        ):
            raise CustodyRequestRefused(
                "not_holder",
                "reassignment prior_holder does not match handed-back holder",
            )
        return auth_json

    if (
        existing.state == STATE_HANDED_BACK
        and existing.prior_holder_agent_id
        and not sender_is_ts
    ):
        if not req.has_reassignment or req.reassignment_prior_holder != existing.prior_holder_agent_id:
            raise CustodyRequestRefused(
                "not_holder",
                "re-queueing a handed_back task requires body.reassignment matching prior_holder",
            )
        if (
            existing.last_handback_id
            and req.reassignment_handback_id
            and req.reassignment_handback_id != existing.last_handback_id
        ):
            raise CustodyRequestRefused(
                "not_holder",
                "re-queueing a handed_back task requires matching reassignment.handback_id",
            )

    if not sender_is_ts:
        if existing.requester_id == LEGACY_MIGRATION_REQUESTER:
            # A migrated row already taken over in 0.10 (custody_token >= 2) must satisfy the
            # reassignment/handback checks above plus gateway or verified lead session authority (C58).
            if req.sender_roles:
                lead_requeue = (
                    "lead_host" in req.sender_roles
                    and req.sender_session_role == "lead"
                    and (
                        req.requester_target == "edge"
                        or (
                            req.requester_target == "agent"
                            and bool(req.sender_agent_id)
                            and req.requester_id == req.sender_agent_id
                        )
                    )
                )
                if "gateway" not in req.sender_roles and not lead_requeue:
                    raise CustodyRequestRefused(
                        "edge_not_allowed",
                        "only a gateway host or verified lead_host may re-queue a taken-over legacy task",
                    )
            if existing.person_ref is not None and req.person_ref != existing.person_ref:
                raise CustodyRequestRefused(
                    "not_holder",
                    "re-queue person does not match existing taken-over legacy task owner",
                )
            if existing.authority_token_json is not None and auth_json is None:
                raise CustodyRequestRefused(
                    "not_holder",
                    "re-queue of a taken-over legacy task with authority requires authority continuity",
                )
            return auth_json
        if existing.requester_id == SCHEDULE_OCCURRENCE_REQUESTER and existing.requester_target == "edge":
            # C02: Locally-claimed scheduled worker run seeded on handback may be redispatched
            # to its worker pool by a verified lead_host with scheduler-signed root_task authority.
            if req.sender_roles:
                lead_seeded_pool_requeue = (
                    "lead_host" in req.sender_roles
                    and req.sender_session_role == "lead"
                    and existing.origin in {"schedule_run", "system_work"}
                    and req.origin == existing.origin
                    and req.target_kind == "pool"
                    and "scheduler" in req.authority_issuer_roles
                    and req.authority_bound_type == "root_task"
                    and (
                        req.requester_target == "edge"
                        or (
                            req.requester_target == "agent"
                            and bool(req.sender_agent_id)
                            and req.requester_id == req.sender_agent_id
                        )
                    )
                )
                if "gateway" not in req.sender_roles and not lead_seeded_pool_requeue:
                    raise CustodyRequestRefused(
                        "edge_not_allowed",
                        "only a verified lead_host redispatching a scheduled pool task may re-queue a seeded scheduled handback",
                    )
                if lead_seeded_pool_requeue and (
                    ((existing.origin == "system_work" or existing.person_ref is not None) and req.person_ref != existing.person_ref)
                    or req.root_task_id != existing.root_task_id
                    or (existing.schedule_id is not None and req.schedule_id != existing.schedule_id)
                ):
                    raise CustodyRequestRefused(
                        "not_holder",
                        "scheduled pool re-queue authority does not match seeded occurrence person, root_task_id, or schedule_id",
                    )
            return auth_json

        if existing.requester_target == "edge":
            if req.requester_target != "edge" or req.requester_id != existing.requester_id:
                raise CustodyRequestRefused(
                    "not_holder",
                    "only the original edge requester may re-queue an edge-bound task",
                )
            if req.sender_roles:
                lead_scheduled_pool_requeue = (
                    "lead_host" in req.sender_roles
                    and req.sender_session_role == "lead"
                    and existing.origin in {"schedule_run", "system_work"}
                    and existing.target_kind == "pool"
                    and req.origin == existing.origin
                    and req.target_kind == "pool"
                    and "scheduler" in req.authority_issuer_roles
                    and req.authority_bound_type == "root_task"
                )
                if "gateway" not in req.sender_roles and not lead_scheduled_pool_requeue:
                    raise CustodyRequestRefused(
                        "edge_not_allowed",
                        "only a gateway host or verified lead_host redispatching a scheduled pool task may re-queue an edge-bound task",
                    )
                if lead_scheduled_pool_requeue and (
                    req.person_ref != existing.person_ref
                    or req.root_task_id != existing.root_task_id
                    or (existing.schedule_id is not None and req.schedule_id != existing.schedule_id)
                ):
                    raise CustodyRequestRefused(
                        "not_holder",
                        "scheduled pool re-queue authority does not match existing task person, root_task_id, or schedule_id",
                    )
        else:
            if req.requester_target != "agent":
                raise CustodyRequestRefused(
                    "not_holder",
                    "only an agent requester may re-queue a delegated task",
                )
            if req.sender_roles:
                same_agent = (
                    bool(req.sender_agent_id)
                    and req.sender_agent_id == existing.requester_id
                    and req.requester_id == existing.requester_id
                )
                replacement_lead = (
                    "lead_host" in req.sender_roles
                    and req.sender_session_role == "lead"
                    and bool(req.sender_agent_id)
                    and req.requester_id == req.sender_agent_id
                )
                if not (same_agent or replacement_lead):
                    raise CustodyRequestRefused(
                        "not_holder",
                        "re-queue sender does not match original requester or lead session role",
                    )
            elif req.requester_id != existing.requester_id:
                raise CustodyRequestRefused(
                    "not_holder",
                    "re-queue requester_id does not match original requester",
                )

    if existing.authority_token_json is not None:
        if sender_is_ts:
            return auth_json if auth_json is not None else existing.authority_token_json
        if auth_json is None:
            raise CustodyRequestRefused(
                "not_holder",
                "re-queueing an authority-bearing task requires a matching verified authority token",
            )
        if req.person_ref != existing.person_ref or req.root_task_id != existing.root_task_id:
            raise CustodyRequestRefused(
                "not_holder",
                "re-queue authority token person or root_task_id does not match existing task custody",
            )
        if existing.schedule_id is not None and req.schedule_id != existing.schedule_id:
            raise CustodyRequestRefused(
                "not_holder",
                "re-queue authority token schedule_id does not match existing task custody",
            )
        return auth_json
    return auth_json


PersonSteerRefusalCode = Literal["not_started", "request_finished"]


class PersonSteerRefused(Exception):
    """``accept_person_steer`` found the task not (or no longer) claimed; nothing was stored or sent.

    ``not_started``: no holder yet (queued, handed back, or unknown), so the sender retries.
    ``request_finished``: the task is closed, so the guidance must become a new request.
    """

    def __init__(self, code: PersonSteerRefusalCode, row: Optional["TeamTaskCustodyRecord"]) -> None:
        super().__init__(code)
        self.code: PersonSteerRefusalCode = code
        self.row = row


@dataclass(frozen=True)
class PersonSteerRecord:
    """One accepted person guidance sent to a holder (``TEAM_PERSON_STEERS_TABLE``)."""

    team_id: str
    steer_id: str
    task_id: str
    message_id: str
    person_ref: Optional[str]
    holder_agent_id: str
    text_excerpt: str
    accepted_at: datetime
    refusal_notice_at: Optional[datetime]


_PERSON_STEER_COLUMNS = (
    "team_id, steer_id, task_id, message_id, person_ref, holder_agent_id, text_excerpt, accepted_at, "
    "refusal_notice_at"
)


def _row_to_person_steer(row: Any) -> PersonSteerRecord:
    return PersonSteerRecord(
        team_id=str(row["team_id"]),
        steer_id=str(row["steer_id"]),
        task_id=str(row["task_id"]),
        message_id=str(row["message_id"]),
        person_ref=None if row["person_ref"] is None else str(row["person_ref"]),
        holder_agent_id=str(row["holder_agent_id"]),
        text_excerpt=str(row["text_excerpt"]),
        accepted_at=_parse_utc(str(row["accepted_at"])),
        refusal_notice_at=_opt_parse_utc(row["refusal_notice_at"]),
    )


class TeamCustodyRepository:
    """SQLite and PostgreSQL storage for ``team_services_task_custody``."""

    def __init__(self, settings: StorageSettings) -> None:
        self.settings = settings
        self.dialect = POSTGRES if settings.postgres_dsn else SQLITE
        if not settings.postgres_dsn and not settings.sqlite_path:
            raise ValueError("TeamCustodyRepository requires configured storage.")
        ensure_storage_parent_dir(settings.sqlite_path)
        with self._connect() as conn:
            # Canonical schema-setup advisory lock order across all stores:
            # protocol1_durable_repository -> protocol1_replay_ledger -> team_services_task_custody -> operation_outcomes (F5).
            ensure_outbox_table(conn, self.dialect)
            ensure_replay_ledger_table(conn, self.dialect)
            ensure_team_custody_schema(conn, self.dialect)
            ensure_outcome_table(conn)
            conn.commit()

    def _connect(self) -> Any:
        if self.settings.postgres_dsn:
            return connect_postgres(self.settings.postgres_dsn)
        return connect_sqlite(str(self.settings.sqlite_path), row_factory=sqlite3.Row)

    def _lock_clause(self) -> str:
        return " FOR UPDATE" if self.dialect == POSTGRES else ""

    def _select_one(
        self,
        conn: Any,
        team_id: str,
        task_id: str,
        *,
        for_update: bool = False,
    ) -> Optional[TeamTaskCustodyRecord]:
        p = self.dialect.bind
        lock = self._lock_clause() if for_update else ""
        row = conn.execute(
            f"SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE} "
            f"WHERE team_id = {p} AND task_id = {p}{lock}",
            (team_id, task_id),
        ).fetchone()
        return None if row is None else _row_to_record(row)

    def close(self) -> None:
        """Lifecycle symmetry with other team_services repositories."""

    # -- Stored command outcomes (OutcomeStore for custody.decide) -------------------

    def stored_command_outcome(self, command_outcome: CommandOutcome) -> Optional[StoredOutcome]:
        with self._connect() as conn:
            return stored_outcome(conn, self.dialect, command_outcome.team_id, command_outcome.retry_key)

    def save_command_outcome(
        self, command_outcome: CommandOutcome, reply: dict[str, Any]
    ) -> Optional[StoredOutcome]:
        with self._connect() as conn:
            conn.begin_write()
            stored = save_outcome(conn, self.dialect, command_outcome, reply)
            conn.commit()
            return stored

    def save_command_refusal(
        self, command_outcome: CommandOutcome, reply: dict[str, Any]
    ) -> Optional[StoredOutcome]:
        return self.save_command_outcome(command_outcome, reply)

    def purge_command_outcomes(self, now: datetime) -> int:
        with self._connect() as conn:
            conn.begin_write()
            deleted = purge_expired(conn, self.dialect, now)
            conn.commit()
            return deleted

    # -- Reads -----------------------------------------------------------------------

    def get(self, team_id: str, task_id: str) -> Optional[TeamTaskCustodyRecord]:
        with self._connect() as conn:
            return self._select_one(conn, team_id, task_id)

    def get_many(self, team_id: str, task_ids: Iterable[str]) -> dict[str, TeamTaskCustodyRecord]:
        ids = sorted({str(task_id) for task_id in task_ids if task_id})
        if not ids:
            return {}
        p = self.dialect.bind
        placeholders = ",".join(p for _ in ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE} "
                f"WHERE team_id = {p} AND task_id IN ({placeholders})",
                (team_id, *ids),
            ).fetchall()
        return {str(row["task_id"]): _row_to_record(row) for row in rows}

    def list_open_for_person(self, team_id: str, person_ref: str) -> list[TeamTaskCustodyRecord]:
        """Return open custody rows for ``person_ref`` using ``idx_team_services_task_custody_person``."""

        if not team_id or not person_ref:
            return []
        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND person_ref = {p}
                      AND state IN ({p}, {p}, {p})
                    ORDER BY updated_at DESC, task_id ASC""",
                (team_id, person_ref, STATE_QUEUED, STATE_CLAIMED, STATE_HANDED_BACK),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def list_by_root_tasks(
        self,
        team_id: str,
        root_task_ids: Iterable[str],
        *,
        open_only: bool = False,
    ) -> list[TeamTaskCustodyRecord]:
        """Return custody rows belonging to ``root_task_ids`` using ``idx_team_services_task_custody_root``."""

        ids = sorted({str(root_id) for root_id in root_task_ids if root_id})
        if not team_id or not ids:
            return []
        p = self.dialect.bind
        placeholders = ",".join(p for _ in ids)
        state_clause = f" AND state IN ({p}, {p}, {p})" if open_only else ""
        params: list[Any] = [team_id, *ids]
        if open_only:
            params.extend((STATE_QUEUED, STATE_CLAIMED, STATE_HANDED_BACK))
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND root_task_id IN ({placeholders}){state_clause}
                    ORDER BY root_task_id ASC, task_id ASC""",
                tuple(params),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def list_open_by_objective(
        self,
        team_id: str,
        objective_id: str,
        *,
        person_ref: Optional[str] = None,
    ) -> list[TeamTaskCustodyRecord]:
        """Return open custody rows linked to ``objective_id`` (optionally scoped to ``person_ref``)."""

        if not team_id or not objective_id:
            return []
        p = self.dialect.bind
        clauses = [
            f"team_id = {p}",
            f"objective_id = {p}",
            f"state IN ({p}, {p}, {p})",
        ]
        params: list[Any] = [team_id, objective_id, STATE_QUEUED, STATE_CLAIMED, STATE_HANDED_BACK]
        if person_ref is not None:
            clauses.append(f"person_ref = {p}")
            params.append(person_ref)
        where_sql = " AND ".join(clauses)
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                    WHERE {where_sql}
                    ORDER BY updated_at DESC, task_id ASC""",
                tuple(params),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def holds_root_task(
        self,
        team_id: str,
        agent_id: str,
        root_task_id: str,
        *,
        person_ref: Optional[str] = None,
        schedule_id: Optional[str] = None,
    ) -> bool:
        """Whether ``agent_id`` currently holds an open claimed task under ``root_task_id`` (#227 F18, F3)."""

        if not agent_id or not root_task_id:
            return False
        p = self.dialect.bind
        clauses = [
            f"team_id = {p}",
            f"state = {p}",
            f"holder_agent_id = {p}",
            f"(root_task_id = {p} OR task_id = {p})",
        ]
        params: list[Any] = [team_id, STATE_CLAIMED, agent_id, root_task_id, root_task_id]
        if person_ref is not None:
            clauses.append(f"person_ref = {p}")
            params.append(person_ref)
        if schedule_id is not None:
            clauses.append(f"schedule_id = {p}")
            params.append(schedule_id)
        where_sql = " AND ".join(clauses)
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT 1 FROM {TEAM_CUSTODY_TABLE} WHERE {where_sql} LIMIT 1",
                tuple(params),
            ).fetchone()
        return row is not None

    def holds_schedule_task(
        self,
        team_id: str,
        agent_id: str,
        schedule_id: str,
        *,
        person_ref: Optional[str] = None,
    ) -> bool:
        """Whether ``agent_id`` currently holds an open claimed task for ``schedule_id`` (#227 F18, F3)."""

        if not agent_id or not schedule_id:
            return False
        p = self.dialect.bind
        clauses = [
            f"team_id = {p}",
            f"state = {p}",
            f"holder_agent_id = {p}",
            f"schedule_id = {p}",
        ]
        params: list[Any] = [team_id, STATE_CLAIMED, agent_id, schedule_id]
        if person_ref is not None:
            clauses.append(f"person_ref = {p}")
            params.append(person_ref)
        where_sql = " AND ".join(clauses)
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT 1 FROM {TEAM_CUSTODY_TABLE} WHERE {where_sql} LIMIT 1",
                tuple(params),
            ).fetchone()
        return row is not None

    def open_schedule_tasks(
        self,
        team_id: str,
        agent_id: str,
        schedule_id: str,
        *,
        person_ref: Optional[str] = None,
        limit: int = 2,
    ) -> list[TeamTaskCustodyRecord]:
        """Return open claimed custody rows held by ``agent_id`` for ``schedule_id`` (C35)."""

        if not agent_id or not schedule_id:
            return []
        p = self.dialect.bind
        clauses = [
            f"team_id = {p}",
            f"state = {p}",
            f"holder_agent_id = {p}",
            f"schedule_id = {p}",
        ]
        params: list[Any] = [team_id, STATE_CLAIMED, agent_id, schedule_id]
        if person_ref is not None:
            clauses.append(f"person_ref = {p}")
            params.append(person_ref)
        where_sql = " AND ".join(clauses)
        safe_limit = max(1, int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE} WHERE {where_sql} LIMIT {safe_limit}",
                tuple(params),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def has_conflicting_root_task(
        self,
        team_id: str,
        root_task_id: str,
        *,
        person_ref: Optional[str],
        schedule_id: Optional[str] = None,
    ) -> bool:
        """Whether ``root_task_id`` already belongs to a custody row for another person or schedule (F3)."""

        if not team_id or not root_task_id:
            return False
        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT person_ref, schedule_id FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND (task_id = {p} OR root_task_id = {p})""",
                (team_id, root_task_id, root_task_id),
            ).fetchall()
        expected_person = person_ref or None
        expected_schedule = schedule_id or None
        for row in rows:
            row_person = None if row["person_ref"] is None else (str(row["person_ref"]) or None)
            row_schedule = None if row["schedule_id"] is None else (str(row["schedule_id"]) or None)
            if row_person != expected_person:
                return True
            if expected_schedule is not None and row_schedule != expected_schedule:
                return True
        return False

    def list_active_team_view_rows(self, team_id: str, *, now: datetime) -> list[TeamTaskCustodyRecord]:
        """Return every row that should currently have an entry in ``UA1_TEAM_VIEW_<team>``."""

        p = self.dialect.bind
        now_text = _iso_utc(now)
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND requester_id != {p}
                      AND (
                        state IN ({p}, {p}, {p})
                        OR (
                            requester_target = 'edge'
                            AND state IN ({p}, {p}, {p}, {p}, {p})
                            AND team_view_delete_after IS NOT NULL
                            AND team_view_delete_after > {p}
                        )
                      )""",
                (
                    team_id,
                    LEGACY_MIGRATION_REQUESTER,
                    STATE_QUEUED,
                    STATE_CLAIMED,
                    STATE_HANDED_BACK,
                    STATE_COMPLETED,
                    STATE_PARTIAL,
                    STATE_FAILED,
                    STATE_CANCELLED,
                    STATE_REJECTED,
                    now_text,
                ),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def list_open_for_request(self, team_id: str, request_id: str) -> list[TeamTaskCustodyRecord]:
        """Return every open custody row belonging to ``request_id`` in ``team_id``."""

        if not team_id or not request_id:
            return []
        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND request_id = {p}
                      AND requester_id != {p}
                      AND state IN ({p}, {p}, {p})
                    ORDER BY created_at ASC, task_number ASC, task_id ASC""",
                (
                    team_id,
                    request_id,
                    LEGACY_MIGRATION_REQUESTER,
                    STATE_QUEUED,
                    STATE_CLAIMED,
                    STATE_HANDED_BACK,
                ),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def list_open_team_rows(self, team_id: str) -> list[TeamTaskCustodyRecord]:
        """Return every open custody row in ``team_id`` ordered by creation time."""

        if not team_id:
            return []
        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND requester_id != {p}
                      AND state IN ({p}, {p}, {p})
                    ORDER BY created_at ASC, task_number ASC, task_id ASC""",
                (
                    team_id,
                    LEGACY_MIGRATION_REQUESTER,
                    STATE_QUEUED,
                    STATE_CLAIMED,
                    STATE_HANDED_BACK,
                ),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def list_dirty_team_view_rows(self, team_id: str, *, limit: int = 200) -> list[TeamTaskCustodyRecord]:
        """Return rows whose latest SQL state has not yet been mirrored to ``UA1_TEAM_VIEW_<team>``."""

        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND team_view_dirty = 1
                    ORDER BY updated_at ASC, task_id ASC
                    LIMIT {p}""",
                (team_id, max(1, int(limit))),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def list_due_terminal_team_view_deletes(
        self, team_id: str, *, now: datetime, limit: int = 200
    ) -> list[TeamTaskCustodyRecord]:
        """Return terminal edge-bound rows whose fallback team-view TTL has elapsed."""

        p = self.dialect.bind
        now_text = _iso_utc(now)
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND requester_target = 'edge'
                      AND state IN ({p}, {p}, {p}, {p}, {p})
                      AND team_view_delete_after IS NOT NULL
                      AND team_view_delete_after <= {p}
                    ORDER BY team_view_delete_after ASC, task_id ASC
                    LIMIT {p}""",
                (
                    team_id,
                    STATE_COMPLETED,
                    STATE_PARTIAL,
                    STATE_FAILED,
                    STATE_CANCELLED,
                    STATE_REJECTED,
                    now_text,
                    max(1, int(limit)),
                ),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def clear_terminal_team_view_deadline(
        self, team_id: str, task_id: str, *, expected_sequence: int
    ) -> bool:
        """Clear ``team_view_delete_after`` and ``team_view_dirty`` after deleting a terminal KV key."""

        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            cursor = conn.execute(
                f"""UPDATE {TEAM_CUSTODY_TABLE}
                    SET team_view_dirty = 0,
                        team_view_delete_after = NULL
                    WHERE team_id = {p}
                      AND task_id = {p}
                      AND team_view_sequence = {p}""",
                (team_id, task_id, expected_sequence),
            )
            conn.commit()
        return int(cursor.rowcount or 0) == 1

    def mark_team_view_synced(self, team_id: str, task_id: str, *, expected_sequence: int) -> bool:
        """Clear ``team_view_dirty`` only if ``team_view_sequence`` has not advanced since read."""

        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            cursor = conn.execute(
                f"""UPDATE {TEAM_CUSTODY_TABLE}
                    SET team_view_dirty = 0
                    WHERE team_id = {p}
                      AND task_id = {p}
                      AND team_view_sequence = {p}""",
                (team_id, task_id, expected_sequence),
            )
            conn.commit()
        return int(cursor.rowcount or 0) == 1

    # -- Writes ----------------------------------------------------------------------

    def _lock_task_copy_refusal(self, conn: Any, team_id: str, task_id: str) -> None:
        """Serialize copy-vs-early-refusal checks for ``(team_id, task_id)`` on PostgreSQL."""

        if self.dialect is POSTGRES and team_id and task_id:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"team_custody_task:{team_id}:{task_id}",),
            )

    def record_task_request_copy(
        self,
        req: NewTaskCustodyRequest,
        *,
        replay_admission: Optional[ReplayAdmission] = None,
    ) -> tuple[ReplayStatus, Optional[TeamTaskCustodyRecord], bool]:
        """Atomically record a ``task.request`` copy on ``work.team`` (or re-queue after handback)."""

        status, record, changed, _outbox = self.record_task_request_copy_with_outbox(
            req,
            replay_admission=replay_admission,
        )
        return status, record, changed

    def record_task_request_copy_with_outbox(
        self,
        req: NewTaskCustodyRequest,
        *,
        replay_admission: Optional[ReplayAdmission] = None,
        build_edge_failure_outbox: Optional[
            Callable[[TeamTaskCustodyRecord, str], NewDurableOutboxEntry]
        ] = None,
    ) -> tuple[ReplayStatus, Optional[TeamTaskCustodyRecord], bool, Optional[DurableOutboxEntry]]:
        """Atomically record a ``task.request`` copy, applying any early stop or early refusal."""

        p = self.dialect.bind
        now_utc = _utc(req.now)
        now_text = _iso_utc(now_utc)
        auth_json = _json_dumps(req.authority_token)
        copy_exp_text = _opt_iso(req.copy_expires_at)

        with self._connect() as conn:
            conn.begin_write()
            if not req.has_reassignment:
                self._lock_task_copy_refusal(conn, req.team_id, req.task_id)
            prior_replay = self._existing_replay_status(conn, replay_admission)
            if prior_replay is not None:
                existing = self._select_one(conn, req.team_id, req.task_id)
                conn.commit()
                return prior_replay, existing, False, None

            if req.has_reassignment:
                existing = self._select_one(conn, req.team_id, req.task_id, for_update=True)
                if existing is None:
                    conn.rollback()
                    raise CustodyRequestRefused(
                        "not_holder",
                        "body.reassignment is only allowed when re-queueing a handed_back task",
                    )
                if existing.state != STATE_HANDED_BACK:
                    conn.rollback()
                    raise CustodyRequestRefused(
                        "not_holder",
                        f"body.reassignment requires state=handed_back (current={existing.state!r})",
                    )
            else:
                # Check for an out-of-order early task.stop recorded before this task.request copy arrived.
                early_stop_at = self._consume_matching_early_stop(
                    conn,
                    team_id=req.team_id,
                    task_id=req.task_id,
                    requester_target=req.requester_target,
                    requester_id=req.requester_id,
                    now_text=now_text,
                )
                early_refusal_reason: Optional[str] = None
                if early_stop_at is None:
                    early_refusal_reason = self._consume_matching_early_refusal(
                        conn,
                        req=req,
                        now_text=now_text,
                    )
                if early_stop_at is not None:
                    initial_state = STATE_WITHDRAWN
                    initial_progress = "cancelled"
                    initial_auth_json = None
                    initial_delete_after: Optional[str] = now_text
                    initial_ended_at: Optional[str] = now_text
                elif early_refusal_reason is not None:
                    initial_state = STATE_REJECTED
                    initial_progress = "abandoned"
                    initial_auth_json = None
                    initial_delete_after = _iso_utc(
                        now_utc + timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
                    )
                    initial_ended_at = now_text
                else:
                    initial_state = STATE_QUEUED
                    initial_progress = "not_started"
                    initial_auth_json = auth_json
                    initial_delete_after = None
                    initial_ended_at = None
                # Insert first with ON CONFLICT DO NOTHING so concurrent PG transactions lock cleanly.
                inserted = conn.execute(
                    f"""INSERT INTO {TEAM_CUSTODY_TABLE} (
                            team_id, task_id, root_task_id, parent_task_id, request_id, task_number,
                            origin, requester_id, requester_target, target_kind, target_id,
                            dispatch_message_id, state, progress_state,
                            holder_agent_id, holder_runtime_id, holder_agent_type, prior_holder_agent_id,
                            stop_requested_at,
                            custody_token, custody_sequence, custody_window_json, authority_token_json,
                            person_ref, schedule_id, objective_id, delivery_ref, conversation_id,
                            team_view_sequence, team_view_dirty, team_view_delete_after,
                            copy_expires_at, created_at, claimed_at, updated_at, ended_at,
                            decisions_ahead_json
                        ) VALUES (
                            {", ".join([p] * 37)}
                        ) ON CONFLICT (team_id, task_id) DO NOTHING""",
                    (
                        req.team_id,
                        req.task_id,
                        req.root_task_id,
                        req.parent_task_id,
                        req.request_id,
                        int(req.task_number),
                        req.origin,
                        req.requester_id,
                        req.requester_target,
                        req.target_kind,
                        req.target_id,
                        req.dispatch_message_id,
                        initial_state,
                        initial_progress,
                        None,
                        None,
                        None,
                        None,
                        early_stop_at,
                        0,
                        0,
                        None,
                        initial_auth_json,
                        req.person_ref,
                        req.schedule_id,
                        req.objective_id,
                        req.delivery_ref,
                        req.conversation_id,
                        1,
                        1,
                        initial_delete_after,
                        copy_exp_text,
                        now_text,
                        None,
                        now_text,
                        initial_ended_at,
                        req.decisions_ahead_json,
                    ),
                )
                if int(inserted.rowcount or 0) == 1:
                    status = (
                        record_replay(conn, self.dialect, replay_admission)
                        if replay_admission is not None
                        else ReplayStatus.NEW
                    )
                    stored = self._select_one(conn, req.team_id, req.task_id)
                    outbox_entry: Optional[DurableOutboxEntry] = None
                    if (
                        early_refusal_reason is not None
                        and stored is not None
                        and stored.requester_target == "edge"
                        and build_edge_failure_outbox is not None
                    ):
                        outbox_entry = insert_outbox_entry_in_tx(
                            conn,
                            self.dialect,
                            build_edge_failure_outbox(stored, early_refusal_reason),
                        )
                    conn.commit()
                    return status, stored, True, outbox_entry
                existing = self._select_one(conn, req.team_id, req.task_id, for_update=True)
                assert existing is not None

            if existing.state == STATE_HANDED_BACK and existing.dispatch_message_id != req.dispatch_message_id:
                try:
                    new_auth_json = _authorize_requeue(existing, req, auth_json)
                except CustodyRequestRefused:
                    conn.rollback()
                    raise
                status = (
                    record_replay(conn, self.dialect, replay_admission)
                    if replay_admission is not None
                    else ReplayStatus.NEW
                )
                if status is not ReplayStatus.NEW:
                    conn.commit()
                    return status, existing, False, None
                if existing.requester_id in (LEGACY_MIGRATION_REQUESTER, SCHEDULE_OCCURRENCE_REQUESTER):
                    # Supersede a handed-back legacy or seeded-schedule row with real protocol 1 request fields (F6, C02).
                    conn.execute(
                        f"""UPDATE {TEAM_CUSTODY_TABLE}
                            SET root_task_id = {p},
                                parent_task_id = {p},
                                request_id = {p},
                                task_number = {p},
                                origin = {p},
                                requester_id = {p},
                                requester_target = {p},
                                target_kind = {p},
                                target_id = {p},
                                dispatch_message_id = {p},
                                state = {p},
                                progress_state = 'not_started',
                                holder_agent_id = NULL,
                                holder_runtime_id = NULL,
                                holder_agent_type = NULL,
                                holder_session_id = NULL,
                                stop_requested_at = NULL,
                                stopped_by_stop_id = NULL,
                                custody_window_json = NULL,
                                authority_token_json = {p},
                                person_ref = {p},
                                schedule_id = {p},
                                objective_id = {p},
                                delivery_ref = {p},
                                conversation_id = {p},
                                copy_expires_at = {p},
                                team_view_sequence = team_view_sequence + 1,
                                team_view_dirty = 1,
                                updated_at = {p}
                            WHERE team_id = {p} AND task_id = {p}""",
                        (
                            req.root_task_id,
                            req.parent_task_id,
                            req.request_id,
                            int(req.task_number),
                            req.origin,
                            req.requester_id,
                            req.requester_target,
                            req.target_kind,
                            req.target_id,
                            req.dispatch_message_id,
                            STATE_QUEUED,
                            new_auth_json,
                            req.person_ref,
                            req.schedule_id,
                            req.objective_id,
                            req.delivery_ref,
                            req.conversation_id,
                            copy_exp_text,
                            now_text,
                            req.team_id,
                            req.task_id,
                        ),
                    )
                else:
                    conn.execute(
                        f"""UPDATE {TEAM_CUSTODY_TABLE}
                            SET dispatch_message_id = {p},
                                requester_id = {p},
                                target_kind = {p},
                                target_id = {p},
                                state = {p},
                                progress_state = 'not_started',
                                holder_agent_id = NULL,
                                holder_runtime_id = NULL,
                                holder_agent_type = NULL,
                                holder_session_id = NULL,
                                stop_requested_at = NULL,
                                stopped_by_stop_id = NULL,
                                custody_window_json = NULL,
                                authority_token_json = {p},
                                copy_expires_at = {p},
                                team_view_sequence = team_view_sequence + 1,
                                team_view_dirty = 1,
                                updated_at = {p}
                            WHERE team_id = {p} AND task_id = {p}""",
                        (
                            req.dispatch_message_id,
                            req.requester_id,
                            req.target_kind,
                            req.target_id,
                            STATE_QUEUED,
                            new_auth_json,
                            copy_exp_text,
                            now_text,
                            req.team_id,
                            req.task_id,
                        ),
                    )
                updated = self._select_one(conn, req.team_id, req.task_id)
                conn.commit()
                return status, updated, True, None

            # F23: Allow an authorized gateway resend to retarget an unclaimed edge-bound root task to a new lead.
            if (
                existing.state == STATE_QUEUED
                and existing.dispatch_message_id != req.dispatch_message_id
                and existing.requester_target == "edge"
                and existing.parent_task_id is None
                and existing.target_kind == "agent"
                and req.target_kind == "agent"
                and req.target_id
                and req.target_id != existing.target_id
            ):
                try:
                    new_auth_json = _authorize_requeue(existing, req, auth_json)
                except CustodyRequestRefused:
                    conn.rollback()
                    raise
                status = (
                    record_replay(conn, self.dialect, replay_admission)
                    if replay_admission is not None
                    else ReplayStatus.NEW
                )
                if status is not ReplayStatus.NEW:
                    conn.commit()
                    return status, existing, False, None
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET dispatch_message_id = {p},
                            target_id = {p},
                            authority_token_json = {p},
                            copy_expires_at = {p},
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (
                        req.dispatch_message_id,
                        req.target_id,
                        new_auth_json,
                        copy_exp_text,
                        now_text,
                        req.team_id,
                        req.task_id,
                    ),
                )
                updated = self._select_one(conn, req.team_id, req.task_id)
                conn.commit()
                return status, updated, True, None

            status = (
                record_replay(conn, self.dialect, replay_admission)
                if replay_admission is not None
                else ReplayStatus.NEW
            )
            conn.commit()
            return status, existing, False, None

    def process_claim(
        self,
        *,
        team_id: str,
        task_id: str,
        claimant_agent_id: str,
        claimant_runtime_id: str,
        claimant_agent_type: Optional[str],
        claimant_roles: frozenset[str],
        claimant_agent_types: frozenset[str],
        claimant_session_role: Optional[str],
        custody_window: Mapping[str, Any],
        now: datetime,
        claimant_session_id: Optional[str] = None,
        clock_skew_seconds: int = 30,
        replay_admission: Optional[ReplayAdmission] = None,
        build_confirmed_outbox: Optional[Callable[[TeamTaskCustodyRecord], NewDurableOutboxEntry]] = None,
        build_confirmed_extra_outbox: Optional[
            Callable[[TeamTaskCustodyRecord], Sequence[NewDurableOutboxEntry]]
        ] = None,
        build_pending_withdrawal_outbox: Optional[
            Callable[[TeamTaskCustodyRecord, Sequence[str]], Sequence[NewDurableOutboxEntry]]
        ] = None,
        build_moved_outbox: Optional[Callable[[TeamTaskCustodyRecord, str], NewDurableOutboxEntry]] = None,
    ) -> CustodyClaimOutcome:
        """Atomically resolve a ``task.claimed`` frame under row lock with outbox persistence."""

        p = self.dialect.bind
        now_utc = _utc(now)
        now_text = _iso_utc(now_utc)
        window_json = _json_dumps(custody_window)

        with self._connect() as conn:
            conn.begin_write()
            row = self._select_one(conn, team_id, task_id, for_update=True)
            if row is None:
                conn.rollback()
                return CustodyClaimOutcome("missing", None, None, ReplayStatus.NEW, "task_request_copy_not_recorded")

            already_current_holder = (
                row.state == STATE_CLAIMED and row.holder_agent_id == claimant_agent_id
            )
            if not already_current_holder and not _claimant_matches_target(
                row,
                claimant_agent_id=claimant_agent_id,
                claimant_agent_type=claimant_agent_type,
                claimant_roles=claimant_roles,
                claimant_agent_types=claimant_agent_types,
                claimant_session_role=claimant_session_role,
            ):
                conn.rollback()
                return CustodyClaimOutcome(
                    "invalid_claimant",
                    row,
                    None,
                    ReplayStatus.NEW,
                    f"claimant {claimant_agent_id} does not match {row.target_kind}:{row.target_id}",
                )

            if replay_admission is not None:
                status = record_replay(conn, self.dialect, replay_admission)
                if status is ReplayStatus.DUPLICATE:
                    conn.commit()
                    return CustodyClaimOutcome("duplicate", row, None, status)
                if status is ReplayStatus.CONFLICT:
                    conn.commit()
                    return CustodyClaimOutcome("conflict", row, None, status)
            else:
                status = ReplayStatus.NEW

            # Lazily detect an expired unsent copy before confirming any claim (Step 1 open point).
            copy_expired = (
                row.state == STATE_EXPIRED_UNSENT
                or (
                    row.state == STATE_QUEUED
                    and row.copy_expires_at is not None
                    and row.copy_expires_at + timedelta(seconds=clock_skew_seconds) < now_utc
                )
            )
            if copy_expired:
                new_seq = row.custody_sequence + 1
                if row.state == STATE_QUEUED:
                    conn.execute(
                        f"""UPDATE {TEAM_CUSTODY_TABLE}
                            SET state = {p},
                                progress_state = 'abandoned',
                                authority_token_json = NULL,
                                custody_sequence = {p},
                                team_view_sequence = team_view_sequence + 1,
                                team_view_dirty = 1,
                                team_view_delete_after = {p},
                                ended_at = {p},
                                updated_at = {p}
                            WHERE team_id = {p} AND task_id = {p}""",
                        (STATE_EXPIRED_UNSENT, new_seq, now_text, now_text, now_text, team_id, task_id),
                    )
                    self._delete_pending_access_withdrawals_on_conn(conn, team_id, task_id)
                else:
                    conn.execute(
                        f"""UPDATE {TEAM_CUSTODY_TABLE}
                            SET custody_sequence = {p},
                                access_list_sequence = access_list_sequence + 1,
                                updated_at = {p}
                            WHERE team_id = {p} AND task_id = {p}""",
                        (new_seq, now_text, team_id, task_id),
                    )
                updated = self._select_one(conn, team_id, task_id)
                assert updated is not None
                outbox_entry = (
                    insert_outbox_entry_in_tx(conn, self.dialect, build_moved_outbox(updated, "withdrawn"))
                    if build_moved_outbox is not None
                    else None
                )
                conn.commit()
                return CustodyClaimOutcome("withdrawn", updated, outbox_entry, status, "copy_expired_unsent")

            if row.state == STATE_WITHDRAWN:
                new_seq = row.custody_sequence + 1
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET custody_sequence = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (new_seq, now_text, team_id, task_id),
                )
                updated = self._select_one(conn, team_id, task_id)
                assert updated is not None
                outbox_entry = (
                    insert_outbox_entry_in_tx(conn, self.dialect, build_moved_outbox(updated, "withdrawn"))
                    if build_moved_outbox is not None
                    else None
                )
                conn.commit()
                return CustodyClaimOutcome("withdrawn", updated, outbox_entry, status, "task_withdrawn")

            if row.is_terminal:
                new_seq = row.custody_sequence + 1
                move_reason = "cancelled" if row.state == STATE_CANCELLED else "claimed_elsewhere"
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET custody_sequence = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (new_seq, now_text, team_id, task_id),
                )
                updated = self._select_one(conn, team_id, task_id)
                assert updated is not None
                outbox_entry = (
                    insert_outbox_entry_in_tx(conn, self.dialect, build_moved_outbox(updated, move_reason))
                    if build_moved_outbox is not None
                    else None
                )
                conn.commit()
                return CustodyClaimOutcome("claimed_elsewhere", updated, outbox_entry, status, row.state)

            if row.stop_requested:
                # C12: Never confirm custody for any task with stop_requested set (even if in
                # STATE_QUEUED or STATE_HANDED_BACK). Unclaimed stopped tasks transition to
                # STATE_WITHDRAWN with custody.moved(reason='withdrawn'); when the active holder
                # itself retries task.claimed while stop_requested, atomically transition to
                # STATE_CANCELLED alongside custody.moved(reason='cancelled') so the row never
                # stalls in STATE_CLAIMED if custody.moved is processed before task.stop (and a
                # racing cancelled task.result still matches prior_holder_agent_id + custody_token).
                new_seq = row.custody_sequence + 1
                if row.state in (STATE_QUEUED, STATE_HANDED_BACK):
                    conn.execute(
                        f"""UPDATE {TEAM_CUSTODY_TABLE}
                            SET state = {p},
                                progress_state = 'cancelled',
                                holder_agent_id = NULL,
                                holder_runtime_id = NULL,
                                holder_agent_type = NULL,
                                holder_session_id = NULL,
                                custody_window_json = NULL,
                                authority_token_json = NULL,
                                custody_sequence = {p},
                                team_view_sequence = team_view_sequence + 1,
                                team_view_dirty = 1,
                                team_view_delete_after = {p},
                                ended_at = {p},
                                updated_at = {p}
                            WHERE team_id = {p} AND task_id = {p}""",
                        (STATE_WITHDRAWN, new_seq, now_text, now_text, now_text, team_id, task_id),
                    )
                    self._delete_pending_access_withdrawals_on_conn(conn, team_id, task_id)
                    updated = self._select_one(conn, team_id, task_id)
                    assert updated is not None
                    outbox_entry = (
                        insert_outbox_entry_in_tx(conn, self.dialect, build_moved_outbox(updated, "withdrawn"))
                        if build_moved_outbox is not None
                        else None
                    )
                    conn.commit()
                    return CustodyClaimOutcome("withdrawn", updated, outbox_entry, status, "stop_requested")

                if row.holder_agent_id == claimant_agent_id:
                    if row.holder_agent_id and int(row.custody_token) >= 1:
                        record_former_holder_in_tx(
                            conn,
                            self.dialect,
                            team_id=team_id,
                            task_id=task_id,
                            holder_agent_id=row.holder_agent_id,
                            custody_token=int(row.custody_token),
                            lost_reason="cancelled",
                            lost_at=now_utc,
                        )
                    delete_after = (
                        now_utc + timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
                        if row.requester_target == "edge"
                        else now_utc
                    )
                    conn.execute(
                        f"""UPDATE {TEAM_CUSTODY_TABLE}
                            SET state = {p},
                                progress_state = 'cancelled',
                                prior_holder_agent_id = {p},
                                holder_agent_id = NULL,
                                holder_runtime_id = NULL,
                                holder_agent_type = NULL,
                                holder_session_id = NULL,
                                custody_window_json = NULL,
                                authority_token_json = NULL,
                                custody_sequence = {p},
                                team_view_sequence = team_view_sequence + 1,
                                team_view_dirty = 1,
                                team_view_delete_after = {p},
                                ended_at = {p},
                                updated_at = {p}
                            WHERE team_id = {p} AND task_id = {p}""",
                        (
                            STATE_CANCELLED,
                            row.holder_agent_id,
                            new_seq,
                            _iso_utc(delete_after),
                            now_text,
                            now_text,
                            team_id,
                            task_id,
                        ),
                    )
                    updated = self._select_one(conn, team_id, task_id)
                    assert updated is not None
                    outbox_entry = (
                        insert_outbox_entry_in_tx(conn, self.dialect, build_moved_outbox(updated, "cancelled"))
                        if build_moved_outbox is not None
                        else None
                    )
                    conn.commit()
                    return CustodyClaimOutcome(
                        "claimed_elsewhere",
                        updated,
                        outbox_entry,
                        status,
                        "holder_claim_retry_cancelled",
                    )

                # Different racing claimant while active holder is stopping: keep STATE_CLAIMED
                # for the active holder's cancelled task.result and reject the racing claimant.
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET custody_sequence = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (new_seq, now_text, team_id, task_id),
                )
                updated = self._select_one(conn, team_id, task_id)
                assert updated is not None
                outbox_entry = (
                    insert_outbox_entry_in_tx(conn, self.dialect, build_moved_outbox(updated, "cancelled"))
                    if build_moved_outbox is not None
                    else None
                )
                conn.commit()
                return CustodyClaimOutcome("claimed_elsewhere", updated, outbox_entry, status, "stop_requested")

            if row.state == STATE_HANDED_BACK and row.prior_holder_agent_id == claimant_agent_id:
                # F12 (CON-5): Reject a delayed task.claimed from the exact worker that already
                # handed this dispatch back (before any new task.request copy re-queues it to
                # STATE_QUEUED). A replacement worker (or a redispatch that transitions the row
                # back to STATE_QUEUED first) can still claim normally.
                new_seq = row.custody_sequence + 1
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET custody_sequence = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (new_seq, now_text, team_id, task_id),
                )
                updated = self._select_one(conn, team_id, task_id)
                assert updated is not None
                outbox_entry = (
                    insert_outbox_entry_in_tx(
                        conn, self.dialect, build_moved_outbox(updated, "claimed_elsewhere")
                    )
                    if build_moved_outbox is not None
                    else None
                )
                conn.commit()
                return CustodyClaimOutcome(
                    "claimed_elsewhere",
                    updated,
                    outbox_entry,
                    status,
                    "handed_back_by_claimant",
                )

            if row.state in (STATE_QUEUED, STATE_HANDED_BACK):
                if (
                    row.state == STATE_HANDED_BACK
                    and row.prior_holder_agent_id
                    and int(row.custody_token) >= 1
                ):
                    record_former_holder_in_tx(
                        conn,
                        self.dialect,
                        team_id=team_id,
                        task_id=task_id,
                        holder_agent_id=row.prior_holder_agent_id,
                        custody_token=int(row.custody_token),
                        lost_reason="handed_back",
                        lost_at=now_utc,
                    )
                new_token = row.custody_token + 1
                new_seq = row.custody_sequence + 1
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET state = {p},
                            progress_state = 'accepted',
                            holder_agent_id = {p},
                            holder_runtime_id = {p},
                            holder_agent_type = {p},
                            holder_session_id = {p},
                            custody_token = {p},
                            custody_sequence = {p},
                            access_list_sequence = access_list_sequence + 1,
                            custody_window_json = {p},
                            claimed_at = {p},
                            updated_at = {p},
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1
                        WHERE team_id = {p} AND task_id = {p}""",
                    (
                        STATE_CLAIMED,
                        claimant_agent_id,
                        claimant_runtime_id,
                        claimant_agent_type,
                        claimant_session_id,
                        new_token,
                        new_seq,
                        window_json,
                        now_text,
                        now_text,
                        team_id,
                        task_id,
                    ),
                )
                updated = self._select_one(conn, team_id, task_id)
                assert updated is not None
                outbox_entry = (
                    insert_outbox_entry_in_tx(conn, self.dialect, build_confirmed_outbox(updated))
                    if build_confirmed_outbox is not None
                    else None
                )
                extra_specs: list[NewDurableOutboxEntry] = list(
                    build_confirmed_extra_outbox(updated)
                    if build_confirmed_extra_outbox is not None
                    else ()
                )
                # C34: Atomically deliver any deferred lead access withdrawals once a new holder claims task_id.
                if build_pending_withdrawal_outbox is not None:
                    pending_rows = conn.execute(
                        f"""SELECT access_request_id FROM {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE}
                            WHERE team_id = {p} AND task_id = {p}
                            ORDER BY created_at ASC, access_request_id ASC""",
                        (team_id, task_id),
                    ).fetchall()
                    pending_req_ids = [str(r[0]) for r in pending_rows]
                    if pending_req_ids:
                        extra_specs.extend(build_pending_withdrawal_outbox(updated, pending_req_ids))
                        conn.execute(
                            f"""DELETE FROM {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE}
                                WHERE team_id = {p} AND task_id = {p}""",
                            (team_id, task_id),
                        )
                extra_entries = tuple(
                    insert_outbox_entry_in_tx(conn, self.dialect, extra_spec)
                    for extra_spec in extra_specs
                )
                conn.commit()
                return CustodyClaimOutcome(
                    "confirmed",
                    updated,
                    outbox_entry,
                    status,
                    extra_outbox_entries=extra_entries,
                )

            # row.state == STATE_CLAIMED
            if row.holder_agent_id == claimant_agent_id:
                new_seq = row.custody_sequence + 1
                view_changed = (
                    row.holder_runtime_id != claimant_runtime_id
                    or row.holder_agent_type != claimant_agent_type
                    or row.holder_session_id != claimant_session_id
                    or row.custody_window_json != window_json
                )
                if view_changed:
                    conn.execute(
                        f"""UPDATE {TEAM_CUSTODY_TABLE}
                            SET holder_runtime_id = {p},
                                holder_agent_type = {p},
                                holder_session_id = {p},
                                custody_sequence = {p},
                                access_list_sequence = access_list_sequence + 1,
                                custody_window_json = {p},
                                team_view_sequence = team_view_sequence + 1,
                                team_view_dirty = 1,
                                updated_at = {p}
                            WHERE team_id = {p} AND task_id = {p}""",
                        (
                            claimant_runtime_id,
                            claimant_agent_type,
                            claimant_session_id,
                            new_seq,
                            window_json,
                            now_text,
                            team_id,
                            task_id,
                        ),
                    )
                else:
                    conn.execute(
                        f"""UPDATE {TEAM_CUSTODY_TABLE}
                            SET custody_sequence = {p},
                                access_list_sequence = access_list_sequence + 1,
                                updated_at = {p}
                            WHERE team_id = {p} AND task_id = {p}""",
                        (new_seq, now_text, team_id, task_id),
                    )
                updated = self._select_one(conn, team_id, task_id)
                assert updated is not None
                outbox_entry = (
                    insert_outbox_entry_in_tx(conn, self.dialect, build_confirmed_outbox(updated))
                    if build_confirmed_outbox is not None
                    else None
                )
                conn.commit()
                return CustodyClaimOutcome("already_holder", updated, outbox_entry, status)

            # Racing loser: winner keeps custody_token and holder_agent_id untouched.
            new_seq = row.custody_sequence + 1
            conn.execute(
                f"""UPDATE {TEAM_CUSTODY_TABLE}
                    SET custody_sequence = {p},
                        updated_at = {p}
                    WHERE team_id = {p} AND task_id = {p}""",
                (new_seq, now_text, team_id, task_id),
            )
            updated = self._select_one(conn, team_id, task_id)
            assert updated is not None
            outbox_entry = (
                insert_outbox_entry_in_tx(conn, self.dialect, build_moved_outbox(updated, "claimed_elsewhere"))
                if build_moved_outbox is not None
                else None
            )
            conn.commit()
            return CustodyClaimOutcome("claimed_elsewhere", updated, outbox_entry, status)

    def _existing_replay_status(
        self,
        conn: Any,
        replay_admission: Optional[ReplayAdmission],
    ) -> Optional[ReplayStatus]:
        if replay_admission is None:
            return None
        existing_digest = lookup_replay(
            conn,
            self.dialect,
            receiver_scope=replay_admission.receiver_scope,
            key=replay_admission.replay_key,
        )
        if existing_digest is None:
            return None
        if existing_digest == replay_admission.frame_digest:
            return ReplayStatus.DUPLICATE
        return ReplayStatus.CONFLICT

    def record_task_result_copy(
        self,
        *,
        team_id: str,
        task_id: str,
        sender_agent_id: Optional[str],
        sender_is_team_services: bool,
        outcome_state: str,
        outcome_custody_token: Optional[int],
        now: datetime,
        replay_admission: Optional[ReplayAdmission] = None,
        build_decision_ahead_forward_outbox: Optional[
            Callable[[TeamTaskCustodyRecord, TeamTaskCustodyRecord], Sequence[NewDurableOutboxEntry]]
        ] = None,
        primary_message_id: Optional[str] = None,
        copy_message_id: Optional[str] = None,
        result_body: Optional[Mapping[str, Any]] = None,
        build_former_holder_moved_outbox: Optional[
            Callable[[TeamTaskCustodyRecord, str, int, int], NewDurableOutboxEntry]
        ] = None,
        build_late_work_fact_outbox: Optional[
            Callable[[TeamTaskCustodyRecord, LateWorkRecord], Sequence[NewDurableOutboxEntry]]
        ] = None,
    ) -> CustodyTransitionResult:
        """Enforce open-claim + holder + custody_token and transition custody on a ``task.result`` copy.

        When a genuine former holder (recorded in ``team_services_task_former_holders`` or
        ``prior_holder_agent_id`` with a strictly older ``custody_token``) sends a late
        ``task.result``, stores it in ``team_services_late_work`` keyed by primary
        ``message_id`` (C05) without auto-adopting and atomically enqueues ``custody.moved``
        + ``ledger.fact(late_work)``. Unrelated non-holders are still strictly refused
        with ``not_holder`` (A5).
        """

        p = self.dialect.bind
        now_utc = _utc(now)
        now_text = _iso_utc(now_utc)

        def _lookup_former_holder(
            conn: Any,
            row: TeamTaskCustodyRecord,
        ) -> Optional[tuple[Optional[str], int]]:
            if not sender_agent_id:
                return None
            # Canonical lock order (C05): team_services_task_custody -> team_services_task_former_holders
            # -> team_services_late_work -> replay/outbox.
            matched = former_holder_match_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                task_id=task_id,
                agent_id=sender_agent_id,
                outcome_custody_token=outcome_custody_token,
                for_update=True,
            )
            if matched is not None:
                return matched[0], matched[1]
            # Backstop for rows where prior_holder_agent_id predates the former-holder table:
            # accept only when sender matches prior_holder_agent_id and carries an older token.
            if (
                row.prior_holder_agent_id == sender_agent_id
                and outcome_custody_token is not None
                and int(outcome_custody_token) >= 1
                and int(outcome_custody_token) < int(row.custody_token)
            ):
                return None, int(outcome_custody_token)
            return None

        def _try_record_former_holder_late_work(
            conn: Any,
            row: TeamTaskCustodyRecord,
        ) -> Optional[CustodyTransitionResult]:
            if (
                not sender_agent_id
                or not primary_message_id
                or result_body is None
                or (
                    sender_agent_id == row.holder_agent_id
                    and (
                        outcome_custody_token is None
                        or int(outcome_custody_token) == int(row.custody_token)
                    )
                )
            ):
                return None
            former_match = _lookup_former_holder(conn, row)
            if former_match is None:
                return None
            lost_reason, matched_token = former_match
            former_token = (
                int(outcome_custody_token)
                if outcome_custody_token is not None and int(outcome_custody_token) >= 1
                else int(matched_token)
            )

            status = (
                record_replay(conn, self.dialect, replay_admission)
                if replay_admission is not None
                else ReplayStatus.NEW
            )
            if status is not ReplayStatus.NEW:
                conn.commit()
                return CustodyTransitionResult(False, row, None, status)

            # C34: A cancelled task.result from a former holder displaced by adoption or stop
            # (or on an already-terminal task) is a benign stop acknowledgment, never adoptable late work.
            if outcome_state == "cancelled" and (
                row.is_terminal or lost_reason in {"adopted_elsewhere", "cancelled"}
            ):
                conn.commit()
                return CustodyTransitionResult(False, row, None, status)

            late_rec, inserted = insert_late_work_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                task_id=task_id,
                message_id=primary_message_id,
                copy_message_id=copy_message_id,
                former_holder_agent_id=sender_agent_id,
                former_custody_token=former_token,
                outcome_state=outcome_state,
                body=result_body,
                received_at=now_utc,
            )
            moved_seq = int(row.custody_sequence) + 1
            conn.execute(
                f"""UPDATE {TEAM_CUSTODY_TABLE}
                    SET custody_sequence = {p},
                        updated_at = {p}
                    WHERE team_id = {p} AND task_id = {p}""",
                (moved_seq, now_text, team_id, task_id),
            )
            updated_row = self._select_one(conn, team_id, task_id)
            assert updated_row is not None
            moved_entry = (
                insert_outbox_entry_in_tx(
                    conn,
                    self.dialect,
                    build_former_holder_moved_outbox(updated_row, sender_agent_id, former_token, moved_seq),
                )
                if build_former_holder_moved_outbox is not None
                else None
            )
            fact_entries: list[DurableOutboxEntry] = []
            if inserted and build_late_work_fact_outbox is not None:
                for fact_spec in build_late_work_fact_outbox(updated_row, late_rec):
                    fact_entries.append(insert_outbox_entry_in_tx(conn, self.dialect, fact_spec))
            conn.commit()
            return CustodyTransitionResult(
                applied=False,
                record=updated_row,
                outbox_entry=moved_entry,
                replay_status=status,
                refusal_code=None,
                extra_outbox_entries=tuple(fact_entries),
                late_work_recorded=late_rec,
            )

        with self._connect() as conn:
            conn.begin_write()
            prior_replay = self._existing_replay_status(conn, replay_admission)
            if prior_replay is not None:
                row = self._select_one(conn, team_id, task_id)
                conn.commit()
                return CustodyTransitionResult(False, row, None, prior_replay)

            row = self._select_one(conn, team_id, task_id, for_update=True)
            if row is None:
                # Untracked local-only tasks (for example local scheduled runs) have no custody row.
                status = (
                    record_replay(conn, self.dialect, replay_admission)
                    if replay_admission is not None
                    else ReplayStatus.NEW
                )
                conn.commit()
                return CustodyTransitionResult(False, None, None, status)

            if sender_is_team_services:
                status = (
                    record_replay(conn, self.dialect, replay_admission)
                    if replay_admission is not None
                    else ReplayStatus.NEW
                )
                # C13: team_services' own copy_to:[work.team] loop-back (such as _build_edge_failure)
                # on an already-terminal row is an idempotent no-op after recording replay.
                if status is not ReplayStatus.NEW or row.is_terminal:
                    conn.commit()
                    return CustodyTransitionResult(False, row, None, status)
            else:
                if row.is_terminal:
                    # C01/C17: Accept idempotent cancelled task.result matching the recorded holder
                    # (or prior holder) and custody_token if custody already transitioned to cancelled
                    # or withdrawn (for example when a compensating handback closed a stopping task first).
                    matching_cancelled_holder = (
                        row.state in {STATE_CANCELLED, STATE_WITHDRAWN}
                        and outcome_state == "cancelled"
                        and bool(sender_agent_id)
                        and sender_agent_id in {row.holder_agent_id, row.prior_holder_agent_id}
                        and (
                            row.custody_token == 0
                            or (outcome_custody_token is not None and int(outcome_custody_token) == row.custody_token)
                        )
                    )
                    if matching_cancelled_holder or (
                        outcome_state == "cancelled" and _lookup_former_holder(conn, row) is not None
                    ):
                        status = (
                            record_replay(conn, self.dialect, replay_admission)
                            if replay_admission is not None
                            else ReplayStatus.NEW
                        )
                        conn.commit()
                        return CustodyTransitionResult(False, row, None, status)
                    # C02: When decisions_ahead already closed the root row and forwarded the
                    # subtask result (for example after a >6s team_services outage during which
                    # the lead timed out and published its own root task.result), accept the
                    # lead's matching late root copy idempotently without disturbing custody
                    # or creating former-holder/late-work rows.
                    matching_decision_ahead_late_root = (
                        row.decision_ahead_result_forwarded
                        and outcome_state in {"completed", "partial"}
                        and bool(sender_agent_id)
                        and sender_agent_id == row.holder_agent_id
                        and (
                            row.custody_token == 0
                            or (
                                outcome_custody_token is not None
                                and int(outcome_custody_token) == row.custody_token
                            )
                        )
                    )
                    if matching_decision_ahead_late_root:
                        status = (
                            record_replay(conn, self.dialect, replay_admission)
                            if replay_admission is not None
                            else ReplayStatus.NEW
                        )
                        conn.commit()
                        _LOGGER.info(
                            "Ignored late lead root task.result copy because decisions_ahead already forwarded "
                            "and closed this root task. event=team_custody_decision_ahead_late_root_result_ignored "
                            "team=%s task_id=%s sender=%s custody_token=%s outcome_state=%s",
                            team_id,
                            task_id,
                            sender_agent_id,
                            row.custody_token,
                            outcome_state,
                        )
                        return CustodyTransitionResult(False, row, None, status)
                    conn.rollback()
                    return CustodyTransitionResult(
                        False,
                        row,
                        None,
                        ReplayStatus.NEW,
                        refusal_code="task_closed",
                        refusal_reason=f"task {task_id!r} is already closed in state {row.state!r}",
                    )
                if row.state != STATE_CLAIMED or not sender_agent_id or row.holder_agent_id != sender_agent_id:
                    late_outcome = _try_record_former_holder_late_work(conn, row)
                    if late_outcome is not None:
                        return late_outcome
                    conn.rollback()
                    return CustodyTransitionResult(
                        False,
                        row,
                        None,
                        ReplayStatus.NEW,
                        refusal_code="not_holder",
                        refusal_reason=(
                            f"sender {sender_agent_id!r} is not active holder {row.holder_agent_id!r} "
                            f"(state={row.state!r})"
                        ),
                    )
                if row.custody_token > 0:
                    if outcome_custody_token is None:
                        if outcome_state != "rejected":
                            conn.rollback()
                            return CustodyTransitionResult(
                                False,
                                row,
                                None,
                                ReplayStatus.NEW,
                                refusal_code="stale_custody",
                                refusal_reason=(
                                    f"custody_token is required while current custody_token is {row.custody_token}"
                                ),
                            )
                    elif int(outcome_custody_token) != row.custody_token:
                        late_outcome = _try_record_former_holder_late_work(conn, row)
                        if late_outcome is not None:
                            return late_outcome
                        conn.rollback()
                        return CustodyTransitionResult(
                            False,
                            row,
                            None,
                            ReplayStatus.NEW,
                            refusal_code="stale_custody",
                            refusal_reason=(
                                f"custody_token {outcome_custody_token} does not match current {row.custody_token}"
                            ),
                        )
                status = (
                    record_replay(conn, self.dialect, replay_admission)
                    if replay_admission is not None
                    else ReplayStatus.NEW
                )
                if status is not ReplayStatus.NEW:
                    conn.commit()
                    return CustodyTransitionResult(False, row, None, status)

            progress = _PROGRESS_FOR_OUTCOME.get(outcome_state, row.progress_state)
            if outcome_state in TERMINAL_CUSTODY_STATES:
                delete_after = (
                    now_utc + timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
                    if row.requester_target == "edge"
                    else now_utc
                )
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET state = {p},
                            progress_state = {p},
                            authority_token_json = NULL,
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            team_view_delete_after = {p},
                            ended_at = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (outcome_state, progress, _iso_utc(delete_after), now_text, now_text, team_id, task_id),
                )
                self._delete_pending_access_withdrawals_on_conn(conn, team_id, task_id)
            else:
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET progress_state = {p},
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (progress, now_text, team_id, task_id),
                )
            updated = self._select_one(conn, team_id, task_id)
            extra_records: list[TeamTaskCustodyRecord] = []
            extra_outbox_entries: list[DurableOutboxEntry] = []
            # A3 / C01 / C32: Atomically execute pre-approved forward_result_to_person inside the exact
            # same DB transaction as task closure for either a delegated subtask OR a schedule_run root.
            if (
                updated is not None
                and not sender_is_team_services
                and outcome_state in ("completed", "partial")
                and updated.decisions_ahead_json
                and build_decision_ahead_forward_outbox is not None
                and any(d.get("kind") == "forward_result_to_person" for d in updated.decisions_ahead)
            ):
                is_delegated_subtask = (
                    updated.parent_task_id is not None and updated.root_task_id != updated.task_id
                )
                is_scheduled_run_root = (
                    updated.origin == "schedule_run" and updated.root_task_id == updated.task_id
                )
                if is_delegated_subtask:
                    root_row = self._select_one(conn, team_id, updated.root_task_id, for_update=True)
                    if (
                        root_row is not None
                        and root_row.is_open
                        and root_row.stop_requested_at is None
                        and not root_row.request_paused
                        and root_row.requester_target == "edge"
                        and bool(root_row.requester_id)
                        and bool(root_row.delivery_ref)
                    ):
                        other_open_row = conn.execute(
                            f"""SELECT COUNT(*) FROM {TEAM_CUSTODY_TABLE}
                                WHERE team_id = {p}
                                  AND root_task_id = {p}
                                  AND task_id != {p}
                                  AND task_id != {p}
                                  AND state IN ({p}, {p}, {p})""",
                            (
                                team_id,
                                updated.root_task_id,
                                updated.root_task_id,
                                updated.task_id,
                                STATE_QUEUED,
                                STATE_CLAIMED,
                                STATE_HANDED_BACK,
                            ),
                        ).fetchone()
                        other_open_count = int(other_open_row[0]) if other_open_row is not None else 0
                        if other_open_count == 0:
                            forward_specs = tuple(build_decision_ahead_forward_outbox(updated, root_row))
                            if forward_specs:
                                root_delete_after = now_utc + timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
                                conn.execute(
                                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                                        SET state = {p},
                                            progress_state = {p},
                                            authority_token_json = NULL,
                                            team_view_sequence = team_view_sequence + 1,
                                            team_view_dirty = 1,
                                            team_view_delete_after = {p},
                                            ended_at = {p},
                                            updated_at = {p},
                                            decision_ahead_forwarded_at = {p}
                                        WHERE team_id = {p} AND task_id = {p}""",
                                    (
                                        outcome_state,
                                        progress,
                                        _iso_utc(root_delete_after),
                                        now_text,
                                        now_text,
                                        now_text,
                                        team_id,
                                        root_row.task_id,
                                    ),
                                )
                                conn.execute(
                                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                                        SET decision_ahead_forwarded_at = {p}
                                        WHERE team_id = {p} AND task_id = {p}""",
                                    (now_text, team_id, updated.task_id),
                                )
                                refreshed_sub = self._select_one(conn, team_id, updated.task_id)
                                if refreshed_sub is not None:
                                    updated = refreshed_sub
                                self._delete_pending_access_withdrawals_on_conn(conn, team_id, root_row.task_id)
                                updated_root = self._select_one(conn, team_id, root_row.task_id)
                                if updated_root is not None:
                                    extra_records.append(updated_root)
                                for spec in forward_specs:
                                    extra_outbox_entries.append(insert_outbox_entry_in_tx(conn, self.dialect, spec))
                elif (
                    is_scheduled_run_root
                    and updated.stop_requested_at is None
                    and not updated.request_paused
                    and updated.requester_target == "agent"
                    and bool(updated.requester_id)
                    and bool(updated.delivery_ref)
                ):
                    # C35 / F3: Only forward lead-reporting schedule runs (requester_target == 'agent');
                    # edge-replying schedule runs already send task.result straight to the gateway.
                    # Mark decision_ahead_forwarded_at atomically ONLY when forward_specs are enqueued.
                    other_open_row = conn.execute(
                        f"""SELECT COUNT(*) FROM {TEAM_CUSTODY_TABLE}
                            WHERE team_id = {p}
                              AND root_task_id = {p}
                              AND task_id != {p}
                              AND state IN ({p}, {p}, {p})""",
                        (
                            team_id,
                            updated.task_id,
                            updated.task_id,
                            STATE_QUEUED,
                            STATE_CLAIMED,
                            STATE_HANDED_BACK,
                        ),
                    ).fetchone()
                    other_open_count = int(other_open_row[0]) if other_open_row is not None else 0
                    if other_open_count == 0:
                        forward_specs = tuple(build_decision_ahead_forward_outbox(updated, updated))
                        if forward_specs:
                            conn.execute(
                                f"""UPDATE {TEAM_CUSTODY_TABLE}
                                    SET decision_ahead_forwarded_at = {p},
                                        updated_at = {p}
                                    WHERE team_id = {p} AND task_id = {p}""",
                                (now_text, now_text, team_id, updated.task_id),
                            )
                            refreshed_run = self._select_one(conn, team_id, updated.task_id)
                            if refreshed_run is not None:
                                updated = refreshed_run
                            for spec in forward_specs:
                                extra_outbox_entries.append(insert_outbox_entry_in_tx(conn, self.dialect, spec))
            conn.commit()
            return CustodyTransitionResult(
                True,
                updated,
                None,
                status,
                extra_records=tuple(extra_records),
                extra_outbox_entries=tuple(extra_outbox_entries),
            )

    def record_task_request_refused(
        self,
        *,
        team_id: str,
        task_id: str,
        refused_message_id: str,
        sender_agent_id: Optional[str],
        sender_roles: frozenset[str],
        sender_agent_types: frozenset[str],
        sender_agent_type: Optional[str],
        sender_session_role: Optional[str],
        now: datetime,
        reason: str = "edge_not_allowed",
        replay_admission: Optional[ReplayAdmission] = None,
        build_edge_failure_outbox: Optional[Callable[[TeamTaskCustodyRecord], NewDurableOutboxEntry]] = None,
    ) -> CustodyTransitionResult:
        """Close an open custody row (``queued`` or ``claimed``) to ``rejected`` on target refusal.

        The ``work.team`` request copy carries the primary frame's ``message_id`` in
        ``causation_id``, which ``team_services`` stores as ``dispatch_message_id``.
        Closing custody therefore requires BOTH a matching ``refused_message_id ==
        row.dispatch_message_id`` and an authorized refusing sender:

        - On ``queued`` rows: an eligible target (``_claimant_matches_target``).
        - On ``claimed`` rows: the current ``holder_agent_id``, or a replacement lead on
          ``lead_host`` taking over an edge-bound agent-targeted root task (never a peer
          worker on a claimed pool row).

        If the refusal arrives before the ``task.request`` copy commits, an early-refusal
        record is stored and applied only when the arriving copy matches both target
        eligibility and ``refused_message_id == req.dispatch_message_id``.
        """

        p = self.dialect.bind
        now_utc = _utc(now)
        now_text = _iso_utc(now_utc)

        with self._connect() as conn:
            conn.begin_write()
            self._lock_task_copy_refusal(conn, team_id, task_id)
            if replay_admission is not None:
                status = record_replay(conn, self.dialect, replay_admission)
                if status is not ReplayStatus.NEW:
                    existing = self._select_one(conn, team_id, task_id)
                    conn.commit()
                    return CustodyTransitionResult(False, existing, None, status)
            else:
                status = ReplayStatus.NEW

            row = self._select_one(conn, team_id, task_id, for_update=True)
            if row is None:
                if sender_agent_id and refused_message_id:
                    self._insert_early_refusal_in_tx(
                        conn,
                        team_id=team_id,
                        task_id=task_id,
                        sender_agent_id=sender_agent_id,
                        sender_roles=sender_roles,
                        sender_agent_types=sender_agent_types,
                        sender_agent_type=sender_agent_type,
                        sender_session_role=sender_session_role,
                        reason=reason or "edge_not_allowed",
                        refused_message_id=refused_message_id,
                        now=now_utc,
                        now_text=now_text,
                    )
                    conn.commit()
                    return CustodyTransitionResult(
                        False,
                        None,
                        None,
                        status,
                        refusal_reason="early_refusal_recorded",
                    )
                conn.commit()
                return CustodyTransitionResult(
                    False,
                    None,
                    None,
                    status,
                    refusal_code="task_unknown",
                    refusal_reason="task_request_copy_not_recorded",
                )

            matches_dispatch = bool(refused_message_id and row.dispatch_message_id == refused_message_id)
            matches_target = bool(
                sender_agent_id
                and _claimant_matches_target(
                    row,
                    claimant_agent_id=sender_agent_id,
                    claimant_agent_type=sender_agent_type,
                    claimant_roles=sender_roles,
                    claimant_agent_types=sender_agent_types,
                    claimant_session_role=sender_session_role,
                )
            )
            is_gone_lead_takeover = bool(
                row.target_kind == "agent"
                and row.parent_task_id is None
                and row.requester_target == "edge"
                and sender_session_role == "lead"
                and "lead_host" in sender_roles
            )
            eligible = bool(
                matches_dispatch
                and sender_agent_id
                and (
                    (row.state == STATE_QUEUED and matches_target)
                    or (
                        row.state == STATE_CLAIMED
                        and (sender_agent_id == row.holder_agent_id or is_gone_lead_takeover)
                    )
                )
            )
            if not eligible:
                conn.commit()
                return CustodyTransitionResult(
                    False,
                    row,
                    None,
                    status,
                    refusal_reason="refusal_not_eligible_for_open_request",
                )

            delete_after = now_utc + timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
            if row.state == STATE_CLAIMED:
                prior_holder = row.holder_agent_id or row.prior_holder_agent_id
                next_custody_token = max(1, int(row.custody_token) + 1)
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET state = {p},
                            progress_state = 'abandoned',
                            prior_holder_agent_id = {p},
                            custody_token = {p},
                            holder_agent_id = NULL,
                            holder_runtime_id = NULL,
                            holder_agent_type = NULL,
                            holder_session_id = NULL,
                            custody_window_json = NULL,
                            authority_token_json = NULL,
                            custody_sequence = custody_sequence + 1,
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            team_view_delete_after = {p},
                            ended_at = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (
                        STATE_REJECTED,
                        prior_holder,
                        next_custody_token,
                        _iso_utc(delete_after),
                        now_text,
                        now_text,
                        team_id,
                        task_id,
                    ),
                )
            else:
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET state = {p},
                            progress_state = 'abandoned',
                            authority_token_json = NULL,
                            custody_sequence = custody_sequence + 1,
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            team_view_delete_after = {p},
                            ended_at = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (STATE_REJECTED, _iso_utc(delete_after), now_text, now_text, team_id, task_id),
                )
            self._delete_pending_access_withdrawals_on_conn(conn, team_id, task_id)
            updated = self._select_one(conn, team_id, task_id)
            assert updated is not None
            outbox_entry = (
                insert_outbox_entry_in_tx(conn, self.dialect, build_edge_failure_outbox(updated))
                if updated.requester_target == "edge" and build_edge_failure_outbox is not None
                else None
            )
            conn.commit()
            return CustodyTransitionResult(True, updated, outbox_entry, status)

    def record_task_handback_copy(
        self,
        *,
        team_id: str,
        task_id: str,
        sender_agent_id: Optional[str],
        disposition: str,
        handback_custody_token: Optional[int],
        now: datetime,
        reason: Optional[str] = None,
        handback_id: Optional[str] = None,
        sender_roles: frozenset[str] = frozenset(),
        sender_agent_types: frozenset[str] = frozenset(),
        sender_agent_type: Optional[str] = None,
        sender_session_role: Optional[str] = None,
        schedule_occurrence_seed: Optional[ScheduleOccurrenceHandbackSeed] = None,
        replay_admission: Optional[ReplayAdmission] = None,
        build_edge_failure_outbox: Optional[Callable[[TeamTaskCustodyRecord], NewDurableOutboxEntry]] = None,
    ) -> CustodyTransitionResult:
        """Enforce open-claim + holder + C01 omitted-token guard and transition custody on ``task.handback``."""

        p = self.dialect.bind
        now_utc = _utc(now)
        now_text = _iso_utc(now_utc)
        normalized_handback_id = (
            str(handback_id).strip() if isinstance(handback_id, str) and handback_id.strip() else None
        )

        with self._connect() as conn:
            conn.begin_write()
            prior_replay = self._existing_replay_status(conn, replay_admission)
            if prior_replay is not None:
                row = self._select_one(conn, team_id, task_id)
                conn.commit()
                return CustodyTransitionResult(False, row, None, prior_replay)

            row = self._select_one(conn, team_id, task_id, for_update=True)
            if row is None:
                # C02: Locally-claimed scheduled worker runs have no prior task.request copy on work.team.
                # When verified against ScheduleStore.worker_records, seed a STATE_HANDED_BACK row so
                # the lead's subsequent pool redispatch with body.reassignment follows the normal path.
                if schedule_occurrence_seed is not None and sender_agent_id:
                    if handback_custody_token is not None and int(handback_custody_token) != 1:
                        conn.rollback()
                        return CustodyTransitionResult(
                            False,
                            None,
                            None,
                            ReplayStatus.NEW,
                            refusal_code="stale_custody",
                            refusal_reason=(
                                f"seeded scheduled handback custody_token {handback_custody_token} must be 1 or omitted"
                            ),
                        )
                    seeded_token = 1
                    seeded_created = _iso_utc(schedule_occurrence_seed.created_at)
                    inserted = conn.execute(
                        f"""INSERT INTO {TEAM_CUSTODY_TABLE} (
                                team_id, task_id, root_task_id, parent_task_id, request_id, task_number,
                                origin, requester_id, requester_target, target_kind, target_id,
                                dispatch_message_id, state, progress_state,
                                holder_agent_id, holder_runtime_id, holder_agent_type, holder_session_id,
                                prior_holder_agent_id, last_handback_id, stop_requested_at,
                                custody_token, custody_sequence, custody_window_json, authority_token_json,
                                person_ref, schedule_id, objective_id, delivery_ref, conversation_id,
                                team_view_sequence, team_view_dirty, team_view_delete_after,
                                copy_expires_at, created_at, claimed_at, updated_at, ended_at
                            ) VALUES (
                                {", ".join([p] * 38)}
                            ) ON CONFLICT (team_id, task_id) DO NOTHING""",
                        (
                            team_id,
                            task_id,
                            task_id,
                            None,
                            task_id,
                            1,
                            schedule_occurrence_seed.origin,
                            SCHEDULE_OCCURRENCE_REQUESTER,
                            "edge",
                            "pool",
                            schedule_occurrence_seed.target_id,
                            f"sched_handback_{task_id}",
                            STATE_HANDED_BACK,
                            "not_started",
                            None,
                            None,
                            None,
                            None,
                            sender_agent_id,
                            normalized_handback_id,
                            None,
                            seeded_token,
                            1,
                            None,
                            None,
                            schedule_occurrence_seed.person_ref,
                            schedule_occurrence_seed.schedule_id,
                            None,
                            None,
                            None,
                            1,
                            1,
                            None,
                            None,
                            seeded_created,
                            seeded_created,
                            now_text,
                            None,
                        ),
                    )
                    if int(inserted.rowcount or 0) == 1:
                        status = (
                            record_replay(conn, self.dialect, replay_admission)
                            if replay_admission is not None
                            else ReplayStatus.NEW
                        )
                        stored = self._select_one(conn, team_id, task_id)
                        conn.commit()
                        return CustodyTransitionResult(True, stored, None, status)
                    # A concurrent writer inserted the row; re-lock and continue through normal validation.
                    row = self._select_one(conn, team_id, task_id, for_update=True)
                if row is None:
                    conn.rollback()
                    return CustodyTransitionResult(
                        False, None, None, ReplayStatus.NEW, refusal_code="task_unknown", refusal_reason="task not found"
                    )
            if (
                row.state == STATE_HANDED_BACK
                and bool(sender_agent_id)
                and row.prior_holder_agent_id == sender_agent_id
                and (
                    (normalized_handback_id is not None and row.last_handback_id == normalized_handback_id)
                    or (
                        schedule_occurrence_seed is not None
                        and row.requester_id == SCHEDULE_OCCURRENCE_REQUESTER
                        and row.last_handback_id == normalized_handback_id
                    )
                )
                and (
                    handback_custody_token is None
                    or int(handback_custody_token) == row.custody_token
                )
            ):
                # C59(4) / F21: A lost concurrent seed insert race (ON CONFLICT DO NOTHING) or
                # retried handback whose prior_holder, handback_id, and custody_token already
                # match STATE_HANDED_BACK is an idempotent duplicate, never not_holder.
                status = (
                    record_replay(conn, self.dialect, replay_admission)
                    if replay_admission is not None
                    else ReplayStatus.DUPLICATE
                )
                if status is ReplayStatus.NEW:
                    status = ReplayStatus.DUPLICATE
                conn.commit()
                return CustodyTransitionResult(False, row, None, status)
            if row.is_terminal:
                # C17: Accept idempotent compensating not_started handback from the recorded holder
                # (or prior holder) when a cancelled result or withdrawal already closed the row.
                matching_stopped_handback = (
                    row.state in {STATE_CANCELLED, STATE_WITHDRAWN}
                    and disposition == "not_started"
                    and bool(sender_agent_id)
                    and sender_agent_id in {row.holder_agent_id, row.prior_holder_agent_id}
                    and (
                        row.custody_token == 0
                        or handback_custody_token is None
                        or int(handback_custody_token) == row.custody_token
                    )
                )
                if matching_stopped_handback:
                    status = (
                        record_replay(conn, self.dialect, replay_admission)
                        if replay_admission is not None
                        else ReplayStatus.NEW
                    )
                    conn.commit()
                    return CustodyTransitionResult(False, row, None, status)
                conn.rollback()
                return CustodyTransitionResult(
                    False,
                    row,
                    None,
                    ReplayStatus.NEW,
                    refusal_code="task_closed",
                    refusal_reason=f"task {task_id!r} is already closed in state {row.state!r}",
                )
            early_queued_handback = False
            if (
                row.state == STATE_QUEUED
                and disposition == "not_started"
                and handback_custody_token is None
                and sender_agent_id
            ):
                # F12 (GEN-3/FA-4/CON-5): An unconfirmed confirmation-timeout handback can arrive
                # while the row is still STATE_QUEUED (either because task.claimed was cancelled in
                # the local outbox, delayed in transit, or absent after restart). Accept it only
                # from an eligible target claimant so the row transitions out of STATE_QUEUED and
                # any delayed task.claimed can never confirm the timed-out worker.
                if sender_roles:
                    early_queued_handback = _claimant_matches_target(
                        row,
                        claimant_agent_id=sender_agent_id,
                        claimant_agent_type=sender_agent_type,
                        claimant_roles=sender_roles,
                        claimant_agent_types=sender_agent_types,
                        claimant_session_role=sender_session_role,
                    )
                else:
                    early_queued_handback = (
                        (row.target_kind == "agent" and row.target_id == sender_agent_id)
                        or row.target_kind == "pool"
                    )
            if not early_queued_handback and (
                row.state != STATE_CLAIMED or not sender_agent_id or row.holder_agent_id != sender_agent_id
            ):
                conn.rollback()
                return CustodyTransitionResult(
                    False,
                    row,
                    None,
                    ReplayStatus.NEW,
                    refusal_code="not_holder",
                    refusal_reason=(
                        f"sender {sender_agent_id!r} is not active holder {row.holder_agent_id!r} "
                        f"(state={row.state!r})"
                    ),
                )
            if handback_custody_token is None:
                # C01/C34: omitted custody_token is valid ONLY for unconfirmed not_started handbacks
                # while the active holder has not advanced progress past initial claim ('accepted'),
                # or for an early unconfirmed queued not_started handback from an eligible claimant (F12).
                if not (
                    disposition == "not_started"
                    and (early_queued_handback or row.state == STATE_CLAIMED)
                    and row.progress_state in {"not_started", "accepted"}
                ):
                    conn.rollback()
                    return CustodyTransitionResult(
                        False,
                        row,
                        None,
                        ReplayStatus.NEW,
                        refusal_code="stale_custody",
                        refusal_reason="omitted custody_token is allowed only for unstarted claimed not_started handback",
                    )
            elif int(handback_custody_token) != row.custody_token:
                conn.rollback()
                return CustodyTransitionResult(
                    False,
                    row,
                    None,
                    ReplayStatus.NEW,
                    refusal_code="stale_custody",
                    refusal_reason=(
                        f"handback custody_token {handback_custody_token} does not match current {row.custody_token}"
                    ),
                )

            if replay_admission is not None:
                status = record_replay(conn, self.dialect, replay_admission)
                if status is not ReplayStatus.NEW:
                    conn.commit()
                    return CustodyTransitionResult(False, row, None, status)
            else:
                status = ReplayStatus.NEW

            prior_holder = row.holder_agent_id or sender_agent_id
            if row.holder_agent_id and int(row.custody_token) >= 1:
                record_former_holder_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    task_id=task_id,
                    holder_agent_id=row.holder_agent_id,
                    custody_token=int(row.custody_token),
                    lost_reason=str(reason or "handback").strip() or "handback",
                    lost_at=now_utc,
                )
            # C43: An early unconfirmed not_started handback on STATE_QUEUED abandons the attempt before
            # task.claimed reached team_services. Advance custody_token by 1 so the abandoned attempt
            # consumes an epoch matching the worker's post-timeout min_custody_token floor (max(2, token+1)),
            # ensuring attempt 2 on the same worker receives custody_token = 2 instead of stale token 1.
            next_custody_token = row.custody_token + 1 if early_queued_handback else row.custody_token

            if row.stop_requested:
                # C12: Once task.stop has been recorded on a claimed task, a handback from the
                # active holder (lease loss or contract drain before receiving task.stop) transitions
                # directly to STATE_WITHDRAWN so no replacement worker can claim a stopped task and
                # UA1_TEAM_VIEW_<team> is deleted immediately.
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET state = {p},
                            progress_state = 'cancelled',
                            prior_holder_agent_id = {p},
                            last_handback_id = {p},
                            custody_token = {p},
                            holder_agent_id = NULL,
                            holder_runtime_id = NULL,
                            holder_agent_type = NULL,
                            holder_session_id = NULL,
                            custody_window_json = NULL,
                            authority_token_json = NULL,
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            team_view_delete_after = {p},
                            ended_at = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (
                        STATE_WITHDRAWN,
                        prior_holder,
                        normalized_handback_id,
                        next_custody_token,
                        now_text,
                        now_text,
                        now_text,
                        team_id,
                        task_id,
                    ),
                )
                self._delete_pending_access_withdrawals_on_conn(conn, team_id, task_id)
                updated = self._select_one(conn, team_id, task_id)
                conn.commit()
                return CustodyTransitionResult(True, updated, None, status)

            # F13: Only terminally fail an edge-bound task on not_started handback when
            # reason=='custody_confirmation_timeout' and target_kind=='agent' (no agent requester or
            # pool redispatch path). Pool tasks and lease-loss/drain handbacks transition cleanly to
            # STATE_HANDED_BACK so they remain redispatchable/claimable.
            if (
                row.requester_target == "edge"
                and disposition == "not_started"
                and row.target_kind == "agent"
                and reason == "custody_confirmation_timeout"
            ):
                # C01/C20: edge-bound named-agent confirmation timeout never strands in handed_back; emit
                # signed failed task.result from team_services (which bypasses gateway holder checks) and
                # immediately revoke holder and delete the UA1_TEAM_VIEW_<team> entry.
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET state = {p},
                            progress_state = 'failed',
                            prior_holder_agent_id = {p},
                            last_handback_id = {p},
                            custody_token = {p},
                            holder_agent_id = NULL,
                            holder_runtime_id = NULL,
                            holder_agent_type = NULL,
                            holder_session_id = NULL,
                            custody_window_json = NULL,
                            authority_token_json = NULL,
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            team_view_delete_after = {p},
                            ended_at = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (
                        STATE_FAILED,
                        prior_holder,
                        normalized_handback_id,
                        next_custody_token,
                        now_text,
                        now_text,
                        now_text,
                        team_id,
                        task_id,
                    ),
                )
                updated = self._select_one(conn, team_id, task_id)
                assert updated is not None
                outbox_entry = (
                    insert_outbox_entry_in_tx(conn, self.dialect, build_edge_failure_outbox(updated))
                    if build_edge_failure_outbox is not None
                    else None
                )
                conn.commit()
                return CustodyTransitionResult(True, updated, outbox_entry, status)

            # C42: Clear from_checkpoint_json only once a holder actually started work from it
            # (disposition != 'not_started'); a not_started handback (including an F12 early-queued
            # timeout handback before any claim) preserves the pending checkpoint for the next claimant.
            next_from_checkpoint_json = row.from_checkpoint_json if disposition == "not_started" else None
            conn.execute(
                f"""UPDATE {TEAM_CUSTODY_TABLE}
                    SET state = {p},
                        progress_state = 'not_started',
                        prior_holder_agent_id = {p},
                        last_handback_id = {p},
                        custody_token = {p},
                        holder_agent_id = NULL,
                        holder_runtime_id = NULL,
                        holder_agent_type = NULL,
                        holder_session_id = NULL,
                        custody_window_json = NULL,
                        from_checkpoint_json = {p},
                        team_view_sequence = team_view_sequence + 1,
                        team_view_dirty = 1,
                        updated_at = {p}
                    WHERE team_id = {p} AND task_id = {p}""",
                (
                    STATE_HANDED_BACK,
                    prior_holder,
                    normalized_handback_id,
                    next_custody_token,
                    next_from_checkpoint_json,
                    now_text,
                    team_id,
                    task_id,
                ),
            )
            updated = self._select_one(conn, team_id, task_id)
            conn.commit()
            return CustodyTransitionResult(True, updated, None, status)

    def record_task_progress_or_account_copy(
        self,
        *,
        team_id: str,
        task_id: str,
        sender_agent_id: Optional[str],
        custody_token: Optional[int],
        progress_state: Optional[str],
        now: datetime,
        replay_admission: Optional[ReplayAdmission] = None,
        require_custody_token: bool = False,
        build_decision_ahead_progress_outbox: Optional[
            Callable[[TeamTaskCustodyRecord, TeamTaskCustodyRecord], Sequence[NewDurableOutboxEntry]]
        ] = None,
        steering_seen: Optional[str] = None,
        build_steering_seen_fact: Optional[
            Callable[[TeamTaskCustodyRecord, TeamTaskCustodyRecord, str, str], Optional[NewDurableOutboxEntry]]
        ] = None,
        account_steer_id: Optional[str] = None,
        account_stage_type: Optional[str] = None,
        account_body: Optional[Mapping[str, Any]] = None,
        build_lead_steer_outbox: Optional[Callable[[SteeringSessionRecord], NewDurableOutboxEntry]] = None,
    ) -> CustodyTransitionResult:
        """Enforce open-claim + holder + custody_token on ``task.progress`` / ``task.account`` copies."""

        p = self.dialect.bind
        now_text = _iso_utc(now)

        with self._connect() as conn:
            conn.begin_write()
            try:
                prior_replay = self._existing_replay_status(conn, replay_admission)
                if prior_replay is not None:
                    row = self._select_one(conn, team_id, task_id)
                    conn.commit()
                    return CustodyTransitionResult(False, row, None, prior_replay)

                row = self._select_one(conn, team_id, task_id, for_update=True)
                if row is None:
                    conn.rollback()
                    return CustodyTransitionResult(
                        False, None, None, ReplayStatus.NEW, refusal_code="task_unknown", refusal_reason="task not found"
                    )
                if row.is_terminal:
                    conn.rollback()
                    return CustodyTransitionResult(
                        False,
                        row,
                        None,
                        ReplayStatus.NEW,
                        refusal_code="task_closed",
                        refusal_reason=f"task {task_id!r} is already closed in state {row.state!r}",
                    )
                if row.state != STATE_CLAIMED or not sender_agent_id or row.holder_agent_id != sender_agent_id:
                    conn.rollback()
                    return CustodyTransitionResult(
                        False,
                        row,
                        None,
                        ReplayStatus.NEW,
                        refusal_code="not_holder",
                        refusal_reason=(
                            f"sender {sender_agent_id!r} is not active holder {row.holder_agent_id!r} "
                            f"(state={row.state!r})"
                        ),
                    )
                if row.custody_token > 0:
                    if custody_token is None:
                        if require_custody_token:
                            conn.rollback()
                            return CustodyTransitionResult(
                                False,
                                row,
                                None,
                                ReplayStatus.NEW,
                                refusal_code="stale_custody",
                                refusal_reason=(
                                    f"custody_token is required while current custody_token is {row.custody_token}"
                                ),
                            )
                    elif int(custody_token) != row.custody_token:
                        conn.rollback()
                        return CustodyTransitionResult(
                            False,
                            row,
                            None,
                            ReplayStatus.NEW,
                            refusal_code="stale_custody",
                            refusal_reason=f"custody_token {custody_token} does not match current {row.custody_token}",
                        )
                if replay_admission is not None:
                    status = record_replay(conn, self.dialect, replay_admission)
                    if status is not ReplayStatus.NEW:
                        conn.commit()
                        return CustodyTransitionResult(False, row, None, status)
                else:
                    status = ReplayStatus.NEW

                mapped = _PROGRESS_FOR_TASK_PROGRESS.get(progress_state or "", progress_state or row.progress_state)
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET progress_state = {p},
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (mapped, now_text, team_id, task_id),
                )
                updated = self._select_one(conn, team_id, task_id)
                extra_outbox_entries: list[DurableOutboxEntry] = []
                steering_account_result: Optional[SteeringAccountIngestResult] = None
                # A3: Atomically enqueue pre-approved forward_progress_to_person person.notify +
                # ledger.fact(decision_ahead_used) inside the same transaction while root is open.
                if (
                    updated is not None
                    and updated.decisions_ahead_json
                    and build_decision_ahead_progress_outbox is not None
                    and any(d.get("kind") == "forward_progress_to_person" for d in updated.decisions_ahead)
                ):
                    is_delegated_subtask = (
                        updated.parent_task_id is not None and updated.root_task_id != updated.task_id
                    )
                    is_scheduled_run_root = (
                        updated.origin == "schedule_run" and updated.root_task_id == updated.task_id
                    )
                    if is_delegated_subtask:
                        target_root = self._select_one(conn, team_id, updated.root_task_id)
                        can_forward_progress = (
                            target_root is not None
                            and target_root.is_open
                            and target_root.stop_requested_at is None
                            and not target_root.request_paused
                            and target_root.requester_target == "edge"
                            and bool(target_root.requester_id)
                            and bool(target_root.delivery_ref)
                        )
                    elif is_scheduled_run_root:
                        # C35: Never duplicate progress for edge-replying schedule runs; forward only
                        # lead-reporting schedule runs (requester_target == 'agent').
                        target_root = updated
                        can_forward_progress = (
                            target_root.is_open
                            and target_root.stop_requested_at is None
                            and not target_root.request_paused
                            and target_root.requester_target == "agent"
                            and bool(target_root.requester_id)
                            and bool(target_root.delivery_ref)
                        )
                    else:
                        target_root = None
                        can_forward_progress = False
                    if can_forward_progress and target_root is not None:
                        progress_specs = tuple(build_decision_ahead_progress_outbox(updated, target_root))
                        for spec in progress_specs:
                            extra_outbox_entries.append(insert_outbox_entry_in_tx(conn, self.dialect, spec))
                if updated is not None and steering_seen and sender_agent_id:
                    root_for_seen = (
                        updated
                        if updated.task_id == updated.root_task_id
                        else self._select_one(conn, team_id, updated.root_task_id)
                    )

                    def _build_seen_fact(steer_id_val: str, holder_id_val: str) -> Optional[NewDurableOutboxEntry]:
                        if build_steering_seen_fact is None or root_for_seen is None:
                            return None
                        return build_steering_seen_fact(updated, root_for_seen, steer_id_val, holder_id_val)

                    seen_entries = record_steering_seen_in_tx(
                        conn,
                        self.dialect,
                        team_id=team_id,
                        task_id=updated.task_id,
                        root_task_id=updated.root_task_id,
                        steering_seen=steering_seen,
                        sender_agent_id=sender_agent_id,
                        now=now,
                        build_steering_seen_fact=_build_seen_fact,
                    )
                    extra_outbox_entries.extend(seen_entries)
                # C18: Record task.account into the steering session inside the same transaction as
                # the custody paused update + replay ledger (follows C14 lock order: custody -> session -> targets).
                if (
                    updated is not None
                    and account_steer_id
                    and account_stage_type
                    and account_body is not None
                    and build_lead_steer_outbox is not None
                ):
                    def _is_task_open(tx_conn: Any, tid: str) -> bool:
                        rec = self._select_one(tx_conn, team_id, tid)
                        return rec is not None and rec.is_open and not rec.stop_requested

                    steering_account_result = record_steering_account_in_tx(
                        conn,
                        self.dialect,
                        team_id=team_id,
                        task_id=updated.task_id,
                        steer_id=account_steer_id,
                        stage_type=account_stage_type,
                        account_body=account_body,
                        now=now,
                        is_task_open=_is_task_open,
                        build_lead_steer_outbox=build_lead_steer_outbox,
                        record_person_steer_message=self._update_person_steer_message_on_conn,
                    )
                    if (
                        steering_account_result.lead_triggered
                        and steering_account_result.lead_outbox_entry is not None
                    ):
                        extra_outbox_entries.append(steering_account_result.lead_outbox_entry)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            return CustodyTransitionResult(
                True,
                updated,
                None,
                status,
                extra_outbox_entries=tuple(extra_outbox_entries),
                steering_account_result=steering_account_result,
            )

    def mark_delivery_receipt(
        self,
        *,
        team_id: str,
        task_id: str,
        now: datetime,
    ) -> Optional[TeamTaskCustodyRecord]:
        """Schedule immediate ``UA1_TEAM_VIEW_<team>`` deletion when gateway acknowledges delivery."""

        p = self.dialect.bind
        now_text = _iso_utc(now)
        with self._connect() as conn:
            conn.begin_write()
            row = self._select_one(conn, team_id, task_id, for_update=True)
            if row is None or not row.is_terminal:
                conn.commit()
                return None
            conn.execute(
                f"""UPDATE {TEAM_CUSTODY_TABLE}
                    SET team_view_delete_after = {p},
                        team_view_sequence = team_view_sequence + 1,
                        team_view_dirty = 1,
                        updated_at = {p}
                    WHERE team_id = {p} AND task_id = {p}""",
                (now_text, now_text, team_id, task_id),
            )
            updated = self._select_one(conn, team_id, task_id)
            conn.commit()
            return updated

    def expire_unsent_copies(
        self,
        *,
        team_id: str,
        now: datetime,
        clock_skew_seconds: int = 30,
        limit: int = 200,
    ) -> list[TeamTaskCustodyRecord]:
        """Transition expired unclaimed ``queued`` copies to ``expired_unsent`` (Step 1 open point)."""

        p = self.dialect.bind
        now_utc = _utc(now)
        now_text = _iso_utc(now_utc)
        cutoff_text = _iso_utc(now_utc - timedelta(seconds=clock_skew_seconds))
        expired: list[TeamTaskCustodyRecord] = []

        with self._connect() as conn:
            conn.begin_write()
            lock = self._lock_clause()
            # F25: Select candidate expired task_ids first, then lock rows in canonical
            # ORDER BY team_id ASC, task_id ASC matching depart_person_tasks to prevent PG AB-BA deadlocks.
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND task_id IN (
                          SELECT task_id FROM {TEAM_CUSTODY_TABLE}
                          WHERE team_id = {p}
                            AND state = {p}
                            AND copy_expires_at IS NOT NULL
                            AND copy_expires_at < {p}
                          ORDER BY copy_expires_at ASC, task_id ASC
                          LIMIT {p}
                      )
                      AND state = {p}
                      AND copy_expires_at IS NOT NULL
                      AND copy_expires_at < {p}
                    ORDER BY team_id ASC, task_id ASC{lock}""",
                (
                    team_id,
                    team_id,
                    STATE_QUEUED,
                    cutoff_text,
                    max(1, int(limit)),
                    STATE_QUEUED,
                    cutoff_text,
                ),
            ).fetchall()
            for raw_row in rows:
                task_id = str(raw_row["task_id"])
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET state = {p},
                            progress_state = 'abandoned',
                            authority_token_json = NULL,
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            team_view_delete_after = {p},
                            ended_at = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p} AND state = {p}""",
                    (STATE_EXPIRED_UNSENT, now_text, now_text, now_text, team_id, task_id, STATE_QUEUED),
                )
                self._delete_pending_access_withdrawals_on_conn(conn, team_id, task_id)
                updated = self._select_one(conn, team_id, task_id)
                if updated is not None and updated.state == STATE_EXPIRED_UNSENT:
                    expired.append(updated)
            conn.execute(
                f"DELETE FROM {TEAM_EARLY_STOPS_TABLE} WHERE team_id = {p} AND expires_at < {p}",
                (team_id, now_text),
            )
            conn.commit()
        return expired

    def _apply_stop_transition_in_tx(
        self,
        conn: Any,
        *,
        team_id: str,
        row: TeamTaskCustodyRecord,
        stop_id: str,
        now_text: str,
        replay_status: ReplayStatus,
        build_forward_stop_outbox: Optional[Callable[[TeamTaskCustodyRecord], NewDurableOutboxEntry]] = None,
        scrub_authority: bool = False,
    ) -> CustodyStopResult:
        """Apply the single shared custody stop state transition inside an open write transaction (C01, C06).

        - Terminal rows return ``already_terminal`` unchanged.
        - Unclaimed rows (``queued`` or ``handed_back``) transition immediately to
          ``STATE_WITHDRAWN`` with ``authority_token_json = NULL``, ``stopped_by_stop_id``
          set to the first stopper, and ``team_view_delete_after = now``.
        - Claimed rows stay ``STATE_CLAIMED`` with ``stop_requested_at`` and
          ``stopped_by_stop_id`` set (preserving holder and ``custody_token`` so the holder's
          cancelled ``task.result`` transitions cleanly) and atomically enqueue ``task.stop``
          via ``build_forward_stop_outbox``; departure passes ``scrub_authority=True`` to scrub
          ``authority_token_json`` immediately.
        """

        normalized_stop_id = str(stop_id or "").strip()
        if not normalized_stop_id:
            raise ValueError("stop_id must be a non-empty string")

        p = self.dialect.bind
        if row.is_terminal:
            return CustodyStopResult("already_terminal", row, None, replay_status)

        if row.state in (STATE_QUEUED, STATE_HANDED_BACK):
            conn.execute(
                f"""UPDATE {TEAM_CUSTODY_TABLE}
                    SET state = {p},
                        progress_state = 'cancelled',
                        holder_agent_id = NULL,
                        holder_runtime_id = NULL,
                        holder_agent_type = NULL,
                        holder_session_id = NULL,
                        custody_window_json = NULL,
                        authority_token_json = NULL,
                        stop_requested_at = COALESCE(stop_requested_at, {p}),
                        stopped_by_stop_id = COALESCE(stopped_by_stop_id, {p}),
                        team_view_sequence = team_view_sequence + 1,
                        team_view_dirty = 1,
                        team_view_delete_after = {p},
                        ended_at = {p},
                        updated_at = {p}
                    WHERE team_id = {p} AND task_id = {p}""",
                (STATE_WITHDRAWN, now_text, normalized_stop_id, now_text, now_text, now_text, team_id, row.task_id),
            )
            self._delete_pending_access_withdrawals_on_conn(conn, team_id, row.task_id)
            updated = self._select_one(conn, team_id, row.task_id)
            return CustodyStopResult("withdrawn", updated, None, replay_status)

        # row.state == STATE_CLAIMED (C01): keep claimed + holder + custody_token intact
        # so the holder's cancelled task.result transitions cleanly to STATE_CANCELLED.
        authority_clause = ", authority_token_json = NULL" if scrub_authority else ""
        conn.execute(
            f"""UPDATE {TEAM_CUSTODY_TABLE}
                SET stop_requested_at = COALESCE(stop_requested_at, {p}),
                    stopped_by_stop_id = COALESCE(stopped_by_stop_id, {p}),
                    updated_at = {p}{authority_clause}
                WHERE team_id = {p} AND task_id = {p}""",
            (now_text, normalized_stop_id, now_text, team_id, row.task_id),
        )
        updated = self._select_one(conn, team_id, row.task_id)
        assert updated is not None
        outbox_entry = (
            insert_outbox_entry_in_tx(conn, self.dialect, build_forward_stop_outbox(updated))
            if build_forward_stop_outbox is not None and updated.holder_agent_id
            else None
        )
        return CustodyStopResult("forwarded_to_holder", updated, outbox_entry, replay_status)

    def _insert_early_stop_in_tx(
        self,
        conn: Any,
        *,
        team_id: str,
        task_id: str,
        sender_key: str,
        sender_agent_id: Optional[str],
        sender_is_lead: bool,
        now: datetime,
        now_text: str,
    ) -> None:
        p = self.dialect.bind
        early_exp = _iso_utc(_utc(now) + timedelta(seconds=EARLY_STOP_TTL_SECONDS))
        conn.execute(
            f"""INSERT INTO {TEAM_EARLY_STOPS_TABLE} (
                    team_id, task_id, sender_key, sender_agent_id, sender_is_lead,
                    stopped_at, expires_at
                ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT (team_id, task_id, sender_key) DO UPDATE SET
                    stopped_at = excluded.stopped_at,
                    expires_at = excluded.expires_at""",
            (
                team_id,
                task_id,
                sender_key,
                sender_agent_id,
                1 if sender_is_lead else 0,
                now_text,
                early_exp,
            ),
        )

    def depart_person_tasks(
        self,
        *,
        team_id: str,
        person_ref: str,
        now: datetime,
        build_forward_stop_outbox: Optional[Callable[[TeamTaskCustodyRecord], NewDurableOutboxEntry]] = None,
    ) -> list[CustodyStopResult]:
        """Stop all open custody rows for a departed person via the shared stop transition and purge KV entries (C01, C06).

        - Unclaimed rows (``queued`` / ``handed_back``) transition to ``STATE_WITHDRAWN`` with
          ``authority_token_json = NULL`` and immediate ``team_view_delete_after`` so post-commit
          withdrawal removes queued messages from streams and deletes KV entries.
        - Claimed rows stay ``STATE_CLAIMED`` with ``stop_requested_at`` set, holder and
          ``custody_token`` preserved, ``authority_token_json = NULL``, and a signed ``task.stop``
          atomically inserted into ``protocol1_durable_outbox`` via ``build_forward_stop_outbox``;
          unresponsive holders are closed by ``sweep_dead_holder_stop_requested``.
        - Terminal rows still holding a deferred ``team_view_delete_after`` are scheduled for
          immediate KV removal.
        """

        if not person_ref:
            return []
        p = self.dialect.bind
        now_text = _iso_utc(now)
        results: list[CustodyStopResult] = []

        with self._connect() as conn:
            conn.begin_write()
            lock = self._lock_clause()
            # C26: use a direct SQL subquery (constant 7 bind parameters regardless of task history size).
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND (
                          person_ref = {p}
                          OR (
                              person_ref IS NULL
                              AND root_task_id IN (
                                  SELECT DISTINCT root_task_id FROM {TEAM_CUSTODY_TABLE}
                                  WHERE team_id = {p} AND person_ref = {p}
                              )
                          )
                      )
                      AND (state IN ({p}, {p}, {p}) OR team_view_delete_after IS NOT NULL)
                    ORDER BY team_id ASC, task_id ASC{lock}""",
                (team_id, person_ref, team_id, person_ref, STATE_QUEUED, STATE_CLAIMED, STATE_HANDED_BACK),
            ).fetchall()
            for raw_row in rows:
                row = _row_to_record(raw_row)
                if row.is_open:
                    results.append(
                        self._apply_stop_transition_in_tx(
                            conn,
                            team_id=team_id,
                            row=row,
                            stop_id=f"depart:{person_ref}:{row.task_id}",
                            now_text=now_text,
                            replay_status=ReplayStatus.NEW,
                            build_forward_stop_outbox=build_forward_stop_outbox,
                            scrub_authority=True,
                        )
                    )
                    continue
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET authority_token_json = NULL,
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            team_view_delete_after = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (now_text, now_text, team_id, row.task_id),
                )
                updated = self._select_one(conn, team_id, row.task_id)
                if updated is not None:
                    results.append(CustodyStopResult("already_terminal", updated, None, ReplayStatus.NEW))
            # Accepted guidance excerpts quote the person; they go with the person's tasks.
            conn.execute(
                f"DELETE FROM {TEAM_PERSON_STEERS_TABLE} WHERE team_id = {p} AND person_ref = {p}",
                (team_id, person_ref),
            )
            delete_person_steering_state_in_tx(conn, self.dialect, team_id=team_id, person_ref=person_ref)
            conn.commit()
        return results

    def _record_task_stop(
        self,
        *,
        team_id: str,
        task_id: str,
        stop_id: str,
        authorization_mode: StopAuthorizationMode,
        now: datetime,
        sender_agent_id: Optional[str] = None,
        sender_is_team_services: bool = False,
        sender_is_lead: bool = False,
        authority_root_task_id: Optional[str] = None,
        replay_admission: Optional[ReplayAdmission] = None,
        build_forward_stop_outbox: Optional[Callable[[TeamTaskCustodyRecord], NewDurableOutboxEntry]] = None,
        scrub_authority: bool = False,
    ) -> CustodyStopResult:
        """Shared transactional entry point for both ``work.team`` stop copies and ``team_services`` stop commands (C06)."""

        normalized_stop_id = str(stop_id or "").strip()
        if not normalized_stop_id:
            raise ValueError("stop_id must be a non-empty string")
        now_text = _iso_utc(now)

        with self._connect() as conn:
            conn.begin_write()
            if authorization_mode == "work_team_copy":
                prior_replay = self._existing_replay_status(conn, replay_admission)
                if prior_replay is not None:
                    row = self._select_one(conn, team_id, task_id)
                    conn.commit()
                    action: StopAction = "duplicate" if prior_replay is ReplayStatus.DUPLICATE else "conflict"
                    return CustodyStopResult(action, row, None, prior_replay)

            row = self._select_one(conn, team_id, task_id, for_update=True)

            if authorization_mode == "work_team_copy":
                if sender_is_team_services:
                    status = (
                        record_replay(conn, self.dialect, replay_admission)
                        if replay_admission is not None
                        else ReplayStatus.NEW
                    )
                    conn.commit()
                    return CustodyStopResult("noop_team_services", row, None, status)

                if row is None:
                    if not sender_is_lead and not sender_agent_id:
                        conn.rollback()
                        return CustodyStopResult(
                            "refused",
                            None,
                            None,
                            ReplayStatus.NEW,
                            refusal_code="not_holder",
                            refusal_reason=f"unauthorized sender {sender_agent_id!r} for unknown task {task_id!r}",
                        )
                    status = (
                        record_replay(conn, self.dialect, replay_admission)
                        if replay_admission is not None
                        else ReplayStatus.NEW
                    )
                    if status is not ReplayStatus.NEW:
                        conn.commit()
                        action = "duplicate" if status is ReplayStatus.DUPLICATE else "conflict"
                        return CustodyStopResult(action, None, None, status)
                    sender_key = "__lead__" if sender_is_lead else str(sender_agent_id)
                    self._insert_early_stop_in_tx(
                        conn,
                        team_id=team_id,
                        task_id=task_id,
                        sender_key=sender_key,
                        sender_agent_id=sender_agent_id,
                        sender_is_lead=sender_is_lead,
                        now=now,
                        now_text=now_text,
                    )
                    conn.commit()
                    return CustodyStopResult("early_stop_recorded", None, None, status)

                if authority_root_task_id is not None and row.root_task_id != authority_root_task_id:
                    conn.rollback()
                    return CustodyStopResult(
                        "refused",
                        row,
                        None,
                        ReplayStatus.NEW,
                        refusal_code="not_holder",
                        refusal_reason=(
                            f"authority root_task {authority_root_task_id!r} does not match "
                            f"task root_task_id {row.root_task_id!r}"
                        ),
                    )

                authorized = sender_is_lead or (
                    bool(sender_agent_id)
                    and row.requester_target == "agent"
                    and row.requester_id == sender_agent_id
                )
                if not authorized:
                    conn.rollback()
                    return CustodyStopResult(
                        "refused",
                        row,
                        None,
                        ReplayStatus.NEW,
                        refusal_code="not_holder",
                        refusal_reason=(
                            f"sender {sender_agent_id!r} is neither team lead nor requester {row.requester_id!r}"
                        ),
                    )

                status = (
                    record_replay(conn, self.dialect, replay_admission)
                    if replay_admission is not None
                    else ReplayStatus.NEW
                )
                if status is not ReplayStatus.NEW:
                    conn.commit()
                    action = "duplicate" if status is ReplayStatus.DUPLICATE else "conflict"
                    return CustodyStopResult(action, row, None, status)
            else:
                status = ReplayStatus.NEW
                if row is None:
                    # A service stop only targets rows it discovered; a row deleted in between
                    # (person data removal) is answered ``not_found`` and changes nothing.
                    conn.commit()
                    return CustodyStopResult("not_found", None, None, status)

            result = self._apply_stop_transition_in_tx(
                conn,
                team_id=team_id,
                row=row,
                stop_id=stop_id,
                now_text=now_text,
                replay_status=status,
                build_forward_stop_outbox=build_forward_stop_outbox,
                scrub_authority=scrub_authority,
            )
            conn.commit()
            return result

    def record_task_stop_copy(
        self,
        *,
        team_id: str,
        task_id: str,
        stop_id: str,
        sender_agent_id: Optional[str],
        sender_is_team_services: bool,
        sender_is_lead: bool,
        now: datetime,
        authority_root_task_id: Optional[str] = None,
        replay_admission: Optional[ReplayAdmission] = None,
        build_forward_stop_outbox: Optional[Callable[[TeamTaskCustodyRecord], NewDurableOutboxEntry]] = None,
    ) -> CustodyStopResult:
        """Apply a ``task.stop`` copy on ``work.team`` (A1, Decision 53, C01, C06)."""

        return self._record_task_stop(
            team_id=team_id,
            task_id=task_id,
            stop_id=stop_id,
            authorization_mode="work_team_copy",
            now=now,
            sender_agent_id=sender_agent_id,
            sender_is_team_services=sender_is_team_services,
            sender_is_lead=sender_is_lead,
            authority_root_task_id=authority_root_task_id,
            replay_admission=replay_admission,
            build_forward_stop_outbox=build_forward_stop_outbox,
        )

    def record_service_task_stop(
        self,
        *,
        team_id: str,
        task_id: str,
        stop_id: str,
        now: datetime,
        build_forward_stop_outbox: Optional[Callable[[TeamTaskCustodyRecord], NewDurableOutboxEntry]] = None,
        scrub_authority: bool = False,
    ) -> CustodyStopResult:
        """Apply a team-services command stop (``tasks.cancel``, Objective stop, departure) via the shared transition (C06)."""

        return self._record_task_stop(
            team_id=team_id,
            task_id=task_id,
            stop_id=stop_id,
            authorization_mode="team_services_command",
            now=now,
            build_forward_stop_outbox=build_forward_stop_outbox,
            scrub_authority=scrub_authority,
        )

    # -- Person guidance (tasks.steer, Step 8 A3 / C03) -----------------------------

    def person_steer_for_message(self, team_id: str, message_id: str) -> Optional[PersonSteerRecord]:
        """The accepted guidance whose ``task.steer`` frame had ``message_id``, if any."""

        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_PERSON_STEER_COLUMNS} FROM {TEAM_PERSON_STEERS_TABLE} "
                f"WHERE team_id = {p} AND message_id = {p}",
                (team_id, message_id),
            ).fetchone()
        return None if row is None else _row_to_person_steer(row)

    def claim_person_steer_refusal_notice(
        self,
        *,
        team_id: str,
        steer_id: str,
        now: datetime,
        build_notice_outbox: Callable[[PersonSteerRecord], Optional[NewDurableOutboxEntry]],
    ) -> Optional[DurableOutboxEntry]:
        """Store the person's notice about a refused guidance once, with its record marked.

        Returns the stored notice entry, or None when the notice was already stored, the
        record is gone (retention, the person's departure) or ``build_notice_outbox`` found
        no one to tell (it logs why).
        """

        p = self.dialect.bind
        lock = self._lock_clause()
        with self._connect() as conn:
            conn.begin_write()
            row = conn.execute(
                f"SELECT {_PERSON_STEER_COLUMNS} FROM {TEAM_PERSON_STEERS_TABLE} "
                f"WHERE team_id = {p} AND steer_id = {p}{lock}",
                (team_id, steer_id),
            ).fetchone()
            record = None if row is None else _row_to_person_steer(row)
            if record is None or record.refusal_notice_at is not None:
                conn.rollback()
                return None
            new_entry = build_notice_outbox(record)
            if new_entry is None:
                conn.rollback()
                return None
            entry = insert_outbox_entry_in_tx(conn, self.dialect, new_entry)
            conn.execute(
                f"UPDATE {TEAM_PERSON_STEERS_TABLE} SET refusal_notice_at = {p} "
                f"WHERE team_id = {p} AND steer_id = {p}",
                (_iso_utc(now), team_id, steer_id),
            )
            conn.commit()
            return entry

    def decide_custody_reassign(
        self,
        *,
        team_id: str,
        task_id: str,
        seen_custody_token: int,
        target_kind: Literal["agent", "pool"],
        target_id: str,
        new_holder_runtime_id: Optional[str],
        new_holder_agent_type: Optional[str],
        new_holder_session_id: Optional[str],
        new_custody_window: Optional[Mapping[str, Any]],
        now: datetime,
        command_outcome: CommandOutcome,
        from_checkpoint: Optional[Mapping[str, Any]] = None,
        require_claimed_state: bool = False,
        expected_holder_agent_type: Optional[str] = None,
        expected_custody_sequence: Optional[int] = None,
        build_moved_outbox: Optional[
            Callable[[TeamTaskCustodyRecord, str, int, int], NewDurableOutboxEntry]
        ] = None,
        build_confirmed_outbox: Optional[Callable[[TeamTaskCustodyRecord], NewDurableOutboxEntry]] = None,
        build_checkpoint_steer_outbox: Optional[
            Callable[[TeamTaskCustodyRecord], Optional[NewDurableOutboxEntry]]
        ] = None,
    ) -> CustodyDecideResult:
        """Atomically apply a ``custody.decide`` reassignment with outbox + ``CommandOutcome`` commit."""

        p = self.dialect.bind
        now_utc = _utc(now)
        now_text = _iso_utc(now_utc)
        window_json = _json_dumps(new_custody_window)
        checkpoint_json = _json_dumps(from_checkpoint)

        with self._connect() as conn:
            conn.begin_write()
            command_outcome.raise_if_stored(conn, self.dialect)
            row = self._select_one(conn, team_id, task_id, for_update=True)
            if row is None:
                conn.rollback()
                raise CustodyDecideRefused("not_found", f"Task {task_id} was not found.")
            if row.is_terminal or row.stop_requested:
                conn.rollback()
                raise CustodyDecideRefused(
                    "request_closed",
                    f"Task {task_id} is already closed or stopping (state={row.state}).",
                )
            if row.custody_token < 1:
                conn.rollback()
                raise CustodyDecideRefused(
                    "not_allowed",
                    f"Task {task_id} has not been claimed yet.",
                )
            if require_claimed_state and row.state != STATE_CLAIMED:
                conn.rollback()
                raise CustodyDecideRefused(
                    "not_allowed",
                    f"Self-takeover requires an active claimed task (state={row.state}).",
                )
            if expected_holder_agent_type is not None and row.holder_agent_type != expected_holder_agent_type:
                conn.rollback()
                raise CustodyDecideRefused(
                    "not_allowed",
                    "Worker self-takeover requires a matching agent type.",
                )
            if int(seen_custody_token) != int(row.custody_token):
                conn.rollback()
                raise CustodyDecideRefused(
                    "stale_custody",
                    f"Seen custody_token {seen_custody_token} does not match current {row.custody_token}.",
                    current_custody_token=int(row.custody_token),
                )
            if expected_custody_sequence is not None and int(row.custody_sequence) != int(expected_custody_sequence):
                conn.rollback()
                raise CustodySequenceChanged(int(row.custody_sequence))

            old_holder = row.holder_agent_id
            old_token = int(row.custody_token)
            new_token = old_token + 1
            seq = int(row.custody_sequence)
            outbox_entries: list[DurableOutboxEntry] = []

            if target_kind == "agent":
                needs_moved = bool(old_holder) and old_holder != target_id
                moved_seq = seq + 1 if needs_moved else None
                confirmed_seq = (moved_seq if moved_seq is not None else seq) + 1
                if needs_moved and old_holder and old_token >= 1:
                    record_former_holder_in_tx(
                        conn,
                        self.dialect,
                        team_id=team_id,
                        task_id=task_id,
                        holder_agent_id=old_holder,
                        custody_token=old_token,
                        lost_reason="reassigned",
                        lost_at=now_utc,
                    )
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET state = {p},
                            progress_state = 'accepted',
                            target_kind = 'agent',
                            target_id = {p},
                            prior_holder_agent_id = COALESCE(holder_agent_id, prior_holder_agent_id),
                            holder_agent_id = {p},
                            holder_runtime_id = {p},
                            holder_agent_type = {p},
                            holder_session_id = {p},
                            custody_token = {p},
                            custody_sequence = {p},
                            access_list_sequence = access_list_sequence + 1,
                            custody_window_json = {p},
                            from_checkpoint_json = {p},
                            claimed_at = {p},
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (
                        STATE_CLAIMED,
                        target_id,
                        target_id,
                        new_holder_runtime_id,
                        new_holder_agent_type,
                        new_holder_session_id,
                        new_token,
                        confirmed_seq,
                        window_json,
                        checkpoint_json,
                        now_text,
                        now_text,
                        team_id,
                        task_id,
                    ),
                )
                updated = self._select_one(conn, team_id, task_id)
                assert updated is not None
                if moved_seq is not None and old_holder and build_moved_outbox is not None:
                    outbox_entries.append(
                        insert_outbox_entry_in_tx(
                            conn,
                            self.dialect,
                            build_moved_outbox(row, old_holder, old_token, moved_seq),
                        )
                    )
                if build_confirmed_outbox is not None:
                    outbox_entries.append(
                        insert_outbox_entry_in_tx(
                            conn,
                            self.dialect,
                            build_confirmed_outbox(updated),
                        )
                    )
                if from_checkpoint is not None and build_checkpoint_steer_outbox is not None:
                    cp_spec = build_checkpoint_steer_outbox(updated)
                    if cp_spec is not None:
                        outbox_entries.append(
                            insert_outbox_entry_in_tx(
                                conn,
                                self.dialect,
                                cp_spec,
                            )
                        )
                reply = command_outcome.save(
                    conn,
                    self.dialect,
                    {"outcome": "ok", "custody_token": new_token, "holder": target_id},
                )
            else:
                moved_seq = seq + 1
                if old_holder and old_token >= 1:
                    record_former_holder_in_tx(
                        conn,
                        self.dialect,
                        team_id=team_id,
                        task_id=task_id,
                        holder_agent_id=old_holder,
                        custody_token=old_token,
                        lost_reason="reassigned",
                        lost_at=now_utc,
                    )
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET state = {p},
                            progress_state = 'not_started',
                            target_kind = 'pool',
                            target_id = {p},
                            prior_holder_agent_id = COALESCE(holder_agent_id, prior_holder_agent_id),
                            last_handback_id = NULL,
                            holder_agent_id = NULL,
                            holder_runtime_id = NULL,
                            holder_agent_type = NULL,
                            holder_session_id = NULL,
                            custody_token = {p},
                            custody_sequence = {p},
                            custody_window_json = NULL,
                            from_checkpoint_json = {p},
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (
                        STATE_HANDED_BACK,
                        target_id,
                        new_token,
                        moved_seq,
                        checkpoint_json,
                        now_text,
                        team_id,
                        task_id,
                    ),
                )
                updated = self._select_one(conn, team_id, task_id)
                assert updated is not None
                if old_holder and build_moved_outbox is not None:
                    outbox_entries.append(
                        insert_outbox_entry_in_tx(
                            conn,
                            self.dialect,
                            build_moved_outbox(row, old_holder, old_token, moved_seq),
                        )
                    )
                reply = command_outcome.save(
                    conn,
                    self.dialect,
                    {"outcome": "ok", "custody_token": new_token},
                )
            conn.commit()
            return CustodyDecideResult(
                reply=reply,
                record=updated,
                outbox_entries=tuple(outbox_entries),
            )

    @staticmethod
    def _has_table(conn: Any, dialect: SqlDialect, table_name: str) -> bool:
        if dialect == POSTGRES:
            row = conn.execute("SELECT to_regclass(%s)", (table_name,)).fetchone()
            return row is not None and row[0] is not None
        return (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table_name,),
            ).fetchone()
            is not None
        )

    @classmethod
    def list_open_claimed_tasks_for_owners(
        cls,
        conn: Any,
        dialect: SqlDialect,
        *,
        team_id: str,
        owner_agent_ids: Sequence[str],
    ) -> list[str]:
        """Return task ids currently claimed by any of ``owner_agent_ids`` in ``team_services_task_custody``."""

        owners = sorted({str(owner).strip() for owner in owner_agent_ids if str(owner).strip()})
        if not owners or not cls._has_table(conn, dialect, TEAM_CUSTODY_TABLE):
            return []
        p = dialect.bind
        placeholders = ",".join(p for _ in owners)
        rows = conn.execute(
            f"""SELECT task_id FROM {TEAM_CUSTODY_TABLE}
                WHERE team_id = {p}
                  AND state = {p}
                  AND holder_agent_id IN ({placeholders})
                ORDER BY task_id""",
            (team_id, STATE_CLAIMED, *owners),
        ).fetchall()
        return [str(row[0]) for row in rows]

    @classmethod
    def close_retired_holders_in_tx(
        cls,
        conn: Any,
        dialect: SqlDialect,
        *,
        team_id: str,
        owner_agent_ids: Sequence[str],
        reason: str,
        now: datetime,
    ) -> list[str]:
        """Close open ``claimed`` custody rows held by retired snapshot owners in the caller's transaction (C28).

        Used by offline snapshot retirement (``storage.runtime_snapshot_maintenance.retire_runtime_snapshots``)
        while runtimes are stopped. Marks ``team_view_dirty = 1`` so ``team_services`` reconciles
        ``UA1_TEAM_VIEW_<team>`` on next startup.
        """

        task_ids = cls.list_open_claimed_tasks_for_owners(
            conn, dialect, team_id=team_id, owner_agent_ids=owner_agent_ids
        )
        if not task_ids:
            return []
        p = dialect.bind
        placeholders = ",".join(p for _ in task_ids)
        now_text = _iso_utc(now)
        conn.execute(
            f"""UPDATE {TEAM_CUSTODY_TABLE}
                SET state = {p},
                    progress_state = 'cancelled',
                    stop_requested_at = COALESCE(stop_requested_at, {p}),
                    ended_at = COALESCE(ended_at, {p}),
                    authority_token_json = NULL,
                    team_view_sequence = team_view_sequence + 1,
                    team_view_dirty = 1,
                    team_view_delete_after = COALESCE(team_view_delete_after, {p}),
                    updated_at = {p}
                WHERE team_id = {p}
                  AND state = {p}
                  AND task_id IN ({placeholders})""",
            (
                STATE_CANCELLED,
                now_text,
                now_text,
                now_text,
                now_text,
                team_id,
                STATE_CLAIMED,
                *task_ids,
            ),
        )
        _LOGGER.info(
            "Closed %d open claimed custody row(s) for retired snapshot owner(s). "
            "event=custody_retired_holders_closed team_id=%s reason=%s",
            len(task_ids),
            team_id,
            reason,
        )
        return task_ids

    def close_finished_legacy_migrated_rows(
        self,
        team_id: str,
        *,
        now: datetime,
    ) -> list[TeamTaskCustodyRecord]:
        """Close migrated pre-0.10 custody rows only on positive evidence that the task ended (C28, C32).

        Records migrated from ``runtime_task_custody`` (``requester_id == LEGACY_MIGRATION_REQUESTER``)
        may belong to background/no-reply runs that never publish a protocol 1 ``task.result``.
        During ``team_services`` upkeep, an open ``claimed`` migrated row is closed ONLY when
        positive terminal evidence exists in ``completed_tasks`` or ``runtime_task_cancellations``
        (never inferred from missing ``active_task_runtime_records`` under the old holder id,
        which also happens while a replacement is taking the work over).
        """

        now_text = _iso_utc(now)
        p = self.dialect.bind
        closed: list[TeamTaskCustodyRecord] = []
        with self._connect() as conn:
            conn.begin_write()
            rows = conn.execute(
                f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND requester_id = {p}
                      AND state = {p}
                      AND custody_token = 1
                      AND holder_runtime_id IS NULL
                      AND holder_session_id IS NULL
                    ORDER BY updated_at ASC, task_id ASC{self._lock_clause()}""",
                (team_id, LEGACY_MIGRATION_REQUESTER, STATE_CLAIMED),
            ).fetchall()
            if not rows:
                conn.commit()
                return []
            has_archive = self._has_table(conn, self.dialect, "completed_tasks")
            has_cancellations = self._has_table(conn, self.dialect, "runtime_task_cancellations")
            for raw in rows:
                record = _row_to_record(raw)
                if not is_untransferred_legacy_migration(record):
                    continue
                terminal_state: Optional[str] = None
                if has_archive:
                    archived = conn.execute(
                        f"SELECT status FROM completed_tasks WHERE team_id = {p} AND task_id = {p} LIMIT 1",
                        (team_id, record.task_id),
                    ).fetchone()
                    if archived is not None:
                        raw_status = str(archived[0] or "").lower()
                        if raw_status == STATE_FAILED:
                            terminal_state = STATE_FAILED
                        elif raw_status == STATE_CANCELLED:
                            terminal_state = STATE_CANCELLED
                        else:
                            terminal_state = STATE_COMPLETED
                if terminal_state is None and has_cancellations:
                    cancelled = conn.execute(
                        f"SELECT 1 FROM runtime_task_cancellations WHERE team_id = {p} AND task_id = {p} LIMIT 1",
                        (team_id, record.task_id),
                    ).fetchone()
                    if cancelled is not None:
                        terminal_state = STATE_CANCELLED
                if terminal_state is None:
                    continue
                progress_state = _PROGRESS_FOR_OUTCOME.get(terminal_state, "completed")
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET state = {p},
                            progress_state = {p},
                            ended_at = COALESCE(ended_at, {p}),
                            authority_token_json = NULL,
                            team_view_sequence = team_view_sequence + 1,
                            team_view_dirty = 1,
                            team_view_delete_after = COALESCE(team_view_delete_after, {p}),
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p} AND state = {p}""",
                    (
                        terminal_state,
                        progress_state,
                        now_text,
                        now_text,
                        now_text,
                        team_id,
                        record.task_id,
                        STATE_CLAIMED,
                    ),
                )
                updated = self._select_one(conn, team_id, record.task_id)
                if updated is not None:
                    closed.append(updated)
            conn.commit()
        return closed

    def _insert_early_refusal_in_tx(
        self,
        conn: Any,
        *,
        team_id: str,
        task_id: str,
        sender_agent_id: str,
        sender_roles: frozenset[str],
        sender_agent_types: frozenset[str],
        sender_agent_type: Optional[str],
        sender_session_role: Optional[str],
        reason: str,
        refused_message_id: str,
        now: datetime,
        now_text: str,
    ) -> None:
        p = self.dialect.bind
        early_exp = _iso_utc(_utc(now) + timedelta(seconds=EARLY_STOP_TTL_SECONDS))
        conn.execute(
            f"DELETE FROM {TEAM_EARLY_REFUSALS_TABLE} WHERE team_id = {p} AND expires_at < {p}",
            (team_id, now_text),
        )
        conn.execute(
            f"""INSERT INTO {TEAM_EARLY_REFUSALS_TABLE} (
                    team_id, task_id, sender_agent_id, sender_roles_json, sender_agent_types_json,
                    sender_agent_type, sender_session_role, reason, refused_message_id,
                    refused_at, expires_at
                ) VALUES ({", ".join([p] * 11)})
                ON CONFLICT (team_id, task_id, sender_agent_id, refused_message_id) DO UPDATE SET
                    sender_roles_json = excluded.sender_roles_json,
                    sender_agent_types_json = excluded.sender_agent_types_json,
                    sender_agent_type = excluded.sender_agent_type,
                    sender_session_role = excluded.sender_session_role,
                    reason = excluded.reason,
                    refused_at = excluded.refused_at,
                    expires_at = excluded.expires_at""",
            (
                team_id,
                task_id,
                sender_agent_id,
                json.dumps(sorted(sender_roles), separators=(",", ":")),
                json.dumps(sorted(sender_agent_types), separators=(",", ":")),
                sender_agent_type,
                sender_session_role,
                reason,
                refused_message_id,
                now_text,
                early_exp,
            ),
        )

    def _consume_matching_early_refusal(
        self,
        conn: Any,
        *,
        req: NewTaskCustodyRequest,
        now_text: str,
    ) -> Optional[str]:
        """Return and clear an unexpired matching early refusal when a delayed task.request arrives."""

        p = self.dialect.bind
        rows = conn.execute(
            f"""SELECT sender_agent_id, sender_roles_json, sender_agent_types_json,
                       sender_agent_type, sender_session_role, reason
                FROM {TEAM_EARLY_REFUSALS_TABLE}
                WHERE team_id = {p}
                  AND task_id = {p}
                  AND refused_message_id = {p}
                  AND expires_at >= {p}""",
            (req.team_id, req.task_id, req.dispatch_message_id, now_text),
        ).fetchall()
        if not rows:
            conn.execute(
                f"DELETE FROM {TEAM_EARLY_REFUSALS_TABLE} WHERE team_id = {p} AND task_id = {p}",
                (req.team_id, req.task_id),
            )
            return None
        candidate = TeamTaskCustodyRecord(
            team_id=req.team_id,
            task_id=req.task_id,
            root_task_id=req.root_task_id,
            parent_task_id=req.parent_task_id,
            request_id=req.request_id,
            task_number=int(req.task_number),
            origin=req.origin,
            requester_id=req.requester_id,
            requester_target=req.requester_target,
            target_kind=req.target_kind,
            target_id=req.target_id,
            dispatch_message_id=req.dispatch_message_id,
            state=STATE_QUEUED,
            progress_state="not_started",
            holder_agent_id=None,
            holder_runtime_id=None,
            holder_agent_type=None,
            prior_holder_agent_id=None,
            custody_token=0,
            custody_sequence=0,
            custody_window_json=None,
            authority_token_json=None,
            person_ref=req.person_ref,
            schedule_id=req.schedule_id,
            objective_id=req.objective_id,
            delivery_ref=req.delivery_ref,
            conversation_id=req.conversation_id,
            team_view_sequence=0,
            team_view_dirty=False,
            team_view_delete_after=None,
            copy_expires_at=req.copy_expires_at,
            created_at=req.now,
            claimed_at=None,
            updated_at=req.now,
            ended_at=None,
        )
        matched_reason: Optional[str] = None
        for raw_row in rows:
            sender_agent = str(raw_row["sender_agent_id"] or "").strip()
            if not sender_agent:
                continue
            roles = frozenset(str(x) for x in json.loads(str(raw_row["sender_roles_json"] or "[]")))
            agent_types = frozenset(
                str(x) for x in json.loads(str(raw_row["sender_agent_types_json"] or "[]"))
            )
            agent_type = (
                None if raw_row["sender_agent_type"] is None else str(raw_row["sender_agent_type"])
            )
            session_role = (
                None if raw_row["sender_session_role"] is None else str(raw_row["sender_session_role"])
            )
            if _claimant_matches_target(
                candidate,
                claimant_agent_id=sender_agent,
                claimant_agent_type=agent_type,
                claimant_roles=roles,
                claimant_agent_types=agent_types,
                claimant_session_role=session_role,
            ):
                matched_reason = str(raw_row["reason"] or "edge_not_allowed")
                break
        conn.execute(
            f"DELETE FROM {TEAM_EARLY_REFUSALS_TABLE} WHERE team_id = {p} AND task_id = {p}",
            (req.team_id, req.task_id),
        )
        return matched_reason

    def _consume_matching_early_stop(
        self,
        conn: Any,
        *,
        team_id: str,
        task_id: str,
        requester_target: str,
        requester_id: str,
        now_text: str,
    ) -> Optional[str]:
        """Return and clear an unexpired matching early-stop tombstone when a delayed task.request arrives."""

        p = self.dialect.bind
        rows = conn.execute(
            f"""SELECT sender_key, sender_agent_id, sender_is_lead, stopped_at
                FROM {TEAM_EARLY_STOPS_TABLE}
                WHERE team_id = {p} AND task_id = {p} AND expires_at >= {p}""",
            (team_id, task_id, now_text),
        ).fetchall()
        matched_at: Optional[str] = None
        for raw_row in rows:
            is_lead = bool(int(raw_row["sender_is_lead"] or 0))
            sender_agent = None if raw_row["sender_agent_id"] is None else str(raw_row["sender_agent_id"])
            if is_lead or (requester_target == "agent" and sender_agent and sender_agent == requester_id):
                matched_at = str(raw_row["stopped_at"])
                break
        if rows:
            conn.execute(
                f"DELETE FROM {TEAM_EARLY_STOPS_TABLE} WHERE team_id = {p} AND task_id = {p}",
                (team_id, task_id),
            )
        return matched_at

    def list_claimed_stop_requested(
        self,
        team_id: str,
        *,
        limit: int = 100,
        after_stop_requested_at: Optional[datetime] = None,
        after_task_id: Optional[str] = None,
    ) -> list[TeamTaskCustodyRecord]:
        """Return open ``STATE_CLAIMED`` rows with ``stop_requested_at`` set for dead-holder upkeep (paged, C56)."""

        p = self.dialect.bind
        page_limit = max(1, int(limit))
        with self._connect() as conn:
            if after_stop_requested_at is not None and after_task_id is not None:
                cursor_ts = _iso_utc(after_stop_requested_at)
                rows = conn.execute(
                    f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                        WHERE team_id = {p}
                          AND state = {p}
                          AND stop_requested_at IS NOT NULL
                          AND (
                              stop_requested_at > {p}
                              OR (stop_requested_at = {p} AND task_id > {p})
                          )
                        ORDER BY stop_requested_at ASC, task_id ASC
                        LIMIT {p}""",
                    (team_id, STATE_CLAIMED, cursor_ts, cursor_ts, after_task_id, page_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                        WHERE team_id = {p}
                          AND state = {p}
                          AND stop_requested_at IS NOT NULL
                        ORDER BY stop_requested_at ASC, task_id ASC
                        LIMIT {p}""",
                    (team_id, STATE_CLAIMED, page_limit),
                ).fetchall()
        return [_row_to_record(row) for row in rows]

    def close_dead_holder_stop_requested(
        self,
        *,
        team_id: str,
        task_id: str,
        expected_custody_token: int,
        expected_custody_sequence: int,
        now: datetime,
        build_moved_outbox: Optional[
            Callable[[TeamTaskCustodyRecord, str, int, int], NewDurableOutboxEntry]
        ] = None,
    ) -> tuple[Optional[TeamTaskCustodyRecord], Optional[DurableOutboxEntry]]:
        """Atomically close a ``STATE_CLAIMED`` + ``stop_requested`` row whose holder is dead or expired."""

        p = self.dialect.bind
        now_text = _iso_utc(now)
        with self._connect() as conn:
            conn.begin_write()
            row = self._select_one(conn, team_id, task_id, for_update=True)
            if (
                row is None
                or row.state != STATE_CLAIMED
                or not row.stop_requested
                or int(row.custody_token) != int(expected_custody_token)
                or int(row.custody_sequence) != int(expected_custody_sequence)
            ):
                conn.rollback()
                return None, None
            old_holder = row.holder_agent_id
            old_token = int(row.custody_token)
            moved_seq = int(row.custody_sequence) + 1
            if old_holder and old_token >= 1:
                record_former_holder_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    task_id=task_id,
                    holder_agent_id=old_holder,
                    custody_token=old_token,
                    lost_reason="cancelled",
                    lost_at=_utc(now),
                )
            conn.execute(
                f"""UPDATE {TEAM_CUSTODY_TABLE}
                    SET state = {p},
                        progress_state = 'cancelled',
                        prior_holder_agent_id = COALESCE(holder_agent_id, prior_holder_agent_id),
                        holder_agent_id = NULL,
                        holder_runtime_id = NULL,
                        holder_agent_type = NULL,
                        holder_session_id = NULL,
                        custody_sequence = {p},
                        custody_window_json = NULL,
                        authority_token_json = NULL,
                        team_view_sequence = team_view_sequence + 1,
                        team_view_dirty = 1,
                        team_view_delete_after = {p},
                        ended_at = {p},
                        updated_at = {p}
                    WHERE team_id = {p} AND task_id = {p} AND state = {p}""",
                (STATE_CANCELLED, moved_seq, now_text, now_text, now_text, team_id, task_id, STATE_CLAIMED),
            )
            updated = self._select_one(conn, team_id, task_id)
            outbox_entry = (
                insert_outbox_entry_in_tx(
                    conn,
                    self.dialect,
                    build_moved_outbox(row, old_holder, old_token, moved_seq),
                )
                if old_holder and build_moved_outbox is not None
                else None
            )
            conn.commit()
            return updated, outbox_entry

    def pause_request(
        self,
        *,
        team_id: str,
        root_task_id: str,
        reason: Optional[str] = None,
        now: Optional[datetime] = None,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> tuple[dict[str, Any], Optional[str]]:
        """Atomically pause an open root request and persist ``command_outcome`` (A4, C03)."""

        p = self.dialect.bind
        now_dt = _utc(now or datetime.now(timezone.utc))
        now_text = _iso_utc(now_dt)
        cleaned_reason = str(reason).strip()[:500] if isinstance(reason, str) and reason.strip() else None
        open_placeholders = ", ".join(p for _ in OPEN_CUSTODY_STATES)
        with self._connect() as conn:
            conn.begin_write()
            try:
                row = self._select_one(conn, team_id, root_task_id, for_update=True)
                if command_outcome is not None:
                    command_outcome.raise_if_stored(conn, self.dialect)
                if row is None:
                    raise RequestControlRefused("not_found", f"Request {root_task_id} was not found.")
                if row.task_id != row.root_task_id:
                    raise RequestControlRefused(
                        "not_own_request",
                        "Only the root task of this request may be paused.",
                    )
                if row.is_terminal or row.stop_requested:
                    raise RequestControlRefused(
                        "request_closed",
                        f"Request {root_task_id} has already ended or is stopping.",
                    )
                held_row = conn.execute(
                    f"""SELECT COUNT(*) FROM {TEAM_CUSTODY_TABLE}
                        WHERE team_id = {p} AND root_task_id = {p}
                          AND state IN ({open_placeholders})""",
                    (team_id, root_task_id, *sorted(OPEN_CUSTODY_STATES)),
                ).fetchone()
                held_count = int(held_row[0] or 0) if held_row is not None else 0
                if row.request_paused:
                    reply: dict[str, Any] = {
                        "outcome": "ok",
                        "state": "already_paused",
                        "held": held_count,
                    }
                else:
                    conn.execute(
                        f"""UPDATE {TEAM_CUSTODY_TABLE}
                            SET request_paused = 1,
                                request_paused_at = {p},
                                request_pause_reason = {p},
                                team_view_sequence = team_view_sequence + 1,
                                team_view_dirty = 1,
                                updated_at = {p}
                            WHERE team_id = {p} AND task_id = {p}""",
                        (now_text, cleaned_reason, now_text, team_id, root_task_id),
                    )
                    reply = {
                        "outcome": "ok",
                        "state": "paused",
                        "held": held_count,
                    }
                if command_outcome is not None:
                    save_outcome(conn, self.dialect, command_outcome, reply)
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
            return reply, row.request_id

    def resume_request(
        self,
        *,
        team_id: str,
        root_task_id: str,
        reason: Optional[str] = None,
        now: Optional[datetime] = None,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> tuple[dict[str, Any], Optional[str]]:
        """Atomically resume a paused root request and persist ``command_outcome`` (A4, C03)."""

        _ = reason
        p = self.dialect.bind
        now_dt = _utc(now or datetime.now(timezone.utc))
        now_text = _iso_utc(now_dt)
        with self._connect() as conn:
            conn.begin_write()
            try:
                row = self._select_one(conn, team_id, root_task_id, for_update=True)
                if command_outcome is not None:
                    command_outcome.raise_if_stored(conn, self.dialect)
                if row is None:
                    raise RequestControlRefused("not_found", f"Request {root_task_id} was not found.")
                if row.task_id != row.root_task_id:
                    raise RequestControlRefused(
                        "not_own_request",
                        "Only the root task of this request may be resumed.",
                    )
                if row.is_terminal or row.stop_requested:
                    raise RequestControlRefused(
                        "request_closed",
                        f"Request {root_task_id} has already ended or is stopping.",
                    )
                if not row.request_paused:
                    reply: dict[str, Any] = {"outcome": "ok", "state": "not_paused"}
                else:
                    conn.execute(
                        f"""UPDATE {TEAM_CUSTODY_TABLE}
                            SET request_paused = 0,
                                request_paused_at = NULL,
                                request_pause_reason = NULL,
                                team_view_sequence = team_view_sequence + 1,
                                team_view_dirty = 1,
                                updated_at = {p}
                            WHERE team_id = {p} AND task_id = {p}""",
                        (now_text, team_id, root_task_id),
                    )
                    reply = {"outcome": "ok", "state": "resumed"}
                if command_outcome is not None:
                    save_outcome(conn, self.dialect, command_outcome, reply)
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
            return reply, row.request_id

    def _delete_pending_access_withdrawals_on_conn(
        self,
        conn: Any,
        team_id: str,
        task_id: str,
    ) -> int:
        """Delete any pending access withdrawals for ``task_id`` inside the caller's write tx (C39)."""

        p = self.dialect.bind
        cur = conn.execute(
            f"DELETE FROM {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE} WHERE team_id = {p} AND task_id = {p}",
            (team_id, task_id),
        )
        return int(getattr(cur, "rowcount", 0) or 0)

    def record_pending_access_withdrawal(
        self,
        *,
        team_id: str,
        access_request_id: str,
        task_id: str,
        lead_agent_id: str,
        now: Optional[datetime] = None,
    ) -> Optional[str]:
        """Atomically re-check custody and persist a deferred ``access.decision`` if still unclaimed (C34, C38).

        Serialized under ``begin_write()`` against ``process_claim``:
        - If ``task_id`` is now ``STATE_CLAIMED`` with a holder, inserts nothing and returns
          that ``holder_agent_id`` so the caller enqueues ``access.decision`` immediately.
        - If ``task_id`` is already terminal, removes any stale pending rows, logs, and
          returns ``None``.
        - Otherwise persists the pending withdrawal row and returns ``None``.
        """

        p = self.dialect.bind
        now_text = _iso_utc(now or datetime.now(timezone.utc))
        with self._connect() as conn:
            conn.begin_write()
            row = self._select_one(conn, team_id, task_id, for_update=True)
            if row is not None and row.is_terminal:
                dropped = self._delete_pending_access_withdrawals_on_conn(conn, team_id, task_id)
                conn.commit()
                _LOGGER.info(
                    "Dropped pending access withdrawal because task custody is already terminal. "
                    "event=team_pending_access_withdrawal_dropped_terminal team=%s task_id=%s "
                    "access_request_id=%s custody_state=%s pruned=%d",
                    team_id,
                    task_id,
                    access_request_id,
                    row.state,
                    dropped,
                )
                return None
            if row is not None and row.state == STATE_CLAIMED and row.holder_agent_id:
                holder = str(row.holder_agent_id)
                conn.commit()
                return holder
            conn.execute(
                f"""INSERT INTO {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE}
                    (team_id, access_request_id, task_id, lead_agent_id, created_at)
                    VALUES ({p}, {p}, {p}, {p}, {p})
                    ON CONFLICT (team_id, access_request_id) DO NOTHING""",
                (team_id, access_request_id, task_id, lead_agent_id, now_text),
            )
            conn.commit()
            return None

    def prune_terminal_pending_access_withdrawals(self, team_id: str) -> int:
        """Delete orphaned pending withdrawals whose task is terminal or gone (C39)."""

        p = self.dialect.bind
        terminal_states = tuple(sorted(TERMINAL_CUSTODY_STATES))
        placeholders = ", ".join(p for _ in terminal_states)
        with self._connect() as conn:
            conn.begin_write()
            cur = conn.execute(
                f"""DELETE FROM {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE}
                    WHERE team_id = {p}
                      AND (
                          EXISTS (
                              SELECT 1 FROM {TEAM_CUSTODY_TABLE} c
                              WHERE c.team_id = {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE}.team_id
                                AND c.task_id = {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE}.task_id
                                AND c.state IN ({placeholders})
                          )
                          OR NOT EXISTS (
                              SELECT 1 FROM {TEAM_CUSTODY_TABLE} c
                              WHERE c.team_id = {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE}.team_id
                                AND c.task_id = {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE}.task_id
                          )
                      )""",
                (team_id, *terminal_states),
            )
            conn.commit()
            return int(getattr(cur, "rowcount", 0) or 0)

    def list_pending_access_withdrawals(
        self,
        team_id: str,
        task_id: str,
    ) -> list[str]:
        """List pending lead-withdrawn access_request_ids awaiting a holder claim on ``task_id`` (C34)."""

        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT access_request_id FROM {TEAM_PENDING_ACCESS_WITHDRAWALS_TABLE}
                    WHERE team_id = {p} AND task_id = {p}
                    ORDER BY created_at ASC, access_request_id ASC""",
                (team_id, task_id),
            ).fetchall()
            return [str(r[0]) for r in rows]

    # -- Phase 4 Step 5: steering hold sessions, targets, and request intents --------

    def _lock_root_and_open_claimed_direct_subtasks_on_conn(
        self,
        conn: Any,
        *,
        team_id: str,
        root_task_id: str,
    ) -> tuple[Optional[TeamTaskCustodyRecord], list[TeamTaskCustodyRecord]]:
        """Lock root and open claimed direct subtasks in one sorted ASC task_id query (C08, C14)."""

        p = self.dialect.bind
        lock = self._lock_clause()
        rows = conn.execute(
            f"""SELECT {_SELECT_COLUMNS} FROM {TEAM_CUSTODY_TABLE}
                WHERE team_id = {p}
                  AND (
                      task_id = {p}
                      OR (
                          root_task_id = {p}
                          AND parent_task_id = {p}
                          AND task_id <> {p}
                          AND state = {p}
                          AND holder_agent_id IS NOT NULL
                          AND stop_requested_at IS NULL
                      )
                  )
                ORDER BY task_id ASC{lock}""",
            (team_id, root_task_id, root_task_id, root_task_id, root_task_id, STATE_CLAIMED),
        ).fetchall()
        root_row: Optional[TeamTaskCustodyRecord] = None
        direct_subtasks: list[TeamTaskCustodyRecord] = []
        for raw in rows:
            rec = _row_to_record(raw)
            if rec.task_id == root_task_id:
                root_row = rec
            else:
                direct_subtasks.append(rec)
        return root_row, direct_subtasks

    def _record_person_steer_row_on_conn(
        self,
        conn: Any,
        *,
        team_id: str,
        steer_id: str,
        task_id: str,
        message_id: str,
        person_ref: Optional[str],
        holder_agent_id: str,
        text_excerpt: str,
        now: datetime,
    ) -> None:
        p = self.dialect.bind
        now_text = _iso_utc(now)
        conn.execute(
            f"DELETE FROM {TEAM_PERSON_STEERS_TABLE} WHERE accepted_at < {p}",
            (_iso_utc(now - PERSON_STEER_RETENTION),),
        )
        conn.execute(
            f"""INSERT INTO {TEAM_PERSON_STEERS_TABLE} ({_PERSON_STEER_COLUMNS})
                VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, NULL)""",
            (
                team_id,
                steer_id,
                task_id,
                message_id,
                person_ref,
                holder_agent_id,
                text_excerpt,
                now_text,
            ),
        )

    def _update_person_steer_message_on_conn(
        self,
        conn: Any,
        team_id: str,
        steer_id: str,
        message_id: str,
    ) -> None:
        p = self.dialect.bind
        conn.execute(
            f"""UPDATE {TEAM_PERSON_STEERS_TABLE}
                SET message_id = {p}
                WHERE team_id = {p} AND steer_id = {p}""",
            (message_id, team_id, steer_id),
        )

    def accept_person_steering_session(
        self,
        *,
        team_id: str,
        task_id: str,
        steer_id: str,
        expected_holder_agent_id: str,
        person_ref: Optional[str],
        text: str,
        text_excerpt: str,
        attachments: Sequence[Mapping[str, Any]],
        replied_message: Optional[Mapping[str, Any]],
        knowledge_view: Optional[Mapping[str, Any]] = None,
        command_outcome: CommandOutcome,
        now: datetime,
        plan_builder: Callable[[TeamTaskCustodyRecord, Sequence[TeamTaskCustodyRecord]], SteeringSessionPlan],
    ) -> tuple[dict[str, Any], list[DurableOutboxEntry], Optional[str]]:
        """Atomically persist a steering session, target holds/direct forwards, and command outcome (A1, B4)."""

        with self._connect() as conn:
            conn.begin_write()
            try:
                # C14: lock root and direct subtasks together in ascending task_id order.
                row, direct_subtasks = self._lock_root_and_open_claimed_direct_subtasks_on_conn(
                    conn, team_id=team_id, root_task_id=task_id
                )
                command_outcome.raise_if_stored(conn, self.dialect)
                if row is None:
                    raise PersonSteerRefused("not_started", None)
                if row.is_terminal or row.stop_requested:
                    raise PersonSteerRefused("request_finished", row)
                if (
                    row.state != STATE_CLAIMED
                    or not row.holder_agent_id
                    or row.holder_agent_id != expected_holder_agent_id
                ):
                    raise PersonSteerRefused("not_started", row)

                plan = plan_builder(row, direct_subtasks)
                lead_entry, committed_entries = insert_steering_session_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    person_steering_id=steer_id,
                    root_task_id=row.task_id,
                    request_id=row.request_id,
                    lead_agent_id=row.holder_agent_id,
                    person_ref=person_ref,
                    text=text,
                    attachments=attachments,
                    replied_message=replied_message,
                    knowledge_view=knowledge_view,
                    plan=plan,
                    now=now,
                )
                # Track the root holder's steer delivery for notify_refused (C02: root holder only).
                # When lead delivery is deferred until accounts arrive, message_id starts as a placeholder
                # and is updated once lead_outbox commits.
                root_msg_id = lead_entry.message_id if lead_entry is not None else f"pending_lead:{steer_id}"
                self._record_person_steer_row_on_conn(
                    conn,
                    team_id=team_id,
                    steer_id=steer_id,
                    task_id=row.task_id,
                    message_id=root_msg_id,
                    person_ref=person_ref,
                    holder_agent_id=row.holder_agent_id,
                    text_excerpt=text_excerpt,
                    now=now,
                )
                reply = command_outcome.save(conn, self.dialect, (row, plan.holds_sent))
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
            return reply, committed_entries, row.request_id

    def trigger_due_steering_account_waits(
        self,
        *,
        team_id: str,
        now: datetime,
        build_lead_steer_outbox: Callable[[SteeringSessionRecord], NewDurableOutboxEntry],
    ) -> list[DurableOutboxEntry]:
        """Start lead steering turns for collecting sessions whose ``account_wait_until <= now``."""

        with self._connect() as conn:
            conn.begin_write()
            try:
                entries = trigger_due_account_waits_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    now=now,
                    build_lead_steer_outbox=build_lead_steer_outbox,
                    record_person_steer_message=self._update_person_steer_message_on_conn,
                )
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
            return entries

    def expire_due_steering_holds(
        self,
        *,
        team_id: str,
        now: datetime,
        build_timeout_release_outbox: Callable[
            [SteeringSessionRecord, SteeringTargetRecord, str], tuple[str, NewDurableOutboxEntry]
        ],
        build_hold_timed_out_fact: Callable[[SteeringSessionRecord], Optional[NewDurableOutboxEntry]],
    ) -> SteeringExpiryBatch:
        """Expire due steering holds, releasing held workers with ``person_after_timeout`` + ``ledger.fact``."""

        def _open_holder(conn: Any, tid: str) -> Optional[str]:
            rec = self._select_one(conn, team_id, tid)
            if rec is None or not rec.is_open or rec.state != STATE_CLAIMED or not rec.holder_agent_id:
                return None
            return rec.holder_agent_id

        with self._connect() as conn:
            conn.begin_write()
            try:
                batch = expire_due_steering_holds_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    now=now,
                    resolve_open_holder=_open_holder,
                    build_timeout_release_outbox=build_timeout_release_outbox,
                    build_hold_timed_out_fact=build_hold_timed_out_fact,
                )
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
            return batch

    def purge_expired_steering_state(self, *, team_id: str, now: datetime) -> tuple[int, int]:
        """Purge terminal steering sessions/targets and terminal request intents older than retention (C15, C17, C19)."""

        with self._connect() as conn:
            conn.begin_write()
            try:
                counts = purge_expired_steering_state_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    older_than=now - PERSON_STEER_RETENTION,
                    custody_table=TEAM_CUSTODY_TABLE,
                    open_custody_states=tuple(sorted(OPEN_CUSTODY_STATES)),
                )
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
            return counts

    def extend_steering_hold(
        self,
        *,
        team_id: str,
        person_steering_id: str,
        root_task_id: str,
        requested_until: datetime,
        max_hold_until: datetime,
        now: datetime,
        command_outcome: CommandOutcome,
        is_agent_reachable: Callable[[str], bool],
        build_refresh_hold_outbox: Callable[
            [SteeringSessionRecord, SteeringTargetRecord, str, datetime], tuple[str, NewDurableOutboxEntry]
        ],
    ) -> tuple[dict[str, Any], list[DurableOutboxEntry], Optional[str]]:
        """Atomically extend an active steering hold once and enqueue fresh CG-1 ``task.steer(hold)`` frames."""

        def _open_holder(conn: Any, tid: str) -> tuple[Optional[str], bool]:
            rec = self._select_one(conn, team_id, tid)
            if rec is None or not rec.is_open or rec.state != STATE_CLAIMED or not rec.holder_agent_id:
                return None, False
            return rec.holder_agent_id, bool(is_agent_reachable(rec.holder_agent_id))

        with self._connect() as conn:
            conn.begin_write()
            try:
                reply, entries, custody_req_id = extend_steering_hold_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    person_steering_id=person_steering_id,
                    root_task_id=root_task_id,
                    requested_until=requested_until,
                    max_hold_until=max_hold_until,
                    now=now,
                    command_outcome=command_outcome,
                    resolve_open_holder=_open_holder,
                    build_refresh_hold_outbox=build_refresh_hold_outbox,
                )
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
            return reply, entries, custody_req_id

    def decide_steering_session(
        self,
        *,
        team_id: str,
        person_steering_id: str,
        root_task_id: str,
        actions: Sequence[Mapping[str, Any]],
        note: Optional[str],
        now: datetime,
        command_outcome: CommandOutcome,
        validate_and_build_dispatch: Callable[
            [TeamTaskCustodyRecord, SteeringSessionRecord, Mapping[str, Any]], SteeringDecisionDispatch
        ],
        collected_stops: Optional[list[CustodyStopResult]] = None,
    ) -> tuple[dict[str, Any], list[DurableOutboxEntry], Optional[str]]:
        """Atomically validate coverage and dispatch ``steering.decide(decided)`` actions."""

        now_text = _iso_utc(now)
        local_stops: list[CustodyStopResult] = []

        def _is_open_direct(conn: Any, tid: str) -> bool:
            rec = self._select_one(conn, team_id, tid)
            return (
                rec is not None
                and rec.root_task_id == root_task_id
                and rec.parent_task_id == root_task_id
                and rec.is_open
                and rec.state == STATE_CLAIMED
                and bool(rec.holder_agent_id)
                and not rec.stop_requested
            )

        def _lock_custody_rows(conn: Any, sorted_task_ids: Sequence[str]) -> None:
            # C14: lock all named custody rows in ASC task_id order BEFORE locking session/targets.
            for tid in sorted_task_ids:
                self._select_one(conn, team_id, tid, for_update=True)

        def _validate_item(
            conn: Any,
            session: SteeringSessionRecord,
            item: Mapping[str, Any],
        ) -> SteeringDecisionDispatch:
            tid = str(item.get("task_id") or "").strip()
            rec = self._select_one(conn, team_id, tid, for_update=False)
            if rec is None or rec.root_task_id != root_task_id or rec.task_id == root_task_id:
                raise SteeringDecisionRefused(
                    "not_own_request",
                    f"Task {tid!r} does not belong to request {root_task_id!r}.",
                )
            return validate_and_build_dispatch(rec, session, item)

        def _apply_stop(
            conn: Any,
            tid: str,
            stop_builder: Optional[Callable[[TeamTaskCustodyRecord], NewDurableOutboxEntry]],
        ) -> Optional[DurableOutboxEntry]:
            rec = self._select_one(conn, team_id, tid, for_update=False)
            if rec is None or not rec.is_open:
                return None
            stop_res = self._apply_stop_transition_in_tx(
                conn,
                team_id=team_id,
                row=rec,
                stop_id=f"steer_decide:{person_steering_id}:{tid}",
                now_text=now_text,
                replay_status=ReplayStatus.NEW,
                build_forward_stop_outbox=stop_builder,
            )
            local_stops.append(stop_res)
            return stop_res.outbox_entry

        with self._connect() as conn:
            conn.begin_write()
            try:
                reply, entries, custody_req_id = decide_steering_session_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    person_steering_id=person_steering_id,
                    root_task_id=root_task_id,
                    actions=actions,
                    note=note,
                    now=now,
                    command_outcome=command_outcome,
                    lock_custody_rows_in_order=_lock_custody_rows,
                    is_open_claimed_direct_subtask=_is_open_direct,
                    validate_and_build_dispatch=_validate_item,
                    apply_stop_in_tx=_apply_stop,
                )
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
            if collected_stops is not None:
                collected_stops.extend(local_stops)
            return reply, entries, custody_req_id

    def set_request_intent(
        self,
        *,
        team_id: str,
        root_task_id: str,
        seen_version: int,
        text: str,
        updated_by_agent_id: str,
        now: datetime,
        command_outcome: CommandOutcome,
        build_intent_fact_outbox: Callable[[str, str, int, str], Optional[NewDurableOutboxEntry]],
    ) -> tuple[dict[str, Any], list[DurableOutboxEntry], Optional[str]]:
        """Atomically update a request's intent record (optimistic ``seen_version``, implicit v0 per C06)."""

        p = self.dialect.bind

        def _load(conn: Any) -> tuple[Optional[TeamTaskCustodyRecord], list[tuple[str, str]]]:
            root = self._select_one(conn, team_id, root_task_id, for_update=True)
            if root is None:
                return None, []
            rows = conn.execute(
                f"""SELECT holder_agent_id, task_id FROM {TEAM_CUSTODY_TABLE}
                    WHERE team_id = {p}
                      AND root_task_id = {p}
                      AND task_id <> {p}
                      AND state = {p}
                      AND holder_agent_id IS NOT NULL
                    ORDER BY task_id ASC""",
                (team_id, root_task_id, root_task_id, STATE_CLAIMED),
            ).fetchall()
            holders = [(str(r[0]), str(r[1])) for r in rows if r and r[0] and r[1]]
            return root, holders

        with self._connect() as conn:
            conn.begin_write()
            try:
                reply, entries, custody_req_id = set_request_intent_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    root_task_id=root_task_id,
                    seen_version=seen_version,
                    text=text,
                    updated_by_agent_id=updated_by_agent_id,
                    now=now,
                    command_outcome=command_outcome,
                    load_root_and_holders=_load,
                    build_intent_fact_outbox=build_intent_fact_outbox,
                )
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
            return reply, entries, custody_req_id

    def next_steering_deadlines(
        self, team_id: str
    ) -> tuple[Optional[datetime], Optional[datetime]]:
        """Read-only lookup of earliest pending ``(account_wait_until, hold_until)`` (C17)."""

        with self._connect() as conn:
            return select_next_steering_deadlines(conn, self.dialect, team_id)

    def get_steering_session(self, team_id: str, person_steering_id: str) -> Optional[SteeringSessionRecord]:
        with self._connect() as conn:
            return select_steering_session(conn, self.dialect, team_id, person_steering_id)

    def list_steering_targets(self, team_id: str, person_steering_id: str) -> list[SteeringTargetRecord]:
        with self._connect() as conn:
            return select_steering_targets(conn, self.dialect, team_id, person_steering_id)

    def latest_steering_session_for_root(
        self, team_id: str, root_task_id: str
    ) -> Optional[SteeringSessionRecord]:
        with self._connect() as conn:
            return select_latest_steering_session_for_root(conn, self.dialect, team_id, root_task_id)

    def list_open_steering_sessions_for_root(
        self, team_id: str, root_task_id: str
    ) -> list[SteeringSessionRecord]:
        with self._connect() as conn:
            return select_open_steering_sessions_for_root(conn, self.dialect, team_id, root_task_id)

    def active_steering_hold_roots(self, team_id: str) -> frozenset[str]:
        with self._connect() as conn:
            return select_active_hold_roots(conn, self.dialect, team_id)

    def get_request_intent(self, team_id: str, root_task_id: str) -> Optional[RequestIntentRecord]:
        with self._connect() as conn:
            return select_request_intent(conn, self.dialect, team_id, root_task_id)

    def list_request_intent_versions(self, team_id: str) -> dict[str, int]:
        with self._connect() as conn:
            return select_all_request_intent_versions(conn, self.dialect, team_id)

    def decide_adopt_late_work(
        self,
        *,
        team_id: str,
        task_id: str,
        seen_custody_token: int,
        late_message_id: str,
        stop_current: bool,
        decided_by: str,
        now: datetime,
        command_outcome: CommandOutcome,
        build_stop_current_outbox: Optional[
            Callable[[TeamTaskCustodyRecord, str], NewDurableOutboxEntry]
        ] = None,
        build_moved_current_outbox: Optional[
            Callable[[TeamTaskCustodyRecord, str, int, int], NewDurableOutboxEntry]
        ] = None,
        build_requester_result_outbox: Optional[
            Callable[[TeamTaskCustodyRecord, LateWorkRecord], Optional[NewDurableOutboxEntry]]
        ] = None,
    ) -> CustodyDecideResult:
        """Atomically adopt a pending former-holder ``task.result`` via ``custody.decide(adopt_late_work)`` (A3, C05, C34, C35).

        Always enqueues ``custody.moved(reason="adopted_elsewhere")`` to a displaced claimed holder
        so its Decision 51 outward-action window closes immediately; ``stop_current`` controls only
        whether ``task.stop`` (cascading to subtasks) is also sent (C35).
        """

        p = self.dialect.bind
        now_utc = _utc(now)
        now_text = _iso_utc(now_utc)
        cleaned_mid = str(late_message_id or "").strip()

        with self._connect() as conn:
            conn.begin_write()
            command_outcome.raise_if_stored(conn, self.dialect)
            # Canonical lock order (C05): team_services_task_custody -> team_services_task_former_holders
            # -> team_services_late_work -> outbox / command_outcomes.
            row = self._select_one(conn, team_id, task_id, for_update=True)
            if row is None:
                conn.rollback()
                raise CustodyDecideRefused("not_found", f"Task {task_id} was not found.")
            if row.is_terminal or row.stop_requested:
                conn.rollback()
                raise CustodyDecideRefused(
                    "request_closed",
                    f"Task {task_id} is already closed or stopping (state={row.state}).",
                )
            if row.custody_token < 1:
                conn.rollback()
                raise CustodyDecideRefused(
                    "not_allowed",
                    f"Task {task_id} has not been claimed yet.",
                )
            if int(seen_custody_token) != int(row.custody_token):
                conn.rollback()
                raise CustodyDecideRefused(
                    "stale_custody",
                    f"Seen custody_token {seen_custody_token} does not match current {row.custody_token}.",
                    current_custody_token=int(row.custody_token),
                )

            # Non-locking existence check while #1 (team_services_task_custody) is held FOR UPDATE
            # so we mutate #2 (team_services_task_former_holders) BEFORE locking #3 (team_services_late_work),
            # strictly preserving canonical lock order #1 -> #2 -> #3 across all transactions.
            late_preview = select_late_work_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                task_id=task_id,
                message_id=cleaned_mid,
                for_update=False,
            )
            if late_preview is None or late_preview.status != LATE_WORK_STATUS_PENDING:
                conn.rollback()
                raise CustodyDecideRefused(
                    "late_work_not_found",
                    f"No pending adoptable late work {cleaned_mid!r} was found for task {task_id}.",
                )

            old_holder = row.holder_agent_id
            old_token = int(row.custody_token)
            new_token = old_token + 1
            moved_seq = int(row.custody_sequence) + 1
            if old_holder and old_holder != late_preview.former_holder_agent_id and old_token >= 1:
                record_former_holder_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    task_id=task_id,
                    holder_agent_id=old_holder,
                    custody_token=old_token,
                    lost_reason="adopted_elsewhere",
                    lost_at=now_utc,
                )

            late = select_late_work_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                task_id=task_id,
                message_id=cleaned_mid,
                for_update=True,
            )
            if late is None or late.status != LATE_WORK_STATUS_PENDING:
                conn.rollback()
                raise CustodyDecideRefused(
                    "late_work_not_found",
                    f"No pending adoptable late work {cleaned_mid!r} was found for task {task_id}.",
                )

            mark_late_work_status_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                task_id=task_id,
                message_id=cleaned_mid,
                status=LATE_WORK_STATUS_ADOPTED,
                decided_at=now_utc,
                decided_by=decided_by,
            )

            terminal_state = (
                late.outcome_state
                if late.outcome_state in TERMINAL_CUSTODY_STATES
                else STATE_COMPLETED
            )
            progress = _PROGRESS_FOR_OUTCOME.get(terminal_state, "completed")
            delete_after = (
                now_utc + timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
                if row.requester_target == "edge"
                else now_utc
            )
            conn.execute(
                f"""UPDATE {TEAM_CUSTODY_TABLE}
                    SET state = {p},
                        progress_state = {p},
                        prior_holder_agent_id = COALESCE(holder_agent_id, prior_holder_agent_id),
                        holder_agent_id = {p},
                        holder_runtime_id = NULL,
                        holder_agent_type = NULL,
                        holder_session_id = NULL,
                        custody_token = {p},
                        custody_sequence = {p},
                        custody_window_json = NULL,
                        authority_token_json = NULL,
                        team_view_sequence = team_view_sequence + 1,
                        team_view_dirty = 1,
                        team_view_delete_after = {p},
                        ended_at = {p},
                        updated_at = {p}
                    WHERE team_id = {p} AND task_id = {p}""",
                (
                    terminal_state,
                    progress,
                    late.former_holder_agent_id,
                    new_token,
                    moved_seq,
                    _iso_utc(delete_after),
                    now_text,
                    now_text,
                    team_id,
                    task_id,
                ),
            )
            self._delete_pending_access_withdrawals_on_conn(conn, team_id, task_id)
            updated = self._select_one(conn, team_id, task_id)
            assert updated is not None

            outbox_entries: list[DurableOutboxEntry] = []
            # C35: Always notify a displaced claimed holder with custody.moved(adopted_elsewhere)
            # so it immediately holds outward/irreversible actions; stop_current gates only task.stop.
            if (
                row.state == STATE_CLAIMED
                and old_holder
                and old_holder != late.former_holder_agent_id
            ):
                if stop_current and build_stop_current_outbox is not None:
                    outbox_entries.append(
                        insert_outbox_entry_in_tx(
                            conn,
                            self.dialect,
                            build_stop_current_outbox(row, old_holder),
                        )
                    )
                if build_moved_current_outbox is not None:
                    outbox_entries.append(
                        insert_outbox_entry_in_tx(
                            conn,
                            self.dialect,
                            build_moved_current_outbox(row, old_holder, old_token, moved_seq),
                        )
                    )
            if build_requester_result_outbox is not None:
                requester_spec = build_requester_result_outbox(updated, late)
                if requester_spec is not None:
                    outbox_entries.append(insert_outbox_entry_in_tx(conn, self.dialect, requester_spec))

            reply = command_outcome.save(
                conn,
                self.dialect,
                {
                    "outcome": "ok",
                    "custody_token": new_token,
                    "holder": late.former_holder_agent_id,
                },
            )
            conn.commit()
            return CustodyDecideResult(
                reply=reply,
                record=updated,
                outbox_entries=tuple(outbox_entries),
            )

    def get_late_work(self, team_id: str, task_id: str, message_id: str) -> Optional[LateWorkRecord]:
        with self._connect() as conn:
            return select_late_work_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                task_id=task_id,
                message_id=message_id,
            )

    def list_late_work(
        self,
        team_id: str,
        task_id: str,
        *,
        status: Optional[str] = None,
    ) -> list[LateWorkRecord]:
        with self._connect() as conn:
            return list_late_work_for_task_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                task_id=task_id,
                status=status,
            )

    def list_former_holders(self, team_id: str, task_id: str) -> list[FormerHolderRecord]:
        with self._connect() as conn:
            return list_former_holders_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                task_id=task_id,
            )

    def is_former_holder(
        self,
        team_id: str,
        task_id: str,
        agent_id: str,
        *,
        outcome_custody_token: Optional[int] = None,
    ) -> bool:
        with self._connect() as conn:
            return is_former_holder_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                task_id=task_id,
                agent_id=agent_id,
                outcome_custody_token=outcome_custody_token,
            )

    def former_holder_lost_reason(
        self,
        team_id: str,
        task_id: str,
        agent_id: str,
        *,
        outcome_custody_token: Optional[int] = None,
    ) -> Optional[str]:
        with self._connect() as conn:
            return former_holder_lost_reason_in_tx(
                conn,
                self.dialect,
                team_id=team_id,
                task_id=task_id,
                agent_id=agent_id,
                outcome_custody_token=outcome_custody_token,
            )

    def purge_expired_late_work(
        self,
        *,
        team_id: str,
        now: datetime,
        late_work_retention_days: int = DEFAULT_LATE_WORK_RETENTION_DAYS,
        former_holder_retention_days: int = DEFAULT_FORMER_HOLDER_RETENTION_DAYS,
    ) -> tuple[int, int]:
        """Prune expired late-work and former-holder rows past retention in separate short transactions (C05)."""

        # Delete each table in its own short write transaction so retention never holds locks across
        # #2 (team_services_task_former_holders) and #3 (team_services_late_work) simultaneously.
        with self._connect() as conn:
            conn.begin_write()
            try:
                former_pruned = purge_expired_former_holders_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    now=now,
                    former_holder_retention_days=former_holder_retention_days,
                )
            except BaseException:
                conn.rollback()
                raise
            conn.commit()

        with self._connect() as conn:
            conn.begin_write()
            try:
                late_pruned = purge_expired_late_work_rows_in_tx(
                    conn,
                    self.dialect,
                    team_id=team_id,
                    now=now,
                    late_work_retention_days=late_work_retention_days,
                )
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
        return late_pruned, former_pruned

    def next_access_list_sequence(
        self,
        team_id: str,
        task_id: str,
        *,
        digest: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> int:
        """Atomically allocate the next strictly rising ``task_access_list`` sequence for ``task_id``."""

        p = self.dialect.bind
        now_text = _iso_utc(now or datetime.now(timezone.utc))
        with self._connect() as conn:
            conn.begin_write()
            try:
                row = self._select_one(conn, team_id, task_id, for_update=True)
                if row is None:
                    conn.rollback()
                    return 1
                next_seq = int(row.access_list_sequence) + 1
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET access_list_sequence = {p},
                            last_access_list_digest = COALESCE({p}, last_access_list_digest),
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (next_seq, digest, now_text, team_id, task_id),
                )
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
            return next_seq

    def commit_custody_confirmation_update(
        self,
        *,
        team_id: str,
        task_id: str,
        expected_holder_agent_id: str,
        expected_custody_token: int,
        new_custody_window: Optional[Mapping[str, Any]] = None,
        bump_access_list_sequence: bool = False,
        access_list_digest: Optional[str] = None,
        now: datetime,
        build_confirmed_outbox: Callable[[TeamTaskCustodyRecord], NewDurableOutboxEntry],
    ) -> Optional[tuple[TeamTaskCustodyRecord, DurableOutboxEntry]]:
        """Atomically bump custody (and optionally access-list) sequence and enqueue ``custody.confirmed``.

        Used by 11A.13 ``access_changed`` notifications and 11A.14 ``renewed`` custody-window
        confirmations so sequence monotonicity and outbox persistence commit together while
        verifying the task is still claimed by ``expected_holder_agent_id`` under
        ``expected_custody_token``.
        """

        p = self.dialect.bind
        now_text = _iso_utc(now)
        with self._connect() as conn:
            conn.begin_write()
            try:
                row = self._select_one(conn, team_id, task_id, for_update=True)
                if (
                    row is None
                    or row.state != STATE_CLAIMED
                    or row.holder_agent_id != expected_holder_agent_id
                    or int(row.custody_token) != int(expected_custody_token)
                ):
                    conn.rollback()
                    return None
                next_custody_seq = int(row.custody_sequence) + 1
                next_access_seq = (
                    int(row.access_list_sequence) + 1
                    if bump_access_list_sequence
                    else int(row.access_list_sequence)
                )
                window_json = (
                    _json_dumps(new_custody_window)
                    if new_custody_window is not None
                    else row.custody_window_json
                )
                digest_value = (
                    access_list_digest
                    if access_list_digest is not None
                    else row.last_access_list_digest
                )
                conn.execute(
                    f"""UPDATE {TEAM_CUSTODY_TABLE}
                        SET custody_sequence = {p},
                            custody_window_json = {p},
                            access_list_sequence = {p},
                            last_access_list_digest = {p},
                            updated_at = {p}
                        WHERE team_id = {p} AND task_id = {p}""",
                    (
                        next_custody_seq,
                        window_json,
                        next_access_seq,
                        digest_value,
                        now_text,
                        team_id,
                        task_id,
                    ),
                )
                updated = self._select_one(conn, team_id, task_id)
                assert updated is not None
                entry = insert_outbox_entry_in_tx(
                    conn,
                    self.dialect,
                    build_confirmed_outbox(updated),
                )
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
            return updated, entry


__all__ = [
    "ClaimDecision",
    "CustodyClaimOutcome",
    "CustodyDecideRefused",
    "CustodyDecideResult",
    "CustodyRequestRefused",
    "CustodySequenceChanged",
    "CustodyStopResult",
    "CustodyTransitionResult",
    "EARLY_STOP_TTL_SECONDS",
    "EDGE_TERMINAL_VIEW_TTL_SECONDS",
    "FormerHolderRecord",
    "IntentSetRefused",
    "LATE_WORK_STATUS_ADOPTED",
    "LATE_WORK_STATUS_EXPIRED",
    "LATE_WORK_STATUS_PENDING",
    "LATE_WORK_STATUS_REJECTED",
    "LEGACY_CUSTODY_TABLE",
    "LEGACY_MIGRATION_REQUESTER",
    "LateWorkRecord",
    "NewTaskCustodyRequest",
    "OPEN_CUSTODY_STATES",
    "PERSON_STEER_RETENTION",
    "PersonSteerRecord",
    "PersonSteerRefusalCode",
    "PersonSteerRefused",
    "RequestControlRefused",
    "RequestIntentRecord",
    "SCHEDULE_OCCURRENCE_REQUESTER",
    "STATE_CANCELLED",
    "STATE_CLAIMED",
    "STATE_COMPLETED",
    "STATE_EXPIRED_UNSENT",
    "STATE_FAILED",
    "STATE_HANDED_BACK",
    "STATE_PARTIAL",
    "STATE_QUEUED",
    "STATE_REJECTED",
    "STATE_WITHDRAWN",
    "ScheduleOccurrenceHandbackSeed",
    "SteeringAccountIngestResult",
    "SteeringDecisionDispatch",
    "SteeringDecisionRefused",
    "SteeringExpiryBatch",
    "SteeringSessionPlan",
    "SteeringSessionRecord",
    "SteeringTargetRecord",
    "StopAction",
    "StopAuthorizationMode",
    "TEAM_CUSTODY_TABLE",
    "TEAM_EARLY_REFUSALS_TABLE",
    "TEAM_EARLY_STOPS_TABLE",
    "TEAM_FORMER_HOLDERS_TABLE",
    "TEAM_LATE_WORK_TABLE",
    "TEAM_PERSON_STEERS_TABLE",
    "TEAM_REQUEST_INTENTS_TABLE",
    "TEAM_STEERING_SESSIONS_TABLE",
    "TEAM_STEERING_TARGETS_TABLE",
    "TERMINAL_CUSTODY_STATES",
    "TeamCustodyRepository",
    "TeamTaskCustodyRecord",
    "ensure_team_custody_schema",
    "is_untransferred_legacy_migration",
    "migrate_and_drop_legacy_runtime_custody",
    "migrate_legacy_runtime_custody",
]
