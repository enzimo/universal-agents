"""Unified durable per-agent WorkLedger and monotonic crash-safe S/Q/A/R/T labels (11A.7, 11A.8).

Provides:
- ``parse_label_ref``: strict parser for ``T<n>``, task-local ``S<n>/Q<n>/A<n>/R<n>``, and
  qualified ``T<m>.S<n>/Q<n>/A<n>/R<n>`` references (rejecting raw addresses and chat IDs).
- ``LedgerVisibilityScope`` / ``is_task_visible`` / ``is_event_visible``: single central
  person- and request-scoping gate (C02) shared by the ``Your Work`` digest,
  ``inspect_work_ledger``, label resolution, and refusal valid-label lists. Another person's
  labels are always treated as unknown so refusals never confirm existence.
- ``WorkLedger``: durable agent-scoped facade over ``RuntimeStateRepository`` supporting
  commit-before-show idempotent label allocation (C09), ``require_open`` and
  ``require_own_request`` label resolution with valid-open-label refusals, bounded
  ``common.$defs.ledger_snapshot`` export/restore (C10), and startup terminalization
  reconciliation (C08).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import re
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, cast

from default_values import AGENT_DEFAULTS, MAX_UNREACHABLE_OVERDUE_SECONDS
from storage.work_ledger_sql import (
    LABEL_KIND_ATTACHMENT,
    LABEL_KIND_BY_PREFIX,
    LABEL_KIND_QUESTION,
    LABEL_KIND_REPORT,
    LABEL_KIND_SUBTASK,
    LABEL_PREFIX_BY_KIND,
    ScopedLedgerEventsPage,
    VALID_LABEL_KINDS,
    WorkLedgerApplyResult,
    WorkLedgerChanges,
    WorkLedgerDigestCursorUpdate,
    WorkLedgerEventAppend,
    WorkLedgerEventRow,
    WorkLedgerLabelAllocation,
    WorkLedgerLabelRow,
    WorkLedgerLabelStateUpdate,
    WorkLedgerSnapshotRestore,
    WorkLedgerTaskClosure,
    WorkLedgerTaskRow,
    WorkLedgerTaskUpsert,
    WorkLedgerWaitClose,
    WorkLedgerWaitRow,
    WorkLedgerWaitUpsert,
    format_short_label,
    format_task_label,
)

_LOGGER = logging.getLogger(__name__)


def format_timestamp(value: datetime) -> str:
    """Lazily delegate to ``custom_messages.wire.encoding.format_timestamp`` so CLI imports stay light (C07)."""

    from custom_messages.wire.encoding import format_timestamp as _wire_format_timestamp

    return _wire_format_timestamp(value)

# Contract schema limits (contracts/messages/v1/schemas/common.schema.json#/$defs/ledger_snapshot).
MAX_SNAPSHOT_DELEGATIONS = 200
MAX_SNAPSHOT_QUESTIONS = 50
MAX_SNAPSHOT_ASSUMPTIONS = 50
MAX_SNAPSHOT_HELD_ACTIONS = 50
MAX_SNAPSHOT_HISTORY_SUMMARY = 4000

_TASK_ONLY_RE = re.compile(r"^[Tt]([1-9][0-9]*)$")
_SHORT_LABEL_RE = re.compile(r"^([SsQqAaRr])([1-9][0-9]*)$")
_QUALIFIED_LABEL_RE = re.compile(r"^[Tt]([1-9][0-9]*)\.([SsQqAaRr])([1-9][0-9]*)$")
_PURPOSE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")
_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_SNAPSHOT_DELEGATION_STATES: Mapping[str, str] = {
    "open": "open",
    "waiting": "open",
    "standin": "standin",
    "resolved": "resolved",
    "completed": "resolved",
    "partial": "resolved",
    "failed": "resolved",
    "cancelled": "resolved",
    "closed": "resolved",
    "superseded": "resolved",
    "abandoned": "resolved",
    "handed_back": "open",
    "late_work": "late_work",
}

_HELD_ACTION_STATES = frozenset({"held", "outcome_unknown", "sent", "completed"})

# Requester stand-in factual states (Phase 4 Section 11A.10, Decisions 45 & 63).
STANDIN_STATE_ACTIVE = "active"
STANDIN_STATE_QUIET = "quiet"
STANDIN_STATE_OFFLINE_AS_EXPECTED = "offline_as_expected"
STANDIN_STATE_UNREACHABLE = "unreachable"
STANDIN_STATE_OVERDUE = "overdue"
STANDIN_STATE_RESOLVED = "resolved"
STANDIN_STATE_SUPERSEDED = "superseded"
STANDIN_STATE_ABANDONED = "abandoned"

TERMINAL_STANDIN_STATES = frozenset(
    {
        STANDIN_STATE_RESOLVED,
        STANDIN_STATE_SUPERSEDED,
        STANDIN_STATE_ABANDONED,
    }
)
MAX_CUTOFF_ABANDON_SECONDS = MAX_UNREACHABLE_OVERDUE_SECONDS  # 7 days (604,800s)
DEFAULT_QUIET_AFTER_SECONDS = 300
# Matches the gateway's default 15-minute broker form TTL (assistant_gateway.http_secure_broker)
# so display-only lead form waits always carry a bounded deadline (C68).
DEFAULT_CREDENTIAL_FORM_WAIT_SECONDS = 900
if TYPE_CHECKING:
    OFFLINE_ROSTER_AVAILABILITIES: frozenset[str]


def __getattr__(name: str) -> Any:
    if name == "OFFLINE_ROSTER_AVAILABILITIES":
        from team_services.team_view import UNREACHABLE_ROSTER_AVAILABILITIES

        return UNREACHABLE_ROSTER_AVAILABILITIES
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def parse_utc_opt(raw: Any) -> Optional[datetime]:
    """Parse an optional ISO-8601 timestamp or datetime into timezone-aware UTC."""

    if isinstance(raw, datetime):
        return raw.replace(tzinfo=timezone.utc) if raw.tzinfo is None else raw.astimezone(timezone.utc)
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


_parse_utc_opt = parse_utc_opt


def resolve_delegation_deadline(
    ledger: Optional["WorkLedger"],
    *,
    parent_task_id: Optional[str],
    subtask_id: Optional[str] = None,
    deadline_at: Optional[datetime | str] = None,
    deadline_rule: Optional[str] = None,
    expected_offline_until: Optional[datetime | str] = None,
    default_deadline_rule: Optional[str] = None,
    read_existing_standin: bool = False,
    logger: Optional[logging.Logger] = None,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Single source of truth for delegation deadline inheritance, clamping, and rule resolution (C03, C11, C17).

    Returns normalized ``(deadline_at, deadline_rule, expected_offline_until)`` UTC strings:
    - Optionally fills unset values from an existing ``S<n>`` stand-in label (for outbox retries).
    - Inherits ``deadline_at`` (and ``deadline_rule`` when unset) from the parent ``WorkLedger`` task row,
      and clamps any child deadline later than its parent's deadline so a subtask never outlives its parent.
    - Fills ``deadline_rule`` from ``default_deadline_rule`` (or ``AGENT_DEFAULTS.cutoff_deadline_action``)
      whenever ``deadline_at`` is set.
    """

    log = logger or _LOGGER
    resolved_dl_dt = parse_utc_opt(deadline_at)
    resolved_dl: Optional[str] = format_timestamp(resolved_dl_dt) if resolved_dl_dt is not None else None
    resolved_rule: Optional[str] = (
        deadline_rule.strip() if isinstance(deadline_rule, str) and deadline_rule.strip() else None
    )
    resolved_off_dt = parse_utc_opt(expected_offline_until)
    resolved_off: Optional[str] = format_timestamp(resolved_off_dt) if resolved_off_dt is not None else None

    if ledger is not None and parent_task_id:
        try:
            if read_existing_standin and subtask_id and (
                resolved_dl is None or resolved_rule is None or resolved_off is None
            ):
                existing_sub = ledger.get_label_by_record_id(
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id=subtask_id,
                    task_id=parent_task_id,
                )
                if existing_sub is not None:
                    s_meta = existing_sub.metadata or {}
                    if resolved_dl is None and s_meta.get("deadline_at"):
                        parsed_sub_dl = parse_utc_opt(s_meta["deadline_at"])
                        if parsed_sub_dl is not None:
                            resolved_dl_dt = parsed_sub_dl
                            resolved_dl = format_timestamp(parsed_sub_dl)
                    if resolved_rule is None and isinstance(s_meta.get("deadline_rule"), str) and s_meta["deadline_rule"].strip():
                        resolved_rule = s_meta["deadline_rule"].strip()
                    if resolved_off is None and s_meta.get("expected_offline_until"):
                        parsed_sub_off = parse_utc_opt(s_meta["expected_offline_until"])
                        if parsed_sub_off is not None:
                            resolved_off = format_timestamp(parsed_sub_off)
            parent_row = ledger.get_task(parent_task_id)
            if parent_row is not None and parent_row.deadline_at:
                parent_dl_dt = parse_utc_opt(parent_row.deadline_at)
                if parent_dl_dt is not None:
                    parent_dl_iso = format_timestamp(parent_dl_dt)
                    if resolved_dl_dt is None:
                        resolved_dl_dt = parent_dl_dt
                        resolved_dl = parent_dl_iso
                        if resolved_rule is None and parent_row.deadline_rule:
                            resolved_rule = parent_row.deadline_rule
                    elif resolved_dl_dt > parent_dl_dt:
                        resolved_dl_dt = parent_dl_dt
                        resolved_dl = parent_dl_iso
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Failed to resolve delegation deadline from WorkLedger. "
                "event=delegation_deadline_lookup_failed task_id=%s subtask_id=%s error=%s",
                parent_task_id,
                subtask_id or "-",
                exc,
            )

    if resolved_dl is not None and not resolved_rule:
        resolved_rule = (
            default_deadline_rule.strip()
            if isinstance(default_deadline_rule, str) and default_deadline_rule.strip()
            else AGENT_DEFAULTS.cutoff_deadline_action.value
        )
    return resolved_dl, resolved_rule, resolved_off


@dataclass(frozen=True)
class StandInEvaluation:
    """Factual requester stand-in state derived strictly from records, liveness, and clocks (11A.10, C04)."""

    state: str
    unreachable_since: Optional[datetime] = None
    expected_offline_until: Optional[datetime] = None
    overdue_at: Optional[datetime] = None
    abandoned_at: Optional[datetime] = None
    reason: str = ""
    transitioned: bool = False
    should_wake_lead: bool = False


def derive_standin_state(
    *,
    label_state: str,
    metadata: Mapping[str, Any],
    now: datetime,
    holder_reachable: Optional[bool],
    unreachable_overdue_seconds: int = AGENT_DEFAULTS.unreachable_overdue_seconds.value,
    quiet_after_seconds: int = DEFAULT_QUIET_AFTER_SECONDS,
    created_at: Optional[datetime | str] = None,
    has_blocking_dependency: bool = False,
    person_asked: bool = False,
) -> StandInEvaluation:
    """Derive factual requester stand-in state from facts only (11A.10, Decisions 45 & 63, C04).

    Rules:
    - Terminal label/stand-in states (``resolved``, ``superseded``, ``abandoned``) remain terminal.
    - Abandonment counts from ``last_heard_at`` (falling back to ``delegated_at`` / ``created_at``)
      and triggers at exactly 7 days (604,800s) with lead wake/notice.
    - Overdue follows Decision 63 strictly: at ``deadline_at`` if the task has one; otherwise at
      ``unreachable_since + min(unreachable_overdue_seconds, 604_800)``.
    - When ``expected_offline_until`` is in the future and the holder is unreachable, state is
      ``offline_as_expected`` (not a warning, does not wake the lead unless ``deadline_at`` passed).
      Once ``now >= expected_offline_until`` while still unreachable, state switches to
      ``unreachable`` with ``unreachable_since = expected_offline_until`` and the waiting rule
      runs from there.
    """

    now_utc = _parse_utc_opt(now)
    assert now_utc is not None
    prev_state = str(metadata.get("standin_state") or "").strip().lower()
    raw_lbl_state = str(label_state or "").strip().lower()

    if raw_lbl_state in {"resolved", "completed", "partial", "failed", "cancelled", "closed"} or (
        prev_state == STANDIN_STATE_RESOLVED
    ):
        return StandInEvaluation(state=STANDIN_STATE_RESOLVED, reason="resolved")
    if raw_lbl_state == STANDIN_STATE_SUPERSEDED or prev_state == STANDIN_STATE_SUPERSEDED:
        return StandInEvaluation(state=STANDIN_STATE_SUPERSEDED, reason="superseded")
    if raw_lbl_state == STANDIN_STATE_ABANDONED or prev_state == STANDIN_STATE_ABANDONED:
        return StandInEvaluation(
            state=STANDIN_STATE_ABANDONED,
            abandoned_at=_parse_utc_opt(metadata.get("abandoned_at")),
            reason="abandoned",
        )

    last_heard = (
        _parse_utc_opt(metadata.get("last_heard_at"))
        or _parse_utc_opt(metadata.get("delegated_at"))
        or _parse_utc_opt(created_at)
        or now_utc
    )
    deadline_at = _parse_utc_opt(metadata.get("deadline_at"))
    expected_offline_until = _parse_utc_opt(metadata.get("expected_offline_until"))
    stored_unreachable_since = _parse_utc_opt(metadata.get("unreachable_since"))
    capped_overdue_secs = max(
        1, min(int(unreachable_overdue_seconds), MAX_CUTOFF_ABANDON_SECONDS)
    )

    abandon_at = last_heard + timedelta(seconds=MAX_CUTOFF_ABANDON_SECONDS)
    if now_utc >= abandon_at:
        return StandInEvaluation(
            state=STANDIN_STATE_ABANDONED,
            unreachable_since=stored_unreachable_since,
            expected_offline_until=expected_offline_until,
            abandoned_at=abandon_at,
            reason="past_7_day_cutoff",
            transitioned=(prev_state != STANDIN_STATE_ABANDONED),
            should_wake_lead=(prev_state != STANDIN_STATE_ABANDONED),
        )

    # C21: Unreachability is sticky once established (even if holder_reachable later becomes None
    # because the lead pruned the gone worker's AgentStateStore row or restarted and forgot in-memory
    # TeamAgents departures). Cleared only by confirmed holder_reachable=True or fresh progress/claim.
    is_offline = (holder_reachable is False) or (
        holder_reachable is None and stored_unreachable_since is not None
    )

    # Task deadline applies whenever present (absolute requester clock, Rule 9).
    if deadline_at is not None and now_utc >= deadline_at:
        eff_unreach = stored_unreachable_since
        if is_offline and eff_unreach is None:
            eff_unreach = (
                expected_offline_until
                if expected_offline_until is not None and now_utc >= expected_offline_until
                else now_utc
            )
        transitioned = prev_state != STANDIN_STATE_OVERDUE
        return StandInEvaluation(
            state=STANDIN_STATE_OVERDUE,
            unreachable_since=eff_unreach if is_offline else None,
            expected_offline_until=expected_offline_until,
            overdue_at=deadline_at,
            reason="past_task_deadline",
            transitioned=transitioned,
            should_wake_lead=transitioned or person_asked,
        )

    if is_offline:
        if expected_offline_until is not None and now_utc < expected_offline_until:
            return StandInEvaluation(
                state=STANDIN_STATE_OFFLINE_AS_EXPECTED,
                unreachable_since=None,
                expected_offline_until=expected_offline_until,
                reason="expected_offline",
                transitioned=(prev_state != STANDIN_STATE_OFFLINE_AS_EXPECTED),
                should_wake_lead=person_asked,
            )
        if expected_offline_until is not None and now_utc >= expected_offline_until:
            if stored_unreachable_since is not None and stored_unreachable_since >= expected_offline_until:
                eff_unreachable_since = stored_unreachable_since
            else:
                eff_unreachable_since = expected_offline_until
        else:
            eff_unreachable_since = stored_unreachable_since or now_utc

        # C04 / Decision 63: overdue at task's deadline if set, else unreachable_since + unreachable_overdue_seconds.
        if deadline_at is None:
            overdue_at = min(
                eff_unreachable_since + timedelta(seconds=capped_overdue_secs),
                abandon_at,
            )
            if now_utc >= overdue_at:
                transitioned = prev_state != STANDIN_STATE_OVERDUE
                return StandInEvaluation(
                    state=STANDIN_STATE_OVERDUE,
                    unreachable_since=eff_unreachable_since,
                    expected_offline_until=expected_offline_until,
                    overdue_at=overdue_at,
                    reason="unreachable_past_waiting_rule",
                    transitioned=transitioned,
                    should_wake_lead=transitioned or person_asked,
                )
        transitioned = prev_state != STANDIN_STATE_UNREACHABLE
        return StandInEvaluation(
            state=STANDIN_STATE_UNREACHABLE,
            unreachable_since=eff_unreachable_since,
            expected_offline_until=expected_offline_until,
            overdue_at=deadline_at
            or min(eff_unreachable_since + timedelta(seconds=capped_overdue_secs), abandon_at),
            reason="holder_unreachable",
            transitioned=transitioned,
            should_wake_lead=bool(person_asked or (has_blocking_dependency and transitioned)),
        )

    quiet_threshold = max(1, int(quiet_after_seconds))
    if (now_utc - last_heard).total_seconds() < quiet_threshold:
        return StandInEvaluation(
            state=STANDIN_STATE_ACTIVE,
            expected_offline_until=expected_offline_until,
            overdue_at=deadline_at,
            reason="recent_activity",
            transitioned=(prev_state != STANDIN_STATE_ACTIVE),
            should_wake_lead=person_asked,
        )
    return StandInEvaluation(
        state=STANDIN_STATE_QUIET,
        expected_offline_until=expected_offline_until,
        overdue_at=deadline_at,
        reason="quiet_host_reachable",
        transitioned=(prev_state != STANDIN_STATE_QUIET),
        should_wake_lead=person_asked,
    )


@dataclass(frozen=True)
class ParsedLabelRef:
    """Structured result of parsing a short or qualified work ledger label."""

    raw: str
    task_number: Optional[int]
    label_kind: Optional[str]  # None for task-only T<n>
    label_number: Optional[int]

    @property
    def is_task_only(self) -> bool:
        return self.task_number is not None and self.label_kind is None

    @property
    def is_qualified(self) -> bool:
        return self.task_number is not None and self.label_kind is not None

    @property
    def normalized(self) -> str:
        if self.is_task_only:
            assert self.task_number is not None
            return format_task_label(self.task_number)
        assert self.label_kind is not None and self.label_number is not None
        short = format_short_label(self.label_kind, self.label_number)
        if self.task_number is not None:
            return f"{format_task_label(self.task_number)}.{short}"
        return short


def parse_label_ref(raw: str) -> Optional[ParsedLabelRef]:
    """Parse ``T<n>``, ``S/Q/A/R<n>``, or ``T<m>.S/Q/A/R<n>``; return ``None`` if not a label."""

    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 32:
        return None
    match_task = _TASK_ONLY_RE.fullmatch(cleaned)
    if match_task:
        return ParsedLabelRef(
            raw=cleaned,
            task_number=int(match_task.group(1)),
            label_kind=None,
            label_number=None,
        )
    match_short = _SHORT_LABEL_RE.fullmatch(cleaned)
    if match_short:
        prefix = match_short.group(1).upper()
        return ParsedLabelRef(
            raw=cleaned,
            task_number=None,
            label_kind=LABEL_KIND_BY_PREFIX[prefix],
            label_number=int(match_short.group(2)),
        )
    match_qual = _QUALIFIED_LABEL_RE.fullmatch(cleaned)
    if match_qual:
        prefix = match_qual.group(2).upper()
        return ParsedLabelRef(
            raw=cleaned,
            task_number=int(match_qual.group(1)),
            label_kind=LABEL_KIND_BY_PREFIX[prefix],
            label_number=int(match_qual.group(3)),
        )
    return None


@dataclass(frozen=True)
class LedgerVisibilityScope:
    """Single person- and request-scoping gate for every ledger read and refusal (C02)."""

    verified_person_ref: Optional[str]
    is_team_lead: bool = False
    current_task_id: Optional[str] = None
    current_root_task_id: Optional[str] = None


def is_task_visible(task: WorkLedgerTaskRow, scope: LedgerVisibilityScope) -> bool:
    """Whether ``task`` may be seen in ``scope`` (digest, inspect tool, resolution, refusals)."""

    if scope.verified_person_ref is not None:
        if task.person_ref != scope.verified_person_ref:
            return False
    else:
        if task.person_ref is not None:
            return False
    if not scope.is_team_lead:
        if scope.current_root_task_id:
            return task.root_task_id == scope.current_root_task_id
        if scope.current_task_id:
            return task.task_id == scope.current_task_id
        return False
    return True


def is_task_in_own_request(task: WorkLedgerTaskRow, scope: LedgerVisibilityScope) -> bool:
    """Whether ``task`` belongs to the running turn's own request (11A.12)."""

    if not is_task_visible(task, scope):
        return False
    if scope.current_root_task_id:
        return task.root_task_id == scope.current_root_task_id
    if scope.current_task_id:
        return task.task_id == scope.current_task_id or task.root_task_id == scope.current_task_id
    return False


def is_event_visible(
    event: WorkLedgerEventRow,
    scope: LedgerVisibilityScope,
    *,
    visible_task_ids: Optional[frozenset[str]] = None,
) -> bool:
    """Whether ``event`` may appear in ``scope``'s digest or inspection output (C01, C02)."""

    if scope.verified_person_ref is not None:
        if event.person_ref != scope.verified_person_ref:
            return False
    else:
        if event.person_ref is not None:
            return False
    if event.task_id is None:
        return scope.is_team_lead
    if scope.current_root_task_id and event.root_task_id:
        if event.root_task_id == scope.current_root_task_id:
            return True
        if not scope.is_team_lead:
            return False
    if scope.current_task_id and event.task_id == scope.current_task_id:
        return True
    if not scope.is_team_lead:
        return False
    if visible_task_ids is not None:
        return event.task_id in visible_task_ids
    return True


class LabelResolutionError(ValueError):
    """Raised when a model supplies an unknown, closed, or out-of-scope label (11A.7, C02)."""

    def __init__(
        self,
        message: str,
        *,
        code: str,  # "invalid_label" | "unknown_label" | "closed_label" | "wrong_kind" | "other_request_label"
        label: str,
        valid_open_labels: Sequence[str] = (),
        state: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.label = label
        self.valid_open_labels = tuple(valid_open_labels)
        self.state = state


@dataclass(frozen=True)
class ResolvedLabelRef:
    """Resolved target behind a validated short or qualified label."""

    parsed: ParsedLabelRef
    task: WorkLedgerTaskRow
    label_row: Optional[WorkLedgerLabelRow] = None

    @property
    def record_id(self) -> str:
        if self.label_row is not None:
            return self.label_row.record_id
        return self.task.task_id

    @property
    def canonical_label(self) -> str:
        if self.label_row is not None:
            return f"{self.task.label}.{self.label_row.label}"
        return self.task.label


def _format_valid_labels_hint(valid_labels: Sequence[str], *, kind_desc: str) -> str:
    if not valid_labels:
        return f"There are no valid open {kind_desc} labels right now."
    return f"Valid open {kind_desc} labels: {', '.join(valid_labels)}."


def _sanitize_snapshot_delegations(
    labels: Sequence[WorkLedgerLabelRow],
) -> list[dict[str, Any]]:
    """Export open/standin delegations first, deterministically capped at 200 (C10)."""

    subtasks = [lbl for lbl in labels if lbl.label_kind == LABEL_KIND_SUBTASK]
    subtasks.sort(key=lambda lbl: (0 if lbl.is_open else 1, lbl.label_number))
    result: list[dict[str, Any]] = []
    for item in subtasks:
        if len(result) >= MAX_SNAPSHOT_DELEGATIONS:
            break
        if not _RECORD_ID_RE.fullmatch(item.record_id):
            continue
        state = _SNAPSHOT_DELEGATION_STATES.get(item.state, "resolved")
        entry: dict[str, Any] = {
            "task_id": item.record_id,
            "number": int(item.label_number),
            "state": state,
        }
        holder = item.metadata.get("holder")
        if isinstance(holder, str) and _AGENT_ID_RE.fullmatch(holder.strip()):
            entry["holder"] = holder.strip()
        result.append(entry)
    return result


def _sanitize_snapshot_questions(
    labels: Sequence[WorkLedgerLabelRow],
) -> list[dict[str, Any]]:
    """Export open questions first, deterministically capped at 50 (C10)."""

    questions = [lbl for lbl in labels if lbl.label_kind == LABEL_KIND_QUESTION]
    questions.sort(key=lambda lbl: (0 if lbl.is_open else 1, lbl.label_number))
    result: list[dict[str, Any]] = []
    for item in questions:
        if len(result) >= MAX_SNAPSHOT_QUESTIONS:
            break
        if not item.is_open:
            continue
        if not _RECORD_ID_RE.fullmatch(item.record_id):
            continue
        raw_purpose = str(item.metadata.get("purpose") or "input").strip().lower()
        purpose = raw_purpose if _PURPOSE_RE.fullmatch(raw_purpose) else "input"
        result.append(
            {
                "question_id": item.record_id,
                "number": int(item.label_number),
                "purpose": purpose,
            }
        )
    return result


def _sanitize_snapshot_assumptions(raw_items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in raw_items:
        if len(result) >= MAX_SNAPSHOT_ASSUMPTIONS:
            break
        aid = str(item.get("assumption_id") or "").strip()
        text = str(item.get("text") or "").strip()[:500]
        if not aid or not _RECORD_ID_RE.fullmatch(aid) or not text:
            continue
        entry: dict[str, Any] = {"assumption_id": aid, "text": text}
        affects = item.get("affects")
        if isinstance(affects, Sequence) and not isinstance(affects, (str, bytes)):
            cleaned_affects = [
                str(a).strip()[:500] for a in affects if isinstance(a, str) and str(a).strip()
            ][:20]
            if cleaned_affects:
                entry["affects"] = cleaned_affects
        result.append(entry)
    return result


def _sanitize_snapshot_held_actions(raw_items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in raw_items:
        if len(result) >= MAX_SNAPSHOT_HELD_ACTIONS:
            break
        aid = str(item.get("action_id") or "").strip()
        atype = re.sub(r"[^a-z0-9_]", "_", str(item.get("action_type") or "").strip().lower())
        if not atype or not atype[0].isalpha():
            atype = f"action_{atype}" if atype else "action_unknown"
        atype = atype[:120]
        summary = str(item.get("summary") or "").strip()[:500] or atype
        state = str(item.get("state") or "outcome_unknown").strip()
        if state not in _HELD_ACTION_STATES:
            state = "outcome_unknown"
        if not aid or not _RECORD_ID_RE.fullmatch(aid):
            continue
        result.append(
            {
                "action_id": aid,
                "action_type": atype,
                "summary": summary,
                "state": state,
            }
        )
    return result


class WorkLedger:
    """Durable per-agent work ledger backed by ``RuntimeStateRepository`` (11A.7, 11A.8)."""

    def __init__(
        self,
        *,
        repository: Any,
        team_id: str,
        owner_agent_id: str,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._repository = repository
        self.team_id = str(team_id).strip()
        self.owner_agent_id = str(owner_agent_id).strip()
        self._logger = logger or _LOGGER

    # -- Reads ---------------------------------------------------------------------

    def get_task(self, task_id: str) -> Optional[WorkLedgerTaskRow]:
        return cast(
            Optional[WorkLedgerTaskRow],
            self._repository.get_work_ledger_task(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                task_id=task_id,
            ),
        )

    def get_task_by_number(self, task_number: int) -> Optional[WorkLedgerTaskRow]:
        return cast(
            Optional[WorkLedgerTaskRow],
            self._repository.get_work_ledger_task_by_number(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                task_number=task_number,
            ),
        )

    def list_tasks(
        self,
        *,
        scope: Optional[LedgerVisibilityScope] = None,
        open_only: bool = False,
    ) -> list[WorkLedgerTaskRow]:
        tasks = list(
            self._repository.list_work_ledger_tasks(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                open_only=open_only,
            )
        )
        if scope is None:
            return tasks
        return [task for task in tasks if is_task_visible(task, scope)]

    def get_label(
        self, *, task_id: str, label_kind: str, label_number: int
    ) -> Optional[WorkLedgerLabelRow]:
        return cast(
            Optional[WorkLedgerLabelRow],
            self._repository.get_work_ledger_label(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                task_id=task_id,
                label_kind=label_kind,
                label_number=label_number,
            ),
        )

    def get_label_by_record_id(
        self, *, label_kind: str, record_id: str, task_id: Optional[str] = None
    ) -> Optional[WorkLedgerLabelRow]:
        return cast(
            Optional[WorkLedgerLabelRow],
            self._repository.get_work_ledger_label_by_record_id(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                label_kind=label_kind,
                record_id=record_id,
                task_id=task_id,
            ),
        )

    def get_label_by_idempotency(
        self, *, task_id: str, label_kind: str, idempotency_key: str
    ) -> Optional[WorkLedgerLabelRow]:
        return cast(
            Optional[WorkLedgerLabelRow],
            self._repository.get_work_ledger_label_by_idempotency(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                task_id=task_id,
                label_kind=label_kind,
                idempotency_key=idempotency_key,
            ),
        )

    def list_labels(
        self,
        *,
        task_id: Optional[str] = None,
        label_kind: Optional[str] = None,
        open_only: bool = False,
        include_closed_with_pending_wakes: bool = False,
    ) -> list[WorkLedgerLabelRow]:
        return list(
            self._repository.list_work_ledger_labels(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                task_id=task_id,
                label_kind=label_kind,
                open_only=open_only,
                include_closed_with_pending_wakes=include_closed_with_pending_wakes,
            )
        )

    def list_waits(
        self,
        *,
        task_id: Optional[str] = None,
        open_only: bool = False,
    ) -> list[WorkLedgerWaitRow]:
        return list(
            self._repository.list_work_ledger_waits(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                task_id=task_id,
                open_only=open_only,
            )
        )

    def record_credential_form_wait(
        self,
        *,
        task_id: str,
        form_id: str,
        credential_key: str,
        service_name: str = "",
        person_id: str = "",
        flow: str = "credential_collection",
        deadline_at: Optional[str] = None,
        team_shared: bool = False,
        now: Optional[str] = None,
    ) -> Optional[WorkLedgerWaitRow]:
        """Record a lead-side credential form wait, marking ``other_request_form`` when deduplicated (11A.12, CG-3).

        Display-only on the lead: ``GatewayCredentialWorkflow`` owns authoritative form deduplication,
        waiter deadlines, and multi-request ``credential.form.result`` delivery. Always records a
        bounded ``deadline_at`` (defaulting to ``DEFAULT_CREDENTIAL_FORM_WAIT_SECONDS``) so a lost
        result never leaves a stale wait open forever (C68). Setups never wait on non-form requests,
        so no loop forms.
        """

        from secure_tools.credential_dedupe import credential_form_dedupe_key

        clean_task = str(task_id or "").strip()
        clean_form = str(form_id or "").strip()
        clean_key = str(credential_key or "").strip()
        if not clean_task or not clean_form:
            return None

        now_iso = now or format_timestamp(datetime.now(timezone.utc))
        now_dt = parse_utc_opt(now_iso) or datetime.now(timezone.utc)
        resolved_deadline = deadline_at or format_timestamp(
            now_dt + timedelta(seconds=DEFAULT_CREDENTIAL_FORM_WAIT_SECONDS)
        )
        dedupe_key = credential_form_dedupe_key(
            team_id=self.team_id,
            person_id=person_id,
            credential_key=clean_key,
            flow=flow,
            service_name=service_name,
            team_shared=team_shared,
        )
        matching_existing: Optional[WorkLedgerWaitRow] = None
        if dedupe_key is not None:
            for existing in self.list_waits(open_only=True):
                if existing.task_id == clean_task:
                    continue
                if existing.wait_kind not in ("credential_form", "other_request_form"):
                    continue
                if existing.deadline_at:
                    exp_dt = parse_utc_opt(existing.deadline_at)
                    if exp_dt is not None and exp_dt <= now_dt:
                        continue
                meta = existing.metadata if isinstance(existing.metadata, Mapping) else {}
                if str(meta.get("dedupe_key") or "") == dedupe_key:
                    matching_existing = existing
                    break

        is_deduped = matching_existing is not None
        wait_kind = "other_request_form" if is_deduped else "credential_form"
        wait_id = f"credential_form:{clean_form}"
        wait_meta: dict[str, Any] = {
            "form_id": clean_form,
            "credential_key": clean_key,
            "service_name": str(service_name or "").strip(),
        }
        if dedupe_key is not None:
            wait_meta["dedupe_key"] = dedupe_key
        if matching_existing is not None:
            wait_meta["display_only"] = True
            wait_meta["primary_task_id"] = matching_existing.task_id
            if matching_existing.target_id:
                wait_meta["primary_form_id"] = matching_existing.target_id
        summary = (
            f"Waiting on another request's open credential form for {clean_key or 'account'}"
            if is_deduped
            else f"Waiting on credential form for {clean_key or 'account'}"
        )
        self.apply_changes(
            WorkLedgerChanges(
                wait_upserts=(
                    WorkLedgerWaitUpsert(
                        wait_id=wait_id,
                        task_id=clean_task,
                        wait_kind=wait_kind,
                        target_id=clean_form,
                        state="open",
                        deadline_at=resolved_deadline,
                        summary=summary[:300],
                        metadata=wait_meta,
                        now=now_iso,
                    ),
                ),
            )
        )
        for row in self.list_waits(task_id=clean_task, open_only=True):
            if row.wait_id == wait_id:
                return row
        return None

    def close_credential_form_wait(
        self,
        *,
        form_id: str,
        status: str = "resolved",
        now: Optional[str] = None,
    ) -> None:
        """Close a lead-side ``credential_form`` or ``other_request_form`` wait when its result arrives."""

        clean_form = str(form_id or "").strip()
        if not clean_form:
            return
        now_iso = now or format_timestamp(datetime.now(timezone.utc))
        self.apply_changes(
            WorkLedgerChanges(
                wait_closes=(
                    WorkLedgerWaitClose(
                        wait_id=f"credential_form:{clean_form}",
                        state=str(status or "resolved").strip() or "resolved",
                        summary=f"Credential form {clean_form} finished ({status})"[:300],
                        metadata_patch={"status": str(status or "resolved").strip() or "resolved"},
                        now=now_iso,
                    ),
                ),
            )
        )

    def query_events_since(
        self,
        *,
        after_seq: int = 0,
        limit: int = 50,
        scope: Optional[LedgerVisibilityScope] = None,
        task_id: Optional[str] = None,
        newest_first: bool = False,
    ) -> ScopedLedgerEventsPage:
        """Query visible events with SQL-side visibility filtering, exact total count, and newest-first option (C30)."""

        query_fn = getattr(self._repository, "query_work_ledger_events_since", None)
        if callable(query_fn):
            return cast(
                ScopedLedgerEventsPage,
                query_fn(
                    team_id=self.team_id,
                    owner_agent_id=self.owner_agent_id,
                    after_seq=after_seq,
                    limit=limit,
                    newest_first=newest_first,
                    filter_scope=scope is not None,
                    person_ref=scope.verified_person_ref if scope is not None else None,
                    is_team_lead=scope.is_team_lead if scope is not None else False,
                    current_root_task_id=scope.current_root_task_id if scope is not None else None,
                    current_task_id=scope.current_task_id if scope is not None else None,
                    task_id=task_id,
                ),
            )
        # Fallback for mock repositories without query_work_ledger_events_since
        events = self.list_events_since(after_seq=after_seq, limit=limit, scope=scope)
        if task_id is not None:
            events = [ev for ev in events if ev.task_id == task_id]
        if newest_first and len(events) > limit:
            events = events[-limit:]
        max_seq = max((ev.event_seq for ev in events), default=0)
        return ScopedLedgerEventsPage(
            events=tuple(events),
            total_count=len(events),
            max_event_seq=max_seq,
        )

    def get_event_by_id(self, event_id: str) -> Optional[WorkLedgerEventRow]:
        """Indexed O(1) lookup of one ledger event by ``event_id`` (C31)."""

        return cast(
            Optional[WorkLedgerEventRow],
            self._repository.get_work_ledger_event_by_id(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                event_id=event_id,
            ),
        )

    def list_events_since(
        self,
        *,
        after_seq: int = 0,
        limit: int = 50,
        scope: Optional[LedgerVisibilityScope] = None,
        newest_first: bool = False,
    ) -> list[WorkLedgerEventRow]:
        query_fn = getattr(self._repository, "query_work_ledger_events_since", None)
        if callable(query_fn):
            page = self.query_events_since(
                after_seq=after_seq,
                limit=limit,
                scope=scope,
                newest_first=newest_first,
            )
            return list(page.events)
        raw_events = list(
            self._repository.list_work_ledger_events_since(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                after_seq=after_seq,
                limit=max(limit * 4, 200) if scope is not None else limit,
            )
        )
        if scope is None:
            return raw_events[:limit]
        visible_task_ids = frozenset(
            t.task_id for t in self.list_tasks(scope=scope, open_only=False)
        )
        filtered = [
            ev
            for ev in raw_events
            if is_event_visible(ev, scope, visible_task_ids=visible_task_ids)
        ]
        return filtered[:limit]

    # -- Writes --------------------------------------------------------------------

    def apply_changes(
        self, changes: WorkLedgerChanges, *, durable: bool = False
    ) -> WorkLedgerApplyResult:
        return cast(
            WorkLedgerApplyResult,
            self._repository.apply_work_ledger_changes(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                changes=changes,
                durable=durable,
            ),
        )

    def allocate_progress_sequence(
        self,
        task_id: str,
        *,
        custody_token: int,
        emitted_at: Optional[str] = None,
        bump_sequence: bool = True,
        durable: bool = True,
    ) -> int:
        """Atomically allocate the single durable holder sequence for ``task_id`` (C25, C29)."""

        return int(
            self._repository.allocate_work_ledger_progress_sequence(
                team_id=self.team_id,
                owner_agent_id=self.owner_agent_id,
                task_id=task_id,
                custody_token=custody_token,
                emitted_at=emitted_at,
                bump_sequence=bump_sequence,
                durable=durable,
            )
        )

    def register_task(
        self,
        *,
        task_id: str,
        root_task_id: str,
        parent_task_id: Optional[str] = None,
        requester_target: Optional[str] = None,
        requester_id: Optional[str] = None,
        requester_role: Optional[str] = None,
        person_ref: Optional[str] = None,
        state: str = "open",
        intent_version: int = 0,
        intent_text: Optional[str] = None,
        deadline_at: Optional[str] = None,
        deadline_rule: Optional[str] = None,
        durable: bool = False,
    ) -> WorkLedgerTaskRow:
        self.apply_changes(
            WorkLedgerChanges(
                task_upserts=(
                    WorkLedgerTaskUpsert(
                        task_id=task_id,
                        root_task_id=root_task_id,
                        parent_task_id=parent_task_id,
                        requester_target=requester_target,
                        requester_id=requester_id,
                        requester_role=requester_role,
                        person_ref=person_ref,
                        state=state,
                        intent_version=intent_version,
                        intent_text=intent_text,
                        deadline_at=deadline_at,
                        deadline_rule=deadline_rule,
                    ),
                )
            ),
            durable=durable,
        )
        row = self.get_task(task_id)
        assert row is not None
        return row

    def allocate_label(
        self,
        *,
        task_id: str,
        label_kind: str,
        record_id: str,
        idempotency_key: Optional[str] = None,
        state: str = "open",
        summary: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
        durable: bool = True,
    ) -> WorkLedgerLabelRow:
        """Commit-before-show idempotent label allocation (11A.7).

        Defaults to ``durable=True`` (``PRAGMA synchronous=FULL`` on SQLite) so the label
        exists on disk before the caller returns it to the model or enqueues an outbox frame.
        When allocating alongside a runtime snapshot save (C09), build ``WorkLedgerChanges``
        with ``WorkLedgerLabelAllocation`` and pass it to ``save_task_runtime`` instead.
        """

        result = self.apply_changes(
            WorkLedgerChanges(
                label_allocations=(
                    WorkLedgerLabelAllocation(
                        task_id=task_id,
                        label_kind=label_kind,
                        record_id=record_id,
                        idempotency_key=idempotency_key,
                        state=state,
                        summary=summary,
                        metadata=metadata,
                    ),
                )
            ),
            durable=durable,
        )
        assert result.allocated_labels
        return result.allocated_labels[0]

    def update_label_state(
        self,
        *,
        label_kind: str,
        record_id: str,
        state: str,
        task_id: Optional[str] = None,
        summary: Optional[str] = None,
        metadata_patch: Optional[Mapping[str, Any]] = None,
        durable: bool = False,
    ) -> Optional[WorkLedgerLabelRow]:
        self.apply_changes(
            WorkLedgerChanges(
                label_updates=(
                    WorkLedgerLabelStateUpdate(
                        task_id=task_id,
                        label_kind=label_kind,
                        record_id=record_id,
                        state=state,
                        summary=summary,
                        metadata_patch=metadata_patch,
                    ),
                )
            ),
            durable=durable,
        )
        return self.get_label_by_record_id(
            label_kind=label_kind, record_id=record_id, task_id=task_id
        )

    def resolve_owner_task_id(self, task_id: Optional[str]) -> Optional[str]:
        """Map ``task_id`` (or a delegated child subtask's ``record_id``) to its owning ledger task ID (F1, F4)."""

        cleaned = str(task_id or "").strip()
        if not cleaned:
            return None
        if self.get_task(cleaned) is not None:
            return cleaned
        sub_label = self.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK,
            record_id=cleaned,
            task_id=None,
        )
        if sub_label is not None and sub_label.task_id:
            return str(sub_label.task_id)
        return cleaned

    def advance_digest_cursor(self, *, task_id: str, cursor_seq: int) -> None:
        self.apply_changes(
            WorkLedgerChanges(
                digest_cursor_updates=(
                    WorkLedgerDigestCursorUpdate(task_id=task_id, cursor_seq=cursor_seq),
                )
            )
        )

    def close_task(
        self,
        *,
        task_id: str,
        terminal_state: str,
        close_open_labels_as: str = "closed",
        close_open_waits_as: str = "cancelled",
        durable: bool = False,
    ) -> None:
        self.apply_changes(
            WorkLedgerChanges(
                task_closures=(
                    WorkLedgerTaskClosure(
                        task_id=task_id,
                        terminal_state=terminal_state,
                        close_open_labels_as=close_open_labels_as,
                        close_open_waits_as=close_open_waits_as,
                    ),
                )
            ),
            durable=durable,
        )

    # -- Scoped label resolution (11A.7, C02) --------------------------------------

    def valid_open_labels(
        self,
        *,
        scope: LedgerVisibilityScope,
        expected_kind: Optional[str] = None,
        own_request_only: bool = False,
    ) -> list[str]:
        """Return visible open labels sorted deterministically for refusal messages (C02)."""

        visible_tasks = [
            t
            for t in self.list_tasks(scope=scope, open_only=True)
            if not own_request_only or is_task_in_own_request(t, scope)
        ]
        if expected_kind is None:
            out: list[str] = []
            for task in visible_tasks:
                out.append(task.label)
                for lbl in self.list_labels(task_id=task.task_id, open_only=True):
                    if scope.current_task_id and task.task_id == scope.current_task_id:
                        out.append(lbl.label)
                    else:
                        out.append(f"{task.label}.{lbl.label}")
            return out
        if expected_kind == "task":
            return [task.label for task in visible_tasks]
        if expected_kind not in VALID_LABEL_KINDS:
            return []
        result: list[str] = []
        for task in visible_tasks:
            for lbl in self.list_labels(
                task_id=task.task_id, label_kind=expected_kind, open_only=True
            ):
                if scope.current_task_id and task.task_id == scope.current_task_id:
                    result.append(lbl.label)
                else:
                    result.append(f"{task.label}.{lbl.label}")
        return result

    def resolve_label(
        self,
        raw_label: str,
        *,
        scope: LedgerVisibilityScope,
        expected_kind: Optional[str] = None,  # None (any), "task", or one of VALID_LABEL_KINDS
        require_open: bool = True,
        require_own_request: bool = False,
    ) -> ResolvedLabelRef:
        """Resolve a short or qualified label strictly within ``scope`` (11A.7, C02).

        Refuses unknown, invisible (other-person), wrong-kind, closed, or cross-request
        labels with a clear message listing valid open labels within ``scope``.
        """

        parsed = parse_label_ref(raw_label)
        kind_desc = expected_kind or "work"
        valid_open = self.valid_open_labels(
            scope=scope, expected_kind=expected_kind, own_request_only=require_own_request
        )
        if parsed is None:
            raise LabelResolutionError(
                f"Invalid label {raw_label!r}. Expected a short label (S1, Q1, A1, R1, T1) or qualified label (T1.S2). "
                + _format_valid_labels_hint(valid_open, kind_desc=kind_desc),
                code="invalid_label",
                label=str(raw_label),
                valid_open_labels=valid_open,
            )

        if expected_kind == "task" and not parsed.is_task_only:
            raise LabelResolutionError(
                f"Label {parsed.normalized!r} is not a task label (expected T<n>). "
                + _format_valid_labels_hint(valid_open, kind_desc="task"),
                code="wrong_kind",
                label=parsed.normalized,
                valid_open_labels=valid_open,
            )
        if expected_kind in VALID_LABEL_KINDS and parsed.label_kind != expected_kind:
            expected_prefix = LABEL_PREFIX_BY_KIND[expected_kind]
            raise LabelResolutionError(
                f"Label {parsed.normalized!r} is not a {expected_kind} label (expected {expected_prefix}<n>). "
                + _format_valid_labels_hint(valid_open, kind_desc=expected_kind),
                code="wrong_kind",
                label=parsed.normalized,
                valid_open_labels=valid_open,
            )

        target_task: Optional[WorkLedgerTaskRow]
        if parsed.task_number is not None:
            target_task = self.get_task_by_number(parsed.task_number)
        elif scope.current_task_id:
            target_task = self.get_task(scope.current_task_id)
        else:
            target_task = None

        # C02: Treat another person's (or otherwise invisible) task as unknown, never closed.
        if target_task is None or not is_task_visible(target_task, scope):
            raise LabelResolutionError(
                f"Unknown label {parsed.normalized!r}. "
                + _format_valid_labels_hint(valid_open, kind_desc=kind_desc),
                code="unknown_label",
                label=parsed.normalized,
                valid_open_labels=valid_open,
            )

        if require_own_request and not is_task_in_own_request(target_task, scope):
            raise LabelResolutionError(
                f"Label {parsed.normalized!r} belongs to another request and cannot be modified from this turn. "
                + _format_valid_labels_hint(valid_open, kind_desc=kind_desc),
                code="other_request_label",
                label=parsed.normalized,
                valid_open_labels=valid_open,
            )

        if parsed.is_task_only:
            if require_open and not target_task.is_open:
                raise LabelResolutionError(
                    f"Label {parsed.normalized!r} is closed ({target_task.state}) and cannot be used. "
                    + _format_valid_labels_hint(valid_open, kind_desc="task"),
                    code="closed_label",
                    label=parsed.normalized,
                    valid_open_labels=valid_open,
                    state=target_task.state,
                )
            return ResolvedLabelRef(parsed=parsed, task=target_task, label_row=None)

        assert parsed.label_kind is not None and parsed.label_number is not None
        label_row = self.get_label(
            task_id=target_task.task_id,
            label_kind=parsed.label_kind,
            label_number=parsed.label_number,
        )
        if label_row is None:
            raise LabelResolutionError(
                f"Unknown label {parsed.normalized!r}. "
                + _format_valid_labels_hint(valid_open, kind_desc=kind_desc),
                code="unknown_label",
                label=parsed.normalized,
                valid_open_labels=valid_open,
            )
        if require_open and (not label_row.is_open or not target_task.is_open):
            closed_state = label_row.state if not label_row.is_open else target_task.state
            raise LabelResolutionError(
                f"Label {parsed.normalized!r} is closed ({closed_state}) and cannot be used. "
                + _format_valid_labels_hint(valid_open, kind_desc=kind_desc),
                code="closed_label",
                label=parsed.normalized,
                valid_open_labels=valid_open,
                state=closed_state,
            )
        return ResolvedLabelRef(parsed=parsed, task=target_task, label_row=label_row)

    # -- Handback ledger_snapshot export & restore (11A.7, 11A.8, C10) -------------

    def export_ledger_snapshot(self, task_id: str) -> Optional[dict[str, Any]]:
        """Serialize ``task_id`` into a schema-valid ``common.$defs.ledger_snapshot`` dict (C10)."""

        task = self.get_task(task_id)
        if task is None:
            return None
        labels = self.list_labels(task_id=task_id, open_only=False)
        snapshot: dict[str, Any] = {
            "delegations": _sanitize_snapshot_delegations(labels),
            "questions": _sanitize_snapshot_questions(labels),
            "assumptions": _sanitize_snapshot_assumptions(task.assumptions),
            "held_actions": _sanitize_snapshot_held_actions(task.held_actions),
            "counters": {
                "subtask": max(
                    task.subtask_counter,
                    max(
                        (lbl.label_number for lbl in labels if lbl.label_kind == LABEL_KIND_SUBTASK),
                        default=0,
                    ),
                ),
                "question": max(
                    task.question_counter,
                    max(
                        (lbl.label_number for lbl in labels if lbl.label_kind == LABEL_KIND_QUESTION),
                        default=0,
                    ),
                ),
                "attachment": max(
                    task.attachment_counter,
                    max(
                        (lbl.label_number for lbl in labels if lbl.label_kind == LABEL_KIND_ATTACHMENT),
                        default=0,
                    ),
                ),
                "report": max(
                    task.report_counter,
                    max(
                        (lbl.label_number for lbl in labels if lbl.label_kind == LABEL_KIND_REPORT),
                        default=0,
                    ),
                ),
            },
        }
        if isinstance(task.plan_ref, Mapping) and task.plan_ref:
            snapshot["plan"] = dict(task.plan_ref)
        if isinstance(task.checkpoint_ref, Mapping) and task.checkpoint_ref:
            snapshot["checkpoint"] = dict(task.checkpoint_ref)
        if task.history_summary and task.history_summary.strip():
            snapshot["history_summary"] = task.history_summary.strip()[:MAX_SNAPSHOT_HISTORY_SUMMARY]
        # Validate against generated wire contract model so malformed snapshots never block handback.
        from custom_messages.wire.models import LedgerSnapshot

        validated = LedgerSnapshot.model_validate(snapshot)
        return validated.model_dump(mode="json", exclude_none=True)

    def restore_ledger_snapshot(
        self,
        *,
        task_id: str,
        snapshot: Mapping[str, Any],
        durable: bool = False,
    ) -> WorkLedgerTaskRow:
        """Restore a validated ``common.$defs.ledger_snapshot`` into ``task_id``."""

        from custom_messages.wire.models import LedgerSnapshot

        validated = LedgerSnapshot.model_validate(dict(snapshot))
        payload = validated.model_dump(mode="json", exclude_none=True)
        self.apply_changes(
            WorkLedgerChanges(
                snapshot_restores=(
                    WorkLedgerSnapshotRestore(task_id=task_id, snapshot=payload),
                )
            ),
            durable=durable,
        )
        row = self.get_task(task_id)
        assert row is not None
        return row

    # -- Requester stand-in & late-work helpers (Phase 4 Step 6, 11A.10) -----------

    def list_subtask_standins(
        self,
        *,
        task_id: Optional[str] = None,
        scope: Optional[LedgerVisibilityScope] = None,
        open_only: bool = True,
        include_closed_with_pending_wakes: bool = False,
    ) -> list[WorkLedgerLabelRow]:
        """Return subtask stand-in label rows, optionally filtered by ``task_id`` and ``scope``."""

        rows = self.list_labels(
            task_id=task_id,
            label_kind=LABEL_KIND_SUBTASK,
            open_only=open_only,
            include_closed_with_pending_wakes=include_closed_with_pending_wakes,
        )
        if scope is None:
            return rows
        visible_tasks = {t.task_id for t in self.list_tasks(scope=scope, open_only=False)}
        return [r for r in rows if r.task_id in visible_tasks]

    def update_subtask_standin(
        self,
        *,
        parent_task_id: str,
        subtask_id: str,
        evaluation: StandInEvaluation,
        now: Optional[datetime] = None,
        person_ref: Optional[str] = None,
        root_task_id: Optional[str] = None,
        durable: bool = True,
    ) -> Optional[WorkLedgerLabelRow]:
        """Persist a factual stand-in state update and record a durable event on key transitions."""

        now_utc = _parse_utc_opt(now) or datetime.now(timezone.utc)
        now_iso = format_timestamp(now_utc)
        meta_patch: dict[str, Any] = {
            "standin_state": evaluation.state,
            "standin_updated_at": now_iso,
        }
        if evaluation.unreachable_since is not None:
            meta_patch["unreachable_since"] = format_timestamp(evaluation.unreachable_since)
        elif evaluation.state in {STANDIN_STATE_ACTIVE, STANDIN_STATE_QUIET, STANDIN_STATE_OFFLINE_AS_EXPECTED}:
            meta_patch["unreachable_since"] = None
        if evaluation.overdue_at is not None:
            meta_patch["overdue_at"] = format_timestamp(evaluation.overdue_at)
        if evaluation.abandoned_at is not None:
            meta_patch["abandoned_at"] = format_timestamp(evaluation.abandoned_at)

        new_label_state: Optional[str] = None
        if evaluation.state == STANDIN_STATE_ABANDONED:
            new_label_state = STANDIN_STATE_ABANDONED
        elif evaluation.state == STANDIN_STATE_SUPERSEDED:
            new_label_state = STANDIN_STATE_SUPERSEDED

        events: list[WorkLedgerEventAppend] = []
        if evaluation.transitioned and evaluation.state in {
            STANDIN_STATE_UNREACHABLE,
            STANDIN_STATE_OFFLINE_AS_EXPECTED,
            STANDIN_STATE_OVERDUE,
            STANDIN_STATE_ABANDONED,
        }:
            if evaluation.state == STANDIN_STATE_ABANDONED:
                summary = f"Subtask {subtask_id} abandoned after 7 days without resolution."
            elif evaluation.state == STANDIN_STATE_OVERDUE:
                summary = f"Subtask {subtask_id} is overdue ({evaluation.reason})."
            elif evaluation.state == STANDIN_STATE_OFFLINE_AS_EXPECTED:
                until_s = (
                    format_timestamp(evaluation.expected_offline_until)
                    if evaluation.expected_offline_until is not None
                    else "expected time"
                )
                summary = f"Subtask {subtask_id} holder is offline as expected until {until_s}."
            else:
                since_s = (
                    format_timestamp(evaluation.unreachable_since)
                    if evaluation.unreachable_since is not None
                    else now_iso
                )
                summary = f"Subtask {subtask_id} holder unreachable since {since_s}."
            events.append(
                WorkLedgerEventAppend(
                    event_id=f"standin:{subtask_id}:{evaluation.state}:{now_iso}",
                    task_id=parent_task_id,
                    root_task_id=root_task_id or parent_task_id,
                    person_ref=person_ref,
                    kind="standin.state",
                    effect="standin_state",
                    summary=summary,
                    details={
                        "child_task_id": subtask_id,
                        "standin_state": evaluation.state,
                        "reason": evaluation.reason,
                    },
                    now=now_iso,
                )
            )

        self.apply_changes(
            WorkLedgerChanges(
                label_updates=(
                    WorkLedgerLabelStateUpdate(
                        task_id=parent_task_id,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=subtask_id,
                        state=new_label_state,
                        metadata_patch=meta_patch,
                        now=now_iso,
                    ),
                ),
                events=tuple(events),
            ),
            durable=durable,
        )
        return self.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK,
            record_id=subtask_id,
            task_id=parent_task_id,
        )

    def record_standin_late_work(
        self,
        *,
        parent_task_id: Optional[str],
        subtask_id: str,
        message_id: str,
        former_holder: str,
        kind: str = "task.result",
        summary: Optional[str] = None,
        outcome_state: Optional[str] = None,
        answer_preview: Optional[str] = None,
        adoptable: bool = True,
        person_ref: Optional[str] = None,
        root_task_id: Optional[str] = None,
        now: Optional[datetime] = None,
        durable: bool = True,
    ) -> Optional[WorkLedgerLabelRow]:
        """Record a deduplicated late-work entry on a subtask stand-in without auto-adopting (11A.10, C05)."""

        now_iso = format_timestamp(_parse_utc_opt(now) or datetime.now(timezone.utc))
        item: dict[str, Any] = {
            "message_id": str(message_id).strip(),
            "former_holder": str(former_holder).strip(),
            "kind": str(kind).strip() or "task.result",
            "status": "pending",
            "adoptable": bool(adoptable),
            "received_at": now_iso,
        }
        if summary and str(summary).strip():
            item["summary"] = str(summary).strip()[:300]
        if outcome_state and str(outcome_state).strip():
            item["outcome_state"] = str(outcome_state).strip()
        if answer_preview and str(answer_preview).strip():
            item["answer_preview"] = str(answer_preview).strip()[:500]

        self.apply_changes(
            WorkLedgerChanges(
                label_updates=(
                    WorkLedgerLabelStateUpdate(
                        task_id=parent_task_id,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=subtask_id,
                        state=None,
                        list_merge_patches={
                            "late_work": ("message_id", (item,)),
                            "former_holders": (None, (item["former_holder"],)),
                        },
                        list_merge_only_when_pending=frozenset({"late_work"}),
                        now=now_iso,
                    ),
                ),
                events=(
                    WorkLedgerEventAppend(
                        event_id=f"late_work:{subtask_id}:{item['message_id']}",
                        task_id=parent_task_id,
                        root_task_id=root_task_id or parent_task_id,
                        person_ref=person_ref,
                        kind="ledger.fact",
                        effect="fact_recorded",
                        summary=(
                            f"Late {item['kind']} arrived from former holder {item['former_holder']} "
                            f"(message {item['message_id']}); awaiting lead decision."
                        ),
                        details={
                            "fact_type": "late_work",
                            "child_task_id": subtask_id,
                            "former_holder": item["former_holder"],
                            "message_id": item["message_id"],
                            "kind": item["kind"],
                            "adoptable": bool(adoptable),
                        },
                        now=now_iso,
                    ),
                ),
            ),
            durable=durable,
        )
        return self.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK,
            record_id=subtask_id,
            task_id=parent_task_id,
        )

    def resolve_standin_late_work(
        self,
        *,
        parent_task_id: Optional[str],
        subtask_id: str,
        message_id: str,
        resolution: str,  # "adopted" | "merged" | "dropped"
        note: Optional[str] = None,
        resolve_standin: bool = False,
        person_ref: Optional[str] = None,
        root_task_id: Optional[str] = None,
        now: Optional[datetime] = None,
        durable: bool = True,
    ) -> Optional[WorkLedgerLabelRow]:
        """Mark a stand-in's late-work item adopted/merged/dropped (and optionally resolve the stand-in)."""

        if resolution not in {"adopted", "merged", "dropped"}:
            raise ValueError(f"Unsupported late-work resolution {resolution!r}")
        now_iso = format_timestamp(_parse_utc_opt(now) or datetime.now(timezone.utc))
        patch_entry: dict[str, Any] = {
            "message_id": str(message_id).strip(),
            "status": resolution,
            "resolved_at": now_iso,
        }
        if note and str(note).strip():
            patch_entry["resolution_note"] = str(note).strip()[:300]
        meta_patch: dict[str, Any] = {}
        new_state: Optional[str] = None
        if resolve_standin:
            new_state = STANDIN_STATE_RESOLVED
            meta_patch["standin_state"] = STANDIN_STATE_RESOLVED
            meta_patch["adopted_late_message_id"] = str(message_id).strip()
        self.apply_changes(
            WorkLedgerChanges(
                label_updates=(
                    WorkLedgerLabelStateUpdate(
                        task_id=parent_task_id,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=subtask_id,
                        state=new_state,
                        metadata_patch=meta_patch or None,
                        list_merge_patches={"late_work": ("message_id", (patch_entry,))},
                        now=now_iso,
                    ),
                ),
                events=(
                    WorkLedgerEventAppend(
                        event_id=f"late_work_resolved:{subtask_id}:{message_id}:{resolution}",
                        task_id=parent_task_id,
                        root_task_id=root_task_id or parent_task_id,
                        person_ref=person_ref,
                        kind="custody.decide",
                        effect="fact_recorded",
                        summary=f"Late work {message_id} on {subtask_id} marked {resolution}.",
                        details={
                            "child_task_id": subtask_id,
                            "message_id": str(message_id).strip(),
                            "resolution": resolution,
                        },
                        now=now_iso,
                    ),
                ),
            ),
            durable=durable,
        )
        return self.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK,
            record_id=subtask_id,
            task_id=parent_task_id,
        )

    def mark_standin_superseded(
        self,
        *,
        parent_task_id: Optional[str],
        subtask_id: str,
        old_holder: Optional[str] = None,
        new_holder: Optional[str] = None,
        new_custody_token: Optional[int] = None,
        close_standin: bool = False,
        now: Optional[datetime] = None,
        durable: bool = True,
    ) -> Optional[WorkLedgerLabelRow]:
        """Record a holder takeover/reassignment on a stand-in, tracking former holders (11A.10)."""

        now_iso = format_timestamp(_parse_utc_opt(now) or datetime.now(timezone.utc))
        meta_patch: dict[str, Any] = {
            "standin_state": STANDIN_STATE_SUPERSEDED if close_standin else STANDIN_STATE_ACTIVE,
            "last_heard_at": now_iso,
            "unreachable_since": None,
        }
        if new_holder is not None:
            meta_patch["holder"] = new_holder
        if new_custody_token is not None:
            meta_patch["custody_token"] = int(new_custody_token)
            meta_patch["progress_sequence"] = 0
        list_patches: dict[str, tuple[Optional[str], Sequence[Any]]] = {}
        if old_holder and str(old_holder).strip():
            list_patches["former_holders"] = (None, (str(old_holder).strip(),))
        self.apply_changes(
            WorkLedgerChanges(
                label_updates=(
                    WorkLedgerLabelStateUpdate(
                        task_id=parent_task_id,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=subtask_id,
                        state=STANDIN_STATE_SUPERSEDED if close_standin else None,
                        metadata_patch=meta_patch,
                        list_merge_patches=list_patches or None,
                        now=now_iso,
                    ),
                ),
            ),
            durable=durable,
        )
        return self.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK,
            record_id=subtask_id,
            task_id=parent_task_id,
        )

    # -- Startup terminalization reconciliation (C08) ------------------------------

    def reconcile_terminal_tasks(self, task_manager: Any) -> list[str]:
        """Close open WorkLedger tasks whose runtime task is terminal or absent (C08)."""

        open_tasks = self.list_tasks(open_only=True)
        if not open_tasks:
            return []
        closures: list[WorkLedgerTaskClosure] = []
        for task in open_tasks:
            info = task_manager.get_task_info(task.task_id)
            if info is None:
                archived = None
                get_archived = getattr(task_manager, "get_task_from_db", None)
                if callable(get_archived):
                    archived = get_archived(task.task_id)
                if archived is not None:
                    raw_status = getattr(archived.get("status"), "value", archived.get("status"))
                    term_state = str(raw_status or "completed").strip().lower()
                else:
                    term_state = "completed"
                closures.append(
                    WorkLedgerTaskClosure(task_id=task.task_id, terminal_state=term_state)
                )
                continue
            is_terminal = getattr(task_manager, "is_terminal_state", None)
            if callable(is_terminal) and is_terminal(info.state):
                raw_state = getattr(info.state, "value", info.state)
                closures.append(
                    WorkLedgerTaskClosure(
                        task_id=task.task_id,
                        terminal_state=str(raw_state or "completed").strip().lower(),
                    )
                )
        if not closures:
            return []
        self.apply_changes(WorkLedgerChanges(task_closures=tuple(closures)), durable=True)
        reconciled_ids = [c.task_id for c in closures]
        self._logger.warning(
            "Closed drifted open WorkLedger tasks whose runtime state was already terminal. "
            "event=work_ledger_terminal_reconciled team_id=%s owner_agent_id=%s task_ids=%s",
            self.team_id,
            self.owner_agent_id,
            ",".join(reconciled_ids),
        )
        return reconciled_ids


def build_admission_work_ledger_changes(
    task_info: Any,
    *,
    thread_changes: Any = None,
    parent_root_task_id: Optional[str] = None,
    intent_text: Optional[str] = None,
    deadline_at: Optional[str] = None,
    deadline_rule: Optional[str] = None,
) -> Optional[WorkLedgerChanges]:
    """Build atomic ``WorkLedgerChanges`` for a newly admitted task (and any handback snapshot).

    - ``person_ref`` stores strictly the verified canonical ``TaskInfo.owner_person_id`` (C15);
      never overwrites it with opaque Protocol 1 ``person_ref`` or unchecked ``MessageMeta.user_id``.
    - ``root_task_id`` prefers thread record ``root_task_id``, then ``TaskInfo.protocol1_root_task_id``,
      then ``parent_root_task_id``, before falling back to ``task_id`` (C15).
    - Incoming task attachments allocate in ``pre_restore_label_allocations`` BEFORE ``snapshot_restores``
      so reassigned tasks keep identical ``A1..An`` labels (C13) and reopen on same-agent re-admission (C14).
    """

    task = getattr(task_info, "task", None)
    task_id = str(getattr(task, "task_id", "") or "").strip()
    if not task_id:
        return None
    meta = getattr(task_info, "meta", None)
    root_task_id: Optional[str] = None
    parent_task_id = getattr(task, "parent_task_id", None)
    requester_target: Optional[str] = None
    requester_id: Optional[str] = None
    requester_role: Optional[str] = None
    raw_owner_person = getattr(task_info, "owner_person_id", None)
    person_ref: Optional[str] = (
        raw_owner_person.strip()
        if isinstance(raw_owner_person, str) and raw_owner_person.strip()
        else None
    )
    intent_version = 0
    upsert_records = getattr(thread_changes, "upsert_records", None) or ()
    for rec in upsert_records:
        if getattr(rec, "task_id", None) == task_id:
            rec_root = str(getattr(rec, "root_task_id", "") or "").strip()
            if rec_root:
                root_task_id = rec_root
            parent_task_id = getattr(rec, "parent_task_id", parent_task_id)
            requester_target = getattr(rec, "requester_target", None)
            requester_id = getattr(rec, "requester_id", None)
            requester_role = getattr(rec, "requester_role", None)
            intent_version = int(getattr(rec, "intent_version", 0) or 0)
            break
    if not requester_target or not requester_id:
        # C41: Persist verified agent requester identity in the durable ledger row at admission
        # because MessageHeader.verified_issuer_kind is exclude=True and lost across restarts.
        admission_hdr = getattr(task_info, "header", None)
        if admission_hdr is not None and getattr(admission_hdr, "verified_issuer_kind", None) == "agent":
            raw_from = getattr(admission_hdr, "from_agent_id", None)
            if isinstance(raw_from, str) and raw_from.strip():
                requester_target = "agent"
                requester_id = raw_from.strip()
    if not root_task_id:
        p1_root = getattr(task_info, "protocol1_root_task_id", None)
        if isinstance(p1_root, str) and p1_root.strip():
            root_task_id = p1_root.strip()
    if not root_task_id and isinstance(parent_root_task_id, str) and parent_root_task_id.strip():
        root_task_id = parent_root_task_id.strip()
    if not root_task_id:
        root_task_id = task_id

    cleaned_intent_text = (
        str(intent_text).strip()[:2000]
        if isinstance(intent_text, str) and intent_text.strip()
        else None
    )
    raw_deadline_at = deadline_at or getattr(task_info, "deadline_at", None)
    resolved_deadline_at = (
        str(raw_deadline_at).strip()
        if isinstance(raw_deadline_at, str) and raw_deadline_at.strip()
        else None
    )
    raw_deadline_rule = deadline_rule or getattr(task_info, "deadline_rule", None)
    resolved_deadline_rule = (
        str(raw_deadline_rule).strip()
        if isinstance(raw_deadline_rule, str) and raw_deadline_rule.strip()
        else None
    )
    task_upsert = WorkLedgerTaskUpsert(
        task_id=task_id,
        root_task_id=root_task_id,
        parent_task_id=str(parent_task_id) if parent_task_id else None,
        requester_target=requester_target,
        requester_id=requester_id,
        requester_role=requester_role,
        person_ref=person_ref,
        state="open",
        intent_version=intent_version,
        intent_text=cleaned_intent_text,
        deadline_at=resolved_deadline_at,
        deadline_rule=resolved_deadline_rule,
    )

    snapshot_restores: list[WorkLedgerSnapshotRestore] = []
    redispatch = getattr(meta, "redispatch_notice", None)
    raw_snapshot = getattr(redispatch, "ledger_snapshot", None)
    if isinstance(raw_snapshot, Mapping):
        try:
            from custom_messages.wire.models import LedgerSnapshot

            validated = LedgerSnapshot.model_validate(dict(raw_snapshot))
            snapshot_restores.append(
                WorkLedgerSnapshotRestore(
                    task_id=task_id,
                    snapshot=validated.model_dump(mode="json", exclude_none=True),
                )
            )
        except Exception as exc:
            _LOGGER.warning(
                "Ignored invalid reassignment ledger_snapshot during task admission. "
                "event=work_ledger_admission_snapshot_invalid task_id=%s error=%s",
                task_id,
                exc,
            )

    attachment_allocations: list[WorkLedgerLabelAllocation] = []
    for attachment in list(getattr(task, "attachments", None) or []):
        aid = str(getattr(attachment, "attachment_id", "") or "").strip()
        if not aid:
            continue
        attachment_allocations.append(
            WorkLedgerLabelAllocation(
                task_id=task_id,
                label_kind=LABEL_KIND_ATTACHMENT,
                record_id=aid,
                idempotency_key=f"attach:{aid}",
                state="open",
                summary=str(getattr(attachment, "filename", "") or aid)[:200],
                metadata={
                    "filename": str(getattr(attachment, "filename", "") or ""),
                    "kind": str(getattr(attachment, "kind", "") or ""),
                    "content_type": str(getattr(attachment, "content_type", "") or ""),
                },
                reopen_if_closed=True,
            )
        )

    return WorkLedgerChanges(
        task_upserts=(task_upsert,),
        pre_restore_label_allocations=tuple(attachment_allocations),
        snapshot_restores=tuple(snapshot_restores),
    )


def work_ledger_for_agent(agent: Any) -> Optional[WorkLedger]:
    """Return a ``WorkLedger`` for ``agent`` when runtime storage and team identity exist."""

    existing = getattr(agent, "_work_ledger", None)
    if isinstance(existing, WorkLedger):
        return existing
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    agent_id = str(getattr(agent, "id", "") or "").strip()
    manager = getattr(agent, "task_manager", None)
    repo = getattr(manager, "runtime_state_store", None) or getattr(
        manager, "runtime_state_repository", None
    )
    if not team_id or not agent_id or repo is None:
        return None
    if not callable(getattr(repo, "apply_work_ledger_changes", None)):
        return None
    return WorkLedger(
        repository=repo,
        team_id=team_id,
        owner_agent_id=agent_id,
        logger=getattr(agent, "_logger", None),
    )


__all__ = [
    "DEFAULT_QUIET_AFTER_SECONDS",
    "LABEL_KIND_ATTACHMENT",
    "LABEL_KIND_BY_PREFIX",
    "LABEL_KIND_QUESTION",
    "LABEL_KIND_REPORT",
    "LABEL_KIND_SUBTASK",
    "LABEL_PREFIX_BY_KIND",
    "LabelResolutionError",
    "LedgerVisibilityScope",
    "MAX_CUTOFF_ABANDON_SECONDS",
    "MAX_SNAPSHOT_ASSUMPTIONS",
    "MAX_SNAPSHOT_DELEGATIONS",
    "MAX_SNAPSHOT_HELD_ACTIONS",
    "MAX_SNAPSHOT_HISTORY_SUMMARY",
    "MAX_SNAPSHOT_QUESTIONS",
    "OFFLINE_ROSTER_AVAILABILITIES",
    "ParsedLabelRef",
    "ResolvedLabelRef",
    "STANDIN_STATE_ABANDONED",
    "STANDIN_STATE_ACTIVE",
    "STANDIN_STATE_OFFLINE_AS_EXPECTED",
    "STANDIN_STATE_OVERDUE",
    "STANDIN_STATE_QUIET",
    "STANDIN_STATE_RESOLVED",
    "STANDIN_STATE_SUPERSEDED",
    "STANDIN_STATE_UNREACHABLE",
    "StandInEvaluation",
    "TERMINAL_STANDIN_STATES",
    "WorkLedger",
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
    "build_admission_work_ledger_changes",
    "derive_standin_state",
    "format_short_label",
    "format_task_label",
    "is_event_visible",
    "is_task_in_own_request",
    "is_task_visible",
    "parse_label_ref",
    "work_ledger_for_agent",
]
