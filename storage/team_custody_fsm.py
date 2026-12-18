"""Pure, side-effect-free custody transition state machine (DS, Phase 3C A1).

Separates deterministic claim, release/handback, and reassignment/handoff decision
rules from SQL row locking, replay-ledger writes, and durable outbox insertion in
``storage.team_custody_repository.TeamCustodyRepository``.

This module performs zero I/O, executes zero SQL, and never mutates its inputs.
Every decision returns a frozen transition plan with explicit transaction
(``tx``) and replay-ledger (``replay``) directives so the repository executor
applies row updates, relative sequence increments, re-selects, and side-table
writes deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, Optional, Protocol

SCHEDULE_OCCURRENCE_REQUESTER = "schedule_occurrence"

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
ALL_CUSTODY_STATES = OPEN_CUSTODY_STATES | TERMINAL_CUSTODY_STATES

# Align terminal edge-bound team-view retention with UA1_EDGE_WORK_<team> (7 days);
# gateway delivery.receipt still deletes the entry immediately on receipt.
EDGE_TERMINAL_VIEW_TTL_SECONDS = 7 * 24 * 60 * 60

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

ReplayDirective = Literal["none", "record", "record_force_duplicate"]
TxDirective = Literal["commit", "rollback"]

ClaimUpdateKind = Literal[
    "expire_queued",
    "bump_expired_unsent",
    "bump_sequence_only",
    "stop_withdraw_unclaimed",
    "stop_cancel_holder_retry",
    "confirm_new_holder",
    "refresh_holder_view",
    "refresh_holder_noop",
]

ClaimOutboxKind = Literal["confirmed", "confirmed_with_extras", "moved"]

HandbackAction = Literal[
    "refuse",
    "seed_schedule_occurrence",
    "idempotent_duplicate",
    "compensating_terminal_noop",
    "transition_withdrawn",
    "transition_edge_failed",
    "transition_handed_back",
]

ReassignAction = Literal[
    "refuse",
    "sequence_changed",
    "reassign_agent",
    "reassign_pool",
]


class CustodyRowView(Protocol):
    """Read-only structural view of a locked ``team_services_task_custody`` row."""

    @property
    def task_id(self) -> str: ...
    @property
    def parent_task_id(self) -> Optional[str]: ...
    @property
    def requester_id(self) -> str: ...
    @property
    def requester_target(self) -> str: ...
    @property
    def target_kind(self) -> str: ...
    @property
    def target_id(self) -> str: ...
    @property
    def state(self) -> str: ...
    @property
    def progress_state(self) -> str: ...
    @property
    def holder_agent_id(self) -> Optional[str]: ...
    @property
    def holder_runtime_id(self) -> Optional[str]: ...
    @property
    def holder_agent_type(self) -> Optional[str]: ...
    @property
    def holder_session_id(self) -> Optional[str]: ...
    @property
    def prior_holder_agent_id(self) -> Optional[str]: ...
    @property
    def last_handback_id(self) -> Optional[str]: ...
    @property
    def custody_token(self) -> int: ...
    @property
    def custody_sequence(self) -> int: ...
    @property
    def custody_window_json(self) -> Optional[str]: ...
    @property
    def copy_expires_at(self) -> Optional[datetime]: ...
    @property
    def from_checkpoint_json(self) -> Optional[str]: ...
    @property
    def stop_requested(self) -> bool: ...
    @property
    def is_terminal(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class FormerHolderDirective:
    """Instruction to record a departing holder in ``team_services_task_former_holders``."""

    holder_agent_id: str
    custody_token: int
    lost_reason: str


@dataclass(frozen=True, slots=True)
class ClaimInput:
    """Pure input snapshot for evaluating a ``task.claimed`` transition."""

    claimant_agent_id: str
    claimant_runtime_id: str
    claimant_agent_type: Optional[str]
    claimant_roles: frozenset[str]
    claimant_agent_types: frozenset[str]
    claimant_session_role: Optional[str]
    claimant_session_id: Optional[str]
    custody_window_json: Optional[str]
    now_utc: datetime
    clock_skew_seconds: int = 30


@dataclass(frozen=True, slots=True)
class ClaimPreconditionFailure:
    """Pre-replay claim rejection; must roll back without writing to ``protocol1_replay_ledger``."""

    decision: Literal["missing", "invalid_claimant"]
    reason: str
    tx: TxDirective = "rollback"
    replay: ReplayDirective = "none"


@dataclass(frozen=True, slots=True)
class ClaimTransitionPlan:
    """Pure post-replay transition plan for ``TeamCustodyRepository.process_claim``."""

    decision: ClaimDecision
    reason: str
    update_kind: ClaimUpdateKind
    next_state: str
    next_progress_state: str
    next_custody_token: int
    next_custody_sequence: int
    bump_access_list_sequence: bool
    bump_team_view: bool
    team_view_delete_after: Optional[datetime]
    ended_at: Optional[datetime]
    delete_pending_access_withdrawals: bool
    deliver_pending_access_withdrawals: bool
    former_holder: Optional[FormerHolderDirective]
    outbox_kind: ClaimOutboxKind
    moved_reason: Optional[str]
    replay: ReplayDirective = "record"
    tx: TxDirective = "commit"


@dataclass(frozen=True, slots=True)
class HandbackInput:
    """Pure input snapshot for evaluating a ``task.handback`` transition."""

    task_id: str
    sender_agent_id: Optional[str]
    disposition: str
    handback_custody_token: Optional[int]
    reason: Optional[str]
    normalized_handback_id: Optional[str]
    sender_roles: frozenset[str]
    sender_agent_types: frozenset[str]
    sender_agent_type: Optional[str]
    sender_session_role: Optional[str]
    has_schedule_occurrence_seed: bool
    now_utc: datetime


@dataclass(frozen=True, slots=True)
class HandbackTransitionPlan:
    """Pure transition plan for ``TeamCustodyRepository.record_task_handback_copy``."""

    action: HandbackAction
    applied: bool
    tx: TxDirective
    replay: ReplayDirective
    reevaluate_on_seed_conflict: bool = False
    refusal_code: Optional[CustodyRefusalCode] = None
    refusal_reason: str = ""
    next_state: Optional[str] = None
    next_progress_state: Optional[str] = None
    prior_holder_agent_id: Optional[str] = None
    next_custody_token: Optional[int] = None
    next_from_checkpoint_json: Optional[str] = None
    delete_pending_access_withdrawals: bool = False
    former_holder: Optional[FormerHolderDirective] = None
    emit_edge_failure_outbox: bool = False


@dataclass(frozen=True, slots=True)
class ReassignInput:
    """Pure input snapshot for evaluating a ``custody.decide`` reassignment."""

    task_id: str
    seen_custody_token: int
    target_kind: Literal["agent", "pool"]
    target_id: str
    from_checkpoint_provided: bool
    require_claimed_state: bool = False
    expected_holder_agent_type: Optional[str] = None
    expected_custody_sequence: Optional[int] = None


@dataclass(frozen=True, slots=True)
class ReassignTransitionPlan:
    """Pure transition plan for ``TeamCustodyRepository.decide_custody_reassign``."""

    action: ReassignAction
    tx: TxDirective
    refusal_outcome: Optional[str] = None
    refusal_message: str = ""
    current_custody_token: Optional[int] = None
    current_custody_sequence: Optional[int] = None
    next_state: Optional[str] = None
    next_progress_state: Optional[str] = None
    next_custody_token: Optional[int] = None
    moved_sequence: Optional[int] = None
    final_custody_sequence: Optional[int] = None
    bump_access_list_sequence: bool = False
    former_holder: Optional[FormerHolderDirective] = None
    emit_moved_outbox: bool = False
    emit_confirmed_outbox: bool = False
    emit_checkpoint_steer_outbox: bool = False
    reply_holder: Optional[str] = None


def claimant_matches_target(
    row: CustodyRowView,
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


def validate_claim_admission(
    row: Optional[CustodyRowView],
    inp: ClaimInput,
) -> Optional[ClaimPreconditionFailure]:
    """Check pre-replay claim eligibility; failures must roll back before recording replay."""

    if row is None:
        return ClaimPreconditionFailure(
            decision="missing",
            reason="task_request_copy_not_recorded",
        )
    already_current_holder = (
        row.state == STATE_CLAIMED and row.holder_agent_id == inp.claimant_agent_id
    )
    if not already_current_holder and not claimant_matches_target(
        row,
        claimant_agent_id=inp.claimant_agent_id,
        claimant_agent_type=inp.claimant_agent_type,
        claimant_roles=inp.claimant_roles,
        claimant_agent_types=inp.claimant_agent_types,
        claimant_session_role=inp.claimant_session_role,
    ):
        return ClaimPreconditionFailure(
            decision="invalid_claimant",
            reason=f"claimant {inp.claimant_agent_id} does not match {row.target_kind}:{row.target_id}",
        )
    return None


def _decide_expired_claim(row: CustodyRowView, inp: ClaimInput, new_seq: int) -> ClaimTransitionPlan:
    if row.state == STATE_QUEUED:
        return ClaimTransitionPlan(
            decision="withdrawn",
            reason="copy_expired_unsent",
            update_kind="expire_queued",
            next_state=STATE_EXPIRED_UNSENT,
            next_progress_state="abandoned",
            next_custody_token=row.custody_token,
            next_custody_sequence=new_seq,
            bump_access_list_sequence=False,
            bump_team_view=True,
            team_view_delete_after=inp.now_utc,
            ended_at=inp.now_utc,
            delete_pending_access_withdrawals=True,
            deliver_pending_access_withdrawals=False,
            former_holder=None,
            outbox_kind="moved",
            moved_reason="withdrawn",
        )
    return ClaimTransitionPlan(
        decision="withdrawn",
        reason="copy_expired_unsent",
        update_kind="bump_expired_unsent",
        next_state=row.state,
        next_progress_state=row.progress_state,
        next_custody_token=row.custody_token,
        next_custody_sequence=new_seq,
        bump_access_list_sequence=True,
        bump_team_view=False,
        team_view_delete_after=None,
        ended_at=None,
        delete_pending_access_withdrawals=False,
        deliver_pending_access_withdrawals=False,
        former_holder=None,
        outbox_kind="moved",
        moved_reason="withdrawn",
    )


def _decide_stopped_claim(row: CustodyRowView, inp: ClaimInput, new_seq: int) -> ClaimTransitionPlan:
    # C12: Never confirm custody for any task with stop_requested set (even if in
    # STATE_QUEUED or STATE_HANDED_BACK).
    if row.state in (STATE_QUEUED, STATE_HANDED_BACK):
        return ClaimTransitionPlan(
            decision="withdrawn",
            reason="stop_requested",
            update_kind="stop_withdraw_unclaimed",
            next_state=STATE_WITHDRAWN,
            next_progress_state="cancelled",
            next_custody_token=row.custody_token,
            next_custody_sequence=new_seq,
            bump_access_list_sequence=False,
            bump_team_view=True,
            team_view_delete_after=inp.now_utc,
            ended_at=inp.now_utc,
            delete_pending_access_withdrawals=True,
            deliver_pending_access_withdrawals=False,
            former_holder=None,
            outbox_kind="moved",
            moved_reason="withdrawn",
        )
    if row.holder_agent_id == inp.claimant_agent_id:
        former = (
            FormerHolderDirective(
                holder_agent_id=row.holder_agent_id,
                custody_token=int(row.custody_token),
                lost_reason="cancelled",
            )
            if row.holder_agent_id and int(row.custody_token) >= 1
            else None
        )
        delete_after = (
            inp.now_utc + timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
            if row.requester_target == "edge"
            else inp.now_utc
        )
        return ClaimTransitionPlan(
            decision="claimed_elsewhere",
            reason="holder_claim_retry_cancelled",
            update_kind="stop_cancel_holder_retry",
            next_state=STATE_CANCELLED,
            next_progress_state="cancelled",
            next_custody_token=row.custody_token,
            next_custody_sequence=new_seq,
            bump_access_list_sequence=False,
            bump_team_view=True,
            team_view_delete_after=delete_after,
            ended_at=inp.now_utc,
            delete_pending_access_withdrawals=False,
            deliver_pending_access_withdrawals=False,
            former_holder=former,
            outbox_kind="moved",
            moved_reason="cancelled",
        )
    # Different racing claimant while active holder is stopping: keep STATE_CLAIMED for
    # the active holder's cancelled task.result and reject the racing claimant.
    return ClaimTransitionPlan(
        decision="claimed_elsewhere",
        reason="stop_requested",
        update_kind="bump_sequence_only",
        next_state=row.state,
        next_progress_state=row.progress_state,
        next_custody_token=row.custody_token,
        next_custody_sequence=new_seq,
        bump_access_list_sequence=False,
        bump_team_view=False,
        team_view_delete_after=None,
        ended_at=None,
        delete_pending_access_withdrawals=False,
        deliver_pending_access_withdrawals=False,
        former_holder=None,
        outbox_kind="moved",
        moved_reason="cancelled",
    )


def decide_claim_transition(
    row: CustodyRowView,
    inp: ClaimInput,
) -> ClaimTransitionPlan:
    """Compute the pure post-replay transition plan for an eligible ``task.claimed`` frame."""

    new_seq = row.custody_sequence + 1

    copy_expired = row.state == STATE_EXPIRED_UNSENT or (
        row.state == STATE_QUEUED
        and row.copy_expires_at is not None
        and row.copy_expires_at + timedelta(seconds=inp.clock_skew_seconds) < inp.now_utc
    )
    if copy_expired:
        return _decide_expired_claim(row, inp, new_seq)

    if row.state == STATE_WITHDRAWN:
        return ClaimTransitionPlan(
            decision="withdrawn",
            reason="task_withdrawn",
            update_kind="bump_sequence_only",
            next_state=row.state,
            next_progress_state=row.progress_state,
            next_custody_token=row.custody_token,
            next_custody_sequence=new_seq,
            bump_access_list_sequence=False,
            bump_team_view=False,
            team_view_delete_after=None,
            ended_at=None,
            delete_pending_access_withdrawals=False,
            deliver_pending_access_withdrawals=False,
            former_holder=None,
            outbox_kind="moved",
            moved_reason="withdrawn",
        )

    if row.is_terminal:
        move_reason = "cancelled" if row.state == STATE_CANCELLED else "claimed_elsewhere"
        return ClaimTransitionPlan(
            decision="claimed_elsewhere",
            reason=row.state,
            update_kind="bump_sequence_only",
            next_state=row.state,
            next_progress_state=row.progress_state,
            next_custody_token=row.custody_token,
            next_custody_sequence=new_seq,
            bump_access_list_sequence=False,
            bump_team_view=False,
            team_view_delete_after=None,
            ended_at=None,
            delete_pending_access_withdrawals=False,
            deliver_pending_access_withdrawals=False,
            former_holder=None,
            outbox_kind="moved",
            moved_reason=move_reason,
        )

    if row.stop_requested:
        return _decide_stopped_claim(row, inp, new_seq)

    if row.state == STATE_HANDED_BACK and row.prior_holder_agent_id == inp.claimant_agent_id:
        # F12 (CON-5): Reject a delayed task.claimed from the exact worker that already
        # handed this dispatch back before any new task.request re-queues it to STATE_QUEUED.
        return ClaimTransitionPlan(
            decision="claimed_elsewhere",
            reason="handed_back_by_claimant",
            update_kind="bump_sequence_only",
            next_state=row.state,
            next_progress_state=row.progress_state,
            next_custody_token=row.custody_token,
            next_custody_sequence=new_seq,
            bump_access_list_sequence=False,
            bump_team_view=False,
            team_view_delete_after=None,
            ended_at=None,
            delete_pending_access_withdrawals=False,
            deliver_pending_access_withdrawals=False,
            former_holder=None,
            outbox_kind="moved",
            moved_reason="claimed_elsewhere",
        )

    if row.state in (STATE_QUEUED, STATE_HANDED_BACK):
        former = (
            FormerHolderDirective(
                holder_agent_id=row.prior_holder_agent_id,
                custody_token=int(row.custody_token),
                lost_reason="handed_back",
            )
            if (
                row.state == STATE_HANDED_BACK
                and row.prior_holder_agent_id
                and int(row.custody_token) >= 1
            )
            else None
        )
        return ClaimTransitionPlan(
            decision="confirmed",
            reason="",
            update_kind="confirm_new_holder",
            next_state=STATE_CLAIMED,
            next_progress_state="accepted",
            next_custody_token=row.custody_token + 1,
            next_custody_sequence=new_seq,
            bump_access_list_sequence=True,
            bump_team_view=True,
            team_view_delete_after=None,
            ended_at=None,
            delete_pending_access_withdrawals=False,
            deliver_pending_access_withdrawals=True,
            former_holder=former,
            outbox_kind="confirmed_with_extras",
            moved_reason=None,
        )

    # row.state == STATE_CLAIMED
    if row.holder_agent_id == inp.claimant_agent_id:
        view_changed = (
            row.holder_runtime_id != inp.claimant_runtime_id
            or row.holder_agent_type != inp.claimant_agent_type
            or row.holder_session_id != inp.claimant_session_id
            or row.custody_window_json != inp.custody_window_json
        )
        return ClaimTransitionPlan(
            decision="already_holder",
            reason="",
            update_kind="refresh_holder_view" if view_changed else "refresh_holder_noop",
            next_state=STATE_CLAIMED,
            next_progress_state=row.progress_state,
            next_custody_token=row.custody_token,
            next_custody_sequence=new_seq,
            bump_access_list_sequence=True,
            bump_team_view=view_changed,
            team_view_delete_after=None,
            ended_at=None,
            delete_pending_access_withdrawals=False,
            deliver_pending_access_withdrawals=False,
            former_holder=None,
            outbox_kind="confirmed",
            moved_reason=None,
        )

    # Racing loser: winner keeps custody_token and holder_agent_id untouched.
    return ClaimTransitionPlan(
        decision="claimed_elsewhere",
        reason="",
        update_kind="bump_sequence_only",
        next_state=row.state,
        next_progress_state=row.progress_state,
        next_custody_token=row.custody_token,
        next_custody_sequence=new_seq,
        bump_access_list_sequence=False,
        bump_team_view=False,
        team_view_delete_after=None,
        ended_at=None,
        delete_pending_access_withdrawals=False,
        deliver_pending_access_withdrawals=False,
        former_holder=None,
        outbox_kind="moved",
        moved_reason="claimed_elsewhere",
    )


def decide_handback_transition(
    row: Optional[CustodyRowView],
    inp: HandbackInput,
) -> HandbackTransitionPlan:
    """Compute the pure transition plan for ``TeamCustodyRepository.record_task_handback_copy``."""

    if row is None:
        if inp.has_schedule_occurrence_seed and inp.sender_agent_id:
            if inp.handback_custody_token is not None and int(inp.handback_custody_token) != 1:
                return HandbackTransitionPlan(
                    action="refuse",
                    applied=False,
                    tx="rollback",
                    replay="none",
                    refusal_code="stale_custody",
                    refusal_reason=(
                        f"seeded scheduled handback custody_token {inp.handback_custody_token} "
                        "must be 1 or omitted"
                    ),
                )
            return HandbackTransitionPlan(
                action="seed_schedule_occurrence",
                applied=True,
                tx="commit",
                replay="record",
                reevaluate_on_seed_conflict=True,
                next_state=STATE_HANDED_BACK,
                next_progress_state="not_started",
                prior_holder_agent_id=inp.sender_agent_id,
                next_custody_token=1,
            )
        return HandbackTransitionPlan(
            action="refuse",
            applied=False,
            tx="rollback",
            replay="none",
            refusal_code="task_unknown",
            refusal_reason="task not found",
        )

    # C59(4) / F21: A lost concurrent seed insert race (ON CONFLICT DO NOTHING) or
    # retried handback whose prior_holder, handback_id, and custody_token already
    # match STATE_HANDED_BACK is an idempotent duplicate, never not_holder.
    if (
        row.state == STATE_HANDED_BACK
        and bool(inp.sender_agent_id)
        and row.prior_holder_agent_id == inp.sender_agent_id
        and (
            (inp.normalized_handback_id is not None and row.last_handback_id == inp.normalized_handback_id)
            or (
                inp.has_schedule_occurrence_seed
                and row.requester_id == SCHEDULE_OCCURRENCE_REQUESTER
                and row.last_handback_id == inp.normalized_handback_id
            )
        )
        and (
            inp.handback_custody_token is None
            or int(inp.handback_custody_token) == row.custody_token
        )
    ):
        return HandbackTransitionPlan(
            action="idempotent_duplicate",
            applied=False,
            tx="commit",
            replay="record_force_duplicate",
        )

    if row.is_terminal:
        # C17: Accept idempotent compensating not_started handback from the recorded holder
        # (or prior holder) when a cancelled result or withdrawal already closed the row.
        matching_stopped_handback = (
            row.state in {STATE_CANCELLED, STATE_WITHDRAWN}
            and inp.disposition == "not_started"
            and bool(inp.sender_agent_id)
            and inp.sender_agent_id in {row.holder_agent_id, row.prior_holder_agent_id}
            and (
                row.custody_token == 0
                or inp.handback_custody_token is None
                or int(inp.handback_custody_token) == row.custody_token
            )
        )
        if matching_stopped_handback:
            return HandbackTransitionPlan(
                action="compensating_terminal_noop",
                applied=False,
                tx="commit",
                replay="record",
            )
        return HandbackTransitionPlan(
            action="refuse",
            applied=False,
            tx="rollback",
            replay="none",
            refusal_code="task_closed",
            refusal_reason=f"task {inp.task_id!r} is already closed in state {row.state!r}",
        )

    early_queued_handback = False
    if (
        row.state == STATE_QUEUED
        and inp.disposition == "not_started"
        and inp.handback_custody_token is None
        and inp.sender_agent_id
    ):
        # F12 (GEN-3/FA-4/CON-5): Early unconfirmed confirmation-timeout handback while still QUEUED.
        if inp.sender_roles:
            early_queued_handback = claimant_matches_target(
                row,
                claimant_agent_id=inp.sender_agent_id,
                claimant_agent_type=inp.sender_agent_type,
                claimant_roles=inp.sender_roles,
                claimant_agent_types=inp.sender_agent_types,
                claimant_session_role=inp.sender_session_role,
            )
        else:
            early_queued_handback = (
                (row.target_kind == "agent" and row.target_id == inp.sender_agent_id)
                or row.target_kind == "pool"
            )

    if not early_queued_handback and (
        row.state != STATE_CLAIMED or not inp.sender_agent_id or row.holder_agent_id != inp.sender_agent_id
    ):
        return HandbackTransitionPlan(
            action="refuse",
            applied=False,
            tx="rollback",
            replay="none",
            refusal_code="not_holder",
            refusal_reason=(
                f"sender {inp.sender_agent_id!r} is not active holder {row.holder_agent_id!r} "
                f"(state={row.state!r})"
            ),
        )

    if inp.handback_custody_token is None:
        # C01/C34: omitted custody_token is valid ONLY for unconfirmed not_started handbacks
        # while the active holder has not advanced progress past initial claim ('accepted'),
        # or for an early unconfirmed queued not_started handback from an eligible claimant (F12).
        if not (
            inp.disposition == "not_started"
            and (early_queued_handback or row.state == STATE_CLAIMED)
            and row.progress_state in {"not_started", "accepted"}
        ):
            return HandbackTransitionPlan(
                action="refuse",
                applied=False,
                tx="rollback",
                replay="none",
                refusal_code="stale_custody",
                refusal_reason="omitted custody_token is allowed only for unstarted claimed not_started handback",
            )
    elif int(inp.handback_custody_token) != row.custody_token:
        return HandbackTransitionPlan(
            action="refuse",
            applied=False,
            tx="rollback",
            replay="none",
            refusal_code="stale_custody",
            refusal_reason=(
                f"handback custody_token {inp.handback_custody_token} does not match current {row.custody_token}"
            ),
        )

    prior_holder = row.holder_agent_id or inp.sender_agent_id
    former = (
        FormerHolderDirective(
            holder_agent_id=row.holder_agent_id,
            custody_token=int(row.custody_token),
            lost_reason=str(inp.reason or "handback").strip() or "handback",
        )
        if row.holder_agent_id and int(row.custody_token) >= 1
        else None
    )
    # C43: Early queued not_started handback advances custody_token by 1 to consume an epoch.
    next_custody_token = row.custody_token + 1 if early_queued_handback else row.custody_token

    if row.stop_requested:
        return HandbackTransitionPlan(
            action="transition_withdrawn",
            applied=True,
            tx="commit",
            replay="record",
            next_state=STATE_WITHDRAWN,
            next_progress_state="cancelled",
            prior_holder_agent_id=prior_holder,
            next_custody_token=next_custody_token,
            delete_pending_access_withdrawals=True,
            former_holder=former,
            emit_edge_failure_outbox=False,
        )

    # F13 / C01 / C20: Edge-bound named-agent confirmation timeout transitions directly to FAILED.
    if (
        row.requester_target == "edge"
        and inp.disposition == "not_started"
        and row.target_kind == "agent"
        and inp.reason == "custody_confirmation_timeout"
    ):
        return HandbackTransitionPlan(
            action="transition_edge_failed",
            applied=True,
            tx="commit",
            replay="record",
            next_state=STATE_FAILED,
            next_progress_state="failed",
            prior_holder_agent_id=prior_holder,
            next_custody_token=next_custody_token,
            delete_pending_access_withdrawals=False,
            former_holder=former,
            emit_edge_failure_outbox=True,
        )

    # C42: Clear from_checkpoint_json only once a holder actually started work from it.
    next_from_checkpoint_json = row.from_checkpoint_json if inp.disposition == "not_started" else None
    return HandbackTransitionPlan(
        action="transition_handed_back",
        applied=True,
        tx="commit",
        replay="record",
        next_state=STATE_HANDED_BACK,
        next_progress_state="not_started",
        prior_holder_agent_id=prior_holder,
        next_custody_token=next_custody_token,
        next_from_checkpoint_json=next_from_checkpoint_json,
        delete_pending_access_withdrawals=False,
        former_holder=former,
        emit_edge_failure_outbox=False,
    )


def decide_reassign_transition(
    row: Optional[CustodyRowView],
    inp: ReassignInput,
) -> ReassignTransitionPlan:
    """Compute the pure transition plan for ``TeamCustodyRepository.decide_custody_reassign``."""

    if row is None:
        return ReassignTransitionPlan(
            action="refuse",
            tx="rollback",
            refusal_outcome="not_found",
            refusal_message=f"Task {inp.task_id} was not found.",
        )
    if row.is_terminal or row.stop_requested:
        return ReassignTransitionPlan(
            action="refuse",
            tx="rollback",
            refusal_outcome="request_closed",
            refusal_message=f"Task {inp.task_id} is already closed or stopping (state={row.state}).",
        )
    if row.custody_token < 1:
        return ReassignTransitionPlan(
            action="refuse",
            tx="rollback",
            refusal_outcome="not_allowed",
            refusal_message=f"Task {inp.task_id} has not been claimed yet.",
        )
    if inp.require_claimed_state and row.state != STATE_CLAIMED:
        return ReassignTransitionPlan(
            action="refuse",
            tx="rollback",
            refusal_outcome="not_allowed",
            refusal_message=f"Self-takeover requires an active claimed task (state={row.state}).",
        )
    if inp.expected_holder_agent_type is not None and row.holder_agent_type != inp.expected_holder_agent_type:
        return ReassignTransitionPlan(
            action="refuse",
            tx="rollback",
            refusal_outcome="not_allowed",
            refusal_message="Worker self-takeover requires a matching agent type.",
        )
    if int(inp.seen_custody_token) != int(row.custody_token):
        return ReassignTransitionPlan(
            action="refuse",
            tx="rollback",
            refusal_outcome="stale_custody",
            refusal_message=(
                f"Seen custody_token {inp.seen_custody_token} does not match current {row.custody_token}."
            ),
            current_custody_token=int(row.custody_token),
        )
    if inp.expected_custody_sequence is not None and int(row.custody_sequence) != int(inp.expected_custody_sequence):
        return ReassignTransitionPlan(
            action="sequence_changed",
            tx="rollback",
            current_custody_sequence=int(row.custody_sequence),
        )

    old_holder = row.holder_agent_id
    old_token = int(row.custody_token)
    new_token = old_token + 1
    seq = int(row.custody_sequence)

    if inp.target_kind == "agent":
        needs_moved = bool(old_holder) and old_holder != inp.target_id
        moved_seq = seq + 1 if needs_moved else None
        confirmed_seq = (moved_seq if moved_seq is not None else seq) + 1
        former = (
            FormerHolderDirective(
                holder_agent_id=old_holder,
                custody_token=old_token,
                lost_reason="reassigned",
            )
            if needs_moved and old_holder and old_token >= 1
            else None
        )
        return ReassignTransitionPlan(
            action="reassign_agent",
            tx="commit",
            next_state=STATE_CLAIMED,
            next_progress_state="accepted",
            next_custody_token=new_token,
            moved_sequence=moved_seq,
            final_custody_sequence=confirmed_seq,
            bump_access_list_sequence=True,
            former_holder=former,
            emit_moved_outbox=needs_moved,
            emit_confirmed_outbox=True,
            emit_checkpoint_steer_outbox=inp.from_checkpoint_provided,
            reply_holder=inp.target_id,
        )

    moved_seq = seq + 1
    former = (
        FormerHolderDirective(
            holder_agent_id=old_holder,
            custody_token=old_token,
            lost_reason="reassigned",
        )
        if old_holder and old_token >= 1
        else None
    )
    return ReassignTransitionPlan(
        action="reassign_pool",
        tx="commit",
        next_state=STATE_HANDED_BACK,
        next_progress_state="not_started",
        next_custody_token=new_token,
        moved_sequence=moved_seq if old_holder else None,
        final_custody_sequence=moved_seq,
        bump_access_list_sequence=False,
        former_holder=former,
        emit_moved_outbox=bool(old_holder),
        emit_confirmed_outbox=False,
        emit_checkpoint_steer_outbox=False,
        reply_holder=None,
    )


__all__ = [
    "ALL_CUSTODY_STATES",
    "ClaimDecision",
    "ClaimInput",
    "ClaimOutboxKind",
    "ClaimPreconditionFailure",
    "ClaimTransitionPlan",
    "ClaimUpdateKind",
    "CustodyRefusalCode",
    "CustodyRowView",
    "EDGE_TERMINAL_VIEW_TTL_SECONDS",
    "FormerHolderDirective",
    "HandbackAction",
    "HandbackInput",
    "HandbackTransitionPlan",
    "OPEN_CUSTODY_STATES",
    "ReassignAction",
    "ReassignInput",
    "ReassignTransitionPlan",
    "ReplayDirective",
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
    "TERMINAL_CUSTODY_STATES",
    "TxDirective",
    "claimant_matches_target",
    "decide_claim_transition",
    "decide_handback_transition",
    "decide_reassign_transition",
    "validate_claim_admission",
]
