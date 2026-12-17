"""Requester late-work handling, >7-day abandonment set-aside, and TeamLead ``fn:custody`` controls (A3, C05, C08, C34, C36, C37).

Isolates Step 6 late-work arrival logic and ``custody.decide`` lead callers from
``custom_agents/protocol1_work.py``:

- ``handle_requester_late_work_arrival``: distinguishes genuine former holders from
  unrelated non-holders (A5), ignores benign ``cancelled`` acks from displaced former
  holders (C34), records late ``task.result`` (``adoptable=True``) and former-holder
  ``task.report`` (``adoptable=False``, C05) on the requester's subtask stand-in without
  auto-adopting, and delegates the 7-day abandonment boundary to ``derive_standin_state``
  so the arrival handler and digest share one rule (C36).
- ``reassign_subtask_custody_control``: TeamLead ``svc.team`` caller for
  ``custody.decide(type="reassign", ...)`` supporting short ``S<n>`` labels and
  optional ``from_checkpoint`` blob references.
- ``decide_late_work_control``: TeamLead controller for adopting (via
  ``custody.decide(type="adopt_late_work")``, with ``team_services``'s durable signed
  ``task.result`` as the single delivery path to the requester's inbox per C37),
  merging, or dropping late work on a subtask stand-in, enforcing C05 guards.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Optional

from custom_agents.agent_requests import ask_team
from custom_agents.label_intent import (
    LABEL_KIND_TASK,
    is_forbidden_raw_transport_id,
    resolve_target_reference,
)
from custom_agents.lead_request_controls import (
    _active_bound_root_task_id,
    _require_lead_agent,
    _require_matches_active_turn_root,
    _resolve_root_task_authority,
)
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    STANDIN_STATE_ABANDONED,
    STANDIN_STATE_RESOLVED,
    WorkLedger,
    derive_standin_state,
    work_ledger_for_agent,
)
from pydantic import MISSING

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame, wire_optional
from custom_messages.wire.models import TaskReportBody, TaskResultBody
from default_values import AGENT_DEFAULTS
from id_generation import new_id
from storage.team_custody_repository import TeamCustodyRepository
from storage.work_ledger_sql import (
    WorkLedgerChanges,
    WorkLedgerEventAppend,
    WorkLedgerLabelRow,
    WorkLedgerLabelStateUpdate,
)

_LOGGER = logging.getLogger(__name__)

CUSTODY_DECIDE_KIND = "custody.decide"
ABANDONMENT_THRESHOLD_DAYS = 7
VALID_LATE_WORK_ACTIONS = frozenset({"adopt", "merge", "drop"})


@dataclass(frozen=True)
class LateWorkArrivalDecision:
    """Outcome of classifying a non-holder ``task.result`` or ``task.report`` arrival at the requester."""

    action: Literal[
        "recorded_late_work",
        "abandoned_set_aside",
        "ignored_cancelled_displaced",
        "refuse_not_holder",
    ]
    message_id: str
    subtask_id: str
    parent_task_id: Optional[str]
    reason: str


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _extract_result_preview(body: Any) -> tuple[Optional[str], Optional[str]]:
    """Extract ``(outcome_state, answer_preview)`` from a ``task.result`` wire body."""

    if isinstance(body, TaskResultBody):
        outcome = body.outcome
        state = str(outcome.state or "").strip() or None
        preview: Optional[str] = None
        answer = wire_optional(getattr(outcome, "answer", MISSING))
        if answer is not None:
            text = wire_optional(getattr(answer, "text", MISSING))
            if isinstance(text, str) and text.strip():
                preview = text.strip()[:500]
        if preview is None:
            failure = wire_optional(getattr(outcome, "failure", MISSING))
            if failure is not None:
                msg = wire_optional(getattr(failure, "message", MISSING))
                if isinstance(msg, str) and msg.strip():
                    preview = msg.strip()[:500]
        return state, preview
    if not isinstance(body, Mapping):
        return None, None
    outcome = body.get("outcome")
    if not isinstance(outcome, Mapping):
        return None, None
    state = str(outcome.get("state") or "").strip() or None
    preview = None
    answer = outcome.get("answer")
    if isinstance(answer, Mapping):
        text = answer.get("text")
        if isinstance(text, str) and text.strip():
            preview = text.strip()[:500]
    if preview is None:
        failure = outcome.get("failure")
        if isinstance(failure, Mapping):
            msg = failure.get("message")
            if isinstance(msg, str) and msg.strip():
                preview = msg.strip()[:500]
    return state, preview


def _extract_report_summary(body: Any) -> Optional[str]:
    if isinstance(body, TaskReportBody):
        if isinstance(body.summary, str) and body.summary.strip():
            return body.summary.strip()[:300]
        kind_obj = body.kind
        text = wire_optional(getattr(kind_obj, "text", MISSING)) or wire_optional(getattr(kind_obj, "message", MISSING))
        if isinstance(text, str) and text.strip():
            return text.strip()[:300]
        return None
    if not isinstance(body, Mapping):
        return None
    summary = body.get("summary")
    if isinstance(summary, str) and summary.strip():
        return summary.strip()[:300]
    kind_obj = body.get("kind")
    if isinstance(kind_obj, Mapping):
        text = kind_obj.get("text") or kind_obj.get("message")
        if isinstance(text, str) and text.strip():
            return text.strip()[:300]
    return None


def _find_subtask_standin(
    work_ledger: Optional[WorkLedger],
    *,
    subtask_id: str,
    parent_task_id: Optional[str] = None,
) -> Optional[WorkLedgerLabelRow]:
    if work_ledger is None or not subtask_id:
        return None
    if parent_task_id:
        row = work_ledger.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK,
            record_id=subtask_id,
            task_id=parent_task_id,
        )
        if row is not None:
            return row
    return work_ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_SUBTASK,
        record_id=subtask_id,
    )


def _standin_is_abandoned(
    standin: Optional[WorkLedgerLabelRow],
    *,
    now: datetime,
    unreachable_overdue_seconds: Optional[int] = None,
) -> bool:
    """Single source of truth for 7-day abandonment: delegates to ``derive_standin_state`` (C36)."""

    if standin is None:
        return False
    evaluation = derive_standin_state(
        label_state=standin.state,
        metadata=standin.metadata or {},
        created_at=standin.created_at,
        now=now,
        holder_reachable=None,
        unreachable_overdue_seconds=(
            int(unreachable_overdue_seconds)
            if unreachable_overdue_seconds is not None and unreachable_overdue_seconds > 0
            else AGENT_DEFAULTS.unreachable_overdue_seconds.value
        ),
    )
    return evaluation.state == STANDIN_STATE_ABANDONED


def handle_requester_late_work_arrival(
    *,
    work_ledger: Optional[WorkLedger],
    team_custody_repo: Optional[TeamCustodyRepository],
    team_id: str,
    task_id: str,
    sender_agent_id: str,
    kind: Literal["task.result", "task.report"],
    verified: VerifiedFrame,
    custody_token: Optional[int] = None,
    receiver_agent_id: Optional[str] = None,
    receiver_is_lead: bool = False,
    parent_task_id: Optional[str] = None,
    root_task_id: Optional[str] = None,
    person_ref: Optional[str] = None,
    now: Optional[datetime] = None,
    unreachable_overdue_seconds: Optional[int] = None,
    logger: logging.Logger = _LOGGER,
) -> LateWorkArrivalDecision:
    """Classify and record a non-holder ``task.result`` or ``task.report`` at the requester (A3, A5, C05, C34, C36).

    Returns ``action="refuse_not_holder"`` whenever ``sender_agent_id`` is NOT a
    confirmed former holder, preserving strict ``DeliveryRefused("not_holder")`` for
    unrelated non-holders (A5). Benign ``cancelled`` results from a displaced former
    holder return ``action="ignored_cancelled_displaced"`` without creating a late item (C34).
    """

    moment = _utc(now or datetime.now(timezone.utc))
    cleaned_sender = str(sender_agent_id or "").strip()
    # Primary frames delivered to the requester carry the primary message_id directly;
    # only copy frames (audience.target == "team") reference it via causation_id (C05).
    raw_target = getattr(getattr(verified.frame, "audience", None), "target", None)
    raw_causation = getattr(verified.frame, "causation_id", None)
    if (
        raw_target == "team"
        and isinstance(raw_causation, str)
        and raw_causation.strip()
    ):
        primary_message_id = raw_causation.strip()
    else:
        primary_message_id = str(verified.frame.message_id)

    if not cleaned_sender or not task_id:
        return LateWorkArrivalDecision(
            action="refuse_not_holder",
            message_id=primary_message_id,
            subtask_id=task_id,
            parent_task_id=parent_task_id,
            reason="missing_sender_or_task_id",
        )

    custody_row = team_custody_repo.get(team_id, task_id) if team_custody_repo is not None else None
    if (
        custody_row is not None
        and receiver_agent_id is not None
        and not receiver_is_lead
        and (custody_row.requester_target != "agent" or custody_row.requester_id != receiver_agent_id)
    ):
        return LateWorkArrivalDecision(
            action="refuse_not_holder",
            message_id=primary_message_id,
            subtask_id=task_id,
            parent_task_id=parent_task_id,
            reason="wrong_recipient",
        )
    resolved_parent = parent_task_id or (custody_row.parent_task_id if custody_row is not None else None)
    resolved_root = root_task_id or (custody_row.root_task_id if custody_row is not None else resolved_parent)
    resolved_person = person_ref or (custody_row.person_ref if custody_row is not None else None)

    standin = _find_subtask_standin(work_ledger, subtask_id=task_id, parent_task_id=resolved_parent)
    if resolved_parent is None and standin is not None:
        resolved_parent = standin.task_id

    # 1. Verify genuine former-holder status before accepting any late work (A5).
    is_former = False
    lost_reason: Optional[str] = None
    if team_custody_repo is not None:
        token_filter = custody_token if kind == "task.result" else None
        if hasattr(team_custody_repo, "former_holder_lost_reason"):
            lost_reason = team_custody_repo.former_holder_lost_reason(
                team_id,
                task_id,
                cleaned_sender,
                outcome_custody_token=token_filter,
            )
            is_former = lost_reason is not None
        else:
            is_former = team_custody_repo.is_former_holder(
                team_id,
                task_id,
                cleaned_sender,
                outcome_custody_token=token_filter,
            )
        if (
            not is_former
            and custody_row is not None
            and custody_row.prior_holder_agent_id == cleaned_sender
            and (
                kind == "task.report"
                or (
                    custody_token is not None
                    and int(custody_token) >= 1
                    and int(custody_token) < int(custody_row.custody_token)
                )
            )
        ):
            is_former = True
    if not is_former and standin is not None:
        raw_former = (standin.metadata or {}).get("former_holders")
        if isinstance(raw_former, list) and cleaned_sender in raw_former:
            if custody_row is None or custody_row.holder_agent_id != cleaned_sender:
                is_former = True

    if not is_former:
        return LateWorkArrivalDecision(
            action="refuse_not_holder",
            message_id=primary_message_id,
            subtask_id=task_id,
            parent_task_id=resolved_parent,
            reason="sender_is_not_former_holder",
        )

    typed_body = verified.body
    outcome_state: Optional[str] = None
    answer_preview: Optional[str] = None
    summary: Optional[str] = None
    if kind == "task.result":
        outcome_state, answer_preview = _extract_result_preview(typed_body)
        # C34: A cancelled task.result from a holder displaced by adoption or stop (or after
        # the task/stand-in is already resolved/terminal) is a closed stop ack, never new late work.
        standin_resolved = bool(
            standin is not None
            and (
                standin.state == STANDIN_STATE_RESOLVED
                or (standin.metadata or {}).get("standin_state") == STANDIN_STATE_RESOLVED
            )
        )
        if outcome_state == "cancelled" and (
            lost_reason in {"adopted_elsewhere", "cancelled"}
            or (custody_row is not None and custody_row.is_terminal)
            or standin_resolved
        ):
            logger.info(
                "Ignored cancelled task.result from displaced former holder on closed/adopted subtask. "
                "event=requester_displaced_holder_cancelled_ignored team_id=%s task_id=%s "
                "former_holder=%s lost_reason=%s message_id=%s",
                team_id,
                task_id,
                cleaned_sender,
                lost_reason or "-",
                primary_message_id,
            )
            return LateWorkArrivalDecision(
                action="ignored_cancelled_displaced",
                message_id=primary_message_id,
                subtask_id=task_id,
                parent_task_id=resolved_parent,
                reason="displaced_holder_cancelled",
            )
        summary = (
            f"Late {outcome_state or 'result'} from former holder {cleaned_sender}"
            + (f": {answer_preview[:160]}" if answer_preview else "")
        )
    else:
        summary = _extract_report_summary(typed_body) or f"Late task.report from former holder {cleaned_sender}"

    # 2. Check >7-day abandonment boundary via shared evaluate_standin_state rule (C36).
    if _standin_is_abandoned(
        standin,
        now=moment,
        unreachable_overdue_seconds=unreachable_overdue_seconds,
    ):
        if work_ledger is not None:
            now_iso = format_timestamp(moment)
            set_aside_item: dict[str, Any] = {
                "message_id": primary_message_id,
                "former_holder": cleaned_sender,
                "kind": kind,
                "status": "set_aside",
                "adoptable": False,
                "received_at": now_iso,
                "summary": f"Set aside after 7-day abandonment: {summary}"[:300],
            }
            if outcome_state:
                set_aside_item["outcome_state"] = outcome_state
            if answer_preview:
                set_aside_item["answer_preview"] = answer_preview
            work_ledger.apply_changes(
                WorkLedgerChanges(
                    label_updates=(
                        WorkLedgerLabelStateUpdate(
                            task_id=resolved_parent,
                            label_kind=LABEL_KIND_SUBTASK,
                            record_id=task_id,
                            state=STANDIN_STATE_ABANDONED,
                            metadata_patch={
                                "standin_state": STANDIN_STATE_ABANDONED,
                                "abandoned_at": (standin.metadata or {}).get("abandoned_at")
                                if standin is not None
                                else now_iso,
                            },
                            list_merge_patches={
                                "late_work": ("message_id", (set_aside_item,)),
                                "former_holders": (None, (cleaned_sender,)),
                            },
                            list_merge_only_when_pending=frozenset({"late_work"}),
                            now=now_iso,
                        ),
                    ),
                    events=(
                        WorkLedgerEventAppend(
                            event_id=f"late_work_abandoned:{task_id}:{primary_message_id}",
                            task_id=resolved_parent,
                            root_task_id=resolved_root or resolved_parent,
                            person_ref=resolved_person,
                            kind="ledger.fact",
                            effect="fact_recorded",
                            summary=(
                                f"Late {kind} from former holder {cleaned_sender} arrived after "
                                f"7-day abandonment on {task_id}; set aside without adopting."
                            ),
                            details={
                                "fact_type": "late_work_abandoned",
                                "child_task_id": task_id,
                                "former_holder": cleaned_sender,
                                "message_id": primary_message_id,
                                "kind": kind,
                            },
                            now=now_iso,
                        ),
                    ),
                ),
                durable=True,
            )
        logger.info(
            "Set aside late arrival from former holder after 7-day abandonment. "
            "event=requester_late_work_abandoned_set_aside team_id=%s task_id=%s "
            "former_holder=%s kind=%s message_id=%s",
            team_id,
            task_id,
            cleaned_sender,
            kind,
            primary_message_id,
        )
        return LateWorkArrivalDecision(
            action="abandoned_set_aside",
            message_id=primary_message_id,
            subtask_id=task_id,
            parent_task_id=resolved_parent,
            reason="abandoned_after_7_days",
        )

    # 3. Record late work on the requester stand-in without auto-adopting.
    # C05: former-holder task.report lives only on the stand-in with adoptable=False.
    adoptable = kind == "task.result"
    if work_ledger is not None:
        work_ledger.record_standin_late_work(
            parent_task_id=resolved_parent,
            subtask_id=task_id,
            message_id=primary_message_id,
            former_holder=cleaned_sender,
            kind=kind,
            summary=summary,
            outcome_state=outcome_state,
            answer_preview=answer_preview,
            adoptable=adoptable,
            person_ref=resolved_person,
            root_task_id=resolved_root,
            now=moment,
            durable=True,
        )
    logger.info(
        "Recorded late %s from former holder on subtask stand-in without auto-adopting. "
        "event=requester_late_work_recorded team_id=%s task_id=%s former_holder=%s "
        "message_id=%s adoptable=%s",
        kind,
        team_id,
        task_id,
        cleaned_sender,
        primary_message_id,
        adoptable,
    )
    return LateWorkArrivalDecision(
        action="recorded_late_work",
        message_id=primary_message_id,
        subtask_id=task_id,
        parent_task_id=resolved_parent,
        reason="former_holder_recorded",
    )


# -- TeamLead fn:custody controls -------------------------------------------------


def _resolve_root_task_id(agent: Any, root_task_id: Optional[str], *, kind: str) -> str:
    cleaned = str(root_task_id or "").strip()
    if cleaned:
        resolved = resolve_target_reference(
            agent,
            cleaned,
            expected_kind=LABEL_KIND_TASK,
            require_open=True,
            require_own_request=True,
        )
    else:
        resolved = str(_active_bound_root_task_id(agent) or "").strip()
    if not resolved:
        raise ValueError(f"{kind} requires a root_task_id or an active bound task turn.")
    _require_matches_active_turn_root(agent, resolved_root=resolved, kind=kind)
    return resolved


def _resolve_subtask_id(agent: Any, subtask_ref: str, *, root_task_id: str) -> str:
    cleaned = str(subtask_ref or "").strip()
    if not cleaned:
        raise ValueError("A non-empty subtask label (e.g. 'S1') or task_id is required.")
    if is_forbidden_raw_transport_id(cleaned):
        raise ValueError("Subtask reference must be a short label or task ID, not a transport subject.")
    return resolve_target_reference(
        agent,
        cleaned,
        expected_kind=LABEL_KIND_SUBTASK,
        current_task_id=root_task_id,
        require_open=False,
        require_own_request=True,
        allow_raw_record_id=True,
    )


def _infer_seen_custody_token(
    standin: Optional[WorkLedgerLabelRow],
    explicit_token: Optional[int],
) -> int:
    if explicit_token is not None:
        if isinstance(explicit_token, bool) or int(explicit_token) < 1:
            raise ValueError("seen_custody_token must be an integer >= 1.")
        return int(explicit_token)
    if standin is not None:
        raw_tok = (standin.metadata or {}).get("custody_token")
        if isinstance(raw_tok, int) and not isinstance(raw_tok, bool) and raw_tok >= 1:
            return int(raw_tok)
    raise ValueError(
        "Could not determine seen_custody_token from the subtask stand-in; pass seen_custody_token explicitly."
    )


async def reassign_subtask_custody_control(
    agent: Any,
    *,
    subtask_ref: str,
    to_agent: Optional[str] = None,
    to_pool: Optional[str] = None,
    from_checkpoint: Optional[Mapping[str, Any]] = None,
    use_latest_checkpoint: bool = True,
    seen_custody_token: Optional[int] = None,
    root_task_id: Optional[str] = None,
    request_id: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """Send signed ``custody.decide(type="reassign")`` on ``svc.team`` for a lead's subtask."""

    _require_lead_agent(agent, CUSTODY_DECIDE_KIND)
    cleaned_agent = str(to_agent or "").strip() or None
    cleaned_pool = str(to_pool or "").strip() or None
    if bool(cleaned_agent) == bool(cleaned_pool):
        raise ValueError("Specify exactly one of to_agent or to_pool when reassigning subtask custody.")

    resolved_root = _resolve_root_task_id(agent, root_task_id, kind=CUSTODY_DECIDE_KIND)
    subtask_id = _resolve_subtask_id(agent, subtask_ref, root_task_id=resolved_root)
    resolved_authority = _resolve_root_task_authority(
        agent,
        root_task_id=resolved_root,
        explicit_authority=authority,
    )
    ledger = work_ledger_for_agent(agent)
    standin = _find_subtask_standin(ledger, subtask_id=subtask_id, parent_task_id=resolved_root)
    token = _infer_seen_custody_token(standin, seen_custody_token)

    checkpoint_ref: Optional[dict[str, Any]] = None
    if isinstance(from_checkpoint, Mapping):
        checkpoint_ref = dict(from_checkpoint)
    elif use_latest_checkpoint and standin is not None:
        raw_cp = (standin.metadata or {}).get("checkpoint_ref")
        if isinstance(raw_cp, Mapping):
            checkpoint_ref = dict(raw_cp)

    target_spec: dict[str, Any] = (
        {"target": "agent", "agent": cleaned_agent}
        if cleaned_agent is not None
        else {"target": "pool", "pool": cleaned_pool}
    )
    decision: dict[str, Any] = {"type": "reassign", "to": target_spec}
    if checkpoint_ref is not None:
        decision["from_checkpoint"] = checkpoint_ref

    body: dict[str, Any] = {
        "request_id": str(request_id or new_id("cust_dec")).strip(),
        "task_id": subtask_id,
        "seen_custody_token": token,
        "decision": decision,
    }
    reply = await ask_team(
        agent,
        CUSTODY_DECIDE_KIND,
        body,
        authority=resolved_authority,
        timeout=timeout,
    )
    reply_dict = dict(reply) if isinstance(reply, Mapping) else {"outcome": "error", "raw": reply}
    if reply_dict.get("outcome") == "ok" and ledger is not None:
        old_holder = str((standin.metadata or {}).get("holder") or "").strip() or None if standin is not None else None
        new_holder = str(reply_dict.get("holder") or "").strip() or None
        new_tok = reply_dict.get("custody_token")
        ledger.mark_standin_superseded(
            parent_task_id=resolved_root,
            subtask_id=subtask_id,
            old_holder=old_holder,
            new_holder=new_holder,
            new_custody_token=int(new_tok) if isinstance(new_tok, int) else None,
            close_standin=False,
        )
    return reply_dict


async def decide_late_work_control(
    agent: Any,
    *,
    subtask_ref: str,
    late_message_id: str,
    action: str,
    stop_current: bool = True,
    note: Optional[str] = None,
    seen_custody_token: Optional[int] = None,
    root_task_id: Optional[str] = None,
    request_id: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """Adopt, merge, or drop a former holder's late work item on a subtask stand-in (A3, C05, C34)."""

    _require_lead_agent(agent, CUSTODY_DECIDE_KIND)
    normalized_action = str(action or "").strip().lower()
    if normalized_action not in VALID_LATE_WORK_ACTIONS:
        raise ValueError("action must be one of 'adopt', 'merge', or 'drop'.")
    cleaned_mid = str(late_message_id or "").strip()
    if not cleaned_mid:
        raise ValueError("late_message_id must be a non-empty message ID.")

    resolved_root = _resolve_root_task_id(agent, root_task_id, kind=CUSTODY_DECIDE_KIND)
    subtask_id = _resolve_subtask_id(agent, subtask_ref, root_task_id=resolved_root)
    ledger = work_ledger_for_agent(agent)
    standin = _find_subtask_standin(ledger, subtask_id=subtask_id, parent_task_id=resolved_root)

    # C05: Enforce local stand-in guards before sending adopt_late_work or resolving locally.
    existing_item: Optional[Mapping[str, Any]] = None
    if standin is not None:
        raw_items = (standin.metadata or {}).get("late_work")
        if isinstance(raw_items, list):
            for entry in raw_items:
                if isinstance(entry, Mapping) and str(entry.get("message_id") or "").strip() == cleaned_mid:
                    existing_item = entry
                    break

    if existing_item is not None:
        current_status = str(existing_item.get("status") or "pending").strip().lower()
        if normalized_action == "adopt" and existing_item.get("adoptable") is False:
            return {
                "outcome": "not_adoptable",
                "message": (
                    "This late arrival is a former-holder task.report (or set-aside item) and "
                    "cannot be adopted via custody.decide; use action='merge' or action='drop' instead."
                ),
            }
        if current_status in {"merged", "dropped", "adopted", "set_aside"}:
            target_status = {"adopt": "adopted", "merge": "merged", "drop": "dropped"}[normalized_action]
            if current_status == target_status:
                return {
                    "outcome": "ok",
                    "status": current_status,
                    "task_id": subtask_id,
                    "late_message_id": cleaned_mid,
                    "idempotent": True,
                }
            return {
                "outcome": "already_resolved",
                "message": (
                    f"Late work {cleaned_mid} on {subtask_id} was already marked {current_status!r} "
                    f"locally and cannot be changed to {target_status!r}."
                ),
            }

    if normalized_action in {"merge", "drop"}:
        resolution = "merged" if normalized_action == "merge" else "dropped"
        if ledger is not None:
            ledger.resolve_standin_late_work(
                parent_task_id=resolved_root,
                subtask_id=subtask_id,
                message_id=cleaned_mid,
                resolution=resolution,
                note=note,
                resolve_standin=False,
            )
        return {
            "outcome": "ok",
            "status": resolution,
            "task_id": subtask_id,
            "late_message_id": cleaned_mid,
        }

    # action == "adopt": call svc.team custody.decide(adopt_late_work) with signed root authority.
    resolved_authority = _resolve_root_task_authority(
        agent,
        root_task_id=resolved_root,
        explicit_authority=authority,
    )
    token = _infer_seen_custody_token(standin, seen_custody_token)
    body: dict[str, Any] = {
        "request_id": str(request_id or new_id("cust_adopt")).strip(),
        "task_id": subtask_id,
        "seen_custody_token": token,
        "decision": {
            "type": "adopt_late_work",
            "late_message_id": cleaned_mid,
            "stop_current": bool(stop_current),
        },
    }
    reply = await ask_team(
        agent,
        CUSTODY_DECIDE_KIND,
        body,
        authority=resolved_authority,
        timeout=timeout,
    )
    reply_dict = dict(reply) if isinstance(reply, Mapping) else {"outcome": "error", "raw": reply}
    if reply_dict.get("outcome") == "ok" and ledger is not None:
        # C37: team_services' durable signed task.result on inbox~<requester> is the single
        # delivery path into deferred_inbox, relays, coordination waits, and on_admitted.
        ledger.resolve_standin_late_work(
            parent_task_id=resolved_root,
            subtask_id=subtask_id,
            message_id=cleaned_mid,
            resolution="adopted",
            note=note,
            resolve_standin=True,
        )
    return reply_dict


__all__ = [
    "ABANDONMENT_THRESHOLD_DAYS",
    "CUSTODY_DECIDE_KIND",
    "LateWorkArrivalDecision",
    "VALID_LATE_WORK_ACTIONS",
    "decide_late_work_control",
    "handle_requester_late_work_arrival",
    "reassign_subtask_custody_control",
]
