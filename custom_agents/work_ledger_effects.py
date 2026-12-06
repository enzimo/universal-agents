"""Registry-driven WorkLedger effect applier across all 133 Protocol 1 message kinds (11A.7, A2).

Every message kind in ``custom_messages.wire.kinds.KINDS`` declares a ``ledger`` effect.
This module maps every non-``"none"`` effect to a deterministic handler producing
``WorkLedgerChanges`` so ledger updates are driven from the wire contract registry rather
than ad hoc per-handler string checks:

- All 108 ``ledger="none"`` kinds return an empty ``WorkLedgerChanges()``.
- All 21 Step 3 active effects (including all 10 ``ledger.fact`` variants and all 6
  ``question.closed`` reasons) produce concrete task/label/wait/event updates.
- Effects whose wire producers belong to later Phase 4 steps (``access_wait_open`` in
  Step 5, ``hold_account`` in Step 6, ``coordination_wait_open`` and
  ``coordination_wait_closed`` in Step 8) route through one shared event-recording handler
  that records the fact and owning step without executing out-of-scope behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from custom_messages.wire.kinds import KINDS
from storage.work_ledger_sql import (
    LABEL_KIND_QUESTION,
    LABEL_KIND_REPORT,
    LABEL_KIND_SUBTASK,
    WorkLedgerChanges,
    WorkLedgerEventAppend,
    WorkLedgerLabelAllocation,
    WorkLedgerLabelStateUpdate,
    WorkLedgerTaskClosure,
    WorkLedgerTaskUpsert,
    WorkLedgerWaitClose,
    WorkLedgerWaitUpsert,
)

LEDGER_EFFECT_NONE = "none"

# Effects whose wire runtime flows belong to later Phase 4 steps (recorded cleanly without
# implementing out-of-scope Step 4-8 runtime behavior).
FUTURE_STEP_EFFECT_OWNERS: Mapping[str, str] = {
    "access_wait_open": "Phase 4 Step 5",
    "hold_account": "Phase 4 Step 6",
    "coordination_wait_open": "Phase 4 Step 8",
    "coordination_wait_closed": "Phase 4 Step 8",
}


@dataclass(frozen=True)
class LedgerEffectContext:
    """Inputs supplied to a registry ledger effect handler."""

    kind: str
    effect: str
    body: Mapping[str, Any]
    event_id: str
    task_id: Optional[str] = None
    root_task_id: Optional[str] = None
    person_ref: Optional[str] = None
    now: Optional[str] = None


EffectHandler = Callable[[LedgerEffectContext], WorkLedgerChanges]


def _str_opt(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _resolve_task_id(ctx: LedgerEffectContext, *body_keys: str) -> Optional[str]:
    if ctx.task_id and ctx.task_id.strip():
        return ctx.task_id.strip()
    for key in body_keys:
        found = _str_opt(ctx.body.get(key))
        if found:
            return found
    return _str_opt(ctx.body.get("task_id"))


def _event(
    ctx: LedgerEffectContext,
    *,
    task_id: Optional[str],
    summary: str,
    details: Optional[Mapping[str, Any]] = None,
    root_task_id: Optional[str] = None,
) -> WorkLedgerEventAppend:
    return WorkLedgerEventAppend(
        event_id=ctx.event_id,
        task_id=task_id,
        root_task_id=root_task_id or ctx.root_task_id,
        person_ref=ctx.person_ref,
        kind=ctx.kind,
        effect=ctx.effect,
        summary=summary[:500],
        details=dict(details) if details else {},
        now=ctx.now,
    )


def _handle_ledger_fact(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    """Apply all 10 ``ledger.fact`` schema variants without waking the model (11A.7, A2)."""

    fact = ctx.body.get("fact")
    if not isinstance(fact, Mapping):
        return WorkLedgerChanges()
    fact_type = str(fact.get("type") or "").strip()
    fact_id = _str_opt(ctx.body.get("fact_id")) or ctx.event_id
    task_id = _resolve_task_id(ctx)

    task_upserts: list[WorkLedgerTaskUpsert] = []
    label_updates: list[WorkLedgerLabelStateUpdate] = []
    wait_upserts: list[WorkLedgerWaitUpsert] = []
    wait_closes: list[WorkLedgerWaitClose] = []
    details: dict[str, Any] = {"fact_id": fact_id, "fact_type": fact_type}
    summary = f"Ledger fact ({fact_type})"
    resolved_root = ctx.root_task_id

    if fact_type == "custody_confirmed":
        holder = _str_opt(fact.get("holder")) or ""
        token = fact.get("custody_token")
        window = fact.get("custody_window")
        details.update({"holder": holder, "custody_token": token})
        if isinstance(window, Mapping):
            details["custody_window"] = dict(window)
        summary = f"Custody confirmed on {holder or 'holder'}" + (
            f" (token {token})" if token is not None else ""
        )
        if task_id:
            label_updates.append(
                WorkLedgerLabelStateUpdate(
                    task_id=None,
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id=task_id,
                    state="open",
                    metadata_patch={
                        "holder": holder,
                        "custody_token": token,
                        "custody_window": dict(window) if isinstance(window, Mapping) else None,
                    },
                    now=ctx.now,
                )
            )
    elif fact_type == "access_requested":
        req_id = _str_opt(fact.get("request_id")) or fact_id
        by_agent = _str_opt(fact.get("by")) or ""
        raw_target = fact.get("target")
        target: Mapping[str, Any] = raw_target if isinstance(raw_target, Mapping) else {}
        level = _str_opt(fact.get("level")) or ""
        target_desc = f"{target.get('kind', '')}:{target.get('id', '')}".strip(":")
        details.update(
            {"request_id": req_id, "by": by_agent, "target": dict(target), "level": level}
        )
        summary = f"Access requested ({level} on {target_desc or 'target'}) by {by_agent or 'agent'}"
        if task_id:
            wait_upserts.append(
                WorkLedgerWaitUpsert(
                    wait_id=f"access:{req_id}",
                    task_id=task_id,
                    wait_kind="access",
                    target_id=req_id,
                    state="open",
                    summary=summary[:300],
                    metadata={"by": by_agent, "target": dict(target), "level": level},
                    now=ctx.now,
                )
            )
    elif fact_type == "access_decided":
        req_id = _str_opt(fact.get("request_id")) or fact_id
        status = _str_opt(fact.get("status")) or "decided"
        details.update({"request_id": req_id, "status": status})
        summary = f"Access request {req_id} decided: {status}"
        wait_closes.append(
            WorkLedgerWaitClose(
                wait_id=f"access:{req_id}",
                state=status,
                summary=summary[:300],
                metadata_patch={"status": status},
                now=ctx.now,
            )
        )
    elif fact_type == "decision_ahead_used":
        decision_id = _str_opt(fact.get("decision_id")) or ""
        produced_msg_id = _str_opt(fact.get("produced_message_id")) or ""
        details.update({"decision_id": decision_id, "produced_message_id": produced_msg_id})
        summary = f"Pre-approved decision {decision_id} applied"
    elif fact_type == "colleague_exchange":
        qid = _str_opt(fact.get("question_id")) or fact_id
        asker = _str_opt(fact.get("asker")) or ""
        answerer = _str_opt(fact.get("answerer")) or ""
        ex_state = _str_opt(fact.get("state")) or "asked"
        details.update(
            {"question_id": qid, "asker": asker, "answerer": answerer, "state": ex_state}
        )
        summary = f"Colleague question {ex_state} ({asker} -> {answerer})"
        if ex_state in ("answered", "closed"):
            label_updates.append(
                WorkLedgerLabelStateUpdate(
                    task_id=task_id,
                    label_kind=LABEL_KIND_QUESTION,
                    record_id=qid,
                    state="answered" if ex_state == "answered" else "closed",
                    metadata_patch={"asker": asker, "answerer": answerer},
                    now=ctx.now,
                )
            )
    elif fact_type == "steering_seen":
        steer_id = _str_opt(fact.get("steer_id")) or ""
        holder = _str_opt(fact.get("holder")) or ""
        details.update({"steer_id": steer_id, "holder": holder})
        summary = f"Steering {steer_id} acknowledged by {holder}"
    elif fact_type == "wait":
        w_kind = _str_opt(fact.get("kind")) or "other_request"
        case_id = _str_opt(fact.get("case_id"))
        w_state = _str_opt(fact.get("state")) or "open"
        until = _str_opt(fact.get("until"))
        wait_key = f"wait:{w_kind}:{case_id or task_id or fact_id}"
        details.update({"kind": w_kind, "case_id": case_id, "state": w_state, "until": until})
        summary = f"Wait ({w_kind}) {w_state}" + (f" until {until}" if until else "")
        if w_state == "open" and task_id:
            wait_upserts.append(
                WorkLedgerWaitUpsert(
                    wait_id=wait_key,
                    task_id=task_id,
                    wait_kind=w_kind,
                    target_id=case_id,
                    state="open",
                    deadline_at=until,
                    summary=summary[:300],
                    metadata={"case_id": case_id},
                    now=ctx.now,
                )
            )
        elif w_state == "resolved":
            wait_closes.append(
                WorkLedgerWaitClose(
                    wait_id=wait_key,
                    state="resolved",
                    summary=summary[:300],
                    now=ctx.now,
                )
            )
    elif fact_type == "hold_timed_out":
        ps_id = _str_opt(fact.get("person_steering_id")) or ""
        details["person_steering_id"] = ps_id
        summary = f"Steering hold {ps_id} timed out"
    elif fact_type == "late_work":
        former_holder = _str_opt(fact.get("former_holder")) or ""
        msg_id = _str_opt(fact.get("message_id")) or ""
        details.update({"former_holder": former_holder, "message_id": msg_id})
        summary = f"Late work arrived from former holder {former_holder}"
    elif fact_type == "intent_changed":
        root_tid = _str_opt(fact.get("root_task_id")) or task_id
        version = int(fact.get("version") or 0)
        text = str(fact.get("text") or "").strip()[:2000]
        resolved_root = root_tid or resolved_root
        details.update({"root_task_id": root_tid, "version": version, "text": text})
        summary = f"Intent updated to v{version}"
        target_tid = task_id or root_tid
        if target_tid and root_tid:
            task_upserts.append(
                WorkLedgerTaskUpsert(
                    task_id=target_tid,
                    root_task_id=root_tid,
                    person_ref=ctx.person_ref,
                    state=None,
                    intent_version=version,
                    intent_text=text or None,
                    now=ctx.now,
                )
            )

    return WorkLedgerChanges(
        task_upserts=tuple(task_upserts),
        label_updates=tuple(label_updates),
        wait_upserts=tuple(wait_upserts),
        wait_closes=tuple(wait_closes),
        events=(
            _event(
                ctx,
                task_id=task_id,
                root_task_id=resolved_root,
                summary=summary,
                details=details,
            ),
        ),
    )


def _handle_question_closed(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    question_id = _str_opt(ctx.body.get("question_id")) or ""
    task_id = _resolve_task_id(ctx)
    reason = _str_opt(ctx.body.get("reason")) or "closed"
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    wait_closes: tuple[WorkLedgerWaitClose, ...] = ()
    if question_id:
        label_updates = (
            WorkLedgerLabelStateUpdate(
                task_id=task_id,
                label_kind=LABEL_KIND_QUESTION,
                record_id=question_id,
                state="expired" if reason == "expired" else "closed",
                metadata_patch={"close_reason": reason},
                now=ctx.now,
            ),
        )
        wait_closes = (
            WorkLedgerWaitClose(
                wait_id=f"question:{question_id}",
                state=reason,
                summary=f"Question closed ({reason})",
                metadata_patch={"reason": reason},
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        label_updates=label_updates,
        wait_closes=wait_closes,
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Question closed without an answer ({reason})",
                details={"question_id": question_id, "reason": reason},
            ),
        ),
    )


def _handle_question_open(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    question_id = _str_opt(ctx.body.get("question_id")) or ""
    task_id = _resolve_task_id(ctx)
    purpose = _str_opt(ctx.body.get("purpose")) or "input"
    wait_upserts: tuple[WorkLedgerWaitUpsert, ...] = ()
    if task_id and question_id:
        wait_upserts = (
            WorkLedgerWaitUpsert(
                wait_id=f"question:{question_id}",
                task_id=task_id,
                wait_kind="question",
                target_id=question_id,
                state="open",
                summary=f"Waiting on question ({purpose})",
                metadata={"purpose": purpose},
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        wait_upserts=wait_upserts,
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Question opened ({purpose})",
                details={"question_id": question_id, "purpose": purpose},
            ),
        ),
    )


def _handle_question_answered(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    question_id = _str_opt(ctx.body.get("question_id")) or ""
    task_id = _resolve_task_id(ctx)
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    wait_closes: tuple[WorkLedgerWaitClose, ...] = ()
    if question_id:
        label_updates = (
            WorkLedgerLabelStateUpdate(
                task_id=task_id,
                label_kind=LABEL_KIND_QUESTION,
                record_id=question_id,
                state="answered",
                now=ctx.now,
            ),
        )
        wait_closes = (
            WorkLedgerWaitClose(
                wait_id=f"question:{question_id}",
                state="answered",
                summary="Question answered",
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        label_updates=label_updates,
        wait_closes=wait_closes,
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary="Question answered",
                details={"question_id": question_id},
            ),
        ),
    )


def _handle_delegated_resolved(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    child_task_id = _str_opt(ctx.body.get("task_id")) or ""
    parent_task_id = ctx.task_id
    raw_outcome = ctx.body.get("outcome")
    outcome: Mapping[str, Any] = raw_outcome if isinstance(raw_outcome, Mapping) else {}
    outcome_state = _str_opt(outcome.get("state")) or "resolved"
    label_state = "resolved" if outcome_state in ("completed", "partial") else outcome_state
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    if child_task_id:
        label_updates = (
            WorkLedgerLabelStateUpdate(
                task_id=parent_task_id,
                label_kind=LABEL_KIND_SUBTASK,
                record_id=child_task_id,
                state=label_state,
                metadata_patch={"outcome_state": outcome_state},
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        label_updates=label_updates,
        events=(
            _event(
                ctx,
                task_id=parent_task_id or child_task_id,
                summary=f"Delegated task finished ({outcome_state})",
                details={"child_task_id": child_task_id, "outcome_state": outcome_state},
            ),
        ),
    )


def _handle_task_held(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    task_id = _resolve_task_id(ctx)
    return WorkLedgerChanges(
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary="Task admitted into work ledger",
                details={"task_id": task_id},
            ),
        )
    )


def _handle_task_stopped(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    task_id = _resolve_task_id(ctx)
    reason = _str_opt(ctx.body.get("reason")) or "stopped"
    closures: tuple[WorkLedgerTaskClosure, ...] = ()
    if task_id:
        closures = (
            WorkLedgerTaskClosure(task_id=task_id, terminal_state="cancelled", now=ctx.now),
        )
    return WorkLedgerChanges(
        task_closures=closures,
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Task stopped ({reason})",
                details={"reason": reason},
            ),
        ),
    )


def _handle_custody_confirmed(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    task_id = _resolve_task_id(ctx)
    token = ctx.body.get("custody_token")
    return WorkLedgerChanges(
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Custody confirmed (token {token})" if token is not None else "Custody confirmed",
                details={"custody_token": token},
            ),
        )
    )


def _handle_custody_lost(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    task_id = _resolve_task_id(ctx)
    reason = _str_opt(ctx.body.get("reason")) or "custody_moved"
    closures: tuple[WorkLedgerTaskClosure, ...] = ()
    if task_id:
        closures = (
            WorkLedgerTaskClosure(task_id=task_id, terminal_state="custody_lost", now=ctx.now),
        )
    return WorkLedgerChanges(
        task_closures=closures,
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Custody moved away ({reason})",
                details={"reason": reason},
            ),
        ),
    )


def _handle_standin_holder(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    child_task_id = _str_opt(ctx.body.get("task_id")) or ""
    holder = _str_opt(ctx.body.get("holder")) or _str_opt(ctx.body.get("agent_id"))
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    if child_task_id:
        patch = {"holder": holder} if holder else {}
        label_updates = (
            WorkLedgerLabelStateUpdate(
                task_id=ctx.task_id,
                label_kind=LABEL_KIND_SUBTASK,
                record_id=child_task_id,
                state="open",
                metadata_patch=patch,
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        label_updates=label_updates,
        events=(
            _event(
                ctx,
                task_id=ctx.task_id or child_task_id,
                summary="Delegated task claimed by worker",
                details={"child_task_id": child_task_id, "holder": holder},
            ),
        ),
    )


def _handle_standin_progress(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    child_task_id = _str_opt(ctx.body.get("task_id")) or ""
    note = _str_opt(ctx.body.get("summary")) or _str_opt(ctx.body.get("state")) or "progress"
    return WorkLedgerChanges(
        events=(
            _event(
                ctx,
                task_id=ctx.task_id or child_task_id,
                summary=f"Worker progress: {note[:200]}",
                details={"child_task_id": child_task_id},
            ),
        )
    )


def _handle_standin_returned(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    child_task_id = _str_opt(ctx.body.get("task_id")) or ""
    disposition = _str_opt(ctx.body.get("disposition")) or "returned"
    reason = _str_opt(ctx.body.get("reason")) or ""
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    if child_task_id:
        label_updates = (
            WorkLedgerLabelStateUpdate(
                task_id=ctx.task_id,
                label_kind=LABEL_KIND_SUBTASK,
                record_id=child_task_id,
                state="standin",
                metadata_patch={"handback_disposition": disposition, "handback_reason": reason},
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        label_updates=label_updates,
        events=(
            _event(
                ctx,
                task_id=ctx.task_id or child_task_id,
                summary=f"Delegated task handed back ({disposition})",
                details={"child_task_id": child_task_id, "disposition": disposition, "reason": reason},
            ),
        ),
    )


def _handle_steering_received(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    task_id = _resolve_task_id(ctx)
    raw_action = ctx.body.get("action")
    action: Mapping[str, Any] = raw_action if isinstance(raw_action, Mapping) else {}
    action_type = _str_opt(action.get("type")) or "guidance"
    return WorkLedgerChanges(
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Steering received ({action_type})",
                details={"steer_id": _str_opt(ctx.body.get("steer_id")), "action_type": action_type},
            ),
        )
    )


def _handle_report_received(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    task_id = _resolve_task_id(ctx)
    report_id = _str_opt(ctx.body.get("report_id")) or ctx.event_id
    report_kind = _str_opt(ctx.body.get("kind")) or "report"
    allocations: tuple[WorkLedgerLabelAllocation, ...] = ()
    if task_id:
        allocations = (
            WorkLedgerLabelAllocation(
                task_id=task_id,
                label_kind=LABEL_KIND_REPORT,
                record_id=report_id,
                idempotency_key=f"report:{report_id}",
                state="open",
                summary=f"Report ({report_kind})",
                metadata={"report_kind": report_kind},
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        label_allocations=allocations,
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Report received ({report_kind})",
                details={"report_id": report_id, "report_kind": report_kind},
            ),
        ),
    )


def _handle_access_wait_closed(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    req_id = _str_opt(ctx.body.get("request_id")) or ""
    task_id = _resolve_task_id(ctx)
    raw_status = ctx.body.get("status")
    status: Mapping[str, Any] = raw_status if isinstance(raw_status, Mapping) else {}
    state = _str_opt(status.get("state")) or "decided"
    wait_closes: tuple[WorkLedgerWaitClose, ...] = ()
    if req_id:
        wait_closes = (
            WorkLedgerWaitClose(
                wait_id=f"access:{req_id}",
                state=state,
                summary=f"Access decision: {state}",
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        wait_closes=wait_closes,
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Access decision received ({state})",
                details={"request_id": req_id, "state": state},
            ),
        ),
    )


def _handle_wait_open_generic(wait_kind: str, id_field: str) -> EffectHandler:
    def _handler(ctx: LedgerEffectContext) -> WorkLedgerChanges:
        task_id = _resolve_task_id(ctx)
        target_id = _str_opt(ctx.body.get(id_field)) or ctx.event_id
        wait_upserts: tuple[WorkLedgerWaitUpsert, ...] = ()
        if task_id:
            wait_upserts = (
                WorkLedgerWaitUpsert(
                    wait_id=f"{wait_kind}:{target_id}",
                    task_id=task_id,
                    wait_kind=wait_kind,
                    target_id=target_id,
                    state="open",
                    summary=f"Waiting on {wait_kind}",
                    now=ctx.now,
                ),
            )
        return WorkLedgerChanges(
            wait_upserts=wait_upserts,
            events=(
                _event(
                    ctx,
                    task_id=task_id,
                    summary=f"Opened {wait_kind} wait",
                    details={id_field: target_id},
                ),
            ),
        )

    return _handler


def _handle_wait_closed_generic(wait_kind: str, id_field: str) -> EffectHandler:
    def _handler(ctx: LedgerEffectContext) -> WorkLedgerChanges:
        task_id = _resolve_task_id(ctx)
        target_id = _str_opt(ctx.body.get(id_field)) or ""
        status = _str_opt(ctx.body.get("status")) or "resolved"
        wait_closes: tuple[WorkLedgerWaitClose, ...] = ()
        if target_id:
            wait_closes = (
                WorkLedgerWaitClose(
                    wait_id=f"{wait_kind}:{target_id}",
                    state=status,
                    summary=f"{wait_kind} finished ({status})",
                    now=ctx.now,
                ),
            )
        return WorkLedgerChanges(
            wait_closes=wait_closes,
            events=(
                _event(
                    ctx,
                    task_id=task_id,
                    summary=f"Closed {wait_kind} wait ({status})",
                    details={id_field: target_id, "status": status},
                ),
            ),
        )

    return _handler


def _handle_person_notified(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    task_id = _resolve_task_id(ctx)
    reason = _str_opt(ctx.body.get("reason")) or "update"
    return WorkLedgerChanges(
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Person notified ({reason})",
                details={"reason": reason},
            ),
        )
    )


def _handle_send_refused(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    task_id = _resolve_task_id(ctx)
    refused_kind = _str_opt(ctx.body.get("refused_kind")) or ""
    reason = _str_opt(ctx.body.get("reason")) or "refused"
    return WorkLedgerChanges(
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Delivery of {refused_kind or 'frame'} refused ({reason})",
                details={"refused_kind": refused_kind, "reason": reason},
            ),
        )
    )


def _record_future_step_effect(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    """Shared handler for effects whose wire runtime belongs to Phase 4 Steps 4-8."""

    owner_step = FUTURE_STEP_EFFECT_OWNERS.get(ctx.effect, "later Phase 4 step")
    task_id = _resolve_task_id(ctx)
    return WorkLedgerChanges(
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Recorded {ctx.effect} ({ctx.kind}; full flow owned by {owner_step})",
                details={"owning_step": owner_step, "kind": ctx.kind},
            ),
        )
    )


LEDGER_EFFECT_HANDLERS: Mapping[str, EffectHandler] = {
    "fact_recorded": _handle_ledger_fact,
    "question_closed": _handle_question_closed,
    "question_open": _handle_question_open,
    "question_answered": _handle_question_answered,
    "delegated_resolved": _handle_delegated_resolved,
    "task_held": _handle_task_held,
    "task_stopped": _handle_task_stopped,
    "custody_confirmed": _handle_custody_confirmed,
    "custody_lost": _handle_custody_lost,
    "standin_holder": _handle_standin_holder,
    "standin_progress": _handle_standin_progress,
    "standin_returned": _handle_standin_returned,
    "steering_received": _handle_steering_received,
    "report_received": _handle_report_received,
    "access_wait_closed": _handle_access_wait_closed,
    "form_wait_open": _handle_wait_open_generic("form", "request_id"),
    "form_wait_closed": _handle_wait_closed_generic("form", "request_id"),
    "setup_wait_open": _handle_wait_open_generic("setup", "request_id"),
    "setup_wait_closed": _handle_wait_closed_generic("setup", "request_id"),
    "person_notified": _handle_person_notified,
    "send_refused": _handle_send_refused,
    # Steps 4-8-owned effects mapped explicitly to the shared event-recording handler.
    "access_wait_open": _record_future_step_effect,
    "hold_account": _record_future_step_effect,
    "coordination_wait_open": _record_future_step_effect,
    "coordination_wait_closed": _record_future_step_effect,
}


def verify_ledger_effect_registry_coverage() -> dict[str, str]:
    """Verify every kind in ``custom_messages.wire.kinds.KINDS`` has a valid registry entry."""

    coverage: dict[str, str] = {}
    missing: list[tuple[str, str]] = []
    for kind_name, spec in sorted(KINDS.items()):
        effect = spec.ledger
        if effect == LEDGER_EFFECT_NONE:
            coverage[kind_name] = LEDGER_EFFECT_NONE
            continue
        if effect not in LEDGER_EFFECT_HANDLERS:
            missing.append((kind_name, effect))
        else:
            coverage[kind_name] = effect
    if missing:
        raise RuntimeError(
            f"Unhandled KindSpec.ledger effects in work_ledger_effects: {missing!r}"
        )
    return coverage


def build_ledger_effect_changes(
    kind: str,
    body: Mapping[str, Any],
    *,
    event_id: str,
    task_id: Optional[str] = None,
    root_task_id: Optional[str] = None,
    person_ref: Optional[str] = None,
    now: Optional[str] = None,
) -> WorkLedgerChanges:
    """Build ``WorkLedgerChanges`` for any Protocol 1 kind via ``KINDS[kind].ledger``."""

    spec = KINDS.get(kind)
    if spec is None:
        raise ValueError(f"Unknown Protocol 1 message kind: {kind!r}")
    if spec.ledger == LEDGER_EFFECT_NONE:
        return WorkLedgerChanges()
    handler = LEDGER_EFFECT_HANDLERS.get(spec.ledger)
    if handler is None:
        raise RuntimeError(f"No ledger effect handler registered for {kind!r} ({spec.ledger!r})")
    ctx = LedgerEffectContext(
        kind=kind,
        effect=spec.ledger,
        body=body,
        event_id=event_id,
        task_id=task_id,
        root_task_id=root_task_id,
        person_ref=person_ref,
        now=now,
    )
    return handler(ctx)


__all__ = [
    "FUTURE_STEP_EFFECT_OWNERS",
    "LEDGER_EFFECT_HANDLERS",
    "LEDGER_EFFECT_NONE",
    "LedgerEffectContext",
    "build_ledger_effect_changes",
    "verify_ledger_effect_registry_coverage",
]
