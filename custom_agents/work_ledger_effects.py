"""Registry-driven WorkLedger effect applier across all 133 Protocol 1 message kinds (11A.7, A2, C10, C23, C24).

Every message kind in ``custom_messages.wire.kinds.KINDS`` declares a ``ledger`` effect.
This module maps every non-``"none"`` effect to a deterministic handler producing
``WorkLedgerChanges``:

- All 108 ``ledger="none"`` kinds return an empty ``WorkLedgerChanges()``.
- All 6 Step 3 production-wired effects (``fact_recorded``, ``question_closed``,
  ``question_open``, ``question_answered``, ``delegated_resolved``, ``report_received``)
  produce concrete label, wait, task-metadata, and event updates without ever emitting
  competing task closures (task closure belongs exclusively to TaskManager terminalization, C08).
- All Step 4–8-owned effects (``access_wait_open``, ``access_wait_closed``, ``form_wait_open``,
  ``form_wait_closed``, ``setup_wait_open``, ``setup_wait_closed``, ``steering_received``,
  ``standin_holder``, ``standin_progress``, ``standin_returned``, ``custody_confirmed``,
  ``custody_lost``, ``hold_account``, ``coordination_wait_open``, ``coordination_wait_closed``)
  and lifecycle-owned effects (``task_held``, ``task_stopped``, ``person_notified``,
  ``send_refused``) route through one shared event-recording handler that names its owning
  step (C10, C24) without executing out-of-scope behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from custom_messages.wire.kinds import KINDS
from storage.work_ledger_sql import (
    LABEL_KIND_ATTACHMENT,
    LABEL_KIND_QUESTION,
    LABEL_KIND_REPORT,
    LABEL_KIND_SUBTASK,
    WorkLedgerChanges,
    WorkLedgerEventAppend,
    WorkLedgerIntentUpdate,
    WorkLedgerLabelAllocation,
    WorkLedgerLabelStateUpdate,
    WorkLedgerTaskUpsert,
    WorkLedgerWaitClose,
    WorkLedgerWaitUpsert,
)

LEDGER_EFFECT_NONE = "none"

# Effects whose full wire runtime flows belong to later Phase 4 steps or admission/terminalization (C10, C24).
FUTURE_STEP_EFFECT_OWNERS: Mapping[str, str] = {
    "access_wait_closed": "Phase 4 Step 4",
    "setup_wait_open": "Phase 4 Step 4",
    "setup_wait_closed": "Phase 4 Step 4",
    "access_wait_open": "Phase 4 Step 5",
    "steering_received": "Phase 4 Step 5",
    "coordination_wait_open": "Phase 4 Step 8",
    "coordination_wait_closed": "Phase 4 Step 8",
}

LIFECYCLE_EVENT_ONLY_OWNERS: Mapping[str, str] = {
    "task_held": "task admission",
    "task_stopped": "task terminalization (C08)",
    "person_notified": "notification delivery",
    "send_refused": "outbox refusal",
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
    direction: str = "inbound"
    sender_agent_id: Optional[str] = None
    message_id: Optional[str] = None
    asking_custody_token: Optional[int] = None
    current_request_intent_version: Optional[int] = None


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
    """Apply all 10 ``ledger.fact`` schema variants without waking the model (11A.7, A2, C23)."""

    fact = ctx.body.get("fact")
    if not isinstance(fact, Mapping):
        return WorkLedgerChanges()
    fact_type = str(fact.get("type") or "").strip()
    fact_id = _str_opt(ctx.body.get("fact_id")) or ctx.event_id
    body_task_id = _str_opt(ctx.body.get("task_id"))
    task_id = _resolve_task_id(ctx)
    child_task_id = body_task_id if (body_task_id and body_task_id != task_id) else None

    task_upserts: list[WorkLedgerTaskUpsert] = []
    intent_updates: list[WorkLedgerIntentUpdate] = []
    label_updates: list[WorkLedgerLabelStateUpdate] = []
    wait_upserts: list[WorkLedgerWaitUpsert] = []
    wait_closes: list[WorkLedgerWaitClose] = []
    details: dict[str, Any] = {"fact_id": fact_id, "fact_type": fact_type}
    if child_task_id:
        details["child_task_id"] = child_task_id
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
        subtask_record_id = body_task_id or task_id
        if subtask_record_id:
            # C23 + F1: Metadata-only patch (state=None) with monotonic custody_token guard so a
            # late custody_confirmed never reopens a closed S label or overwrites a newer holder.
            # Keep child task_id as record_id while task_id scopes to the owning task when known.
            label_updates.append(
                WorkLedgerLabelStateUpdate(
                    task_id=task_id if (task_id and task_id != subtask_record_id) else None,
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id=subtask_record_id,
                    state=None,
                    metadata_patch={
                        "holder": holder,
                        "custody_token": token,
                        "custody_window": dict(window) if isinstance(window, Mapping) else None,
                    },
                    monotonic_int_field="custody_token",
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
            wait_meta: dict[str, Any] = {"by": by_agent, "target": dict(target), "level": level}
            if child_task_id:
                wait_meta["child_task_id"] = child_task_id
            wait_upserts.append(
                WorkLedgerWaitUpsert(
                    wait_id=f"access:{req_id}",
                    task_id=task_id,
                    wait_kind="access",
                    target_id=req_id,
                    state="open",
                    summary=summary[:300],
                    metadata=wait_meta,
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
        subtask_record_id = body_task_id or task_id
        if subtask_record_id and msg_id:
            late_item: dict[str, Any] = {
                "message_id": msg_id,
                "former_holder": former_holder,
                "kind": "task.result",
                "status": "pending",
                "adoptable": True,
            }
            if ctx.now:
                late_item["received_at"] = ctx.now
            list_patches: dict[str, tuple[Optional[str], tuple[Any, ...]]] = {
                "late_work": ("message_id", (late_item,)),
            }
            if former_holder:
                list_patches["former_holders"] = (None, (former_holder,))
            label_updates.append(
                WorkLedgerLabelStateUpdate(
                    task_id=task_id if (task_id and task_id != subtask_record_id) else None,
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id=subtask_record_id,
                    state=None,
                    list_merge_patches=list_patches,
                    list_merge_only_when_pending=frozenset({"late_work"}),
                    now=ctx.now,
                )
            )
    elif fact_type == "intent_changed":
        root_tid = _str_opt(fact.get("root_task_id")) or task_id
        version = int(fact.get("version") or 0)
        text = str(fact.get("text") or "").strip()[:2000]
        resolved_root = root_tid or resolved_root
        details.update({"root_task_id": root_tid, "version": version, "text": text})
        summary = f"Intent updated to v{version}"
        if root_tid:
            intent_updates.append(
                WorkLedgerIntentUpdate(
                    root_task_id=root_tid,
                    intent_version=version,
                    intent_text=text or None,
                    now=ctx.now,
                )
            )

    return WorkLedgerChanges(
        task_upserts=tuple(task_upserts),
        intent_updates=tuple(intent_updates),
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
    if ctx.direction == "outbound":
        # C26 + F6: Answerer / lead sending question.closed clears its own owed_question wait
        # and closes its inbound Q<n> label for that question.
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
                    wait_id=f"owed_question:{question_id}",
                    state=reason,
                    summary=f"Closed owed question ({reason})",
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
                    summary=f"Closed owed question ({reason})",
                    details={"question_id": question_id, "reason": reason, "direction": "outbound"},
                ),
            ),
        )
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
                details={"question_id": question_id, "reason": reason, "direction": "inbound"},
            ),
        ),
    )


def _handle_question_open(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    question_id = _str_opt(ctx.body.get("question_id")) or ""
    task_id = _resolve_task_id(ctx)
    raw_purpose = ctx.body.get("purpose")
    purpose = (
        _str_opt(raw_purpose.get("type"))
        if isinstance(raw_purpose, Mapping)
        else _str_opt(raw_purpose)
    ) or "input"
    wait_upserts: tuple[WorkLedgerWaitUpsert, ...] = ()
    if ctx.direction == "outbound":
        # C26: Asker sending task.question opens a 'question' wait in its own WorkLedger.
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
                    summary=f"Asked question ({purpose})",
                    details={"question_id": question_id, "purpose": purpose, "direction": "outbound"},
                ),
            ),
        )
    # C26 + C31 + F6: Receiver getting an inbound task.question records an 'owed_question' wait,
    # allocates an inbound Q<n> label (direction='inbound') so the lead can answer by short label,
    # and stores child_task_id from the wire body so finishing/cancelling that subtask automatically
    # closes both the owed wait and its Q<n> label.
    child_task_id = _str_opt(ctx.body.get("task_id"))
    label_allocations: tuple[WorkLedgerLabelAllocation, ...] = ()
    if task_id and question_id:
        wait_meta: dict[str, Any] = {"purpose": purpose}
        label_meta: dict[str, Any] = {"direction": "inbound", "purpose": purpose}
        if child_task_id:
            wait_meta["child_task_id"] = child_task_id
            label_meta["child_task_id"] = child_task_id
        if isinstance(raw_purpose, Mapping):
            label_meta["purpose_payload"] = dict(raw_purpose)
        can_answer = _str_opt(ctx.body.get("can_answer"))
        if can_answer:
            label_meta["can_answer"] = can_answer
        deadline = _str_opt(ctx.body.get("deadline"))
        if deadline:
            label_meta["deadline"] = deadline
            wait_meta["deadline"] = deadline
        raw_assumption = ctx.body.get("assumption")
        if isinstance(raw_assumption, Mapping):
            label_meta["assumption"] = dict(raw_assumption)
        if ctx.sender_agent_id:
            label_meta["sender_agent_id"] = ctx.sender_agent_id
        if isinstance(ctx.asking_custody_token, int) and not isinstance(ctx.asking_custody_token, bool) and ctx.asking_custody_token >= 1:
            label_meta["asking_custody_token"] = int(ctx.asking_custody_token)
        raw_q = ctx.body.get("question")
        q_text = ""
        if isinstance(raw_q, Mapping):
            q_text = str(raw_q.get("text") or raw_q.get("summary") or "").strip()
        elif isinstance(raw_q, str):
            q_text = raw_q.strip()
        if not q_text:
            q_text = str(ctx.body.get("text") or "").strip()
        if q_text:
            label_meta["text"] = q_text
        label_summary = (q_text or f"Worker question ({purpose})")[:200]
        label_allocations = (
            WorkLedgerLabelAllocation(
                task_id=task_id,
                label_kind=LABEL_KIND_QUESTION,
                record_id=question_id,
                idempotency_key=f"inbound_question:{question_id}",
                summary=label_summary,
                metadata=label_meta,
                now=ctx.now,
            ),
        )
        wait_upserts = (
            WorkLedgerWaitUpsert(
                wait_id=f"owed_question:{question_id}",
                task_id=task_id,
                wait_kind="owed_question",
                target_id=question_id,
                state="open",
                summary=f"Answer owed for question ({purpose})",
                metadata=wait_meta,
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        label_allocations=label_allocations,
        wait_upserts=wait_upserts,
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Question received ({purpose})",
                details={"question_id": question_id, "purpose": purpose, "direction": "inbound"},
            ),
        ),
    )


def _attachment_label_allocations(
    *,
    task_id: Optional[str],
    raw_items: Any,
    now: Optional[str],
    source: str,
) -> tuple[WorkLedgerLabelAllocation, ...]:
    """Allocate idempotent ``A<n>`` labels for inbound wire attachments/artifacts (A2)."""

    if not task_id or not isinstance(raw_items, list):
        return ()
    allocs: list[WorkLedgerLabelAllocation] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        aid = _str_opt(item.get("attachment_id"))
        if not aid:
            continue
        raw_blob = item.get("blob")
        blob: Mapping[str, Any] = raw_blob if isinstance(raw_blob, Mapping) else {}
        name = _str_opt(blob.get("name")) or aid
        allocs.append(
            WorkLedgerLabelAllocation(
                task_id=task_id,
                label_kind=LABEL_KIND_ATTACHMENT,
                record_id=aid,
                idempotency_key=f"attach:{aid}",
                state="open",
                summary=name[:200],
                metadata={
                    "filename": name,
                    "kind": _str_opt(item.get("kind")) or "other",
                    "content_type": _str_opt(blob.get("media_type")) or "",
                    "source": source,
                    "wire_attachment": dict(item),
                },
                reopen_if_closed=True,
                now=now,
            )
        )
    return tuple(allocs)


def _bounded_question_answer_patch(body: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """Build a bounded, redacted metadata patch for an answered Q<n> label.

    Stores explicit text/decision in ``answer_text`` and preserves ``selected_choice_ids``
    separately so downstream readers resolve choice IDs against the stored question's
    choice labels instead of leaking raw opaque IDs.
    """

    from ua_kernel.redaction import redact_text

    patch: dict[str, Any] = {}
    raw_text = _str_opt(body.get("text")) or _str_opt(body.get("decision"))
    if raw_text:
        cleaned = " ".join(redact_text(raw_text).split())
        if cleaned:
            patch["answer_text"] = cleaned[:240]
    raw_choices = body.get("selected_choice_ids")
    if isinstance(raw_choices, list):
        choice_ids = [str(c).strip() for c in raw_choices if str(c or "").strip()][:20]
        if choice_ids:
            patch["selected_choice_ids"] = choice_ids
    return patch or None


def _handle_question_answered(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    question_id = _str_opt(ctx.body.get("question_id")) or ""
    task_id = _resolve_task_id(ctx)
    answer_patch = _bounded_question_answer_patch(ctx.body)
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    wait_closes: tuple[WorkLedgerWaitClose, ...] = ()
    if ctx.direction == "outbound":
        # Answerer sending task.answer closes its own 'owed_question' wait and inbound Q<n> label.
        if question_id:
            label_updates = (
                WorkLedgerLabelStateUpdate(
                    task_id=task_id,
                    label_kind=LABEL_KIND_QUESTION,
                    record_id=question_id,
                    state="answered",
                    metadata_patch=answer_patch,
                    now=ctx.now,
                ),
            )
            wait_closes = (
                WorkLedgerWaitClose(
                    wait_id=f"owed_question:{question_id}",
                    state="answered",
                    summary="Sent answer to question",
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
                    summary="Sent answer to question",
                    details={"question_id": question_id, "direction": "outbound"},
                ),
            ),
        )
    if question_id:
        label_updates = (
            WorkLedgerLabelStateUpdate(
                task_id=task_id,
                label_kind=LABEL_KIND_QUESTION,
                record_id=question_id,
                state="answered",
                metadata_patch=answer_patch,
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
    attachment_allocs = _attachment_label_allocations(
        task_id=task_id,
        raw_items=ctx.body.get("attachments"),
        now=ctx.now,
        source="task_answer",
    )
    return WorkLedgerChanges(
        label_allocations=attachment_allocs,
        label_updates=label_updates,
        wait_closes=wait_closes,
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary="Question answered",
                details={"question_id": question_id, "direction": "inbound"},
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
    raw_result_iv = ctx.body.get("intent_version")
    result_intent_version = (
        int(raw_result_iv)
        if isinstance(raw_result_iv, int)
        and not isinstance(raw_result_iv, bool)
        and raw_result_iv >= 0
        else None
    )
    steering_seen = _str_opt(ctx.body.get("steering_seen"))
    current_req_iv = (
        int(ctx.current_request_intent_version)
        if isinstance(ctx.current_request_intent_version, int)
        and not isinstance(ctx.current_request_intent_version, bool)
        and ctx.current_request_intent_version >= 0
        else None
    )
    is_stale_intent = bool(
        result_intent_version is not None
        and current_req_iv is not None
        and result_intent_version < current_req_iv
    )
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    wait_closes: tuple[WorkLedgerWaitClose, ...] = ()
    if child_task_id:
        metadata_patch: dict[str, Any] = {
            "outcome_state": outcome_state,
            "standin_state": "resolved",
        }
        if ctx.message_id:
            metadata_patch["result_message_id"] = ctx.message_id
        if result_intent_version is not None:
            metadata_patch["result_intent_version"] = result_intent_version
        if steering_seen is not None:
            metadata_patch["steering_seen"] = steering_seen
        if is_stale_intent:
            metadata_patch["stale_intent"] = True
            metadata_patch["request_intent_version"] = current_req_iv
        raw_answer = outcome.get("answer")
        if isinstance(raw_answer, Mapping):
            metadata_patch["result_answer"] = dict(raw_answer)
        raw_artifacts = outcome.get("artifacts")
        if isinstance(raw_artifacts, list):
            artifacts_list = [dict(item) for item in raw_artifacts if isinstance(item, Mapping)]
            if artifacts_list:
                metadata_patch["result_artifacts"] = artifacts_list
        raw_missing = _str_opt(outcome.get("missing"))
        if raw_missing:
            metadata_patch["result_missing"] = raw_missing
        raw_checks = ctx.body.get("completion_checks")
        if isinstance(raw_checks, list):
            checks_list = [dict(item) for item in raw_checks if isinstance(item, Mapping)]
            if checks_list:
                metadata_patch["completion_check_outcomes"] = checks_list
        label_updates = (
            WorkLedgerLabelStateUpdate(
                task_id=parent_task_id,
                label_kind=LABEL_KIND_SUBTASK,
                record_id=child_task_id,
                state=label_state,
                metadata_patch=metadata_patch,
                now=ctx.now,
            ),
        )
        # C31: Close any open owed_question waits from this finished delegated child so the
        # lead's Your Work digest stops prompting for answers to a subtask that already ended.
        wait_closes = (
            WorkLedgerWaitClose(
                wait_id=None,
                wait_kind="owed_question",
                child_task_id=child_task_id,
                state=label_state,
                summary=f"Subtask finished ({outcome_state})",
                metadata_patch={"outcome_state": outcome_state},
                now=ctx.now,
            ),
        )
    artifact_allocs = _attachment_label_allocations(
        task_id=parent_task_id,
        raw_items=outcome.get("artifacts"),
        now=ctx.now,
        source=f"subtask:{child_task_id}" if child_task_id else "subtask",
    )
    event_details: dict[str, Any] = {"child_task_id": child_task_id, "outcome_state": outcome_state}
    if result_intent_version is not None:
        event_details["result_intent_version"] = result_intent_version
    if steering_seen is not None:
        event_details["steering_seen"] = steering_seen
    event_summary = f"Delegated task finished ({outcome_state})"
    if is_stale_intent:
        event_details["stale_intent"] = True
        event_details["request_intent_version"] = current_req_iv
        event_summary = (
            f"Delegated task finished ({outcome_state}) "
            f"[STALE INTENT v{result_intent_version} < current v{current_req_iv}]"
        )
    return WorkLedgerChanges(
        label_allocations=artifact_allocs,
        label_updates=label_updates,
        wait_closes=wait_closes,
        events=(
            _event(
                ctx,
                task_id=parent_task_id or child_task_id,
                summary=event_summary,
                details=event_details,
            ),
        ),
    )


def _handle_report_received(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    task_id = _resolve_task_id(ctx)
    report_id = _str_opt(ctx.body.get("report_id")) or ctx.event_id
    raw_kind = ctx.body.get("kind")
    report_kind = (
        _str_opt(raw_kind.get("type")) if isinstance(raw_kind, Mapping) else _str_opt(raw_kind)
    ) or "report"
    report_summary = _str_opt(ctx.body.get("summary")) or f"Report ({report_kind})"
    allocations: tuple[WorkLedgerLabelAllocation, ...] = ()
    if task_id:
        allocations = (
            WorkLedgerLabelAllocation(
                task_id=task_id,
                label_kind=LABEL_KIND_REPORT,
                record_id=report_id,
                idempotency_key=f"report:{report_id}",
                state="open",
                summary=report_summary[:200],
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


def _handle_standin_holder(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    """Update requester stand-in holder and liveness on ``task.claimed`` (11A.10, C18).

    ``TaskClaimedBody`` carries ``claim_id``, ``task_id``, ``parent_task_id``, and ``recovered``;
    the claiming worker identity comes from ``ctx.sender_agent_id`` (verified frame issuer).
    Authoritative ``custody_token`` advancement arrives via ``ledger.fact(custody_confirmed)``.
    """

    child_task_id = _str_opt(ctx.body.get("task_id")) or ""
    parent_task_id = ctx.task_id if (ctx.task_id and ctx.task_id != child_task_id) else None
    holder = ctx.sender_agent_id or _str_opt(ctx.body.get("holder")) or ""
    claim_id = _str_opt(ctx.body.get("claim_id")) or ""
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    if child_task_id and holder:
        patch: dict[str, Any] = {
            "holder": holder,
            "standin_state": "active",
            "unreachable_since": None,
        }
        if ctx.now:
            patch["last_heard_at"] = ctx.now
        if claim_id:
            patch["last_claim_id"] = claim_id
        label_updates = (
            WorkLedgerLabelStateUpdate(
                task_id=parent_task_id,
                label_kind=LABEL_KIND_SUBTASK,
                record_id=child_task_id,
                state=None,
                metadata_patch=patch,
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        label_updates=label_updates,
        events=(
            _event(
                ctx,
                task_id=parent_task_id or child_task_id,
                summary=f"Subtask claimed by {holder or 'worker'}",
                details={"child_task_id": child_task_id, "holder": holder, "claim_id": claim_id},
            ),
        ),
    )


def _handle_standin_progress(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    """Update requester stand-in progress monotonically on ``task.progress`` (11A.10)."""

    child_task_id = _str_opt(ctx.body.get("task_id")) or ""
    parent_task_id = ctx.task_id if (ctx.task_id and ctx.task_id != child_task_id) else None
    status_text = _str_opt(ctx.body.get("status")) or ""
    prog_state = _str_opt(ctx.body.get("state")) or "working"
    raw_seq = ctx.body.get("sequence")
    seq = int(raw_seq) if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq >= 1 else 1
    raw_tok = ctx.body.get("custody_token")
    token = int(raw_tok) if isinstance(raw_tok, int) and not isinstance(raw_tok, bool) and raw_tok >= 1 else 1
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    if child_task_id:
        patch: dict[str, Any] = {
            "custody_token": token,
            "progress_sequence": seq,
            "last_progress_status": status_text[:500],
            "last_progress_state": prog_state,
            "standin_state": "active",
            "unreachable_since": None,
        }
        if ctx.now:
            patch["last_heard_at"] = ctx.now
        if ctx.sender_agent_id:
            patch["holder"] = ctx.sender_agent_id
        raw_cp = ctx.body.get("checkpoint")
        if isinstance(raw_cp, Mapping):
            patch["checkpoint_ref"] = dict(raw_cp)
        raw_asm = ctx.body.get("assumptions")
        if isinstance(raw_asm, list):
            patch["assumptions"] = [dict(a) for a in raw_asm if isinstance(a, Mapping)][:20]
        raw_held = ctx.body.get("held_actions")
        if isinstance(raw_held, list):
            patch["held_actions"] = [dict(h) for h in raw_held if isinstance(h, Mapping)][:50]
        expected_finish = _str_opt(ctx.body.get("expected_finish"))
        if expected_finish:
            patch["expected_finish"] = expected_finish
        steering_seen = _str_opt(ctx.body.get("steering_seen"))
        if steering_seen:
            patch["steering_seen"] = steering_seen
        label_updates = (
            WorkLedgerLabelStateUpdate(
                task_id=parent_task_id,
                label_kind=LABEL_KIND_SUBTASK,
                record_id=child_task_id,
                state=None,
                metadata_patch=patch,
                monotonic_tuple_fields=("custody_token", "progress_sequence"),
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        label_updates=label_updates,
        events=(
            _event(
                ctx,
                task_id=parent_task_id or child_task_id,
                summary=f"Progress ({prog_state}): {status_text or 'updated'}"[:500],
                details={
                    "child_task_id": child_task_id,
                    "sequence": seq,
                    "custody_token": token,
                    "state": prog_state,
                },
            ),
        ),
    )


def _handle_standin_returned(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    """Update requester stand-in when a worker hands back a subtask (``task.handback``, 11A.10)."""

    child_task_id = _str_opt(ctx.body.get("task_id")) or ""
    parent_task_id = ctx.task_id if (ctx.task_id and ctx.task_id != child_task_id) else None
    reason = _str_opt(ctx.body.get("reason")) or "handed_back"
    handback_id = _str_opt(ctx.body.get("handback_id")) or ""
    former = ctx.sender_agent_id or ""
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    if child_task_id:
        patch: dict[str, Any] = {
            "holder": None,
            "standin_state": "quiet",
            "unreachable_since": None,
            "last_handback_reason": reason,
        }
        if handback_id:
            patch["last_handback_id"] = handback_id
        if ctx.now:
            patch["last_heard_at"] = ctx.now
        list_patches: Optional[dict[str, tuple[Optional[str], tuple[Any, ...]]]] = (
            {"former_holders": (None, (former,))} if former else None
        )
        label_updates = (
            WorkLedgerLabelStateUpdate(
                task_id=parent_task_id,
                label_kind=LABEL_KIND_SUBTASK,
                record_id=child_task_id,
                state=None,
                metadata_patch=patch,
                list_merge_patches=list_patches,
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        label_updates=label_updates,
        events=(
            _event(
                ctx,
                task_id=parent_task_id or child_task_id,
                summary=f"Subtask handed back by {former or 'holder'} ({reason})",
                details={
                    "child_task_id": child_task_id,
                    "former_holder": former,
                    "reason": reason,
                    "handback_id": handback_id,
                },
            ),
        ),
    )


def _handle_custody_confirmed_effect(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    """Record confirmed custody window/token in holder's WorkLedger (``custody.confirmed``, 11A.14)."""

    task_id = _resolve_task_id(ctx)
    token = ctx.body.get("custody_token")
    seq = ctx.body.get("sequence")
    reason = _str_opt(ctx.body.get("reason")) or "claimed"
    window = ctx.body.get("custody_window")
    details: dict[str, Any] = {
        "custody_token": token,
        "sequence": seq,
        "reason": reason,
    }
    if isinstance(window, Mapping):
        details["custody_window"] = dict(window)
    return WorkLedgerChanges(
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Custody confirmed ({reason}, token {token})",
                details=details,
            ),
        )
    )


def _handle_custody_lost_effect(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    """Record custody move/loss event in former holder's WorkLedger (``custody.moved``, 11A.10)."""

    task_id = _resolve_task_id(ctx)
    token = ctx.body.get("custody_token")
    seq = ctx.body.get("sequence")
    reason = _str_opt(ctx.body.get("reason")) or "reassigned"
    return WorkLedgerChanges(
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Custody moved away ({reason}, token {token})",
                details={"custody_token": token, "sequence": seq, "reason": reason},
            ),
        )
    )


def _handle_hold_account_effect(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    """Update requester stand-in with worker's ``task.account`` checkpoint, assumptions, and held actions."""

    child_task_id = _str_opt(ctx.body.get("task_id")) or ""
    parent_task_id = ctx.task_id if (ctx.task_id and ctx.task_id != child_task_id) else None
    raw_stage = ctx.body.get("stage")
    stage: Mapping[str, Any] = raw_stage if isinstance(raw_stage, Mapping) else {}
    stage_type = _str_opt(stage.get("type")) or "immediate"
    label_updates: tuple[WorkLedgerLabelStateUpdate, ...] = ()
    if child_task_id:
        patch: dict[str, Any] = {
            "standin_state": "active",
            "unreachable_since": None,
            "last_account_stage": stage_type,
        }
        if ctx.now:
            patch["last_heard_at"] = ctx.now
        if stage_type == "immediate":
            step = _str_opt(stage.get("current_step"))
            if step:
                patch["last_progress_status"] = step
            raw_cp = stage.get("checkpoint")
            if isinstance(raw_cp, Mapping):
                patch["checkpoint_ref"] = dict(raw_cp)
            raw_asm = stage.get("assumptions")
            if isinstance(raw_asm, list):
                patch["assumptions"] = [dict(a) for a in raw_asm if isinstance(a, Mapping)][:20]
            raw_held = stage.get("held_actions")
            if isinstance(raw_held, list):
                patch["held_actions"] = [dict(h) for h in raw_held if isinstance(h, Mapping)][:50]
        else:
            note = _str_opt(stage.get("note"))
            if note:
                patch["last_progress_status"] = note[:500]
        label_updates = (
            WorkLedgerLabelStateUpdate(
                task_id=parent_task_id,
                label_kind=LABEL_KIND_SUBTASK,
                record_id=child_task_id,
                state=None,
                metadata_patch=patch,
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        label_updates=label_updates,
        events=(
            _event(
                ctx,
                task_id=parent_task_id or child_task_id,
                summary=f"Worker steering account received ({stage_type})",
                details={"child_task_id": child_task_id, "stage_type": stage_type},
            ),
        ),
    )


def _handle_form_wait_open(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    """Track an open credential form wait (or display-only ``other_request_form`` wait; 11A.12, CG-3)."""

    task_id = _resolve_task_id(ctx, "root_task_id", "task_id")
    form_id = _str_opt(ctx.body.get("form_id")) or _str_opt(ctx.body.get("credential_request_id")) or ""
    cred_key = _str_opt(ctx.body.get("credential_key")) or ""
    service_name = _str_opt(ctx.body.get("service_name")) or ""
    wait_kind = (
        "other_request_form"
        if _str_opt(ctx.body.get("wait_kind")) == "other_request_form"
        else "credential_form"
    )
    deadline = _str_opt(ctx.body.get("deadline_at")) or _str_opt(ctx.body.get("expires_at"))
    wait_upserts: tuple[WorkLedgerWaitUpsert, ...] = ()
    if task_id and form_id:
        meta: dict[str, Any] = {
            "form_id": form_id,
            "credential_key": cred_key,
            "service_name": service_name,
        }
        if wait_kind == "other_request_form":
            meta["display_only"] = True
            primary_form_id = _str_opt(ctx.body.get("primary_form_id"))
            primary_task_id = _str_opt(ctx.body.get("primary_task_id"))
            if primary_form_id:
                meta["primary_form_id"] = primary_form_id
            if primary_task_id:
                meta["primary_task_id"] = primary_task_id
        dedupe_key = _str_opt(ctx.body.get("dedupe_key"))
        if dedupe_key:
            meta["dedupe_key"] = dedupe_key
        summary = (
            f"Waiting on another request's open credential form for {cred_key or 'account'}"
            if wait_kind == "other_request_form"
            else f"Waiting on credential form for {cred_key or 'account'}"
        )
        wait_upserts = (
            WorkLedgerWaitUpsert(
                wait_id=f"credential_form:{form_id}",
                task_id=task_id,
                wait_kind=wait_kind,
                target_id=form_id,
                state="open",
                deadline_at=deadline,
                summary=summary[:300],
                metadata=meta,
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        wait_upserts=wait_upserts,
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Opened {wait_kind} wait for {cred_key or form_id or 'credential form'}",
                details={
                    "form_id": form_id,
                    "credential_key": cred_key,
                    "wait_kind": wait_kind,
                },
            ),
        ),
    )


def _handle_form_wait_closed(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    """Close an open ``credential_form`` or ``other_request_form`` wait when its result arrives."""

    task_id = _resolve_task_id(ctx, "root_task_id", "task_id")
    form_id = _str_opt(ctx.body.get("form_id")) or _str_opt(ctx.body.get("credential_request_id")) or ""
    status = _str_opt(ctx.body.get("status")) or "resolved"
    wait_closes: tuple[WorkLedgerWaitClose, ...] = ()
    if form_id:
        wait_closes = (
            WorkLedgerWaitClose(
                wait_id=f"credential_form:{form_id}",
                state=status,
                summary=f"Credential form {form_id} finished ({status})"[:300],
                metadata_patch={"status": status},
                now=ctx.now,
            ),
        )
    return WorkLedgerChanges(
        wait_closes=wait_closes,
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Credential form result received ({status})",
                details={"form_id": form_id, "status": status},
            ),
        ),
    )


def _record_event_only_effect(ctx: LedgerEffectContext) -> WorkLedgerChanges:
    """Shared event-only handler for Step 4–8 and lifecycle-owned effects (C08, C10, C24)."""

    owner_step = (
        FUTURE_STEP_EFFECT_OWNERS.get(ctx.effect)
        or LIFECYCLE_EVENT_ONLY_OWNERS.get(ctx.effect)
        or "later Phase 4 step"
    )
    task_id = _resolve_task_id(ctx)
    return WorkLedgerChanges(
        events=(
            _event(
                ctx,
                task_id=task_id,
                summary=f"Recorded {ctx.effect} ({ctx.kind}; owned by {owner_step})",
                details={"owning_step": owner_step, "kind": ctx.kind},
            ),
        )
    )


LEDGER_EFFECT_HANDLERS: Mapping[str, EffectHandler] = {
    # Step 3 production-wired concrete handlers
    "fact_recorded": _handle_ledger_fact,
    "question_closed": _handle_question_closed,
    "question_open": _handle_question_open,
    "question_answered": _handle_question_answered,
    "delegated_resolved": _handle_delegated_resolved,
    "report_received": _handle_report_received,
    # Lifecycle-owned effects (task state owned by admission/terminalization per C08)
    "task_held": _record_event_only_effect,
    "task_stopped": _record_event_only_effect,
    "person_notified": _record_event_only_effect,
    "send_refused": _record_event_only_effect,
    # Step 6 production-wired concrete handlers (11A.10, 11A.14)
    "standin_holder": _handle_standin_holder,
    "standin_progress": _handle_standin_progress,
    "standin_returned": _handle_standin_returned,
    "custody_confirmed": _handle_custody_confirmed_effect,
    "custody_lost": _handle_custody_lost_effect,
    "hold_account": _handle_hold_account_effect,
    # Step 8 production-wired account setup / credential form wait handlers (11A.12, CG-3)
    "form_wait_open": _handle_form_wait_open,
    "form_wait_closed": _handle_form_wait_closed,
    # Step 4-8-owned effects mapped to shared event-only handler naming owning step (C10, C24)
    "access_wait_closed": _record_event_only_effect,
    "setup_wait_open": _record_event_only_effect,
    "setup_wait_closed": _record_event_only_effect,
    "access_wait_open": _record_event_only_effect,
    "steering_received": _record_event_only_effect,
    "coordination_wait_open": _record_event_only_effect,
    "coordination_wait_closed": _record_event_only_effect,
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
    direction: str = "inbound",
    sender_agent_id: Optional[str] = None,
    message_id: Optional[str] = None,
    asking_custody_token: Optional[int] = None,
    current_request_intent_version: Optional[int] = None,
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
        direction=direction,
        sender_agent_id=sender_agent_id,
        message_id=message_id,
        asking_custody_token=asking_custody_token,
        current_request_intent_version=current_request_intent_version,
    )
    return handler(ctx)


__all__ = [
    "FUTURE_STEP_EFFECT_OWNERS",
    "LEDGER_EFFECT_HANDLERS",
    "LEDGER_EFFECT_NONE",
    "LIFECYCLE_EVENT_ONLY_OWNERS",
    "LedgerEffectContext",
    "build_ledger_effect_changes",
    "verify_ledger_effect_registry_coverage",
]
