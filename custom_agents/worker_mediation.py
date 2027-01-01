"""Worker mediation across all 12 worker need purposes in 11A.3 (Phase 4 Step 4 A1).

Centralizes:
- Typed builders for worker ``task.question`` (``input``, ``setup``, ``scope``,
  ``budget``, ``coordination``, ``help``, ``outside_help``) and ``task.report``
  (``for_person=True``, ``kind="notice"``).
- Strict content-fenced rendering of every typed worker-need field for the lead
  (A2), enriched with current request intent, deadline/budget, and sibling
  subtask state from ``WorkLedger``.
- Durable 1-turn question relay links (``relays_question_id`` -> ``person_route``,
  fixing A1) with pre-turn code-only ``task.answer`` forwarding to the subtask's
  current custody holder (0 extra lead turns, C06) and ``question.closed``
  propagation.
- Coordination mediation: immediate answer-by-reference from a completed sibling
  subtask or durable dependency wait-linking to subtask ``S<n>`` delivering its
  result automatically on arrival.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Optional, Sequence

from custom_agents.verified_sender import (
    render_fenced_message_content,
    sanitize_single_line_metadata,
)
from custom_messages.wire.frame import body_model
from id_generation import new_id

_LOGGER = logging.getLogger(__name__)

# Raw worker credential/signup direct-form request ID prefixes that retain Phase 3
# immediate DELEGATE_CREDENTIAL_REQUEST_REFUSAL (workers cannot open forms directly).
DIRECT_WORKER_SETUP_REFUSAL_PREFIXES = ("cred_req_", "signup_req_")
RELAY_QUESTION_WAIT_KIND = "relay_question"
COORDINATION_WAIT_KIND = "coordination_subtask"


def relay_wait_id(lead_question_id: str) -> str:
    return f"relay_question:{str(lead_question_id).strip()}"


def coordination_wait_id(worker_question_id: str) -> str:
    return f"coordination_wait:{str(worker_question_id).strip()}"


@dataclass(frozen=True)
class SubtaskHolderResolution:
    """Resolved live holder for a delegated subtask at answer/close send time (C06, F2)."""

    status: Literal["claimed", "unclaimed", "terminal", "unknown"]
    holder_agent_id: Optional[str] = None
    reason: str = ""
    custody_token: Optional[int] = None


def _asking_run_from_question_meta(
    q_meta: Mapping[str, Any],
    *,
    fallback_holder: Optional[SubtaskHolderResolution] = None,
) -> tuple[Optional[str], Optional[int]]:
    """Extract ``(asking_holder_agent_id, asking_custody_token)`` recorded when the worker asked (C48).

    Prefers the ``sender_agent_id`` and ``asking_custody_token`` recorded on the inbound
    ``Q<n>`` label at question receipt. Never adopts a newer re-claimed holder's agent id or
    custody token when the question metadata already identifies a different asking agent.
    """

    asking_holder = str(q_meta.get("sender_agent_id") or "").strip() or None
    raw_token = q_meta.get("asking_custody_token")
    asking_token: Optional[int] = (
        int(raw_token)
        if isinstance(raw_token, int) and not isinstance(raw_token, bool) and raw_token >= 1
        else None
    )
    if asking_holder is None and fallback_holder is not None and fallback_holder.holder_agent_id:
        asking_holder = fallback_holder.holder_agent_id
    if (
        asking_token is None
        and fallback_holder is not None
        and fallback_holder.custody_token is not None
        and (asking_holder is None or fallback_holder.holder_agent_id == asking_holder)
    ):
        asking_token = fallback_holder.custody_token
    return asking_holder, asking_token


def _is_same_asking_run(meta: Mapping[str, Any], holder: SubtaskHolderResolution) -> bool:
    """True when ``holder`` matches the exact custody run (agent + custody_token) that asked the question (F2)."""

    asking_holder = str(meta.get("asking_holder_agent_id") or "").strip() or None
    raw_asking_token = meta.get("asking_custody_token")
    asking_token: Optional[int] = (
        int(raw_asking_token)
        if isinstance(raw_asking_token, int) and not isinstance(raw_asking_token, bool) and raw_asking_token >= 1
        else None
    )
    if asking_token is not None:
        if holder.custody_token is None or int(holder.custody_token) != asking_token:
            return False
    if asking_holder is not None and holder.holder_agent_id != asking_holder:
        return False
    return True


def _bridge_thread_store(bridge: Any) -> Any:
    """Resolve the real ``ThreadRecordStore`` via ``bridge._thread_record_store()`` (C15)."""

    if bridge is None:
        return None
    getter = getattr(bridge, "_thread_record_store", None)
    if callable(getter):
        try:
            store = getter()
            if store is not None:
                return store
        except Exception as exc:
            _LOGGER.warning(
                "Bridge _thread_record_store() failed during worker mediation. "
                "event=worker_mediation_thread_store_failed agent_id=%s error=%s",
                getattr(bridge, "agent_id", None),
                exc,
            )
    return getattr(bridge, "thread_store", None)


def resolve_current_subtask_holder(
    *,
    team_id: str,
    subtask_id: str,
    root_task_id: Optional[str] = None,
    fallback_agent_id: Optional[str] = None,
    custody_repo: Any = None,
    thread_store: Any = None,
) -> SubtaskHolderResolution:
    """Resolve the subtask's live custody holder at send time, never trusting a frozen agent_id (C06, C15)."""

    from storage.team_custody_fsm import (
        STATE_CLAIMED,
        STATE_HANDED_BACK,
        STATE_QUEUED,
        TERMINAL_CUSTODY_STATES,
    )

    _ = fallback_agent_id  # Intentionally never returned (C15): only live custody or thread delegation_holder counts.

    if custody_repo is not None and subtask_id:
        try:
            row = custody_repo.get(team_id, subtask_id)
        except Exception as exc:
            _LOGGER.warning(
                "Custody lookup failed while resolving subtask holder; checking thread store. "
                "event=worker_mediation_custody_lookup_failed team=%s subtask_id=%s root_task_id=%s error=%s",
                team_id,
                subtask_id,
                root_task_id or "-",
                exc,
            )
            row = None
        if row is not None:
            if row.state == STATE_CLAIMED and row.holder_agent_id:
                row_tok = getattr(row, "custody_token", None)
                live_tok = row_tok if isinstance(row_tok, int) and not isinstance(row_tok, bool) and row_tok >= 1 else None
                return SubtaskHolderResolution(
                    status="claimed",
                    holder_agent_id=str(row.holder_agent_id),
                    custody_token=live_tok,
                )
            if row.state in {STATE_QUEUED, STATE_HANDED_BACK}:
                return SubtaskHolderResolution(status="unclaimed", reason=f"custody_state={row.state}")
            if row.state in TERMINAL_CUSTODY_STATES:
                return SubtaskHolderResolution(status="terminal", reason=f"custody_state={row.state}")

    if thread_store is not None and root_task_id and subtask_id:
        try:
            rec = thread_store.get(root_task_id)
            holder = rec.delegation_holder(subtask_id) if rec is not None else None
            if holder:
                return SubtaskHolderResolution(status="claimed", holder_agent_id=str(holder))
        except Exception as exc:
            _LOGGER.warning(
                "ThreadRecordStore lookup failed while resolving subtask holder. "
                "event=worker_mediation_thread_holder_lookup_failed team=%s subtask_id=%s root_task_id=%s error=%s",
                team_id,
                subtask_id,
                root_task_id,
                exc,
            )

    _LOGGER.warning(
        "No live custody or thread-store holder found for delegated subtask; refusing frozen fallback. "
        "event=worker_mediation_holder_unknown team=%s subtask_id=%s root_task_id=%s",
        team_id,
        subtask_id,
        root_task_id or "-",
    )
    return SubtaskHolderResolution(status="unknown", reason="no_live_holder_found")


def _question_label_update_from_answer(
    *,
    task_id: str,
    question_id: str,
    state: str,
    payload: Optional[Mapping[str, Any]],
    now: str,
) -> Any:
    """Build a WorkLedgerLabelStateUpdate for a resolved/answered Q<n> label preserving bounded answer metadata."""

    from custom_agents.work_ledger import LABEL_KIND_QUESTION, WorkLedgerLabelStateUpdate
    from custom_agents.work_ledger_effects import _bounded_question_answer_patch

    metadata_patch = (
        _bounded_question_answer_patch(payload)
        if state == "answered" and isinstance(payload, Mapping)
        else None
    )
    return WorkLedgerLabelStateUpdate(
        task_id=task_id,
        label_kind=LABEL_KIND_QUESTION,
        record_id=question_id,
        state=state,
        metadata_patch=metadata_patch,
        now=now,
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

WORKER_NEED_QUESTION_PURPOSES = frozenset(
    {
        "input",
        "setup",
        "scope",
        "budget",
        "coordination",
        "help",
        "outside_help",
    }
)


def is_direct_worker_credential_request_id(question_id: str) -> bool:
    """True only for raw worker SecureCredentialCollectionRequest/SignupAutomationRequest IDs."""

    cleaned = str(question_id or "").strip()
    return cleaned.startswith(DIRECT_WORKER_SETUP_REFUSAL_PREFIXES)


def build_worker_need_question_body(
    *,
    question_id: str,
    task_id: str,
    text: str,
    purpose: Mapping[str, Any],
    can_answer: str = "lead",
    sequence: int = 1,
    relays_question_id: Optional[str] = None,
    delivery_ref: Optional[str] = None,
    conversation_id: Optional[str] = None,
    deadline: Optional[str] = None,
    assumption: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build and schema-validate a Protocol 1 ``task.question`` body for any worker need."""

    body: dict[str, Any] = {
        "question_id": str(question_id).strip(),
        "task_id": str(task_id).strip(),
        "sequence": max(1, int(sequence)),
        "text": str(text).strip(),
        "can_answer": "person" if str(can_answer).strip() == "person" else "lead",
        "purpose": dict(purpose),
    }
    if relays_question_id and str(relays_question_id).strip():
        body["relays_question_id"] = str(relays_question_id).strip()
    if delivery_ref and str(delivery_ref).strip():
        body["delivery_ref"] = str(delivery_ref).strip()
    if conversation_id and str(conversation_id).strip():
        body["conversation_id"] = str(conversation_id).strip()
    if deadline and str(deadline).strip():
        body["deadline"] = str(deadline).strip()
    if assumption is not None:
        body["assumption"] = dict(assumption)
    adapter, _ = body_model("task.question")
    validated = adapter.validate_python(body)
    return dict(validated.model_dump(mode="json", exclude_none=True))


def build_notice_report_body(
    *,
    report_id: str,
    task_id: str,
    summary: str,
    text: str,
    for_person: bool = True,
    urgency: str = "normal",
    sequence: int = 1,
    attachments: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build and schema-validate a Protocol 1 ``task.report`` (``kind='notice'``) body."""

    kind: dict[str, Any] = {
        "type": "notice",
        "text": str(text).strip(),
        "urgency": "urgent" if str(urgency).strip().lower() == "urgent" else "normal",
    }
    if attachments:
        kind["attachments"] = [dict(item) for item in attachments[:20]]
    body: dict[str, Any] = {
        "report_id": str(report_id).strip(),
        "task_id": str(task_id).strip(),
        "sequence": max(1, int(sequence)),
        "for_person": bool(for_person),
        "summary": str(summary).strip(),
        "kind": kind,
    }
    adapter, _ = body_model("task.report")
    validated = adapter.validate_python(body)
    return dict(validated.model_dump(mode="json", exclude_none=True))


def _sibling_subtasks_summary(
    ledger: Any,
    *,
    root_task_id: Optional[str],
    source_task_id: Optional[str],
) -> list[dict[str, Any]]:
    """Collect compact sibling subtask state from ``WorkLedger`` for scope/coordination mediation."""

    if ledger is None or not root_task_id:
        return []
    try:
        labels = ledger.list_labels(task_id=root_task_id, label_kind="subtask", open_only=False)
    except Exception as exc:
        _LOGGER.debug("Could not read sibling subtask labels for root=%s: %s", root_task_id, exc)
        return []
    siblings: list[dict[str, Any]] = []
    for row in labels:
        siblings.append(
            {
                "label": row.label,
                "task_id": row.record_id,
                "state": row.state,
                "is_open": bool(row.is_open),
                "is_asker": bool(source_task_id and row.record_id == source_task_id),
                "summary": row.summary[:200] if row.summary else "",
            }
        )
    return siblings


def render_worker_need_context(
    escalation: Any,
    *,
    ledger: Any = None,
    root_task_id: Optional[str] = None,
) -> list[str]:
    """Render all typed worker-need fields strictly inside content fences (11A.3, A2).

    Enriches ``scope`` with current intent and sibling subtasks, ``budget`` with
    current task deadline, and ``coordination`` with the referenced subtask label
    and state. All untrusted worker text stays inside ``<<<BEGIN ...>>>`` fences.
    """

    if escalation is None:
        return []
    purpose_type = str(getattr(escalation, "question_purpose_type", None) or "").strip()
    details = dict(getattr(escalation, "question_purpose_details", None) or {})
    can_answer = getattr(escalation, "can_answer", None)
    allow_free_text = getattr(escalation, "allow_free_text", None)
    choice_mode = getattr(escalation, "choice_mode", None)
    choices = list(getattr(escalation, "choices", None) or [])
    for_person = getattr(escalation, "for_person", None)
    notice_urgency = getattr(escalation, "notice_urgency", None)
    source_task_id = getattr(escalation, "source_task_id", None)

    lines: list[str] = ["Worker Mediation Context:"]
    if purpose_type:
        lines.append(f"- Worker need purpose: {sanitize_single_line_metadata(purpose_type, max_chars=64)}")
    if can_answer:
        lines.append(f"- Suggested answerer (can_answer): {sanitize_single_line_metadata(can_answer, max_chars=32)}")
    if choice_mode:
        lines.append(f"- Choice mode: {sanitize_single_line_metadata(choice_mode, max_chars=32)}")
    if allow_free_text is not None:
        lines.append(f"- Allow free text: {bool(allow_free_text)}")
    if for_person is not None:
        lines.append(f"- Requested for person (for_person): {bool(for_person)}")
    if notice_urgency:
        lines.append(f"- Notice urgency: {sanitize_single_line_metadata(notice_urgency, max_chars=32)}")

    # Trusted code-built enrichment from WorkLedger (intent, deadline, sibling subtasks).
    resolved_root = root_task_id
    if not resolved_root and ledger is not None and source_task_id:
        try:
            lbl = ledger.get_label_by_record_id(label_kind="subtask", record_id=source_task_id, task_id=None)
            if lbl is not None:
                resolved_root = lbl.task_id
        except Exception:
            resolved_root = None

    task_row = None
    if ledger is not None and resolved_root:
        try:
            task_row = ledger.get_task(resolved_root)
        except Exception:
            task_row = None

    if purpose_type == "scope":
        if task_row is not None and getattr(task_row, "intent_text", None):
            lines.append(f"- Current request intent (v{getattr(task_row, 'intent_version', 1)}):")
            lines.append(
                render_fenced_message_content(str(task_row.intent_text), label="CURRENT INTENT")
            )
        siblings = _sibling_subtasks_summary(ledger, root_task_id=resolved_root, source_task_id=source_task_id)
        if siblings:
            lines.append("Sibling Subtasks State:")
            lines.append(
                render_fenced_message_content(
                    json.dumps(siblings, ensure_ascii=False, sort_keys=True),
                    label="SIBLING SUBTASKS",
                )
            )
    elif purpose_type == "budget":
        if task_row is not None and getattr(task_row, "deadline_at", None):
            lines.append(
                f"- Current request deadline: {sanitize_single_line_metadata(task_row.deadline_at, max_chars=64)}"
            )
    elif purpose_type == "coordination":
        needs_tid = str(details.get("needs_task_id") or "").strip()
        siblings = _sibling_subtasks_summary(ledger, root_task_id=resolved_root, source_task_id=source_task_id)
        if needs_tid and siblings:
            match = next((s for s in siblings if s["task_id"] == needs_tid), None)
            if match is not None:
                lines.append(
                    f"- Needed subtask: {sanitize_single_line_metadata(match['label'], max_chars=32)} "
                    f"(state={sanitize_single_line_metadata(match['state'], max_chars=32)})"
                )
        if siblings:
            lines.append("Sibling Subtasks State:")
            lines.append(
                render_fenced_message_content(
                    json.dumps(siblings, ensure_ascii=False, sort_keys=True),
                    label="SIBLING SUBTASKS",
                )
            )
        lines.append(
            "- Mediation options: answer immediately with a completed subtask's result by label "
            "(answer_from_subtask='S<n>') or link a dependency wait (wait_for_subtask='S<n>') "
            "so code delivers that subtask's result automatically on arrival."
        )
    elif purpose_type == "input" and can_answer == "person":
        lines.append(
            "- Mediation option: relay this question to the person by reference in one turn "
            "(relay_question_label='Q<n>') so code forwards the choices verbatim and returns "
            "the person's answer directly to the worker."
        )
    elif purpose_type == "setup":
        lines.append(
            "- Mediation option: start the credential form or tool setup with the person; "
            "secrets go directly from the person through the gateway to the broker."
        )

    # Strictly fence all untrusted worker-supplied structured payload fields (A2).
    fenced_payload: dict[str, Any] = {}
    if details:
        fenced_payload["purpose_details"] = details
    if choices:
        fenced_payload["choices"] = [
            c.model_dump(mode="json", exclude_none=True) if hasattr(c, "model_dump") else dict(c)
            for c in choices
        ]
    proposed_cfg = list(getattr(escalation, "proposed_config_changes", None) or [])
    if proposed_cfg and "proposed_changes" not in details:
        fenced_payload["proposed_changes"] = proposed_cfg
    target_spec = getattr(escalation, "target_specialist_type", None)
    if target_spec and "agent_type" not in details:
        fenced_payload["agent_type"] = target_spec

    if fenced_payload:
        lines.append("Worker Need Structured Details:")
        lines.append(
            render_fenced_message_content(
                json.dumps(fenced_payload, ensure_ascii=False, sort_keys=True),
                label="WORKER NEED CONTENT",
            )
        )
    return lines


def _find_wait_by_id(ledger: Any, *, wait_id: str, open_only: bool = False) -> Any:
    """Locate one ``WorkLedgerWaitRow`` by ``wait_id`` across the agent's ledger."""

    if ledger is None or not wait_id:
        return None
    for row in ledger.list_waits(open_only=open_only):
        if row.wait_id == wait_id:
            return row
    return None


def _resolve_person_route_for_relay(
    agent: Any,
    *,
    root_task_id: str,
    thread_store: Any = None,
) -> tuple[str, str, Optional[str]]:
    """Resolve ``(reply_edge, delivery_ref, conversation_id)`` strictly from the root task's person route (A1)."""

    store = thread_store
    if store is None:
        bridge = agent.protocol1.work_bridge
        store = _bridge_thread_store(bridge)
    if store is not None and callable(getattr(store, "get", None)):
        rec = store.get(root_task_id)
        if rec is not None:
            person_target = rec.person_route()
            delivery_ref = str(getattr(rec.row, "delivery_ref", "") or "").strip()
            conversation_id = str(getattr(rec.row, "conversation_id", "") or "").strip() or None
            if person_target.target == "edge" and person_target.target_id and delivery_ref:
                return person_target.target_id, delivery_ref, conversation_id

    tm = getattr(agent, "task_manager", None)
    get_info = getattr(tm, "get_task_info", None) if tm is not None else None
    if callable(get_info):
        info = get_info(root_task_id)
        if info is not None:
            meta = getattr(info, "meta", None) or getattr(info, "msg_meta", None)
            gw = getattr(meta, "gateway_context", None) if meta is not None else None
            delivery_ref = str(getattr(gw, "delivery_ref", "") or "").strip()
            conversation_id = str(getattr(meta, "conversation_id", "") or "").strip() or None
            header = getattr(info, "header", None) or getattr(info, "msg_header", None)
            raw_reply = str(getattr(header, "response_routing_key", "") or "").strip()
            if raw_reply.startswith("edge:") and delivery_ref:
                return raw_reply[len("edge:") :], delivery_ref, conversation_id
    raise ValueError(
        f"Cannot relay question to the person: root task {root_task_id!r} has no verified gateway person route."
    )


async def relay_worker_question_to_person(
    agent: Any,
    *,
    relay_question_label: str,
    current_task_id: Optional[str] = None,
    note: Optional[str] = None,
    lead_question_id: Optional[str] = None,
    bridge: Any = None,
) -> dict[str, Any]:
    """Relay a worker's ``task.question`` to the person by reference in 1 lead turn (11A.3, A1, A2, C06).

    Resolves ``relay_question_label`` (e.g. ``Q1`` or ``T1.Q1``) strictly inside the verified
    person's ``WorkLedger`` scope, routes strictly through the root task's person gateway route
    (never back to the worker, A1), persists the durable relay link keyed to the worker subtask
    BEFORE publishing (C06), and forwards the worker's text and typed ``purpose`` (including
    ``choice_mode``, ``choices``, ``allow_free_text``) verbatim with ``relays_question_id``.
    """

    from custom_agents.label_intent import resolve_target_reference, work_ledger_for_agent
    from custom_agents.work_ledger import (
        LABEL_KIND_QUESTION,
        WorkLedgerChanges,
        WorkLedgerWaitUpsert,
    )
    from custom_messages.contracts.task_v1 import TaskQuery
    from custom_messages.enums import MessageMetaType

    if not bool(getattr(agent, "is_team_lead", False)):
        raise PermissionError("Only the team lead may relay a worker question to the person.")
    ledger = work_ledger_for_agent(agent)
    if ledger is None:
        raise ValueError("WorkLedger is unavailable on the lead; cannot relay worker question by label.")
    active_bridge = bridge or agent.protocol1.work_bridge
    if active_bridge is None:
        raise RuntimeError("Protocol 1 work bridge is unavailable; cannot relay question to gateway.")

    worker_question_id = resolve_target_reference(
        agent,
        relay_question_label,
        expected_kind=LABEL_KIND_QUESTION,
        current_task_id=current_task_id,
        require_open=True,
        require_own_request=True,
    )
    q_row = ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION,
        record_id=worker_question_id,
        task_id=None,
    )
    if q_row is None:
        raise ValueError(f"Worker question {worker_question_id!r} was not found in the lead's work ledger.")

    root_task_id = q_row.task_id
    meta = dict(q_row.metadata or {})
    worker_task_id = str(meta.get("child_task_id") or "").strip()
    if not worker_task_id:
        raise ValueError(f"Worker question {q_row.label} ({worker_question_id!r}) has no owning worker subtask id.")
    fallback_worker_agent_id = str(meta.get("sender_agent_id") or "").strip() or None
    question_text = str(meta.get("text") or q_row.summary or "").strip()
    if not question_text:
        raise ValueError(f"Worker question {q_row.label} has empty text and cannot be relayed.")
    cleaned_note = str(note or "").strip()
    effective_text = f"{cleaned_note}\n\n{question_text}" if cleaned_note else question_text
    raw_purpose = meta.get("purpose_payload")
    purpose_payload: dict[str, Any]
    if isinstance(raw_purpose, Mapping) and raw_purpose.get("type") == "input":
        purpose_payload = dict(raw_purpose)
    else:
        purpose_payload = {"type": "input", "allow_free_text": True}

    reply_edge, delivery_ref, conversation_id = _resolve_person_route_for_relay(
        agent,
        root_task_id=root_task_id,
        thread_store=_bridge_thread_store(active_bridge),
    )
    resolved_lead_qid = str(lead_question_id or "").strip() or new_id("q_relay")
    deadline = str(meta.get("deadline") or "").strip() or None

    # Commit the durable relay link keyed to worker_task_id BEFORE publishing (C06, F2, C48).
    # Take the asking run (holder + custody_token) from the inbound Q<n> label recorded when the
    # worker asked (never overwriting an earlier asking run with a newer re-claimed holder).
    effective_custody = getattr(active_bridge, "team_custody_repo", None)
    current_holder = await asyncio.to_thread(
        resolve_current_subtask_holder,
        team_id=active_bridge.team_id,
        subtask_id=worker_task_id,
        root_task_id=root_task_id,
        custody_repo=effective_custody,
        thread_store=_bridge_thread_store(active_bridge),
    )
    asking_holder_agent_id, asking_custody_token = _asking_run_from_question_meta(
        meta,
        fallback_holder=current_holder,
    )
    now_iso = _utc_now_iso()
    wait_row_id = relay_wait_id(resolved_lead_qid)
    await asyncio.to_thread(
        ledger.apply_changes,
        WorkLedgerChanges(
            wait_upserts=(
                WorkLedgerWaitUpsert(
                    wait_id=wait_row_id,
                    task_id=root_task_id,
                    wait_kind=RELAY_QUESTION_WAIT_KIND,
                    target_id=worker_task_id,
                    state="open",
                    deadline_at=deadline,
                    summary=f"Relayed {q_row.label} to person ({resolved_lead_qid})",
                    metadata={
                        "lead_question_id": resolved_lead_qid,
                        "worker_question_id": worker_question_id,
                        "worker_question_label": q_row.label,
                        "worker_task_id": worker_task_id,
                        "fallback_worker_agent_id": fallback_worker_agent_id,
                        "asking_holder_agent_id": asking_holder_agent_id or fallback_worker_agent_id,
                        "asking_custody_token": asking_custody_token,
                        "root_task_id": root_task_id,
                        "reply_edge": reply_edge,
                    },
                    now=now_iso,
                ),
            ),
        ),
        durable=True,
    )

    relay_query = TaskQuery(
        task_query_id=resolved_lead_qid,
        query_type=MessageMetaType.REQUEST,
        message=effective_text,
        parent_task_id=root_task_id,
    )
    publish_result = await active_bridge.send_task_question(
        query=relay_query,
        reply_edge=reply_edge,
        delivery_ref=delivery_ref,
        task_id=root_task_id,
        conversation_id=conversation_id,
        relays_question_id=worker_question_id,
        raw_purpose=purpose_payload,
        deadline=deadline,
    )
    _LOGGER.info(
        "Relayed worker question to person by reference in 1 lead turn. "
        "event=worker_question_relayed lead_question_id=%s worker_question_id=%s "
        "worker_task_id=%s root_task_id=%s reply_edge=%s",
        resolved_lead_qid,
        worker_question_id,
        worker_task_id,
        root_task_id,
        reply_edge,
    )
    return {
        "lead_question_id": resolved_lead_qid,
        "worker_question_id": worker_question_id,
        "worker_task_id": worker_task_id,
        "root_task_id": root_task_id,
        "reply_edge": reply_edge,
        "publish_result": publish_result,
    }


def _record_pending_delivery_on_wait(
    ledger: Any,
    wait_row: Any,
    pending_payload: Mapping[str, Any],
    *,
    now_iso: str,
) -> None:
    """Persist a deliverable answer/close on an open wait row without blocking unrelated frames (C13)."""

    from custom_agents.work_ledger import WorkLedgerChanges, WorkLedgerWaitUpsert

    updated_meta = dict(wait_row.metadata or {})
    updated_meta["delivery_status"] = "pending_delivery"
    updated_meta["pending_delivery"] = dict(pending_payload)
    ledger.apply_changes(
        WorkLedgerChanges(
            wait_upserts=(
                WorkLedgerWaitUpsert(
                    wait_id=wait_row.wait_id,
                    task_id=wait_row.task_id,
                    wait_kind=wait_row.wait_kind,
                    target_id=wait_row.target_id,
                    state="open",
                    deadline_at=wait_row.deadline_at,
                    summary=f"{wait_row.summary} (pending delivery on next claim)",
                    metadata=updated_meta,
                    now=now_iso,
                ),
            ),
        ),
        durable=True,
    )


async def try_forward_relayed_task_answer(
    *,
    bridge: Any,
    verified: Any,
    custody_repo: Any = None,
    sender_is_gateway: Optional[bool] = None,
) -> bool:
    """Intercept person ``task.answer`` for a relayed question BEFORE lead turn admission (A1, C06, C13).

    Returns ``True`` when the answer belonged to a relayed question:
    - If the worker subtask is currently claimed, forwards directly to the live holder with
      ``passed_on.from='person'`` (0 lead turns).
    - If the worker subtask is currently unclaimed/handed back, records ``pending_delivery`` on
      the durable ``WorkLedger`` wait row and returns ``True`` immediately so the person's answer
      is acknowledged and never dead-lettered (C13). It is delivered on next claim or folded into
      the redispatched task context.
    - If the relay or subtask already ended, drops cleanly with 0 lead turns.
    """

    from custom_agents.work_ledger import (
        LABEL_KIND_QUESTION,
        WorkLedgerChanges,
        WorkLedgerLabelStateUpdate,
        WorkLedgerWaitClose,
    )
    from storage.protocol1_durable_types import DeliveryRefused

    from custom_messages.wire.frame import wire_dump, wire_optional
    from custom_messages.wire.models import TaskAnswerBody

    ledger = bridge._work_ledger() if hasattr(bridge, "_work_ledger") else None
    if ledger is None:
        return False
    body = verified.body
    if not isinstance(body, TaskAnswerBody):
        return False
    lead_question_id = body.question_id.strip()
    if not lead_question_id:
        return False
    wait_row = await asyncio.to_thread(_find_wait_by_id, ledger, wait_id=relay_wait_id(lead_question_id), open_only=False)
    if wait_row is None:
        return False

    meta = dict(wait_row.metadata or {})
    worker_question_id = str(meta.get("worker_question_id") or "").strip()
    worker_task_id = str(meta.get("worker_task_id") or wait_row.target_id or "").strip()
    root_task_id = str(meta.get("root_task_id") or wait_row.task_id or "").strip()

    if sender_is_gateway is False:
        raise DeliveryRefused("not_holder", task_id=root_task_id or None)
    authority = getattr(verified, "authority", None)
    bound_to = getattr(getattr(authority, "token", None), "bound_to", None) if authority is not None else None
    bound_root_id = str(getattr(bound_to, "id", "") or "").strip()
    if bound_root_id and root_task_id and bound_root_id != root_task_id:
        raise DeliveryRefused("not_holder", task_id=root_task_id)

    if not wait_row.is_open:
        _LOGGER.info(
            "Dropped late person task.answer arriving after relayed question was already closed. "
            "event=relayed_answer_dropped_after_close lead_question_id=%s worker_question_id=%s "
            "worker_task_id=%s wait_state=%s",
            lead_question_id,
            worker_question_id or "-",
            worker_task_id or "-",
            wait_row.state,
        )
        return True

    raw_text = str(wire_optional(body.text, "") or "")
    text_file_val = wire_optional(body.text_file)
    raw_text_file = wire_dump(text_file_val) if text_file_val is not None else None
    body_attachments = wire_optional(body.attachments)
    raw_attachments = tuple(wire_dump(item) for item in body_attachments) if body_attachments is not None else ()
    body_choices = wire_optional(body.selected_choice_ids)
    selected_choice_ids = tuple(str(cid) for cid in body_choices) if body_choices is not None else ()
    raw_decision = wire_optional(body.decision)
    decision = str(raw_decision or "").strip() or None

    holder = await asyncio.to_thread(
        resolve_current_subtask_holder,
        team_id=bridge.team_id,
        subtask_id=worker_task_id,
        root_task_id=root_task_id,
        custody_repo=custody_repo,
        thread_store=_bridge_thread_store(bridge),
    )
    now_iso = _utc_now_iso()
    if holder.status == "unclaimed":
        # C13: Never raise DeferDelivery on another task's custody state; record pending_delivery
        # durably on the relay wait and acknowledge the person's answer immediately.
        pending_payload: dict[str, Any] = {
            "kind": "task_answer",
            "question_id": worker_question_id,
            "task_id": worker_task_id,
            "text": raw_text,
            "wire_text_file": raw_text_file,
            "wire_attachments": [dict(a) for a in raw_attachments],
            "selected_choice_ids": list(selected_choice_ids),
            "decision": decision,
            "passed_on_from": "person",
            "passed_on_message_id": verified.frame.message_id,
        }
        await asyncio.to_thread(
            _record_pending_delivery_on_wait,
            ledger,
            wait_row,
            pending_payload,
            now_iso=now_iso,
        )
        _LOGGER.info(
            "Recorded relayed person task.answer as pending_delivery while subtask is unclaimed (C13). "
            "event=relayed_answer_pending_delivery lead_question_id=%s worker_task_id=%s reason=%s",
            lead_question_id,
            worker_task_id,
            holder.reason,
        )
        return True
    if holder.status in {"terminal", "unknown"} or not holder.holder_agent_id:
        _LOGGER.info(
            "Dropped relayed person task.answer because worker subtask has ended or has no live holder. "
            "event=relayed_answer_dropped_subtask_ended lead_question_id=%s worker_task_id=%s status=%s",
            lead_question_id,
            worker_task_id,
            holder.status,
        )
        await asyncio.to_thread(
            ledger.apply_changes,
            WorkLedgerChanges(
                wait_closes=(
                    WorkLedgerWaitClose(wait_id=wait_row.wait_id, state="closed", now=now_iso),
                    WorkLedgerWaitClose(wait_id=f"owed_question:{worker_question_id}", state="closed", now=now_iso),
                ),
                label_updates=(
                    WorkLedgerLabelStateUpdate(
                        task_id=root_task_id,
                        label_kind=LABEL_KIND_QUESTION,
                        record_id=worker_question_id,
                        state="closed",
                        now=now_iso,
                    ),
                ),
            ),
            durable=True,
        )
        return True

    if _is_same_asking_run(meta, holder):
        await bridge.send_task_answer(
            recipient_agent_id=holder.holder_agent_id,
            question_id=worker_question_id,
            task_id=worker_task_id,
            text=raw_text,
            wire_text_file=raw_text_file,
            wire_attachments=raw_attachments,
            selected_choice_ids=selected_choice_ids,
            decision=decision,
            passed_on_from="person",
            passed_on_message_id=verified.frame.message_id,
        )
    else:
        # F2: Subtask was handed back and re-claimed by a different custody run before the
        # person answered; deliver as guidance with all preserved wire attachments/text_file
        # so the new holder is never sent a task.answer for a question_id it did not ask.
        q_label = str(meta.get("worker_question_label") or worker_question_id or "Q").strip()
        steer_payload: dict[str, Any] = {
            "text": raw_text,
            "wire_text_file": raw_text_file,
            "wire_attachments": [dict(a) for a in raw_attachments],
            "selected_choice_ids": list(selected_choice_ids),
            "decision": decision,
        }
        wire_items = _pending_wire_attachments(steer_payload, worker_qid=worker_question_id)
        guidance_text = _format_pending_guidance_text(steer_payload, wire_items)
        await bridge.send_task_steer(
            holder_agent_id=holder.holder_agent_id,
            task_id=worker_task_id,
            steer_id=new_id("steer_med"),
            action_type="guidance",
            guidance_source="person",
            guidance_text=f"Answer for prior run's question {q_label}:\n{guidance_text}",
            attachments=wire_items,
        )
    await asyncio.to_thread(
        ledger.apply_changes,
        WorkLedgerChanges(
            wait_closes=(
                WorkLedgerWaitClose(wait_id=wait_row.wait_id, state="resolved", now=now_iso),
                WorkLedgerWaitClose(wait_id=f"question:{lead_question_id}", state="resolved", now=now_iso),
                WorkLedgerWaitClose(wait_id=f"owed_question:{worker_question_id}", state="resolved", now=now_iso),
            ),
            label_updates=(
                _question_label_update_from_answer(
                    task_id=root_task_id,
                    question_id=worker_question_id,
                    state="answered",
                    payload={
                        "text": raw_text,
                        "selected_choice_ids": list(selected_choice_ids),
                        "decision": decision,
                    },
                    now=now_iso,
                ),
            ),
        ),
        durable=True,
    )
    _LOGGER.info(
        "Forwarded person task.answer directly to waiting worker holder with 0 lead turns. "
        "event=relayed_answer_forwarded_to_worker lead_question_id=%s worker_question_id=%s "
        "worker_task_id=%s holder_agent_id=%s",
        lead_question_id,
        worker_question_id,
        worker_task_id,
        holder.holder_agent_id,
    )
    return True


async def try_propagate_relayed_question_closed(
    *,
    bridge: Any,
    decoded_closed: Any,
    custody_repo: Any = None,
) -> bool:
    """Propagate inbound ``question.closed`` on a relayed question in either direction (C06, C13).

    - Person/gateway closes ``lead_question_id`` -> forward ``question.closed`` to the subtask's
      current custody holder (or record ``pending_delivery`` if unclaimed) and close the relay link.
    - Worker closes ``worker_question_id`` -> forward ``question.closed`` to the person's gateway
      ``reply_edge`` and close the relay link.
    """

    from custom_agents.work_ledger import (
        LABEL_KIND_QUESTION,
        WorkLedgerChanges,
        WorkLedgerLabelStateUpdate,
        WorkLedgerWaitClose,
    )

    ledger = bridge._work_ledger() if hasattr(bridge, "_work_ledger") else None
    if ledger is None:
        return False
    inbound_qid = str(getattr(decoded_closed, "question_id", "") or "").strip()
    reason = str(getattr(decoded_closed, "reason", "") or "request_ended").strip()
    if not inbound_qid:
        return False

    wait_row = await asyncio.to_thread(
        _find_wait_by_id, ledger, wait_id=relay_wait_id(inbound_qid), open_only=False
    )
    direction = "person_to_worker"
    if wait_row is None:
        all_waits = await asyncio.to_thread(ledger.list_waits, open_only=False)
        for candidate in all_waits:
            if candidate.wait_kind != RELAY_QUESTION_WAIT_KIND:
                continue
            cand_meta = dict(candidate.metadata or {})
            if str(cand_meta.get("worker_question_id") or "").strip() == inbound_qid:
                wait_row = candidate
                direction = "worker_to_person"
                break
    if wait_row is None:
        return False
    if not wait_row.is_open:
        return True

    meta = dict(wait_row.metadata or {})
    lead_question_id = str(meta.get("lead_question_id") or "").strip()
    worker_question_id = str(meta.get("worker_question_id") or "").strip()
    worker_task_id = str(meta.get("worker_task_id") or wait_row.target_id or "").strip()
    root_task_id = str(meta.get("root_task_id") or wait_row.task_id or "").strip()
    reply_edge = str(meta.get("reply_edge") or "").strip()

    now_iso = _utc_now_iso()
    if direction == "person_to_worker":
        holder = await asyncio.to_thread(
            resolve_current_subtask_holder,
            team_id=bridge.team_id,
            subtask_id=worker_task_id,
            root_task_id=root_task_id,
            custody_repo=custody_repo,
            thread_store=_bridge_thread_store(bridge),
        )
        if holder.status == "unclaimed":
            await asyncio.to_thread(
                _record_pending_delivery_on_wait,
                ledger,
                wait_row,
                {
                    "kind": "question_closed",
                    "question_id": worker_question_id,
                    "task_id": worker_task_id,
                    "reason": reason,
                },
                now_iso=now_iso,
            )
            return True
        if holder.status == "claimed" and holder.holder_agent_id and worker_question_id:
            if _is_same_asking_run(meta, holder):
                await bridge.send_question_closed(
                    question_id=worker_question_id,
                    task_id=worker_task_id,
                    reason=reason,
                    recipient_target="agent",
                    recipient_id=holder.holder_agent_id,
                    deduplicate_unsent=True,
                )
            else:
                # F2: New custody run never asked worker_question_id; skip stale question.closed.
                _LOGGER.info(
                    "Skipped question.closed for relayed question because subtask custody moved to a new run (F2). "
                    "event=relayed_question_closed_skipped_new_run worker_question_id=%s worker_task_id=%s "
                    "asking_holder=%s asking_token=%s current_holder=%s current_token=%s",
                    worker_question_id,
                    worker_task_id,
                    meta.get("asking_holder_agent_id") or "-",
                    meta.get("asking_custody_token"),
                    holder.holder_agent_id,
                    holder.custody_token,
                )
    else:
        if lead_question_id and root_task_id and reply_edge:
            await bridge.send_question_closed(
                question_id=lead_question_id,
                task_id=root_task_id,
                reason=reason,
                recipient_target="edge",
                recipient_id=reply_edge,
                deduplicate_unsent=True,
            )
    close_state = "expired" if reason == "expired" else "closed"
    await asyncio.to_thread(
        ledger.apply_changes,
        WorkLedgerChanges(
            wait_closes=(
                WorkLedgerWaitClose(wait_id=wait_row.wait_id, state=close_state, now=now_iso),
                WorkLedgerWaitClose(wait_id=f"question:{lead_question_id}", state=close_state, now=now_iso),
                WorkLedgerWaitClose(wait_id=f"owed_question:{worker_question_id}", state=close_state, now=now_iso),
            ),
            label_updates=(
                WorkLedgerLabelStateUpdate(
                    task_id=root_task_id,
                    label_kind=LABEL_KIND_QUESTION,
                    record_id=worker_question_id,
                    state=close_state,
                    now=now_iso,
                ),
            ),
        ),
        durable=True,
    )
    return True


async def close_open_relays_for_subtask(
    *,
    bridge: Any,
    subtask_id: str,
    reason: str = "request_ended",
) -> int:
    """Close any open person-bound relayed questions for ``subtask_id`` when the subtask ends (C06)."""

    from custom_agents.work_ledger import (
        LABEL_KIND_QUESTION,
        WorkLedgerChanges,
        WorkLedgerLabelStateUpdate,
        WorkLedgerWaitClose,
    )

    ledger = bridge._work_ledger() if hasattr(bridge, "_work_ledger") else None
    if ledger is None or not subtask_id:
        return 0
    open_waits = await asyncio.to_thread(ledger.list_waits, open_only=True)
    matching = [
        w
        for w in open_waits
        if w.wait_kind == RELAY_QUESTION_WAIT_KIND and str(w.target_id or "") == subtask_id
    ]
    closed_count = 0
    now_iso = _utc_now_iso()
    for wait_row in matching:
        meta = dict(wait_row.metadata or {})
        lead_qid = str(meta.get("lead_question_id") or "").strip()
        worker_qid = str(meta.get("worker_question_id") or "").strip()
        root_tid = str(meta.get("root_task_id") or wait_row.task_id or "").strip()
        reply_edge = str(meta.get("reply_edge") or "").strip()
        if lead_qid and root_tid and reply_edge:
            await bridge.send_question_closed(
                question_id=lead_qid,
                task_id=root_tid,
                reason=reason,
                recipient_target="edge",
                recipient_id=reply_edge,
                deduplicate_unsent=True,
            )
        label_updates = (
            (
                WorkLedgerLabelStateUpdate(
                    task_id=root_tid,
                    label_kind=LABEL_KIND_QUESTION,
                    record_id=worker_qid,
                    state="closed",
                    now=now_iso,
                ),
            )
            if worker_qid and root_tid
            else ()
        )
        wait_closes = [WorkLedgerWaitClose(wait_id=wait_row.wait_id, state="closed", now=now_iso)]
        if lead_qid:
            wait_closes.append(WorkLedgerWaitClose(wait_id=f"question:{lead_qid}", state="closed", now=now_iso))
        if worker_qid:
            wait_closes.append(WorkLedgerWaitClose(wait_id=f"owed_question:{worker_qid}", state="closed", now=now_iso))
        await asyncio.to_thread(
            ledger.apply_changes,
            WorkLedgerChanges(wait_closes=tuple(wait_closes), label_updates=label_updates),
            durable=True,
        )
        closed_count += 1
    # Also close any open coordination waits filed by this ending subtask so nothing dangles.
    orphan_coord_closes = [
        WorkLedgerWaitClose(wait_id=w.wait_id, state="closed", now=now_iso)
        for w in open_waits
        if w.wait_kind == COORDINATION_WAIT_KIND
        and str((w.metadata or {}).get("worker_task_id") or "") == subtask_id
    ]
    if orphan_coord_closes:
        await asyncio.to_thread(
            ledger.apply_changes,
            WorkLedgerChanges(wait_closes=tuple(orphan_coord_closes)),
            durable=True,
        )
    return closed_count


def _extract_answer_payload_for_forwarding(
    result_answer: Optional[Mapping[str, Any]],
    *,
    note: Optional[str] = None,
) -> tuple[str, Optional[dict[str, Any]]]:
    """Extract ``(text, wire_text_file)`` from a stored ``common.$defs.answer`` mapping."""

    cleaned_note = str(note or "").strip()
    if not isinstance(result_answer, Mapping):
        return cleaned_note, None
    form = str(result_answer.get("form") or "").strip()
    if form == "file" and isinstance(result_answer.get("text_file"), Mapping):
        return "", dict(result_answer["text_file"])
    raw_text = str(result_answer.get("text") or "").strip()
    if cleaned_note and raw_text:
        return f"{cleaned_note}\n\n{raw_text}", None
    return raw_text or cleaned_note, None


async def answer_coordination_from_subtask(
    agent: Any,
    *,
    question_ref: str,
    source_subtask_label: str,
    current_task_id: Optional[str] = None,
    note: Optional[str] = None,
    bridge: Any = None,
    custody_repo: Any = None,
) -> dict[str, Any]:
    """Answer a worker's coordination question immediately using a completed sibling ``S<n>`` (11A.3)."""

    from custom_agents.label_intent import resolve_target_reference, work_ledger_for_agent
    from custom_agents.work_ledger import (
        LABEL_KIND_QUESTION,
        LABEL_KIND_SUBTASK,
        WorkLedgerChanges,
        WorkLedgerWaitClose,
    )

    if not bool(getattr(agent, "is_team_lead", False)):
        raise PermissionError("Only the team lead may mediate worker coordination questions.")
    ledger = work_ledger_for_agent(agent)
    if ledger is None:
        raise ValueError("WorkLedger is unavailable on the lead; cannot mediate coordination by label.")
    active_bridge = bridge or agent.protocol1.work_bridge
    if active_bridge is None:
        raise RuntimeError("Protocol 1 work bridge is unavailable; cannot send coordination answer.")
    effective_custody = custody_repo if custody_repo is not None else getattr(active_bridge, "team_custody_repo", None)

    worker_question_id = resolve_target_reference(
        agent,
        question_ref,
        expected_kind=LABEL_KIND_QUESTION,
        current_task_id=current_task_id,
        require_open=True,
        require_own_request=True,
        allow_raw_record_id=True,
    )
    q_row = ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION,
        record_id=worker_question_id,
        task_id=None,
    )
    if q_row is None:
        raise ValueError(f"Worker question {worker_question_id!r} was not found in the lead's work ledger.")
    root_task_id = q_row.task_id
    q_meta = dict(q_row.metadata or {})
    worker_task_id = str(q_meta.get("child_task_id") or "").strip()
    if not worker_task_id:
        raise ValueError(f"Worker question {q_row.label} has no owning worker subtask id.")

    source_subtask_id = resolve_target_reference(
        agent,
        source_subtask_label,
        expected_kind=LABEL_KIND_SUBTASK,
        current_task_id=root_task_id,
        require_open=False,
        require_own_request=True,
    )
    s_row = ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_SUBTASK,
        record_id=source_subtask_id,
        task_id=root_task_id,
    )
    if s_row is None:
        raise ValueError(f"Subtask {source_subtask_label!r} was not found in request {root_task_id!r}.")
    if s_row.is_open:
        raise ValueError(
            f"Subtask {s_row.label} is still open (state={s_row.state}); "
            "use wait_for_subtask to link a dependency wait until it finishes."
        )
    s_meta = dict(s_row.metadata or {})
    outcome_state = str(s_meta.get("outcome_state") or s_row.state or "").strip()
    if outcome_state not in {"completed", "partial", "resolved"}:
        raise ValueError(
            f"Subtask {s_row.label} did not produce a deliverable result (outcome_state={outcome_state!r})."
        )
    result_answer = s_meta.get("result_answer")
    raw_meta_artifacts = s_meta.get("result_artifacts")
    result_artifacts = (
        tuple(dict(item) for item in raw_meta_artifacts if isinstance(item, Mapping))
        if isinstance(raw_meta_artifacts, list)
        else ()
    )
    result_message_id = str(s_meta.get("result_message_id") or "").strip() or None
    text, wire_text_file = _extract_answer_payload_for_forwarding(result_answer, note=note)
    if not text and wire_text_file is None and not result_artifacts:
        text = str(s_row.summary or f"Subtask {s_row.label} completed.").strip()

    holder = await asyncio.to_thread(
        resolve_current_subtask_holder,
        team_id=active_bridge.team_id,
        subtask_id=worker_task_id,
        root_task_id=root_task_id,
        custody_repo=effective_custody,
        thread_store=_bridge_thread_store(active_bridge),
    )
    asking_holder_agent_id, asking_custody_token = _asking_run_from_question_meta(
        q_meta,
        fallback_holder=holder if holder.status == "claimed" else None,
    )
    asking_meta: dict[str, Any] = {
        "asking_holder_agent_id": asking_holder_agent_id,
        "asking_custody_token": asking_custody_token,
    }
    if holder.status == "unclaimed":
        # F8: Persist pending_delivery on the durable coordination wait instead of raising RuntimeError
        # when the asking subtask is temporarily unclaimed/handed back.
        from custom_agents.work_ledger import WorkLedgerWaitUpsert

        now_iso = _utc_now_iso()
        pending_payload: dict[str, Any] = {
            "kind": "task_answer",
            "question_id": worker_question_id,
            "task_id": worker_task_id,
            "text": text,
            "wire_text_file": dict(wire_text_file) if isinstance(wire_text_file, Mapping) else None,
            "wire_attachments": [dict(a) for a in result_artifacts],
            "selected_choice_ids": [],
            "decision": None,
            "passed_on_from": "lead" if result_message_id else None,
            "passed_on_message_id": result_message_id,
        }
        wait_row_id = coordination_wait_id(worker_question_id)
        await asyncio.to_thread(
            ledger.apply_changes,
            WorkLedgerChanges(
                wait_upserts=(
                    WorkLedgerWaitUpsert(
                        wait_id=wait_row_id,
                        task_id=root_task_id,
                        wait_kind=COORDINATION_WAIT_KIND,
                        target_id=source_subtask_id,
                        state="open",
                        summary=f"Pending coordination answer from {s_row.label} for {q_row.label}",
                        metadata={
                            "worker_question_id": worker_question_id,
                            "worker_question_label": q_row.label,
                            "worker_task_id": worker_task_id,
                            "asking_holder_agent_id": asking_holder_agent_id,
                            "asking_custody_token": asking_custody_token,
                            "root_task_id": root_task_id,
                            "dependency_subtask_id": source_subtask_id,
                            "dependency_label": s_row.label,
                            "note": str(note or "").strip() or None,
                            "pending_delivery": pending_payload,
                        },
                        now=now_iso,
                    ),
                ),
            ),
            durable=True,
        )
        return {
            "worker_question_id": worker_question_id,
            "worker_task_id": worker_task_id,
            "source_subtask_id": source_subtask_id,
            "source_subtask_label": s_row.label,
            "delivered": False,
            "pending_delivery": True,
            "wait_id": wait_row_id,
        }
    if holder.status in {"terminal", "unknown"} or not holder.holder_agent_id:
        raise ValueError(f"Asking subtask {worker_task_id!r} has no active holder (status={holder.status}).")

    delivered_as_guidance = False
    if _is_same_asking_run(asking_meta, holder):
        await active_bridge.send_task_answer(
            recipient_agent_id=holder.holder_agent_id,
            question_id=worker_question_id,
            task_id=worker_task_id,
            text=text,
            wire_text_file=wire_text_file,
            wire_attachments=result_artifacts,
            passed_on_from="lead" if result_message_id else None,
            passed_on_message_id=result_message_id,
        )
    else:
        # C48: Subtask custody moved to a new run after the worker asked worker_question_id;
        # deliver the sibling result as trusted guidance with preserved wire attachments/text_file.
        q_label = str(q_row.label or worker_question_id or "Q").strip()
        steer_payload: dict[str, Any] = {
            "text": text,
            "wire_text_file": dict(wire_text_file) if isinstance(wire_text_file, Mapping) else None,
            "wire_attachments": [dict(a) for a in result_artifacts],
            "selected_choice_ids": [],
            "decision": None,
        }
        wire_items = _pending_wire_attachments(steer_payload, worker_qid=worker_question_id)
        guidance_text = _format_pending_guidance_text(steer_payload, wire_items)
        await active_bridge.send_task_steer(
            holder_agent_id=holder.holder_agent_id,
            task_id=worker_task_id,
            steer_id=new_id("steer_med"),
            action_type="guidance",
            guidance_source="lead",
            guidance_text=f"Answer for prior run's question {q_label}:\n{guidance_text}",
            attachments=wire_items,
        )
        delivered_as_guidance = True
    now_iso = _utc_now_iso()
    await asyncio.to_thread(
        ledger.apply_changes,
        WorkLedgerChanges(
            wait_closes=(
                WorkLedgerWaitClose(wait_id=f"owed_question:{worker_question_id}", state="resolved", now=now_iso),
                WorkLedgerWaitClose(wait_id=coordination_wait_id(worker_question_id), state="resolved", now=now_iso),
            ),
            label_updates=(
                _question_label_update_from_answer(
                    task_id=root_task_id,
                    question_id=worker_question_id,
                    state="answered",
                    payload={"text": text},
                    now=now_iso,
                ),
            ),
        ),
        durable=True,
    )
    return {
        "worker_question_id": worker_question_id,
        "worker_task_id": worker_task_id,
        "source_subtask_id": source_subtask_id,
        "source_subtask_label": s_row.label,
        "recipient_agent_id": holder.holder_agent_id,
        "delivered": True,
        "delivered_as_guidance": delivered_as_guidance,
    }


async def link_coordination_wait_to_subtask(
    agent: Any,
    *,
    question_ref: str,
    dependency_subtask_label: str,
    current_task_id: Optional[str] = None,
    note: Optional[str] = None,
    bridge: Any = None,
    custody_repo: Any = None,
) -> dict[str, Any]:
    """Link a worker's coordination question to a still-running sibling ``S<n>`` (11A.3, C06).

    If ``S<n>`` already completed before the link is recorded, delivers its result immediately.
    If ``S<n>`` already failed/cancelled, closes the worker question with ``request_ended``.
    Otherwise commits a durable ``coordination_subtask`` wait in ``WorkLedger`` so code
    automatically forwards ``S<n>``'s result on arrival with 0 extra lead turns.
    """

    from custom_agents.label_intent import resolve_target_reference, work_ledger_for_agent
    from custom_agents.work_ledger import (
        LABEL_KIND_QUESTION,
        LABEL_KIND_SUBTASK,
        WorkLedgerChanges,
        WorkLedgerLabelStateUpdate,
        WorkLedgerWaitClose,
        WorkLedgerWaitUpsert,
    )

    if not bool(getattr(agent, "is_team_lead", False)):
        raise PermissionError("Only the team lead may link worker coordination waits.")
    ledger = work_ledger_for_agent(agent)
    if ledger is None:
        raise ValueError("WorkLedger is unavailable on the lead; cannot link coordination wait.")
    active_bridge = bridge or agent.protocol1.work_bridge
    if active_bridge is None:
        raise RuntimeError("Protocol 1 work bridge is unavailable; cannot link coordination wait.")
    effective_custody = custody_repo if custody_repo is not None else getattr(active_bridge, "team_custody_repo", None)

    worker_question_id = resolve_target_reference(
        agent,
        question_ref,
        expected_kind=LABEL_KIND_QUESTION,
        current_task_id=current_task_id,
        require_open=True,
        require_own_request=True,
        allow_raw_record_id=True,
    )
    q_row = ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION,
        record_id=worker_question_id,
        task_id=None,
    )
    if q_row is None:
        raise ValueError(f"Worker question {worker_question_id!r} was not found in the lead's work ledger.")
    root_task_id = q_row.task_id
    q_meta = dict(q_row.metadata or {})
    worker_task_id = str(q_meta.get("child_task_id") or "").strip()
    if not worker_task_id:
        raise ValueError(f"Worker question {q_row.label} has no owning worker subtask id.")
    fallback_worker_agent_id = str(q_meta.get("sender_agent_id") or "").strip() or None

    dep_subtask_id = resolve_target_reference(
        agent,
        dependency_subtask_label,
        expected_kind=LABEL_KIND_SUBTASK,
        current_task_id=root_task_id,
        require_open=False,
        require_own_request=True,
    )
    if dep_subtask_id == worker_task_id:
        raise ValueError("A subtask cannot wait on itself for coordination.")
    # F10: Reject circular coordination waits (e.g. S1 -> S2 -> S1) across open waits in this request.
    open_coord_waits = await asyncio.to_thread(ledger.list_waits, task_id=root_task_id, open_only=True)
    wait_edges: dict[str, set[str]] = {}
    for existing_wait in open_coord_waits:
        if existing_wait.wait_kind != COORDINATION_WAIT_KIND:
            continue
        w_meta = dict(existing_wait.metadata or {})
        w_src = str(w_meta.get("worker_task_id") or "").strip()
        w_dst = str(existing_wait.target_id or w_meta.get("dependency_subtask_id") or "").strip()
        if w_src and w_dst:
            wait_edges.setdefault(w_src, set()).add(w_dst)
    frontier = [dep_subtask_id]
    visited: set[str] = set()
    while frontier:
        cur = frontier.pop()
        if cur == worker_task_id:
            raise ValueError(
                f"Circular coordination wait detected: subtask {worker_task_id!r} cannot wait on "
                f"{dependency_subtask_label!r} ({dep_subtask_id!r})."
            )
        if cur in visited:
            continue
        visited.add(cur)
        frontier.extend(wait_edges.get(cur, ()))
    s_row = ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_SUBTASK,
        record_id=dep_subtask_id,
        task_id=root_task_id,
    )
    if s_row is None:
        raise ValueError(f"Dependency subtask {dependency_subtask_label!r} was not found in request {root_task_id!r}.")

    if not s_row.is_open:
        outcome_state = str((s_row.metadata or {}).get("outcome_state") or s_row.state or "").strip()
        if outcome_state in {"completed", "partial", "resolved"}:
            return await answer_coordination_from_subtask(
                agent,
                question_ref=worker_question_id,
                source_subtask_label=s_row.label,
                current_task_id=root_task_id,
                note=note,
                bridge=active_bridge,
                custody_repo=effective_custody,
            )
        holder = await asyncio.to_thread(
            resolve_current_subtask_holder,
            team_id=active_bridge.team_id,
            subtask_id=worker_task_id,
            root_task_id=root_task_id,
            custody_repo=effective_custody,
            thread_store=_bridge_thread_store(active_bridge),
        )
        asking_holder_id, asking_tok = _asking_run_from_question_meta(
            q_meta,
            fallback_holder=holder if holder.status == "claimed" else None,
        )
        if holder.status == "claimed" and holder.holder_agent_id and _is_same_asking_run(
            {"asking_holder_agent_id": asking_holder_id, "asking_custody_token": asking_tok},
            holder,
        ):
            await active_bridge.send_question_closed(
                question_id=worker_question_id,
                task_id=worker_task_id,
                reason="request_ended",
                recipient_target="agent",
                recipient_id=holder.holder_agent_id,
                deduplicate_unsent=True,
            )
        now_iso = _utc_now_iso()
        await asyncio.to_thread(
            ledger.apply_changes,
            WorkLedgerChanges(
                wait_closes=(
                    WorkLedgerWaitClose(wait_id=f"owed_question:{worker_question_id}", state="closed", now=now_iso),
                ),
                label_updates=(
                    WorkLedgerLabelStateUpdate(
                        task_id=root_task_id,
                        label_kind=LABEL_KIND_QUESTION,
                        record_id=worker_question_id,
                        state="closed",
                        now=now_iso,
                    ),
                ),
            ),
            durable=True,
        )
        return {
            "worker_question_id": worker_question_id,
            "worker_task_id": worker_task_id,
            "dependency_subtask_id": dep_subtask_id,
            "dependency_label": s_row.label,
            "closed_immediately": True,
        }

    current_holder = await asyncio.to_thread(
        resolve_current_subtask_holder,
        team_id=active_bridge.team_id,
        subtask_id=worker_task_id,
        root_task_id=root_task_id,
        custody_repo=effective_custody,
        thread_store=_bridge_thread_store(active_bridge),
    )
    asking_holder_agent_id, asking_custody_token = _asking_run_from_question_meta(
        q_meta,
        fallback_holder=current_holder if current_holder.status == "claimed" else None,
    )
    now_iso = _utc_now_iso()
    wait_row_id = coordination_wait_id(worker_question_id)
    cleaned_note = str(note or "").strip() or None
    await asyncio.to_thread(
        ledger.apply_changes,
        WorkLedgerChanges(
            wait_upserts=(
                WorkLedgerWaitUpsert(
                    wait_id=wait_row_id,
                    task_id=root_task_id,
                    wait_kind=COORDINATION_WAIT_KIND,
                    target_id=dep_subtask_id,
                    state="open",
                    summary=f"Waiting on {s_row.label} to answer {q_row.label}",
                    metadata={
                        "worker_question_id": worker_question_id,
                        "worker_question_label": q_row.label,
                        "worker_task_id": worker_task_id,
                        "fallback_worker_agent_id": fallback_worker_agent_id,
                        "asking_holder_agent_id": asking_holder_agent_id or fallback_worker_agent_id,
                        "asking_custody_token": asking_custody_token,
                        "root_task_id": root_task_id,
                        "dependency_subtask_id": dep_subtask_id,
                        "dependency_label": s_row.label,
                        "note": cleaned_note,
                    },
                    now=now_iso,
                ),
            ),
        ),
        durable=True,
    )
    return {
        "wait_id": wait_row_id,
        "worker_question_id": worker_question_id,
        "worker_task_id": worker_task_id,
        "dependency_subtask_id": dep_subtask_id,
        "dependency_label": s_row.label,
        "linked": True,
    }


async def deliver_coordination_waits_for_subtask(
    *,
    bridge: Any,
    subtask_id: str,
    outcome_state: str,
    verified: Any = None,
    custody_repo: Any = None,
) -> int:
    """Auto-deliver a finished subtask's result (or ``question.closed``) to linked coordination waiters (11A.3, C06, C13).

    Never raises ``DeferDelivery`` when the asking subtask is unclaimed/handed back: persists
    ``pending_delivery`` on the coordination wait row instead so the dependency subtask's
    ``task.result`` is always admitted immediately on first delivery (C13).
    """

    from custom_agents.work_ledger import (
        WorkLedgerChanges,
        WorkLedgerWaitClose,
    )

    ledger = bridge._work_ledger() if hasattr(bridge, "_work_ledger") else None
    if ledger is None or not subtask_id:
        return 0
    open_waits = await asyncio.to_thread(ledger.list_waits, open_only=True)
    matching = [
        w
        for w in open_waits
        if w.wait_kind == COORDINATION_WAIT_KIND and str(w.target_id or "") == subtask_id
    ]
    if not matching:
        return 0

    from pydantic import MISSING

    from custom_messages.wire.frame import wire_dump, wire_optional
    from custom_messages.wire.models import TaskResultBody

    typed_body = getattr(verified, "body", None) if verified is not None else None
    result_answer: Optional[Mapping[str, Any]] = None
    result_artifacts: tuple[dict[str, Any], ...] = ()
    if isinstance(typed_body, TaskResultBody):
        ans = wire_optional(getattr(typed_body.outcome, "answer", MISSING))
        if ans is not None:
            result_answer = wire_dump(ans)
        arts = wire_optional(getattr(typed_body.outcome, "artifacts", MISSING))
        if arts is not None:
            result_artifacts = tuple(wire_dump(item) for item in arts)
    result_message_id = (
        str(getattr(getattr(verified, "frame", None), "message_id", "") or "").strip() or None
        if verified is not None
        else None
    )
    effective_custody = custody_repo if custody_repo is not None else getattr(bridge, "team_custody_repo", None)

    delivered = 0
    now_iso = _utc_now_iso()
    for wait_row in matching:
        meta = dict(wait_row.metadata or {})
        if meta.get("pending_delivery"):
            continue
        worker_qid = str(meta.get("worker_question_id") or "").strip()
        worker_tid = str(meta.get("worker_task_id") or "").strip()
        root_tid = str(meta.get("root_task_id") or wait_row.task_id or "").strip()
        note = str(meta.get("note") or "").strip() or None
        dep_label = str(meta.get("dependency_label") or subtask_id).strip()

        holder = await asyncio.to_thread(
            resolve_current_subtask_holder,
            team_id=bridge.team_id,
            subtask_id=worker_tid,
            root_task_id=root_tid,
            custody_repo=effective_custody,
            thread_store=_bridge_thread_store(bridge),
        )
        if holder.status == "unclaimed":
            # C13: Persist pending_delivery on the coordination wait row instead of deferring
            # the dependency subtask's task.result.
            if outcome_state in {"completed", "partial"}:
                text, wire_text_file = _extract_answer_payload_for_forwarding(result_answer, note=note)
                if not text and wire_text_file is None and not result_artifacts:
                    text = f"Subtask {dep_label} finished ({outcome_state})."
                pending_payload: dict[str, Any] = {
                    "kind": "task_answer",
                    "question_id": worker_qid,
                    "task_id": worker_tid,
                    "text": text,
                    "wire_text_file": dict(wire_text_file) if isinstance(wire_text_file, Mapping) else None,
                    "wire_attachments": [dict(a) for a in result_artifacts],
                    "selected_choice_ids": [],
                    "decision": None,
                    "passed_on_from": "lead" if result_message_id else None,
                    "passed_on_message_id": result_message_id,
                }
            else:
                pending_payload = {
                    "kind": "question_closed",
                    "question_id": worker_qid,
                    "task_id": worker_tid,
                    "reason": "request_ended",
                }
            await asyncio.to_thread(
                _record_pending_delivery_on_wait,
                ledger,
                wait_row,
                pending_payload,
                now_iso=now_iso,
            )
            _LOGGER.info(
                "Recorded coordination delivery as pending_delivery while asking subtask is unclaimed (C13). "
                "event=coordination_pending_delivery dependency_subtask=%s asking_subtask=%s reason=%s",
                subtask_id,
                worker_tid,
                holder.reason,
            )
            continue

        answered_text: Optional[str] = None
        if holder.status == "claimed" and holder.holder_agent_id and worker_qid:
            same_run = _is_same_asking_run(meta, holder)
            if outcome_state in {"completed", "partial"}:
                text, wire_text_file = _extract_answer_payload_for_forwarding(result_answer, note=note)
                if not text and wire_text_file is None and not result_artifacts:
                    text = f"Subtask {dep_label} finished ({outcome_state})."
                answered_text = text
                if same_run:
                    await bridge.send_task_answer(
                        recipient_agent_id=holder.holder_agent_id,
                        question_id=worker_qid,
                        task_id=worker_tid,
                        text=text,
                        wire_text_file=wire_text_file,
                        wire_attachments=result_artifacts,
                        passed_on_from="lead" if result_message_id else None,
                        passed_on_message_id=result_message_id,
                    )
                else:
                    # F2: Asking subtask was handed back & re-claimed by a different run before the
                    # dependency finished; deliver as trusted guidance with preserved wire attachments/text_file.
                    q_label = str(meta.get("worker_question_label") or worker_qid or "Q").strip()
                    steer_payload: dict[str, Any] = {
                        "text": text,
                        "wire_text_file": dict(wire_text_file) if isinstance(wire_text_file, Mapping) else None,
                        "wire_attachments": [dict(a) for a in result_artifacts],
                        "selected_choice_ids": [],
                        "decision": None,
                    }
                    wire_items = _pending_wire_attachments(steer_payload, worker_qid=worker_qid)
                    guidance_text = _format_pending_guidance_text(steer_payload, wire_items)
                    await bridge.send_task_steer(
                        holder_agent_id=holder.holder_agent_id,
                        task_id=worker_tid,
                        steer_id=new_id("steer_med"),
                        action_type="guidance",
                        guidance_source="lead",
                        guidance_text=f"Answer for prior run's question {q_label}:\n{guidance_text}",
                        attachments=wire_items,
                    )
                next_state = "answered"
                wait_state = "resolved"
            else:
                if same_run:
                    await bridge.send_question_closed(
                        question_id=worker_qid,
                        task_id=worker_tid,
                        reason="request_ended",
                        recipient_target="agent",
                        recipient_id=holder.holder_agent_id,
                        deduplicate_unsent=True,
                    )
                else:
                    _LOGGER.info(
                        "Skipped question.closed for coordination wait because asking subtask moved to a new run (F2). "
                        "event=coordination_question_closed_skipped_new_run worker_question_id=%s worker_task_id=%s",
                        worker_qid,
                        worker_tid,
                    )
                next_state = "closed"
                wait_state = "closed"
        else:
            next_state = "closed"
            wait_state = "closed"

        await asyncio.to_thread(
            ledger.apply_changes,
            WorkLedgerChanges(
                wait_closes=(
                    WorkLedgerWaitClose(wait_id=wait_row.wait_id, state=wait_state, now=now_iso),
                    WorkLedgerWaitClose(wait_id=f"owed_question:{worker_qid}", state=wait_state, now=now_iso),
                ),
                label_updates=(
                    _question_label_update_from_answer(
                        task_id=root_tid,
                        question_id=worker_qid,
                        state=next_state,
                        payload={"text": answered_text} if (next_state == "answered" and answered_text) else None,
                        now=now_iso,
                    ),
                )
                if worker_qid and root_tid
                else (),
            ),
            durable=True,
        )
        delivered += 1
    return delivered


def _pending_wire_attachments(
    pending: Mapping[str, Any],
    *,
    worker_qid: str,
) -> list[dict[str, Any]]:
    """Collect every verified wire attachment and file-form answer blob ref from a pending delivery (C19)."""

    wire_items: list[dict[str, Any]] = []
    raw_text_file = pending.get("wire_text_file")
    if isinstance(raw_text_file, Mapping):
        wire_items.append(
            {
                "attachment_id": f"ans_file_{worker_qid}"[:64] if worker_qid else new_id("ans_file"),
                "kind": "document",
                "blob": dict(raw_text_file),
                "caption": "Full answer text (file-form response)",
            }
        )
    pending_atts = pending.get("wire_attachments")
    if isinstance(pending_atts, list):
        for item in pending_atts:
            if isinstance(item, Mapping):
                wire_items.append(dict(item))
    return wire_items


def _format_pending_guidance_text(pending: Mapping[str, Any], wire_items: Sequence[Mapping[str, Any]]) -> str:
    """Build concise guidance text naming choices, inline text, decision, and attached file names (C19)."""

    parts: list[str] = []
    pending_choices = pending.get("selected_choice_ids")
    if isinstance(pending_choices, list) and pending_choices:
        parts.append(f"Selected choices: {', '.join(str(c) for c in pending_choices)}")
    raw_text = str(pending.get("text") or "").strip()
    if raw_text:
        parts.append(raw_text)
    decision = str(pending.get("decision") or "").strip()
    if decision:
        parts.append(f"Decision: {decision}")
    if wire_items:
        file_names: list[str] = []
        for item in wire_items:
            raw_blob = item.get("blob")
            blob: Mapping[str, Any] = raw_blob if isinstance(raw_blob, Mapping) else {}
            name = str(blob.get("name") or item.get("attachment_id") or "file").strip()
            file_names.append(name)
        parts.append(f"Attached files: {', '.join(file_names)}")
    return "\n".join(parts).strip() or "Prior question answered while task was handed back."


async def deliver_pending_mediation_answers_for_subtask(
    *,
    bridge: Any,
    subtask_id: str,
    holder_agent_id: str,
) -> int:
    """Deliver any ``pending_delivery`` relay/coordination answers when ``subtask_id`` is claimed (C13, C18, C19).

    A pending entry exists only because custody was unclaimed after a handback, so the claiming
    run never asked the old ``worker_question_id`` (even when the same agent ID claims again).
    Always delivers as trusted guidance (``send_task_steer``) carrying all verified wire
    attachments and any ``wire_text_file`` blob ref, and closes the wait ONLY AFTER the send
    succeeds (C18, C19).
    """

    from custom_agents.work_ledger import (
        WorkLedgerChanges,
        WorkLedgerWaitClose,
    )

    ledger = bridge._work_ledger() if hasattr(bridge, "_work_ledger") else None
    if ledger is None or not subtask_id or not holder_agent_id:
        return 0
    open_waits = await asyncio.to_thread(ledger.list_waits, open_only=True)
    delivered = 0
    now_iso = _utc_now_iso()
    for wait_row in open_waits:
        if wait_row.wait_kind not in {RELAY_QUESTION_WAIT_KIND, COORDINATION_WAIT_KIND}:
            continue
        meta = dict(wait_row.metadata or {})
        pending = meta.get("pending_delivery")
        if not isinstance(pending, Mapping):
            continue
        wait_worker_tid = str(meta.get("worker_task_id") or wait_row.target_id or "").strip()
        if wait_worker_tid != subtask_id:
            continue
        worker_qid = str(meta.get("worker_question_id") or pending.get("question_id") or "").strip()
        lead_qid = str(meta.get("lead_question_id") or "").strip()
        root_tid = str(meta.get("root_task_id") or wait_row.task_id or "").strip()
        q_label = str(meta.get("worker_question_label") or worker_qid or "Q").strip()
        pending_kind = str(pending.get("kind") or "task_answer").strip()

        if pending_kind == "task_answer":
            wire_items = _pending_wire_attachments(pending, worker_qid=worker_qid)
            guidance_text = _format_pending_guidance_text(pending, wire_items)
            passed_from = str(pending.get("passed_on_from") or "").strip() or None
            await bridge.send_task_steer(
                holder_agent_id=holder_agent_id,
                task_id=subtask_id,
                steer_id=new_id("steer_med"),
                action_type="guidance",
                guidance_source="person" if passed_from == "person" else "lead",
                guidance_text=f"Answer for prior run's question {q_label}:\n{guidance_text}",
                attachments=wire_items,
            )
            wait_state = "resolved"
            label_state = "answered"
        else:
            reason = str(pending.get("reason") or "request_ended").strip()
            wait_state = "expired" if reason == "expired" else "closed"
            label_state = wait_state

        wait_closes = [WorkLedgerWaitClose(wait_id=wait_row.wait_id, state=wait_state, now=now_iso)]
        if lead_qid:
            wait_closes.append(WorkLedgerWaitClose(wait_id=f"question:{lead_qid}", state=wait_state, now=now_iso))
        if worker_qid:
            wait_closes.append(WorkLedgerWaitClose(wait_id=f"owed_question:{worker_qid}", state=wait_state, now=now_iso))
        await asyncio.to_thread(
            ledger.apply_changes,
            WorkLedgerChanges(
                wait_closes=tuple(wait_closes),
                label_updates=(
                    _question_label_update_from_answer(
                        task_id=root_tid,
                        question_id=worker_qid,
                        state=label_state,
                        payload=pending if pending_kind == "task_answer" else None,
                        now=now_iso,
                    ),
                )
                if worker_qid and root_tid
                else (),
            ),
            durable=True,
        )
        delivered += 1
    return delivered


def prepare_pending_mediation_answers_for_redispatch(
    agent: Any,
    *,
    subtask_id: str,
) -> tuple[list[str], list[Any], list[str]]:
    """Read-only step 1 of redispatch pending-answer folding (C18, C19).

    Returns ``(fenced_context_lines, decoded_attachments, wait_ids_to_close)`` WITHOUT closing
    any wait or label so a failed or retried redispatch publish never loses the pending answer
    or its verified blob files. Call ``commit_pending_mediation_answers_for_redispatch`` only
    after ``send_agent_outbound`` succeeds.
    """

    from custom_agents.label_intent import work_ledger_for_agent
    from custom_transport.protocol1.work_blobs import decode_protocol1_attachments

    ledger = work_ledger_for_agent(agent)
    if ledger is None or not subtask_id:
        return [], [], []
    open_waits = ledger.list_waits(open_only=True)
    context_lines: list[str] = []
    extra_attachments: list[Any] = []
    wait_ids: list[str] = []
    for wait_row in open_waits:
        if wait_row.wait_kind not in {RELAY_QUESTION_WAIT_KIND, COORDINATION_WAIT_KIND}:
            continue
        meta = dict(wait_row.metadata or {})
        pending = meta.get("pending_delivery")
        if not isinstance(pending, Mapping):
            continue
        wait_worker_tid = str(meta.get("worker_task_id") or wait_row.target_id or "").strip()
        if wait_worker_tid != subtask_id:
            continue
        worker_qid = str(meta.get("worker_question_id") or pending.get("question_id") or "").strip()
        q_label = str(meta.get("worker_question_label") or worker_qid or "Q").strip()
        pending_kind = str(pending.get("kind") or "task_answer").strip()

        if pending_kind == "task_answer":
            wire_items = _pending_wire_attachments(pending, worker_qid=worker_qid)
            if wire_items:
                extra_attachments.extend(decode_protocol1_attachments(wire_items))
            body_text = _format_pending_guidance_text(pending, wire_items)
            source = str(pending.get("passed_on_from") or "lead")
            context_lines.append(
                f"Answer received from {sanitize_single_line_metadata(source, max_chars=32)} "
                f"for prior worker's question {sanitize_single_line_metadata(q_label, max_chars=32)}:"
            )
            context_lines.append(render_fenced_message_content(body_text, label="PENDING MEDIATION ANSWER"))
        else:
            reason = str(pending.get("reason") or "request_ended").strip()
            context_lines.append(
                f"Prior worker's question {sanitize_single_line_metadata(q_label, max_chars=32)} "
                f"was closed ({sanitize_single_line_metadata(reason, max_chars=32)})."
            )
        wait_ids.append(wait_row.wait_id)
    return context_lines, extra_attachments, wait_ids


def commit_pending_mediation_answers_for_redispatch(
    agent: Any,
    *,
    subtask_id: str,
    wait_ids: Sequence[str],
) -> int:
    """Step 2 of redispatch pending-answer folding: close waits/labels AFTER publish succeeds (C18)."""

    from custom_agents.label_intent import work_ledger_for_agent
    from custom_agents.work_ledger import (
        WorkLedgerChanges,
        WorkLedgerWaitClose,
    )

    ledger = work_ledger_for_agent(agent)
    target_ids = {str(wid).strip() for wid in wait_ids if str(wid).strip()}
    if ledger is None or not subtask_id or not target_ids:
        return 0
    open_waits = ledger.list_waits(open_only=True)
    closed_count = 0
    now_iso = _utc_now_iso()
    for wait_row in open_waits:
        if wait_row.wait_id not in target_ids:
            continue
        meta = dict(wait_row.metadata or {})
        pending = meta.get("pending_delivery")
        pending_kind = str(pending.get("kind") or "task_answer").strip() if isinstance(pending, Mapping) else "task_answer"
        worker_qid = str(meta.get("worker_question_id") or "").strip()
        lead_qid = str(meta.get("lead_question_id") or "").strip()
        root_tid = str(meta.get("root_task_id") or wait_row.task_id or "").strip()
        wait_state = "resolved" if pending_kind == "task_answer" else "closed"
        label_state = "answered" if pending_kind == "task_answer" else "closed"
        wait_closes = [WorkLedgerWaitClose(wait_id=wait_row.wait_id, state=wait_state, now=now_iso)]
        if lead_qid:
            wait_closes.append(WorkLedgerWaitClose(wait_id=f"question:{lead_qid}", state=wait_state, now=now_iso))
        if worker_qid:
            wait_closes.append(WorkLedgerWaitClose(wait_id=f"owed_question:{worker_qid}", state=wait_state, now=now_iso))
        ledger.apply_changes(
            WorkLedgerChanges(
                wait_closes=tuple(wait_closes),
                label_updates=(
                    _question_label_update_from_answer(
                        task_id=root_tid,
                        question_id=worker_qid,
                        state=label_state,
                        payload=pending if (pending_kind == "task_answer" and isinstance(pending, Mapping)) else None,
                        now=now_iso,
                    ),
                )
                if worker_qid and root_tid
                else (),
            ),
            durable=True,
        )
        closed_count += 1
    return closed_count


async def cleanup_mediation_for_terminal_subtask(
    *,
    bridge: Any,
    subtask_id: str,
    reason: str = "request_ended",
    custody_repo: Any = None,
) -> dict[str, int]:
    """Idempotently close open relays and coordination waiters when ``subtask_id`` becomes terminal (C16)."""

    relays_closed = await close_open_relays_for_subtask(
        bridge=bridge,
        subtask_id=subtask_id,
        reason=reason,
    )
    coord_closed = await deliver_coordination_waits_for_subtask(
        bridge=bridge,
        subtask_id=subtask_id,
        outcome_state="cancelled",
        verified=None,
        custody_repo=custody_repo,
    )
    return {"relays_closed": relays_closed, "coordination_closed": coord_closed}


def resolve_forwarded_subtask_answer(
    agent: Any,
    *,
    subtask_label: str,
    current_task_id: Optional[str] = None,
    note: Optional[str] = None,
) -> tuple[Any, str]:
    """Resolve ``forward_subtask='S<n>'`` into a verbatim ``TaskAnswer`` + outcome state (0 rewrite turns, A2)."""

    from custom_agents.label_intent import resolve_target_reference, work_ledger_for_agent
    from custom_agents.work_ledger import LABEL_KIND_SUBTASK
    from custom_messages.contracts.task_v1 import TaskAnswer

    if not bool(getattr(agent, "is_team_lead", False)):
        raise PermissionError("Only the team lead may forward a subtask result to the person by reference.")
    ledger = work_ledger_for_agent(agent)
    if ledger is None:
        raise ValueError("WorkLedger is unavailable on the lead; cannot forward subtask by label.")
    subtask_id = resolve_target_reference(
        agent,
        subtask_label,
        expected_kind=LABEL_KIND_SUBTASK,
        current_task_id=current_task_id,
        require_open=False,
        require_own_request=True,
    )
    s_row = ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_SUBTASK,
        record_id=subtask_id,
        task_id=None,
    )
    if s_row is None:
        raise ValueError(f"Subtask {subtask_label!r} ({subtask_id!r}) was not found in the work ledger.")
    if s_row.is_open:
        raise ValueError(f"Subtask {s_row.label} is still open (state={s_row.state}) and cannot be forwarded yet.")
    s_meta = dict(s_row.metadata or {})
    outcome_state = str(s_meta.get("outcome_state") or s_row.state or "").strip()
    if outcome_state not in {"completed", "partial", "resolved"}:
        raise ValueError(
            f"Subtask {s_row.label} did not finish with a forwardable answer (outcome_state={outcome_state!r})."
        )
    raw_answer = s_meta.get("result_answer")
    result_answer = raw_answer if isinstance(raw_answer, Mapping) else {}
    form = str(result_answer.get("form") or "").strip()
    raw_text_file = result_answer.get("text_file") if (form == "file" and isinstance(result_answer.get("text_file"), Mapping)) else None
    answer_text = "" if raw_text_file is not None else str(result_answer.get("text") or s_row.summary or "Completed.").strip()
    raw_artifacts = s_meta.get("result_artifacts")
    forwarded_artifacts = (
        [dict(item) for item in raw_artifacts if isinstance(item, Mapping)]
        if isinstance(raw_artifacts, list)
        else []
    )
    cleaned_note = str(note or "").strip()[:1000] or None
    resolved_state = "partial" if outcome_state == "partial" else "completed"
    raw_missing = str(s_meta.get("result_missing") or "").strip() or None
    task_answer = TaskAnswer(
        answer=answer_text,
        forwarded_from_task_id=subtask_id,
        forward_note=cleaned_note,
        forwarded_text_file=dict(raw_text_file) if raw_text_file is not None else None,
        forwarded_artifacts=forwarded_artifacts,
        forwarded_missing=raw_missing if resolved_state == "partial" else None,
    )
    return task_answer, resolved_state


__all__ = [
    "COORDINATION_WAIT_KIND",
    "DIRECT_WORKER_SETUP_REFUSAL_PREFIXES",
    "RELAY_QUESTION_WAIT_KIND",
    "SubtaskHolderResolution",
    "WORKER_NEED_QUESTION_PURPOSES",
    "answer_coordination_from_subtask",
    "build_notice_report_body",
    "build_worker_need_question_body",
    "cleanup_mediation_for_terminal_subtask",
    "close_open_relays_for_subtask",
    "commit_pending_mediation_answers_for_redispatch",
    "coordination_wait_id",
    "deliver_coordination_waits_for_subtask",
    "deliver_pending_mediation_answers_for_subtask",
    "is_direct_worker_credential_request_id",
    "link_coordination_wait_to_subtask",
    "prepare_pending_mediation_answers_for_redispatch",
    "relay_wait_id",
    "relay_worker_question_to_person",
    "render_worker_need_context",
    "resolve_current_subtask_holder",
    "resolve_forwarded_subtask_answer",
    "try_forward_relayed_task_answer",
    "try_propagate_relayed_question_closed",
]
