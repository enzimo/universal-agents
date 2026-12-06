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

import json
import logging
from typing import Any, Mapping, Optional, Sequence

from custom_agents.verified_sender import (
    render_fenced_message_content,
    sanitize_single_line_metadata,
)
from custom_messages.wire.frame import body_model

_LOGGER = logging.getLogger(__name__)

# Raw worker credential/signup direct-form request ID prefixes that retain Phase 3
# immediate DELEGATE_CREDENTIAL_REQUEST_REFUSAL (workers cannot open forms directly).
DIRECT_WORKER_SETUP_REFUSAL_PREFIXES = ("cred_req_", "signup_req_")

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
    except Exception:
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


__all__ = [
    "DIRECT_WORKER_SETUP_REFUSAL_PREFIXES",
    "WORKER_NEED_QUESTION_PURPOSES",
    "build_notice_report_body",
    "build_worker_need_question_body",
    "is_direct_worker_credential_request_id",
    "render_worker_need_context",
]
