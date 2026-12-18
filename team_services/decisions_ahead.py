"""Pre-approved lead ``decisions_ahead`` validation, serialization, and code-only wire builders (11A.5, A3, C01).

The team lead may attach up to 8 ``common.$defs.decision_ahead`` entries on a delegated
``task.request`` (or schedule):
- ``forward_result_to_person``: when the subtask completes (or returns partial) AND the root
  request is still open, unstopped, unpaused, and has zero other open subtasks, ``team_services``
  atomically closes root custody, forwards the subtask's verbatim result (including ``text_file``
  and ``artifacts``) to the person's gateway edge with ``forwarded_from_task_id``, and emits
  ``ledger.fact(decision_ahead_used)`` so the lead terminalizes locally in 0 turns (C01).
- ``forward_progress_to_person``: when the subtask sends ``task.progress`` while root custody is
  open, ``team_services`` emits ``person.notify`` (``reason.code='delegated_work_progress'``) to
  the person's gateway edge and ``ledger.fact(decision_ahead_used)`` to the lead in 0 turns.
- ``forward_steering_to_holders``: validated and persisted for Step 5 steering runtime.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional, Sequence, cast

from custom_messages.decisions_ahead import (
    DecisionAheadEntry,
    DecisionAheadValidationError,
    validate_decisions_ahead,
)
from custom_messages.wire.frame import body_model

DEFAULT_FORWARDED_RESULT_NOTE = "Sent as the worker wrote it, as the team lead decided ahead."
_NOTE_TEXT_MAX = 1000
_LONG_TEXT_MAX = 32768


def serialize_decisions_ahead(entries: Sequence[DecisionAheadEntry | Mapping[str, Any]]) -> Optional[str]:
    """Serialize validated ``decisions_ahead`` entries to compact canonical JSON for SQL storage."""

    if not entries:
        return None
    normalized = validate_decisions_ahead(list(entries), sender_authorized=True)
    if not normalized:
        return None
    return json.dumps([e.to_wire_dict() for e in normalized], sort_keys=True, separators=(",", ":"))


def parse_decisions_ahead(raw_json: Optional[str]) -> tuple[DecisionAheadEntry, ...]:
    """Deserialize stored ``decisions_ahead_json`` back into ``DecisionAheadEntry`` records."""

    if not raw_json or not str(raw_json).strip():
        return ()
    try:
        parsed = json.loads(str(raw_json))
    except (ValueError, TypeError):
        return ()
    if not isinstance(parsed, list):
        return ()
    try:
        return validate_decisions_ahead(parsed, sender_authorized=True)
    except DecisionAheadValidationError:
        return ()


def find_decision_ahead(
    entries: Sequence[DecisionAheadEntry],
    kind: str,
) -> Optional[DecisionAheadEntry]:
    """Return the ``DecisionAheadEntry`` matching ``kind``, or ``None``."""

    for entry in entries:
        if entry.kind == kind:
            return entry
    return None


def build_forwarded_root_task_result_body(
    *,
    root_task_id: str,
    subtask_id: str,
    delivery_ref: str,
    conversation_id: Optional[str],
    custody_token: int,
    sequence: int,
    subtask_outcome: Mapping[str, Any],
    note: Optional[str] = None,
) -> dict[str, Any]:
    """Build and schema-validate a root ``task.result`` forwarded by ``team_services`` (A3, C01).

    Matches ``contracts/messages/v1/examples/valid/task.result/passed-on-by-team-services.json``
    and preserves ``form='text'`` or ``form='file'`` (``text_file`` blob ref), ``artifacts``,
    and ``missing`` (for ``partial``) without rewriting.
    """

    state = str(subtask_outcome.get("state") or "").strip()
    if state not in {"completed", "partial"}:
        raise ValueError(f"forward_result_to_person supports completed/partial outcomes only, got {state!r}")
    raw_answer = subtask_outcome.get("answer")
    if not isinstance(raw_answer, Mapping):
        raise ValueError("Subtask outcome is missing answer object required for forward_result_to_person.")
    form = str(raw_answer.get("form") or "").strip()
    if form == "file" and isinstance(raw_answer.get("text_file"), Mapping):
        forwarded_answer: dict[str, Any] = {
            "form": "file",
            "text_file": dict(raw_answer["text_file"]),
        }
    elif form == "text":
        text = str(raw_answer.get("text") or "").strip() or "Completed."
        forwarded_answer = {"form": "text", "text": text[:_LONG_TEXT_MAX]}
    else:
        raise ValueError(f"Unsupported subtask answer form {form!r} for forward_result_to_person.")

    forwarded_answer["forwarded_from_task_id"] = str(subtask_id).strip()
    effective_note = str(note or DEFAULT_FORWARDED_RESULT_NOTE).strip()[:_NOTE_TEXT_MAX]
    if effective_note:
        forwarded_answer["note"] = effective_note

    outcome: dict[str, Any] = {
        "state": state,
        "custody_token": max(1, int(custody_token)),
        "answer": forwarded_answer,
    }
    if state == "partial":
        missing = str(subtask_outcome.get("missing") or "Partial result.").strip()[:_NOTE_TEXT_MAX]
        outcome["missing"] = missing
    raw_artifacts = subtask_outcome.get("artifacts")
    if isinstance(raw_artifacts, list):
        artifacts = [dict(item) for item in raw_artifacts if isinstance(item, Mapping)]
        if artifacts:
            outcome["artifacts"] = artifacts[:20]

    body: dict[str, Any] = {
        "task_id": str(root_task_id).strip(),
        "delivery_ref": str(delivery_ref).strip(),
        "sequence": max(1, int(sequence)),
        "outcome": outcome,
    }
    if conversation_id and str(conversation_id).strip():
        body["conversation_id"] = str(conversation_id).strip()

    adapter, _ = body_model("task.result")
    validated = adapter.validate_python(body)
    return cast(dict[str, Any], validated.model_dump(mode="json", exclude_none=True))


def build_forwarded_progress_notify_body(
    *,
    notice_id: str,
    delivery_ref: str,
    task_id: str,
    status_text: str,
    conversation_id: Optional[str] = None,
    urgency: str = "normal",
) -> dict[str, Any]:
    """Build and schema-validate a ``person.notify`` body for ``forward_progress_to_person`` (A3)."""

    cleaned_text = str(status_text or "").strip()
    if not cleaned_text:
        raise ValueError("forward_progress_to_person requires non-empty status_text.")
    body: dict[str, Any] = {
        "notice_id": str(notice_id).strip(),
        "recipient": {"type": "person", "delivery_ref": str(delivery_ref).strip()},
        "task_id": str(task_id).strip(),
        "text": cleaned_text[:_LONG_TEXT_MAX],
        "urgency": "urgent" if str(urgency).strip().lower() == "urgent" else "normal",
        "reason": {"source": "code", "code": "delegated_work_progress"},
    }
    if conversation_id and str(conversation_id).strip():
        body["conversation_id"] = str(conversation_id).strip()
    adapter, _ = body_model("person.notify")
    validated = adapter.validate_python(body)
    return cast(dict[str, Any], validated.model_dump(mode="json", exclude_none=True))


__all__ = [
    "DEFAULT_FORWARDED_RESULT_NOTE",
    "build_forwarded_progress_notify_body",
    "build_forwarded_root_task_result_body",
    "find_decision_ahead",
    "parse_decisions_ahead",
    "serialize_decisions_ahead",
]
