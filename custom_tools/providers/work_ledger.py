"""Read-only Strands tool ``inspect_work_ledger`` for inspecting short work-ledger labels (A3, C02).

Strictly scoped to the verified person (or system task root) via ``LedgerVisibilityScope``.
Refuses raw NATS subjects, raw chat IDs, and labels outside the caller's scope without
disclosing other people's work.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Mapping, Optional

from strands import tool

from custom_agents.label_intent import (
    LABEL_KIND_TASK,
    is_forbidden_raw_transport_id,
    visibility_scope_for_agent,
    work_ledger_for_agent,
)
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    WorkLedgerEventRow,
    WorkLedgerTaskRow,
    WorkLedgerWaitRow,
)
from storage.work_ledger_sql import WorkLedgerLabelRow
from storage.work_ledger_types import LabelResolutionError
from ua_kernel.provider_contract import ToolProvider
from custom_tools.runtime_context import bound_task_id, get_agent_ref

logger = logging.getLogger(__name__)

_SAFE_METADATA_EXCLUDED_KEYS = frozenset(
    {"nats_subject", "subject", "reply_subject", "chat_id", "delivery_ref", "conversation_id"}
)


def _scrub_metadata(meta: Mapping[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in meta.items():
        if str(key).lower() in _SAFE_METADATA_EXCLUDED_KEYS:
            continue
        if isinstance(value, str) and is_forbidden_raw_transport_id(value):
            continue
        cleaned[str(key)] = value
    return cleaned


def _serialize_task(row: WorkLedgerTaskRow) -> dict[str, Any]:
    return {
        "label": row.label,
        "kind": LABEL_KIND_TASK,
        "state": row.state,
        "is_open": row.is_open,
        "intent_version": row.intent_version,
        "intent_text": row.intent_text,
        "deadline_at": row.deadline_at,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def _serialize_label(row: WorkLedgerLabelRow, *, task_label: Optional[str] = None) -> dict[str, Any]:
    from custom_agents.worker_response_offloader import format_bounded_work_ledger_answer

    meta = _scrub_metadata(row.metadata)
    raw_answer = meta.get("result_answer")
    if isinstance(raw_answer, Mapping):
        raw_handle = meta.get("offloaded_answer_handle")
        meta["result_answer"] = format_bounded_work_ledger_answer(
            raw_answer,
            offload_handle=raw_handle if isinstance(raw_handle, Mapping) else None,
        )
    return {
        "label": row.label,
        "qualified_label": f"{task_label}.{row.label}" if task_label else row.label,
        "kind": row.label_kind,
        "state": row.state,
        "is_open": row.is_open,
        "summary": row.summary,
        "metadata": meta,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def _serialize_wait(row: WorkLedgerWaitRow, *, task_label: Optional[str] = None) -> dict[str, Any]:
    return {
        "task_label": task_label,
        "wait_kind": row.wait_kind,
        "state": row.state,
        "is_open": row.is_open,
        "deadline_at": row.deadline_at,
        "summary": row.summary,
        "metadata": _scrub_metadata(row.metadata),
        "since_at": row.since_at,
        "updated_at": row.updated_at,
    }


def _serialize_event(row: WorkLedgerEventRow, *, task_label: Optional[str] = None) -> dict[str, Any]:
    return {
        "seq": row.event_seq,
        "task_label": task_label,
        "kind": row.kind,
        "effect": row.effect,
        "summary": row.summary,
        "details": _scrub_metadata(row.details),
        "created_at": row.created_at,
    }


@tool
def inspect_work_ledger(
    label: str = "",
    include_closed: bool = False,
    include_events: bool = True,
    limit: int = 20,
) -> str:
    """Inspect your open tasks, subtasks, questions, attachments, reports, waits, and recent changes by short label.

    Pass a short label such as ``T1``, ``S1``, ``Q1``, ``A1``, ``R1``, or ``T1.S2`` to inspect
    one item in detail, or leave ``label`` empty to list all items visible to this turn.
    Set ``include_closed=True`` to include completed or closed items. Never pass raw NATS
    subjects or chat IDs.
    """

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    ledger = work_ledger_for_agent(agent)
    if ledger is None:
        return json.dumps({"error": "Work ledger is not configured on this agent."})
    current_tid = bound_task_id()
    scope = visibility_scope_for_agent(agent, task_id=current_tid)
    if scope is None:
        return json.dumps({"error": "Work ledger visibility scope could not be verified for this turn."})

    clamped_limit = max(1, min(int(limit or 20), 50))
    open_only = not bool(include_closed)
    visible_tasks = ledger.list_tasks(scope=scope, open_only=open_only)[:clamped_limit]
    visible_task_ids = {t.task_id for t in visible_tasks}
    task_label_map = {t.task_id: t.label for t in visible_tasks}

    cleaned_label = str(label or "").strip()
    if cleaned_label:
        if is_forbidden_raw_transport_id(cleaned_label):
            return json.dumps(
                {
                    "error": "raw_transport_id_forbidden",
                    "message": "Use a short work ledger label (T/S/Q/A/R) instead of a raw NATS subject or chat ID.",
                    "valid_open_labels": ledger.valid_open_labels(scope=scope),
                }
            )
        try:
            resolved = ledger.resolve_label(
                cleaned_label,
                scope=scope,
                expected_kind=None,
                require_open=open_only,
            )
        except LabelResolutionError as exc:
            return json.dumps(
                {
                    "error": exc.code,
                    "label": cleaned_label,
                    "message": str(exc),
                    "valid_open_labels": list(exc.valid_open_labels),
                }
            )
        if resolved.label_row is None:
            task_row = resolved.task
            labels = ledger.list_labels(task_id=task_row.task_id, open_only=open_only)[:clamped_limit]
            waits = ledger.list_waits(task_id=task_row.task_id, open_only=open_only)[:clamped_limit]
            payload: dict[str, Any] = {
                "item": _serialize_task(task_row),
                "labels": [_serialize_label(row, task_label=task_row.label) for row in labels],
                "waits": [_serialize_wait(row, task_label=task_row.label) for row in waits],
            }
            if include_events:
                page = ledger.query_events_since(
                    after_seq=0,
                    scope=scope,
                    task_id=task_row.task_id,
                    limit=clamped_limit,
                    newest_first=True,
                )
                payload["events"] = [
                    _serialize_event(ev, task_label=task_row.label) for ev in page.events
                ]
            return json.dumps(payload)

        label_row = resolved.label_row
        owner_task = resolved.task
        owner_label = owner_task.label
        payload = {
            "item": _serialize_label(label_row, task_label=owner_label),
            "task": _serialize_task(owner_task),
        }
        related_waits = [
            _serialize_wait(w, task_label=owner_label)
            for w in ledger.list_waits(task_id=label_row.task_id, open_only=open_only)
            if w.target_id == label_row.record_id
            or (
                label_row.label_kind == LABEL_KIND_SUBTASK
                and str(w.metadata.get("child_task_id") or "").strip() == label_row.record_id
            )
        ][:clamped_limit]
        if related_waits:
            payload["waits"] = related_waits
        if include_events:
            page = ledger.query_events_since(
                after_seq=0,
                scope=scope,
                task_id=label_row.task_id,
                limit=clamped_limit,
                newest_first=True,
            )
            payload["events"] = [_serialize_event(ev, task_label=owner_label) for ev in page.events]
        return json.dumps(payload)

    labels = [
        lbl for lbl in ledger.list_labels(open_only=open_only) if lbl.task_id in visible_task_ids
    ][:clamped_limit]
    waits = [
        w for w in ledger.list_waits(open_only=open_only) if w.task_id in visible_task_ids
    ][:clamped_limit]
    result: dict[str, Any] = {
        "tasks": [_serialize_task(t) for t in visible_tasks],
        "labels": [_serialize_label(lbl, task_label=task_label_map.get(lbl.task_id)) for lbl in labels],
        "waits": [_serialize_wait(w, task_label=task_label_map.get(w.task_id)) for w in waits],
    }
    if include_events:
        page = ledger.query_events_since(
            after_seq=0,
            scope=scope,
            limit=clamped_limit,
            newest_first=True,
        )
        result["events"] = [
            _serialize_event(ev, task_label=task_label_map.get(ev.task_id or ""))
            for ev in page.events
        ]
    return json.dumps(result)


@tool
def record_task_assumption(
    text: str,
    affects: Optional[list[str]] = None,
    assumption_id: str = "",
) -> str:
    """Record a working assumption for the current task so later steering can mark dependent parts for rework.

    Pass a clear ``text`` statement of the assumption, optional ``affects`` names of sections,
    files, or subtask labels that rely on it, and an optional short ``assumption_id`` (for
    example ``asm_q3_scope``). Recorded assumptions are included in periodic progress
    checkpoints and the final task result.
    """

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "No active agent context is available."})
    task_id = bound_task_id()
    if not task_id:
        return json.dumps({"error": "No active task is bound to this turn."})
    from custom_agents.pending_report_runtime import get_pending_report_runtime

    runtime = get_pending_report_runtime(agent)
    if runtime is None:
        return json.dumps({"error": "Work ledger is not configured on this agent."})
    if runtime.ledger.get_task(task_id) is None:
        return json.dumps({"error": "The current task is not registered in the work ledger."})
    cleaned_text = str(text or "").strip()
    if not cleaned_text:
        return json.dumps({"error": "Assumption text must not be empty."})
    cleaned_affects = [str(item).strip() for item in (affects or ()) if str(item or "").strip()]
    saved = runtime.record_assumption(
        task_id,
        text=cleaned_text,
        affects=cleaned_affects,
        assumption_id=assumption_id.strip() or None,
    )
    return json.dumps({"status": "recorded", "assumption": saved})


PROVIDER = ToolProvider(name="work_ledger", tools=(inspect_work_ledger, record_task_assumption))
