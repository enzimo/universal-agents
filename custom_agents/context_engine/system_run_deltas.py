"""Compact run-delta context block for ownerless/internal system_automation runs.

Reads recent run records from ``ConversationStore`` and emits a bounded,
credential-redacted, structurally fenced ``<system_run_deltas>`` summary
(status, timestamp, compact outcome/error) without projecting personal memory
or raw chat history.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import logging
from typing import Any, Optional

from custom_agents.token_estimation import estimate_tokens
from custom_agents.turn_provenance import SYSTEM_RUN_DELTAS_TAG, neutralize_fence_tags
from custom_agents.turn_work_notes import redact_coding_text
from custom_agents.verified_sender import sanitize_single_line_metadata
from ua_kernel.redaction import redact_text

_LOGGER = logging.getLogger(__name__)

DEFAULT_SYSTEM_RUN_DELTAS_MAX_RUNS = 5
DEFAULT_SYSTEM_RUN_DELTAS_MAX_TOKENS = 240
_MAX_OUTCOME_CHARS = 160


def _clean_delta_text(value: object, *, max_chars: int = _MAX_OUTCOME_CHARS) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    redacted = redact_coding_text(redact_text(raw))
    neutralized = neutralize_fence_tags(redacted)
    return sanitize_single_line_metadata(neutralized, fallback="", max_chars=max_chars)


def _format_run_delta_line(turn: Mapping[str, Any]) -> Optional[str]:
    task_id = _clean_delta_text(turn.get("task_id"), max_chars=64)
    status = _clean_delta_text(turn.get("task_status") or turn.get("status") or "unknown", max_chars=32)
    ts = _clean_delta_text(
        turn.get("completed_at") or turn.get("updated_at") or turn.get("created_at") or "",
        max_chars=40,
    )
    error_text = _clean_delta_text(turn.get("error_summary") or turn.get("error") or "", max_chars=_MAX_OUTCOME_CHARS)
    answer_text = _clean_delta_text(
        turn.get("final_answer_text") or turn.get("summary_text") or "",
        max_chars=_MAX_OUTCOME_CHARS,
    )
    if error_text:
        detail = f"error: {error_text}"
    elif answer_text:
        detail = answer_text
    else:
        detail = "(no outcome recorded)"
    prefix_parts = [p for p in (ts, f"status={status}", f"task={task_id}" if task_id else "") if p]
    return f"- [{' | '.join(prefix_parts)}] {detail}"


_HUMAN_ORIGIN_CLASSES = frozenset({"person_request", "human_lead"})


def _is_person_owned_or_human_turn(turn: Mapping[str, Any]) -> bool:
    if str(turn.get("owner_canonical_user_id") or "").strip():
        return True
    raw_req = turn.get("requester_type")
    req_val = str(getattr(raw_req, "value", raw_req) or "").strip().lower()
    if req_val == "user_req":
        return True
    origin_val = str(turn.get("origin_class") or "").strip().lower()
    if origin_val in _HUMAN_ORIGIN_CLASSES:
        return True
    return False


def build_system_run_deltas(
    conversation_store: Any,
    conversation_id: Optional[str],
    *,
    exclude_task_id: Optional[str] = None,
    max_runs: int = DEFAULT_SYSTEM_RUN_DELTAS_MAX_RUNS,
    max_tokens: int = DEFAULT_SYSTEM_RUN_DELTAS_MAX_TOKENS,
    estimate_tokens_fn: Optional[Callable[[str], int]] = None,
) -> str:
    """Build a bounded ``<system_run_deltas>`` summary of recent system runs from ``ConversationStore``."""

    clean_conv = str(conversation_id or "").strip()
    if conversation_store is None or not clean_conv:
        return ""
    limit = max(1, int(max_runs or DEFAULT_SYSTEM_RUN_DELTAS_MAX_RUNS))
    budget = max(48, int(max_tokens or DEFAULT_SYSTEM_RUN_DELTAS_MAX_TOKENS))
    estimator = estimate_tokens_fn or estimate_tokens
    excluded = str(exclude_task_id or "").strip()

    # Never pull run deltas from a person-owned conversation thread.
    get_thread = getattr(conversation_store, "get_thread", None)
    if callable(get_thread):
        try:
            thread = get_thread(clean_conv)
        except Exception as exc:  # noqa: BLE001 - optional Layer-4 deltas must never abort assembly
            _LOGGER.warning(
                "Failed to read thread ownership for system_run_deltas; omitting deltas. "
                "event=system_run_deltas_thread_check_failed conversation_id=%s error=%s",
                clean_conv,
                exc,
            )
            return ""
        if isinstance(thread, Mapping) and str(thread.get("owner_canonical_user_id") or "").strip():
            return ""

    rows: list[Mapping[str, Any]] = []
    getter = getattr(conversation_store, "get_recent_turns", None)
    if callable(getter):
        try:
            raw_rows = getter(
                clean_conv,
                limit=limit + (2 if excluded else 0),
                include_pending_delivery=True,
                include_memory_review_turns=False,
            )
            rows = [r for r in (raw_rows or ()) if isinstance(r, Mapping)]
        except Exception as exc:  # noqa: BLE001 - optional Layer-4 deltas must never abort assembly
            _LOGGER.warning(
                "Failed to load recent runs for system_run_deltas; omitting deltas. "
                "event=system_run_deltas_load_failed conversation_id=%s error=%s",
                clean_conv,
                exc,
            )
            return ""
    else:
        return ""

    filtered = [
        row
        for row in rows
        if (not excluded or str(row.get("task_id") or "").strip() != excluded)
        and not _is_person_owned_or_human_turn(row)
    ]
    if not filtered:
        return ""
    recent = filtered[-limit:]

    open_tag = f'<{SYSTEM_RUN_DELTAS_TAG} read_only="true">'
    close_tag = f"</{SYSTEM_RUN_DELTAS_TAG}>"
    formatted = [line for row in recent if (line := _format_run_delta_line(row))]
    if not formatted:
        return ""

    selected_rev: list[str] = []
    for line in reversed(formatted):
        candidate_lines = [line, *reversed(selected_rev)]
        candidate_doc = "\n".join([open_tag, *candidate_lines, close_tag])
        if estimator(candidate_doc) <= budget:
            selected_rev.append(line)
            continue
        if not selected_rev:
            max_line_chars = max(40, (budget - estimator(f"{open_tag}\n{close_tag}") - 4) * 3)
            clipped = line[:max_line_chars].rstrip() + "…" if len(line) > max_line_chars else line
            selected_rev.append(clipped)
        break

    selected = list(reversed(selected_rev))
    if not selected:
        return ""
    body = neutralize_fence_tags("\n".join(selected))
    return f"{open_tag}\n{body}\n{close_tag}"


__all__ = [
    "DEFAULT_SYSTEM_RUN_DELTAS_MAX_RUNS",
    "DEFAULT_SYSTEM_RUN_DELTAS_MAX_TOKENS",
    "build_system_run_deltas",
]
