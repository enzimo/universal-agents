"""Capture and deliver a delegated worker's handover before its tool-call limit.

Why: when a delegated worker hits ``max_tool_calls_per_task``, the lead used to
receive only ``"Delegated work paused: ..."`` with none of the worker's
findings or progress. Now:

1. At the 90% tool-call budget warning, ``RuntimeGuardrailsPlugin`` asks a
   delegated worker to include a brief labeled handover (``Found:`` / ``Done:``
   / ``Left:``) in the **same assistant message as its next tool call** — never
   as a text-only reply (which Strands would treat as ``end_turn`` and force
   into the structured turn answer immediately).
2. ``WorkerHandoverCollector`` is the single capture path: it sits in the
   turn's Strands callback chain (and survives approval/timed-wait interrupt
   pauses via ``session.callback_handler``). After the 90% warning fires, it
   collects streamed assistant text (including text streamed right before the
   tool call that trips the limit). Text counts as a worker handover only when
   it includes the ``Found`` label plus at least one of ``Done`` or ``Left``
   (case-insensitive); the latest matching handover wins, and later unlabeled
   narration never overwrites it.
3. If the worker wrote no labeled handover, ``resolve_worker_limit_handover``
   builds a concise, bounded, redacted summary from the task's saved
   ``turn_work_notes`` (falling back to the current turn's tool calls if no
   saved notes exist) and appends any unlabeled post-warning narration only if
   room remains.
4. All text is redacted (via ``redact_coding_text`` and
   ``SensitiveContentRules``) **before** length trimming, and the combined
   paused-subtask answer fits within Protocol 1's existing 2,000-character
   ``outcome.detail`` limit (no message contract change).
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional

from strands.handlers.callback_handler import CompositeCallbackHandler

from access_catalog.tool_call_limits import ToolCallLimitCallbackHandler
from access_catalog.tool_use_unwrap import NameResolver
from custom_agents.turn_work_notes import (
    note_summary,
    redact_coding_text,
    tool_calls_from_messages,
    turn_work_notes,
)
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules

# Invocation-state key pointing to the active WorkerHandoverCollector for a delegated worker turn.
WORKER_HANDOVER_COLLECTOR_KEY = "worker_limit_handover_collector"

# Matches Protocol 1's ``_NOTE_TEXT_MAX = 2000`` for ``outcome.detail`` and ``failure.message``.
WORKER_PAUSED_DETAIL_MAX_CHARS = 2000

# Upper bound on raw streamed text buffered for a single post-warning assistant message.
_MAX_STREAM_BUFFER_CHARS = 16_384
# Cap on the pause/error prefix when a handover is attached so the handover keeps most of the budget.
_MAX_PREFIX_WITH_HANDOVER_CHARS = 450
_MIN_STRAY_NOTE_ROOM_CHARS = 60

WORKER_HANDOVER_INSTRUCTION = (
    "You are a delegated worker nearing your tool-call limit. "
    "If you still need tools, put a short handover note (Found: / Done: / Left:) "
    "in the same message as your next tool call; do not send the note alone. "
    "If you have enough, give your final answer now."
)

_DEFAULT_SENSITIVE_RULES = SensitiveContentRules()

# Recognize structured handover labels without matching casual prose like "I found X" or "Not found: ...".
_FOUND_LABEL_RE = re.compile(
    r"(?im)(?:^[ \t]*#{1,6}[ \t]+(?:\*\*|__)?found(?:\*\*|__)?[ \t]*:?[ \t]*$)"
    r"|(?:(?:^[ \t]*(?:[-*•][ \t]+)?|[.;|][ \t]+)(?:\*\*|__)?found(?:\*\*|__)?[ \t]*:)"
)
_DONE_OR_LEFT_LABEL_RE = re.compile(
    r"(?im)(?:^[ \t]*#{1,6}[ \t]+(?:\*\*|__)?(?:done|left)(?:\*\*|__)?[ \t]*:?[ \t]*$)"
    r"|(?:(?:^[ \t]*(?:[-*•][ \t]+)?|[.;|][ \t]+)(?:\*\*|__)?(?:done|left)(?:\*\*|__)?[ \t]*:)"
)


def build_worker_budget_handover_instruction() -> str:
    """Return the plain-language handover instruction appended to the 90% budget warning."""

    return WORKER_HANDOVER_INSTRUCTION


def is_structured_handover(text: str) -> bool:
    """Return True when ``text`` contains a ``Found`` label plus at least ``Done`` or ``Left``."""

    cleaned = str(text or "").strip()
    if not cleaned:
        return False
    return bool(_FOUND_LABEL_RE.search(cleaned) and _DONE_OR_LEFT_LABEL_RE.search(cleaned))


def _extract_assistant_message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, Mapping):
            text = block.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text)
    return "\n".join(parts).strip()


class WorkerHandoverCollector:
    """Stream-based callback handler capturing a delegated worker's post-90% handover text."""

    def __init__(
        self,
        *,
        tool_call_limit_handler: Optional[ToolCallLimitCallbackHandler] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._handover_requested = False
        self._current_chunks: list[str] = []
        self._current_chars = 0
        self._latest_handover: Optional[str] = None
        self._latest_post_warning_text: Optional[str] = None
        self._tool_call_limit_handler = tool_call_limit_handler

    @property
    def handover_requested(self) -> bool:
        with self._lock:
            return self._handover_requested

    @property
    def observed_tool_calls(self) -> int:
        handler = self._tool_call_limit_handler
        if handler is None:
            return 0
        return len(handler.tool_sequence)

    def mark_handover_requested(self) -> None:
        """Enable handover capture once the 90% tool-call budget warning fires."""

        with self._lock:
            if not self._handover_requested:
                self._handover_requested = True
                self._current_chunks.clear()
                self._current_chars = 0

    def reset_stream_buffer(self) -> None:
        """Clear any partial streamed chunks (for example on an inline model retry)."""

        with self._lock:
            self._current_chunks.clear()
            self._current_chars = 0

    def __call__(self, **kwargs: Any) -> None:
        with self._lock:
            if not self._handover_requested:
                return
            limit_tripped = (
                self._tool_call_limit_handler is not None
                and self._tool_call_limit_handler.limit_error is not None
            )
            if limit_tripped:
                # ToolCallLimitCallbackHandler cancelled the run: preserve whatever
                # assistant text was streamed before cancellation and ignore Strands'
                # synthetic "Cancelled by user" assistant message.
                if self._current_chunks:
                    self._record_text_locked("".join(self._current_chunks))
                    self._current_chunks.clear()
                    self._current_chars = 0
                return
            data = kwargs.get("data")
            if isinstance(data, str) and data:
                remaining = _MAX_STREAM_BUFFER_CHARS - self._current_chars
                if remaining > 0:
                    chunk = data[:remaining]
                    self._current_chunks.append(chunk)
                    self._current_chars += len(chunk)
            message = kwargs.get("message")
            if isinstance(message, Mapping):
                role = str(message.get("role") or "").strip().lower()
                if role == "assistant":
                    streamed_text = "".join(self._current_chunks).strip()
                    msg_text = _extract_assistant_message_text(message)
                    if streamed_text and (not msg_text or msg_text == "Cancelled by user"):
                        self._record_text_locked(streamed_text)
                    elif msg_text and msg_text != "Cancelled by user":
                        self._record_text_locked(msg_text)
                self._current_chunks.clear()
                self._current_chars = 0

    def _record_text_locked(self, text: str) -> None:
        cleaned = str(text or "").strip()
        if not cleaned:
            return
        self._latest_post_warning_text = cleaned
        if is_structured_handover(cleaned):
            self._latest_handover = cleaned

    def snapshot(self) -> tuple[Optional[str], Optional[str]]:
        """Return ``(latest_labeled_handover, latest_stray_text)`` including uncommitted stream text."""

        with self._lock:
            handover = self._latest_handover
            stray = self._latest_post_warning_text
            pending = "".join(self._current_chunks).strip()
            if pending:
                stray = pending
                if is_structured_handover(pending):
                    handover = pending
            return handover, stray


def _iter_callback_handlers(callback_handler: Any) -> Iterable[Any]:
    if callback_handler is None:
        return
    if isinstance(callback_handler, CompositeCallbackHandler):
        for child in callback_handler.handlers:
            yield from _iter_callback_handlers(child)
        return
    yield callback_handler
    delegate = getattr(callback_handler, "delegate", None)
    if delegate is not None:
        yield from _iter_callback_handlers(delegate)


def find_tool_call_limit_handler(callback_handler: Any) -> Optional[ToolCallLimitCallbackHandler]:
    """Locate the turn's ``ToolCallLimitCallbackHandler`` inside a callback chain."""

    for candidate in _iter_callback_handlers(callback_handler):
        if isinstance(candidate, ToolCallLimitCallbackHandler):
            return candidate
    return None


def find_worker_handover_collector(callback_handler: Any) -> Optional[WorkerHandoverCollector]:
    """Locate the turn's ``WorkerHandoverCollector`` inside a callback chain."""

    for candidate in _iter_callback_handlers(callback_handler):
        if isinstance(candidate, WorkerHandoverCollector):
            return candidate
    return None


def resolve_budget_observed_count(
    observed: int,
    invocation_state: Optional[Mapping[str, Any]],
) -> int:
    """Keep the budget warning count in sync with cumulative tool calls across interrupt pauses."""

    if not isinstance(invocation_state, Mapping):
        return observed
    collector = invocation_state.get(WORKER_HANDOVER_COLLECTOR_KEY)
    if isinstance(collector, WorkerHandoverCollector):
        return max(observed, collector.observed_tool_calls)
    return observed


def apply_worker_handover_to_budget_warning(
    warning: dict[str, Any],
    *,
    invocation_state: Optional[Mapping[str, Any]],
    level: int,
) -> bool:
    """Attach the 90% worker handover request to ``warning`` and arm the stream collector."""

    if level < 90 or not isinstance(invocation_state, Mapping):
        return False
    turn_context = invocation_state.get("turn_decision_structured_output_context")
    is_delegated_worker = bool(
        isinstance(turn_context, Mapping) and turn_context.get("is_delegated_worker")
    )
    collector = invocation_state.get(WORKER_HANDOVER_COLLECTOR_KEY)
    if not is_delegated_worker and not isinstance(collector, WorkerHandoverCollector):
        return False
    if isinstance(collector, WorkerHandoverCollector):
        collector.mark_handover_requested()
    instruction = build_worker_budget_handover_instruction()
    existing_message = str(warning.get("message") or "").strip()
    warning["message"] = f"{existing_message} {instruction}".strip() if existing_message else instruction
    hints = warning.get("mitigation_hints")
    if isinstance(hints, list):
        hints.append(
            "include a brief Found / Done / Left handover in the same message as your next tool call"
        )
    warning["handover_requested"] = True
    return True


def redact_handover_text(
    text: str,
    *,
    rules: Optional[SensitiveContentRules] = None,
) -> str:
    """Redact secrets and sensitive content BEFORE any length truncation."""

    raw = str(text or "")
    if not raw:
        return ""
    bounded_raw = raw[:_MAX_STREAM_BUFFER_CHARS]
    step1 = redact_coding_text(bounded_raw)
    active_rules = rules if isinstance(rules, SensitiveContentRules) else _DEFAULT_SENSITIVE_RULES
    step2, _ = active_rules.redact(step1)
    return step2.strip()


def _trim_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars == 1:
        return "…"
    return cleaned[: max_chars - 1].rstrip() + "…"


def _format_tool_call_bullet(call: Mapping[str, Any]) -> str:
    tool_name = str(call.get("tool") or "unknown").strip() or "unknown"
    status = str(call.get("status") or "unknown").strip() or "unknown"
    preview = str(call.get("input") or "").strip()
    result_preview = str(call.get("result_preview") or "").strip()
    line = f"- {tool_name} ({status})"
    if preview:
        line += f": {preview}"
    if result_preview:
        line += f" -> {result_preview}"
    return line


def summarize_saved_work_notes(
    notes: Sequence[TaskHistoryEntry],
    *,
    fallback_tool_calls: Sequence[Mapping[str, Any]] = (),
    tool_sequence: Sequence[str] = (),
    stray_text: Optional[str] = None,
    max_chars: int = 1400,
    rules: Optional[SensitiveContentRules] = None,
) -> str:
    """Build a concise, bounded, redacted summary from saved ``turn_work_notes``."""

    header = "No handover written by worker. Saved work notes:"
    body_lines: list[str] = []

    if notes:
        # Render up to the 3 most recent saved turns, prioritizing the newest work.
        recent_notes = list(notes[-3:])
        for idx, entry in enumerate(reversed(recent_notes)):
            details = entry.details if isinstance(entry.details, Mapping) else {}
            summary = note_summary(details)
            turn_label = "Latest turn" if idx == 0 else f"Earlier turn (-{idx})"
            body_lines.append(f"{turn_label}: {summary}")
            calls = [c for c in (details.get("tool_calls") or []) if isinstance(c, Mapping)]
            # Keep the most recent calls per note so recent progress is visible inside the bound.
            shown_calls = calls[-8:] if idx == 0 else calls[-3:]
            if len(calls) > len(shown_calls):
                body_lines.append(f"- ({len(calls) - len(shown_calls)} earlier tool call(s) omitted)")
            for call in shown_calls:
                body_lines.append(_format_tool_call_bullet(call))
            hidden = int(details.get("tool_calls_not_shown") or 0)
            if hidden > 0:
                body_lines.append(f"- (+{hidden} more tool call(s) not shown in note)")
            for sent in (details.get("sent") or [])[-3:]:
                if str(sent or "").strip():
                    body_lines.append(f"- sent {sent}")
    elif fallback_tool_calls:
        body_lines.append(f"Latest turn called {len(fallback_tool_calls)} tool(s):")
        for call in list(fallback_tool_calls)[-8:]:
            body_lines.append(_format_tool_call_bullet(call))
    elif tool_sequence:
        counts: dict[str, int] = {}
        for name in tool_sequence:
            counts[name] = counts.get(name, 0) + 1
        top = ", ".join(f"{name} x{count}" for name, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8])
        body_lines.append(f"Observed tool calls ({len(tool_sequence)} total): {top}.")

    if not body_lines:
        body_lines.append("No saved tool calls recorded for this turn.")

    # Redact every line BEFORE length trimming.
    redacted_lines = [redact_handover_text(header, rules=rules)]
    for line in body_lines:
        redacted_line = redact_handover_text(line, rules=rules)
        if redacted_line:
            redacted_lines.append(redacted_line)

    assembled = redacted_lines[0]
    for line in redacted_lines[1:]:
        candidate = f"{assembled}\n{line}"
        if len(candidate) > max_chars:
            remaining = max_chars - len(assembled) - 1
            if remaining > 24:
                assembled = f"{assembled}\n{_trim_text(line, remaining)}"
            break
        assembled = candidate

    # Append stray unlabeled post-warning narration only if meaningful room remains (C04).
    redacted_stray = redact_handover_text(stray_text or "", rules=rules)
    if redacted_stray:
        stray_prefix = "\nLast worker note: "
        remaining = max_chars - len(assembled) - len(stray_prefix)
        if remaining >= _MIN_STRAY_NOTE_ROOM_CHARS:
            assembled = f"{assembled}{stray_prefix}{_trim_text(redacted_stray, remaining)}"

    return _trim_text(assembled, max_chars)


def resolve_worker_limit_handover(
    *,
    collector: Optional[WorkerHandoverCollector],
    task: Optional[Task],
    messages: Optional[Sequence[Any]] = None,
    limit_error: Optional[Any] = None,
    exclude_tool_names: Iterable[str] = (),
    resolve_name: Optional[NameResolver] = None,
    rules: Optional[SensitiveContentRules] = None,
    max_chars: int = 1500,
) -> str:
    """Resolve the redacted, bounded handover text for a delegated worker at its tool limit."""

    labeled_handover: Optional[str] = None
    stray_text: Optional[str] = None
    if collector is not None:
        labeled_handover, stray_text = collector.snapshot()

    if labeled_handover:
        redacted = redact_handover_text(labeled_handover, rules=rules)
        if redacted:
            return _trim_text(redacted, max_chars)

    notes = turn_work_notes(task)
    fallback_calls: list[dict[str, Any]] = []
    if not notes and messages:
        fallback_calls = tool_calls_from_messages(
            messages,
            exclude_tool_names=exclude_tool_names,
            resolve_name=resolve_name,
        )
    tool_sequence = list(getattr(limit_error, "tool_sequence", None) or ())
    return summarize_saved_work_notes(
        notes,
        fallback_tool_calls=fallback_calls,
        tool_sequence=tool_sequence,
        stray_text=stray_text,
        max_chars=max_chars,
        rules=rules,
    )


def _append_handover_within_limit(
    prefix: str,
    *,
    handover: Optional[str],
    max_chars: int,
    rules: Optional[SensitiveContentRules] = None,
) -> str:
    clean_handover = redact_handover_text(handover or "", rules=rules)
    if not clean_handover:
        return prefix
    separator = "\n\nWorker handover:\n"
    redacted_prefix = redact_handover_text(prefix, rules=rules) or prefix
    prefix_cap = min(_MAX_PREFIX_WITH_HANDOVER_CHARS, max(80, max_chars // 3))
    bounded_prefix = _trim_text(redacted_prefix, prefix_cap)
    handover_budget = max_chars - len(bounded_prefix) - len(separator)
    if handover_budget <= 16:
        return _trim_text(redacted_prefix, max_chars)
    bounded_handover = _trim_text(clean_handover, handover_budget)
    return f"{bounded_prefix}{separator}{bounded_handover}"


def build_paused_subtask_answer(
    error_message: str,
    *,
    handover: Optional[str] = None,
    max_chars: int = WORKER_PAUSED_DETAIL_MAX_CHARS,
    rules: Optional[SensitiveContentRules] = None,
) -> str:
    """Format a delegated worker's paused answer with optional bounded, redacted handover."""

    base = f"Delegated work paused: {error_message}"
    if not handover or not str(handover).strip():
        return base
    return _append_handover_within_limit(base, handover=handover, max_chars=max_chars, rules=rules)


def append_handover_to_failure_message(
    base_message: str,
    *,
    handover: Optional[str] = None,
    max_chars: int = WORKER_PAUSED_DETAIL_MAX_CHARS,
    rules: Optional[SensitiveContentRules] = None,
) -> str:
    """Append a bounded, redacted worker handover to a tool-limit failure message."""

    if not handover or not str(handover).strip():
        return base_message
    return _append_handover_within_limit(base_message, handover=handover, max_chars=max_chars, rules=rules)


__all__ = [
    "WORKER_HANDOVER_COLLECTOR_KEY",
    "WORKER_HANDOVER_INSTRUCTION",
    "WORKER_PAUSED_DETAIL_MAX_CHARS",
    "WorkerHandoverCollector",
    "append_handover_to_failure_message",
    "apply_worker_handover_to_budget_warning",
    "build_paused_subtask_answer",
    "build_worker_budget_handover_instruction",
    "find_tool_call_limit_handler",
    "find_worker_handover_collector",
    "is_structured_handover",
    "redact_handover_text",
    "resolve_budget_observed_count",
    "resolve_worker_limit_handover",
    "summarize_saved_work_notes",
]
