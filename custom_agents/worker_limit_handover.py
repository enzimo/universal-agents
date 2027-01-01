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
from custom_agents._ports import TOOL_CALL_SCOPE_PORT
from custom_agents.turn_work_notes import (
    ENDED_BY_TOOL_LIMIT,
    note_summary,
    redact_coding_text,
    tool_calls_from_messages,
    turn_work_notes,
)
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules

# Invocation-state keys for the active tool-call limit handler and worker handover collector.
TOOL_CALL_LIMIT_HANDLER_KEY = "tool_call_limit_handler"
WORKER_HANDOVER_COLLECTOR_KEY = "worker_limit_handover_collector"

# Separator shared with failure-message formatting so wire serialization can prioritize handovers.
WORKER_HANDOVER_SEPARATOR = "\n\nWorker handover:\n"

# Matches Protocol 1's ``_NOTE_TEXT_MAX = 2000`` for ``outcome.detail`` and ``failure.message``.
WORKER_PAUSED_DETAIL_MAX_CHARS = 2000

# Upper bound on raw streamed text buffered for a single post-warning assistant message.
_MAX_STREAM_BUFFER_CHARS = 16_384
# Cap on the pause/error prefix when a handover is attached so the handover keeps most of the budget.
_MAX_PREFIX_WITH_HANDOVER_CHARS = 450
_MIN_STRAY_NOTE_ROOM_CHARS = 60
_MAX_UNREAD_GUIDANCE_NOTE_CHARS = 350
_MIN_UNREAD_GUIDANCE_NOTE_CHARS = 120

WORKER_HANDOVER_INSTRUCTION = (
    "You are a delegated worker nearing your tool-call limit. "
    "If you still need tools, put a short handover note with Found:, Done:, and Left: "
    "each on its own line in the same message as your next tool call; do not send the note alone. "
    "If you have enough, give your final answer now."
)

_DEFAULT_SENSITIVE_RULES = SensitiveContentRules()

# Recognize structured handover labels (on separate lines or one-line formats) without matching
# casual prose like "I found X" or "Not found: ...".
_FOUND_LABEL_RE = re.compile(
    r"(?im)(?:^[ \t]*(?P<heading>#{1,6}[ \t]+(?:\*\*|__)?found(?:\*\*|__)?[ \t]*:?[ \t]*)$)"
    r"|(?:^[ \t]*(?P<line>(?:[-*•][ \t]+)?(?:\*\*|__)?found(?:\*\*|__)?[ \t]*:))"
    r"|(?:[.;|/,][ \t]*(?P<sep>(?:\*\*|__)?found(?:\*\*|__)?[ \t]*:))"
)
_DONE_OR_LEFT_LABEL_RE = re.compile(
    r"(?im)(?:^[ \t]*(?P<heading>#{1,6}[ \t]+(?:\*\*|__)?(?:done|left)(?:\*\*|__)?[ \t]*:?[ \t]*)$)"
    r"|(?:^[ \t]*(?P<line>(?:[-*•][ \t]+)?(?:\*\*|__)?(?:done|left)(?:\*\*|__)?[ \t]*:))"
    r"|(?:[.;|/,][ \t]*(?P<sep>(?:\*\*|__)?(?:done|left)(?:\*\*|__)?[ \t]*:))"
    r"|(?:[ \t]+(?P<inline>(?:\*\*|__)?(?:done|left)(?:\*\*|__)?[ \t]*:))"
)


def build_worker_budget_handover_instruction() -> str:
    """Return the plain-language handover instruction appended to the 90% budget warning."""

    return WORKER_HANDOVER_INSTRUCTION


def _label_match_start(match: re.Match[str]) -> int:
    for group_name in ("heading", "line", "sep", "inline"):
        if group_name in match.re.groupindex:
            start = match.start(group_name)
            if start >= 0:
                return start
    return match.start()


def _is_line_start_label(match: re.Match[str]) -> bool:
    return (
        ("heading" in match.re.groupindex and match.start("heading") >= 0)
        or ("line" in match.re.groupindex and match.start("line") >= 0)
    )


def _is_done_label(match: re.Match[str]) -> bool:
    return "done" in match.group(0).lower()


def _is_left_label(match: re.Match[str]) -> bool:
    return "left" in match.group(0).lower()


def extract_structured_handover(text: str) -> Optional[str]:
    """Return the last labelled handover starting at its earliest label, or ``None``.

    Accepts ``Found:`` / ``Done:`` / ``Left:`` on separate lines or on one line
    (separated by ``/``, ``,``, ``;``, ``|``, or spaces once a ``Found`` label
    matched). When a message contains more than one labelled handover, starts a
    new handover only at a line-initial ``Found`` label that follows both a
    ``Done`` and a ``Left`` label of the earlier handover and is itself
    followed by ``Done`` or ``Left``; any other ``Found`` stays part of the
    current handover.
    """

    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    found_matches = list(_FOUND_LABEL_RE.finditer(cleaned))
    if not found_matches:
        return None
    dl_matches = list(_DONE_OR_LEFT_LABEL_RE.finditer(cleaned))
    if not dl_matches:
        return None
    current_start = min(_label_match_start(found_matches[0]), _label_match_start(dl_matches[0]))
    current_found_end = found_matches[0].end()
    for candidate in found_matches[1:]:
        if not _is_line_start_label(candidate):
            continue
        cand_start = _label_match_start(candidate)
        between_dl = [
            m for m in dl_matches if current_found_end <= _label_match_start(m) < cand_start
        ]
        has_prior_done = any(_is_done_label(m) for m in between_dl)
        has_prior_left = any(_is_left_label(m) for m in between_dl)
        if not (has_prior_done and has_prior_left):
            continue
        has_following_dl = any(_label_match_start(m) >= candidate.end() for m in dl_matches)
        if not has_following_dl:
            continue
        current_start = cand_start
        current_found_end = candidate.end()
    return cleaned[current_start:].strip() or None


def is_structured_handover(text: str) -> bool:
    """Return True when ``text`` contains a ``Found`` label plus at least ``Done`` or ``Left``."""

    return extract_structured_handover(text) is not None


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
    def tool_call_limit_handler(self) -> Optional[ToolCallLimitCallbackHandler]:
        return self._tool_call_limit_handler

    @property
    def handover_requested(self) -> bool:
        with self._lock:
            return self._handover_requested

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
                and (
                    self._tool_call_limit_handler.cancel_callback is not None
                    or self._tool_call_limit_handler.raise_on_exceeded
                )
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
        handover = extract_structured_handover(cleaned)
        if handover is not None:
            self._latest_handover = handover

    def snapshot(self) -> tuple[Optional[str], Optional[str]]:
        """Return ``(latest_labeled_handover, latest_stray_text)`` including uncommitted stream text."""

        with self._lock:
            handover = self._latest_handover
            stray = self._latest_post_warning_text
            pending = "".join(self._current_chunks).strip()
            if pending:
                stray = pending
                pending_handover = extract_structured_handover(pending)
                if pending_handover is not None:
                    handover = pending_handover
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


def in_tool_script_scope() -> bool:
    """Return True when the current tool call is running inside ``run_tool_script``."""

    return TOOL_CALL_SCOPE_PORT.is_bound() and bool(TOOL_CALL_SCOPE_PORT.require().in_tool_script())


def resolve_turn_tool_call_limit_handler(
    invocation_state: Optional[Mapping[str, Any]],
) -> tuple[Optional[ToolCallLimitCallbackHandler], bool]:
    """Return ``(limit_handler, has_turn_override)`` from ``invocation_state``.

    When ``TOOL_CALL_LIMIT_HANDLER_KEY`` is present in ``invocation_state``, the turn
    explicitly supplies its authoritative enforced ``ToolCallLimitCallbackHandler`` (or
    ``None`` when no tool-call limit applies to this turn). Otherwise falls back to a
    ``WorkerHandoverCollector``'s attached handler when present.
    """

    if not isinstance(invocation_state, Mapping):
        return None, False
    if TOOL_CALL_LIMIT_HANDLER_KEY in invocation_state:
        candidate = invocation_state.get(TOOL_CALL_LIMIT_HANDLER_KEY)
        if isinstance(candidate, ToolCallLimitCallbackHandler):
            return candidate, True
        return None, True
    collector = invocation_state.get(WORKER_HANDOVER_COLLECTOR_KEY)
    if isinstance(collector, WorkerHandoverCollector) and collector.tool_call_limit_handler is not None:
        return collector.tool_call_limit_handler, True
    return None, False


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


def _trim_handover_preserving_tail(text: str, max_chars: int) -> str:
    """Trim a structured handover to ``max_chars`` while keeping ``Done:``/``Left:`` intact."""

    if max_chars <= 0:
        return ""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    found_matches = list(_FOUND_LABEL_RE.finditer(cleaned))
    if not found_matches:
        return _trim_text(cleaned, max_chars)
    first_found_end = found_matches[0].end()
    dl_after_found = [
        m for m in _DONE_OR_LEFT_LABEL_RE.finditer(cleaned) if _label_match_start(m) >= first_found_end
    ]
    if not dl_after_found:
        return _trim_text(cleaned, max_chars)

    tail_starts: list[int] = [_label_match_start(dl_after_found[0])]
    left_matches = [m for m in dl_after_found if _is_left_label(m)]
    if left_matches:
        last_left_start = _label_match_start(left_matches[-1])
        if last_left_start != tail_starts[0]:
            tail_starts.append(last_left_start)

    min_head_chars = min(48, max(16, max_chars // 4))
    sep = "\n"
    for tail_start in tail_starts:
        tail = cleaned[tail_start:].strip()
        head_raw = cleaned[:tail_start].rstrip()
        head_budget = max_chars - len(sep) - len(tail)
        if head_budget >= min_head_chars:
            return f"{_trim_text(head_raw, head_budget)}{sep}{tail}"

    last_tail_start = tail_starts[-1]
    head_raw = cleaned[:last_tail_start].rstrip()
    tail_raw = cleaned[last_tail_start:].strip()
    usable = max_chars - len(sep)
    if usable >= 32:
        head_budget = max(16, usable // 2)
        tail_budget = usable - head_budget
        return f"{_trim_text(head_raw, head_budget)}{sep}{_trim_text(tail_raw, tail_budget)}"
    return _trim_text(cleaned, max_chars)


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


def _select_newest_lines_within_budget(
    lines: Sequence[str],
    *,
    budget: int,
    total_calls: int,
) -> list[str]:
    """Keep the newest tool-call lines within ``budget`` (trimming oldest first, F5)."""

    if not lines or budget <= 0:
        return []
    selected_rev: list[str] = []
    used = 0
    for line in reversed(lines):
        sep_cost = 1 if selected_rev else 0
        if used + sep_cost + len(line) <= budget:
            selected_rev.append(line)
            used += sep_cost + len(line)
        else:
            break
    if not selected_rev:
        newest = _trim_text(lines[-1], budget)
        selected = [newest] if newest else []
    else:
        selected = list(reversed(selected_rev))

    omitted = max(0, total_calls - len(selected))
    if omitted > 0:
        omitted_line = f"- ({omitted} earlier tool call(s) omitted)"
        total_len = sum(len(item) for item in selected) + max(0, len(selected) - 1)
        while len(selected) > 1 and total_len + 1 + len(omitted_line) > budget:
            removed = selected.pop(0)
            total_len -= len(removed) + 1
            omitted = max(0, total_calls - len(selected))
            omitted_line = f"- ({omitted} earlier tool call(s) omitted)"
        if total_len + 1 + len(omitted_line) <= budget:
            return [omitted_line, *selected]
    return selected


def _format_unread_guidance_note(
    unread_guidance: Optional[str],
    *,
    rules: Optional[SensitiveContentRules] = None,
) -> str:
    """Format unread guidance received after the tool-call limit into a compact, redacted note (F1)."""

    raw = str(unread_guidance or "").strip()
    if not raw:
        return ""
    cleaned_lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("<<<") and stripped.endswith(">>>"):
            continue
        if stripped.startswith("> "):
            stripped = stripped[2:].strip()
        elif stripped == ">":
            continue
        if stripped:
            cleaned_lines.append(stripped)
    body = redact_handover_text(" ".join(cleaned_lines) if cleaned_lines else raw, rules=rules)
    if not body:
        return ""
    return f"Unread guidance arrived after tool limit (not acted on): {body}"


def _attach_unread_guidance(
    handover_text: str,
    *,
    unread_guidance: Optional[str],
    max_chars: int,
    rules: Optional[SensitiveContentRules] = None,
    preserve_handover_tail: bool = False,
) -> str:
    trim_handover = _trim_handover_preserving_tail if preserve_handover_tail else _trim_text
    guidance_note = _format_unread_guidance_note(unread_guidance, rules=rules)
    if not guidance_note:
        return trim_handover(handover_text, max_chars)
    clean_handover = handover_text.strip()
    note_cap = min(_MAX_UNREAD_GUIDANCE_NOTE_CHARS, max(80, max_chars // 3))
    if not clean_handover:
        return _trim_text(guidance_note, min(note_cap, max_chars))
    sep = "\n"
    full_bounded_note = _trim_text(guidance_note, note_cap)
    if len(clean_handover) + len(sep) + len(full_bounded_note) <= max_chars:
        return f"{clean_handover}{sep}{full_bounded_note}"
    # Shorten the guidance note first (the sender already has its text) before
    # trimming the worker's handover, keeping at least the label and a preview.
    note_floor = min(
        len(full_bounded_note),
        _MIN_UNREAD_GUIDANCE_NOTE_CHARS,
        max(60, max_chars // 4),
    )
    slack = max_chars - len(sep) - len(clean_handover)
    if slack >= note_floor:
        bounded_note = _trim_text(guidance_note, min(note_cap, slack))
        return f"{clean_handover}{sep}{bounded_note}"
    bounded_note = _trim_text(guidance_note, note_floor)
    main_budget = max_chars - len(sep) - len(bounded_note)
    if main_budget <= 24:
        return _trim_text(bounded_note, max_chars)
    return f"{trim_handover(clean_handover, main_budget)}{sep}{bounded_note}"


def summarize_saved_work_notes(
    notes: Sequence[TaskHistoryEntry],
    *,
    current_turn_calls: Sequence[Mapping[str, Any]] = (),
    fallback_tool_calls: Sequence[Mapping[str, Any]] = (),
    tool_sequence: Sequence[str] = (),
    stray_text: Optional[str] = None,
    max_chars: int = 1400,
    rules: Optional[SensitiveContentRules] = None,
) -> str:
    """Build a concise, bounded, redacted summary from saved ``turn_work_notes`` and current turn calls."""

    header = redact_handover_text("No handover written by worker. Saved work notes:", rules=rules)
    live_calls = [c for c in (current_turn_calls or fallback_tool_calls) if isinstance(c, Mapping)]

    latest_summary_line = ""
    latest_calls: list[Mapping[str, Any]] = []
    latest_hidden_after = 0
    latest_sent: list[str] = []
    older_notes: list[TaskHistoryEntry] = []

    if notes:
        newest = notes[-1]
        newest_details = newest.details if isinstance(newest.details, Mapping) else {}
        saved_calls = [c for c in (newest_details.get("tool_calls") or []) if isinstance(c, Mapping)]
        saved_hidden = int(newest_details.get("tool_calls_not_shown") or 0)
        newest_is_current_limit_note = str(newest_details.get("ended_by") or "") == ENDED_BY_TOOL_LIMIT
        if live_calls and (newest_is_current_limit_note or saved_hidden > 0 or len(live_calls) > len(saved_calls)):
            if newest_is_current_limit_note:
                summary_details = {**newest_details, "tool_calls": live_calls, "tool_calls_not_shown": 0}
                latest_summary_line = f"Latest turn: {note_summary(summary_details)}"
                latest_sent = [str(s) for s in (newest_details.get("sent") or []) if str(s or "").strip()]
                older_notes = list(notes[:-1])[-2:]
            else:
                latest_summary_line = f"Latest turn called {len(live_calls)} tool(s):"
                older_notes = list(notes[-2:])
            latest_calls = live_calls
        else:
            latest_summary_line = f"Latest turn: {note_summary(newest_details)}"
            latest_calls = saved_calls
            latest_hidden_after = saved_hidden
            latest_sent = [str(s) for s in (newest_details.get("sent") or []) if str(s or "").strip()]
            older_notes = list(notes[:-1])[-2:]
    elif live_calls:
        latest_summary_line = f"Latest turn called {len(live_calls)} tool(s):"
        latest_calls = live_calls
    elif tool_sequence:
        counts: dict[str, int] = {}
        for name in tool_sequence:
            counts[name] = counts.get(name, 0) + 1
        top = ", ".join(
            f"{name} x{count}"
            for name, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        )
        latest_summary_line = f"Observed tool calls ({len(tool_sequence)} total): {top}."
    else:
        latest_summary_line = "No saved tool calls recorded for this turn."

    assembled = header
    redacted_summary = redact_handover_text(latest_summary_line, rules=rules)
    if redacted_summary and len(assembled) + 1 + len(redacted_summary) <= max_chars:
        assembled = f"{assembled}\n{redacted_summary}"
    elif redacted_summary:
        remaining = max_chars - len(assembled) - 1
        if remaining > 16:
            assembled = f"{assembled}\n{_trim_text(redacted_summary, remaining)}"

    notes_truncated = False
    # Keep the latest turn's trailing calls, trimming oldest first when room is tight (F5).
    if latest_calls:
        trailing_redacted = [
            redacted
            for call in latest_calls[-8:]
            if (redacted := redact_handover_text(_format_tool_call_bullet(call), rules=rules))
        ]
        remaining_for_calls = max_chars - len(assembled) - 1
        chosen_call_lines = _select_newest_lines_within_budget(
            trailing_redacted,
            budget=remaining_for_calls,
            total_calls=len(latest_calls),
        )
        kept_call_bullets = sum(1 for line in chosen_call_lines if not line.startswith("- ("))
        if kept_call_bullets < len(trailing_redacted):
            notes_truncated = True
        for line in chosen_call_lines:
            candidate = f"{assembled}\n{line}"
            if len(candidate) <= max_chars:
                assembled = candidate

    trailing_lines: list[str] = []
    if latest_hidden_after > 0:
        trailing_lines.append(f"- (+{latest_hidden_after} more tool call(s) not shown in note)")
    for sent in latest_sent[-3:]:
        trailing_lines.append(f"- sent {sent}")
    for offset, entry in enumerate(reversed(older_notes), start=1):
        details = entry.details if isinstance(entry.details, Mapping) else {}
        trailing_lines.append(f"Earlier turn (-{offset}): {note_summary(details)}")
        calls = [c for c in (details.get("tool_calls") or []) if isinstance(c, Mapping)]
        shown = calls[-3:]
        if len(calls) > len(shown):
            trailing_lines.append(f"- ({len(calls) - len(shown)} earlier tool call(s) omitted)")
        for call in shown:
            trailing_lines.append(_format_tool_call_bullet(call))
        hidden = int(details.get("tool_calls_not_shown") or 0)
        if hidden > 0:
            trailing_lines.append(f"- (+{hidden} more tool call(s) not shown in note)")
        for sent in (details.get("sent") or [])[-3:]:
            if str(sent or "").strip():
                trailing_lines.append(f"- sent {sent}")

    for raw_line in trailing_lines:
        redacted_line = redact_handover_text(raw_line, rules=rules)
        if not redacted_line:
            continue
        candidate = f"{assembled}\n{redacted_line}"
        if len(candidate) > max_chars:
            notes_truncated = True
            remaining = max_chars - len(assembled) - 1
            if remaining > 24:
                assembled = f"{assembled}\n{_trim_text(redacted_line, remaining)}"
            break
        assembled = candidate

    # Append stray unlabeled post-warning narration only if work notes did not fill the budget
    # and meaningful room remains (C04).
    redacted_stray = redact_handover_text(stray_text or "", rules=rules)
    if redacted_stray and not notes_truncated:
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
    unread_guidance: Optional[str] = None,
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
            return _attach_unread_guidance(
                redacted,
                unread_guidance=unread_guidance,
                max_chars=max_chars,
                rules=rules,
                preserve_handover_tail=True,
            )

    notes = turn_work_notes(task)
    current_turn_calls: list[dict[str, Any]] = []
    if messages:
        current_turn_calls = tool_calls_from_messages(
            messages,
            exclude_tool_names=exclude_tool_names,
            resolve_name=resolve_name,
            rules=rules,
        )
    tool_sequence = list(getattr(limit_error, "tool_sequence", None) or ())
    guidance_reserve = 0
    if unread_guidance and str(unread_guidance).strip():
        guidance_reserve = min(_MAX_UNREAD_GUIDANCE_NOTE_CHARS, max(80, max_chars // 3)) + 1
    summary_budget = max(120, max_chars - guidance_reserve)
    summary = summarize_saved_work_notes(
        notes,
        current_turn_calls=current_turn_calls,
        tool_sequence=tool_sequence,
        stray_text=stray_text,
        max_chars=summary_budget,
        rules=rules,
    )
    return _attach_unread_guidance(
        summary,
        unread_guidance=unread_guidance,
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
    separator = WORKER_HANDOVER_SEPARATOR
    redacted_prefix = redact_handover_text(prefix, rules=rules) or prefix
    prefix_cap = min(_MAX_PREFIX_WITH_HANDOVER_CHARS, max(80, max_chars // 3))
    bounded_prefix = _trim_text(redacted_prefix, prefix_cap)
    handover_budget = max_chars - len(bounded_prefix) - len(separator)
    if handover_budget <= 16:
        return _trim_text(redacted_prefix, max_chars)
    bounded_handover = (
        _trim_handover_preserving_tail(clean_handover, handover_budget)
        if is_structured_handover(clean_handover)
        else _trim_text(clean_handover, handover_budget)
    )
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
    "TOOL_CALL_LIMIT_HANDLER_KEY",
    "WORKER_HANDOVER_COLLECTOR_KEY",
    "WORKER_HANDOVER_INSTRUCTION",
    "WORKER_HANDOVER_SEPARATOR",
    "WORKER_PAUSED_DETAIL_MAX_CHARS",
    "WorkerHandoverCollector",
    "append_handover_to_failure_message",
    "apply_worker_handover_to_budget_warning",
    "build_paused_subtask_answer",
    "build_worker_budget_handover_instruction",
    "extract_structured_handover",
    "find_tool_call_limit_handler",
    "find_worker_handover_collector",
    "in_tool_script_scope",
    "is_structured_handover",
    "redact_handover_text",
    "resolve_turn_tool_call_limit_handler",
    "resolve_worker_limit_handover",
    "summarize_saved_work_notes",
]
