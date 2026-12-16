"""Strands callback helpers for runtime activity and local diagnostics."""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from typing import Any, Callable, Dict, Optional, TextIO

from custom_agents.tool_use_unwrap import NameResolver, StreamingToolUseUnwrapper
from custom_messages.enums import TaskActivityStage, TaskActivityType
from knowledge_base.sensitive_content import SensitiveContentRules

LOGGER = logging.getLogger(__name__)

_FINGERPRINT_EDGE_CHARS = 64
THINKING_DEFAULT_MAX_CHARS = 180
THINKING_DEFAULT_DEBOUNCE_SECONDS = 1.5
_MAX_THINKING_BUFFER_CHARS = 2048
_MIN_BOUNDARY_FLUSH_CHARS = 24
_THINKING_SCAN_LOOKBACK_CHARS = 128

_FENCED_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```.*$", re.DOTALL)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MARKDOWN_LINE_PREFIX_RE = re.compile(r"(?m)^\s*(?:#{1,6}\s+|>\s+|[-*+]\s+)")
# Require whitespace or a newline after sentence punctuation so a reasoning
# chunk ending mid-token after a period (e.g. a JWT's "header.") is never
# flushed early before the rest of the token arrives (C11).
_SENTENCE_BOUNDARY_RE = re.compile(r"(?:[.!?]\s+|\n\n|\r?\n)")
_LAST_WHITESPACE_RE = re.compile(r"\s+(?=\S*$)")
_EXCESSIVE_ELLIPSIS_RE = re.compile(r"(?:\.+…+[.…]*|…+\.+[.…]*|\.{4,}|…{2,})")
_MIN_FORCED_FRAGMENT_WORDS = 3
_MIN_FORCED_FRAGMENT_CHARS = 15
_SENTENCE_END_CHARS = (".", "!", "?")
_TRAILING_SENSITIVE_TAIL_CHARS = 64
# Unambiguous alternating pattern run on the bounded trailing slice so mid-sentence
# timed flushes hold back partial payment cards or IBANs without any exponential
# backtracking on long hyphenated runs (F2, C22).
_TRAILING_SENSITIVE_GROUP_RE = re.compile(
    r"(?:\b[A-Z]{2}\d{2}(?:[ -]+[A-Z0-9]{1,4})*|\b\d+(?:[ -]+\d+)*)[\s-]*$"
)
_SENSITIVE_CONTENT_RULES = SensitiveContentRules()


def _collapse_thinking_text(raw_text: Any) -> str:
    """Strip code fences, ANSI escapes, control chars, and collapse whitespace."""

    text = str(raw_text or "")
    if not text.strip():
        return ""
    text = _FENCED_CODE_BLOCK_RE.sub(" ", text)
    text = _UNCLOSED_FENCE_RE.sub(" ", text)
    text = _ANSI_ESCAPE_RE.sub("", text)
    text = _CONTROL_CHARS_RE.sub(" ", text)
    text = text.replace("`", "")
    text = _MARKDOWN_LINE_PREFIX_RE.sub("", text)
    collapsed = " ".join(text.split())
    if not collapsed or not any(ch.isalnum() for ch in collapsed):
        return ""
    return collapsed


def _truncate_thinking_text(collapsed: str, *, max_chars: int) -> str:
    limit = max(20, int(max_chars))
    normalized = _EXCESSIVE_ELLIPSIS_RE.sub("…", collapsed)
    if len(normalized) <= limit:
        return normalized
    cutoff = normalized[: limit - 1]
    last_space = cutoff.rfind(" ")
    if last_space >= limit // 2:
        cutoff = cutoff[:last_space]
    trimmed = cutoff.rstrip(" ,;:-.…")
    if not trimmed:
        trimmed = cutoff.rstrip(" ")
    return trimmed + "…"


def _is_tiny_incomplete_fragment(snippet: str) -> bool:
    """Return True for tiny mid-sentence orphan tails (e.g. 'The user') on forced flushes."""

    stripped = snippet.strip()
    if not stripped:
        return True
    if stripped.endswith(_SENTENCE_END_CHARS):
        return False
    return (
        len(stripped.split()) < _MIN_FORCED_FRAGMENT_WORDS
        and len(stripped) < _MIN_FORCED_FRAGMENT_CHARS
    )


def _sanitize_thinking_with_findings(
    raw_text: Any,
    *,
    max_chars: int = THINKING_DEFAULT_MAX_CHARS,
    lookback: str = "",
) -> tuple[str, tuple[str, ...]]:
    """Return ``(sanitized_snippet, blocked_kinds)``; snippet is empty if blocked or noise."""

    raw_str = str(raw_text or "")
    collapsed = _collapse_thinking_text(raw_str)
    if not collapsed:
        return "", ()
    # Scan the full collapsed text and direct raw look-back concatenation
    # (never inserting a synthetic space) before truncation so secrets split
    # across the length cutoff or across adjacent flushes are caught (C11).
    texts_to_scan = [collapsed]
    if lookback:
        bridged = _collapse_thinking_text(lookback + raw_str)
        if bridged:
            texts_to_scan.append(bridged)
    scan = _SENSITIVE_CONTENT_RULES.scan(*texts_to_scan)
    if scan.is_blocked:
        kinds = tuple(sorted({finding.kind for finding in scan.blocked}))
        return "", kinds
    return _truncate_thinking_text(collapsed, max_chars=max_chars), ()


def sanitize_thinking_snippet(
    raw_text: Any,
    *,
    max_chars: int = THINKING_DEFAULT_MAX_CHARS,
) -> str:
    """Condense and sanitize provider reasoning text into a short plain-text snippet.

    Strips fenced code blocks, ANSI escapes, control characters, and inline
    backticks, drops any snippet with blocked sensitive content (API keys,
    credentials, payment cards, IBANs, SSNs via ``SensitiveContentRules``),
    and trims cleanly to ``max_chars`` characters.
    """

    snippet, _ = _sanitize_thinking_with_findings(raw_text, max_chars=max_chars)
    return snippet


def _has_unclosed_code_fence(text: str, *, in_fenced_code_block: bool = False) -> bool:
    return (text.count("```") + (1 if in_fenced_code_block else 0)) % 2 == 1


def _last_boundary_end(text: str, *, min_chars: int = _MIN_BOUNDARY_FLUSH_CHARS) -> int:
    """End offset of the latest sentence or paragraph boundary after ``min_chars``."""

    best = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(text):
        end = match.end()
        if end >= min_chars:
            best = end
    return best


def _last_whitespace_split(text: str) -> int:
    """Offset after the last safe whitespace run so trailing tokens and digit/IBAN runs stay buffered."""

    search_text = text
    tail_start = max(0, len(text) - _TRAILING_SENSITIVE_TAIL_CHARS)
    tail = text[tail_start:]
    group_match = _TRAILING_SENSITIVE_GROUP_RE.search(tail)
    if group_match is not None:
        cut_at = tail_start + group_match.start()
        if tail_start > 0 and group_match.start() == 0:
            # A >64-char uninterrupted digit/separator run starts before tail_start; walk back linearly.
            while cut_at > 0 and (text[cut_at - 1].isdigit() or text[cut_at - 1] in " -"):
                cut_at -= 1
        search_text = text[:cut_at]
        if not search_text:
            return 0
        if search_text[-1].isspace():
            return len(search_text)
    match = _LAST_WHITESPACE_RE.search(search_text)
    return match.end() if match is not None else 0


def _extract_reasoning_delta(kwargs: Dict[str, Any]) -> str:
    """Read normalized ``reasoningText`` only (C09).

    Strands ``process_stream`` emits ``ModelStreamChunkEvent`` (raw ``event``)
    and ``ReasoningTextStreamEvent`` (``reasoningText``) as two separate
    callback invocations for every reasoning delta, so reading only
    ``reasoningText`` matches ``TerminalReasoningCallbackHandler`` and avoids
    counting every delta twice.
    """

    reasoning_text = kwargs.get("reasoningText")
    return str(reasoning_text) if reasoning_text else ""


def _input_fingerprint(raw_input: Any) -> tuple[int, str, str]:
    """O(1) fingerprint for a streamed string input (length, head, tail); dumps mappings once."""

    if isinstance(raw_input, str):
        text = raw_input
    elif raw_input is None:
        text = ""
    else:
        try:
            text = json.dumps(raw_input, sort_keys=True, default=str)
        except (TypeError, ValueError):
            text = str(raw_input)
    return len(text), text[:_FINGERPRINT_EDGE_CHARS], text[-_FINGERPRINT_EDGE_CHARS:]


class ActivityPhaseCallbackHandler:
    """Emit coarse tool phase updates and, for TeamLead only, condensed thinking snippets."""

    def __init__(
        self,
        *,
        emit_activity: Callable[..., None],
        task_id: Optional[str],
        resolve_name: Optional[NameResolver] = None,
        is_team_lead: bool = False,
        thinking_debounce_seconds: float = THINKING_DEFAULT_DEBOUNCE_SECONDS,
        thinking_max_chars: int = THINKING_DEFAULT_MAX_CHARS,
        monotonic: Callable[[], float] = time.monotonic,
        emit_telemetry_action: Optional[Callable[[Dict[str, Any]], None]] = None,
        action_context: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.emit_activity = emit_activity
        self.emit_telemetry_action = emit_telemetry_action
        self._action_context: Dict[str, Any] = dict(action_context or {})
        self._proposed_call_seq = 0
        self.task_id = task_id
        self.is_team_lead = bool(is_team_lead)
        self.thinking_debounce_seconds = max(0.0, float(thinking_debounce_seconds))
        self.thinking_max_chars = max(20, int(thinking_max_chars))
        self._monotonic = monotonic
        self._thinking_buffer: str = ""
        self._thinking_started_at: Optional[float] = None
        self._last_thinking_emit: Optional[float] = None
        self._last_thinking_summary: str = ""
        self._thinking_lookback: str = ""
        self._in_fenced_code_block: bool = False
        self._thinking_suppressed_for_message: bool = False
        self.previous_tool_use: Optional[Dict[str, Any]] = None
        # The call streaming now, (toolUseId, tool_name) and its (len, head, tail) fingerprint:
        # its chunks emit once in O(1). Only that call is remembered, and a finished message clears
        # it, so a later step that reuses the id (some model servers do) is reported again, even
        # with the same input.
        self._streaming: Optional[tuple[tuple[str, str], tuple[int, str, str]]] = None
        self._unwrapper = StreamingToolUseUnwrapper(resolve_name=resolve_name)

    def __call__(self, **kwargs: Any) -> None:
        message_ended = kwargs.get("message") is not None
        turn_completed = bool(kwargs.get("complete") or kwargs.get("result") is not None)
        if self.is_team_lead:
            delta = _extract_reasoning_delta(kwargs)
            if delta:
                self._handle_reasoning_delta(delta)
        if message_ended:
            self._streaming = None  # a model step (or its tool results) ended
            self._unwrapper.reset()
        current_tool_use = kwargs.get("current_tool_use") or {}
        has_tool_use = bool(current_tool_use and current_tool_use.get("name"))
        if self.is_team_lead and (has_tool_use or message_ended or turn_completed):
            self._flush_thinking(force=True, at_tool_start=has_tool_use)
            if message_ended or turn_completed:
                self._thinking_started_at = None
                self._thinking_lookback = ""
                self._in_fenced_code_block = False
                self._thinking_suppressed_for_message = False
        if not has_tool_use:
            return
        unwrapped = self._unwrapper.unwrap(current_tool_use)
        if not unwrapped.name:
            if not unwrapped.complete:
                # Streaming call_tool chunks before the target name is readable wait until it arrives.
                return
            tool_name = str(current_tool_use.get("name") or "")
        else:
            tool_name = unwrapped.name
        if self._already_reported(current_tool_use, tool_name):
            return
        summary, detail = self._classify_tool_use(tool_name)
        self.emit_activity(
            activity_type=TaskActivityType.TOOL_PHASE,
            stage=TaskActivityStage.RUNNING,
            task_id=self.task_id,
            summary=summary,
            detail=detail,
            details={"tool_name": tool_name},
        )
        if self.emit_telemetry_action is not None:
            self._emit_proposed_action(current_tool_use, tool_name)

    def _emit_proposed_action(self, tool_use: Dict[str, Any], tool_name: str) -> None:
        try:
            from custom_agents.telemetry_capture import (
                build_action_record,
                derive_action_id,
            )

            self._proposed_call_seq += 1
            raw_tool_use_id = str(tool_use.get("toolUseId") or "").strip() or None
            step_call_id = str(tool_use.get("step_tool_call_id") or "").strip() or None
            ctx = self._action_context
            action_id = derive_action_id(
                step_call_id,
                agent_id=ctx.get("agent_id"),
                turn_id=ctx.get("turn_id"),
                call_seq=self._proposed_call_seq,
                raw_tool_use_id=raw_tool_use_id,
            )
            record = build_action_record(
                action_id=action_id,
                tool_name=tool_name,
                phase="proposed",
                raw_tool_use_id=raw_tool_use_id,
                tool_input=tool_use.get("input"),
                team_id=ctx.get("team_id"),
                owner_canonical_user_id=ctx.get("owner_canonical_user_id"),
                visibility_scope=str(ctx.get("visibility_scope") or "private_unowned"),
                conversation_id=ctx.get("conversation_id"),
                top_level_task_id=ctx.get("top_level_task_id") or self.task_id,
                task_id=self.task_id,
                parent_task_id=ctx.get("parent_task_id"),
                objective_id=ctx.get("objective_id"),
                agent_id=ctx.get("agent_id"),
                agent_name=ctx.get("agent_name"),
                named_agent_type=ctx.get("named_agent_type"),
                status="proposed",
                capture_settings=ctx.get("capture_settings"),
            )
            assert self.emit_telemetry_action is not None
            self.emit_telemetry_action(record)
        except Exception:  # noqa: BLE001 - telemetry capture never interrupts callbacks
            LOGGER.debug(
                "Ignored telemetry proposed action capture error. event=telemetry_proposed_action_error tool=%s",
                tool_name,
                exc_info=True,
            )

    def _suppress_thinking_for_message(self, reasons: tuple[str, ...]) -> None:
        self._thinking_suppressed_for_message = True
        self._thinking_buffer = ""
        self._thinking_lookback = ""
        self._in_fenced_code_block = False
        LOGGER.info(
            "Dropped sensitive TeamLead thinking snippet for the rest of this message. "
            "event=thinking_snippet_dropped task_id=%s reasons=%s",
            self.task_id or "-",
            ",".join(reasons) if reasons else "blocked",
        )

    def _consume_carried_code_fence(self) -> bool:
        """Discard interior text of a >2KB fenced code block until its closing fence arrives (F1)."""

        if not self._in_fenced_code_block:
            return False
        close_idx = self._thinking_buffer.find("```")
        if close_idx < 0:
            return True
        self._thinking_buffer = self._thinking_buffer[close_idx + 3 :]
        self._in_fenced_code_block = False
        return False

    def _handle_reasoning_delta(self, delta: str) -> None:
        if self._thinking_suppressed_for_message:
            return
        now = self._monotonic()
        if self._thinking_started_at is None:
            self._thinking_started_at = now
        self._thinking_buffer += delta
        if self._consume_carried_code_fence():
            if len(self._thinking_buffer) > _MAX_THINKING_BUFFER_CHARS:
                # Stay bounded inside a >2KB fenced code block while keeping enough tail
                # to match a closing "```" split across delta boundaries.
                self._thinking_buffer = self._thinking_buffer[-_MAX_THINKING_BUFFER_CHARS:]
            return
        if len(self._thinking_buffer) > _MAX_THINKING_BUFFER_CHARS:
            cut = len(self._thinking_buffer) - _MAX_THINKING_BUFFER_CHARS
            trimmed = self._thinking_buffer[cut:]
            first_space = next((idx for idx, ch in enumerate(trimmed) if ch.isspace()), -1)
            if first_space >= 0:
                keep_start = cut + first_space
                while keep_start < len(self._thinking_buffer) and self._thinking_buffer[keep_start].isspace():
                    keep_start += 1
            else:
                keep_start = len(self._thinking_buffer)
            dropped = self._thinking_buffer[:keep_start]
            kept = self._thinking_buffer[keep_start:]
            # Scan the dropped overflow together with prior lookback and the leading seam
            # of the kept tail so secrets spanning the 2048-char boundary cannot leak (F1).
            _, blocked = _sanitize_thinking_with_findings(
                dropped + kept[:_THINKING_SCAN_LOOKBACK_CHARS],
                max_chars=self.thinking_max_chars,
                lookback=self._thinking_lookback,
            )
            if blocked:
                self._suppress_thinking_for_message(blocked)
                return
            self._thinking_lookback = (self._thinking_lookback + dropped)[-_THINKING_SCAN_LOOKBACK_CHARS:]
            if dropped.count("```") % 2 == 1:
                self._in_fenced_code_block = not self._in_fenced_code_block
            self._thinking_buffer = kept
            if self._consume_carried_code_fence():
                return
        if _has_unclosed_code_fence(
            self._thinking_buffer,
            in_fenced_code_block=self._in_fenced_code_block,
        ):
            return
        has_paragraph = "\n\n" in self._thinking_buffer
        if self._last_thinking_emit is None:
            eager_boundary = _last_boundary_end(self._thinking_buffer)
            time_ready = (now - self._thinking_started_at) >= self.thinking_debounce_seconds
            first_boundary = has_paragraph or eager_boundary > 0 or len(self._thinking_buffer) >= self.thinking_max_chars
            if first_boundary or time_ready:
                boundary_end = _last_boundary_end(self._thinking_buffer, min_chars=1) if time_ready else eager_boundary
                self._flush_thinking(force=False, now=now, boundary_end=boundary_end)
            return
        if (now - self._last_thinking_emit) >= self.thinking_debounce_seconds:
            boundary_end = _last_boundary_end(self._thinking_buffer, min_chars=1)
            self._flush_thinking(force=False, now=now, boundary_end=boundary_end)

    def _flush_thinking(
        self,
        *,
        force: bool,
        now: Optional[float] = None,
        boundary_end: int = 0,
        at_tool_start: bool = False,
    ) -> None:
        if self._thinking_suppressed_for_message:
            self._thinking_buffer = ""
            return
        if self._consume_carried_code_fence():
            if force:
                self._thinking_buffer = ""
            return
        if not self._thinking_buffer.strip():
            if force:
                self._thinking_buffer = ""
            return
        if not force and boundary_end > 0 and boundary_end < len(self._thinking_buffer):
            raw_chunk = self._thinking_buffer[:boundary_end]
            self._thinking_buffer = self._thinking_buffer[boundary_end:].lstrip()
        elif not force and boundary_end == 0:
            # Never split a trailing partial word/token during a timed flush (C10).
            split_at = _last_whitespace_split(self._thinking_buffer)
            if split_at == 0:
                return
            raw_chunk = self._thinking_buffer[:split_at]
            self._thinking_buffer = self._thinking_buffer[split_at:]
        else:
            raw_chunk = self._thinking_buffer
            self._thinking_buffer = ""
        snippet, blocked = _sanitize_thinking_with_findings(
            raw_chunk,
            max_chars=self.thinking_max_chars,
            lookback=self._thinking_lookback,
        )
        if blocked:
            self._suppress_thinking_for_message(blocked)
            return
        # Keep the raw tail with original whitespace so direct concatenation on
        # the next flush preserves tokens split across flush boundaries (C11).
        if raw_chunk:
            self._thinking_lookback = (self._thinking_lookback + raw_chunk)[-_THINKING_SCAN_LOOKBACK_CHARS:]
        if not snippet or snippet == self._last_thinking_summary:
            return
        # Suppress tiny incomplete trailing fragments on mid-sentence forced flushes
        # at tool start only AFTER secret scanning and lookback updates have run (C10, C11, F1, F2).
        if force and at_tool_start and _is_tiny_incomplete_fragment(snippet):
            return
        emit_time = self._monotonic() if now is None else now
        self._last_thinking_emit = emit_time
        self._last_thinking_summary = snippet
        # THINKING stays out of team-wide user_visible dashboards and notices (C01);
        # only the conversation-progress endpoint reads it for the active root task.
        self.emit_activity(
            activity_type=TaskActivityType.THINKING,
            stage=TaskActivityStage.RUNNING,
            task_id=self.task_id,
            summary=snippet,
            detail=None,
            user_visible=False,
            details={"kind": "thinking"},
        )

    def _already_reported(self, current_tool_use: Dict[str, Any], tool_name: str) -> bool:
        """Whether this streamed piece continues a call already reported (and remember it)."""

        tool_use_id = current_tool_use.get("toolUseId")
        if not tool_use_id:
            normalized_tool_use = dict(current_tool_use)
            repeated = self.previous_tool_use == normalized_tool_use
            self.previous_tool_use = normalized_tool_use
            return repeated
        call_key = (str(tool_use_id), tool_name)
        fingerprint = _input_fingerprint(current_tool_use.get("input"))
        previous = self._streaming[1] if self._streaming is not None and self._streaming[0] == call_key else None
        self._streaming = (call_key, fingerprint)
        if previous is None:
            return False
        prev_len, prev_head, prev_tail = previous
        cur_len, cur_head, cur_tail = fingerprint
        if cur_len < prev_len or not cur_head.startswith(prev_head):
            return False
        if cur_len == prev_len and cur_tail != prev_tail:
            return False
        return True

    @staticmethod
    def _classify_tool_use(tool_name: str) -> tuple[str, str]:
        normalized = tool_name.strip().lower()
        if any(token in normalized for token in ("search", "exa", "web", "browser")):
            return "Researching references.", f"Using `{tool_name}` to gather external information."
        if any(token in normalized for token in ("read", "file", "cat", "rg", "grep", "codebase")):
            return "Inspecting codebase.", f"Using `{tool_name}` to inspect local files or code."
        if any(token in normalized for token in ("shell", "bash", "pytest", "test", "uv")):
            return "Running verification.", f"Using `{tool_name}` to execute a shell or validation step."
        if any(token in normalized for token in ("agent", "instantiate", "team_template")):
            return "Starting specialist agent.", f"Using `{tool_name}` to create or coordinate a worker."
        return "Using a tool.", f"Using `{tool_name}` as part of task execution."


class TerminalReasoningCallbackHandler:
    """Print provider-exposed reasoning deltas to a local terminal stream."""

    def __init__(self, *, stream: TextIO | None = None, label: str = "[provider reasoning] ") -> None:
        self.stream = stream or sys.stderr
        self.label = label
        self._started = False

    def __call__(self, **kwargs: Any) -> None:
        reasoning_text = kwargs.get("reasoningText")
        if reasoning_text:
            if not self._started:
                print(self.label, end="", file=self.stream, flush=True)
                self._started = True
            print(str(reasoning_text), end="", file=self.stream, flush=True)

        if self._started and (kwargs.get("complete") or kwargs.get("result") is not None):
            print("", file=self.stream, flush=True)
            self._started = False


class TerminalReasoningDiagnosticsCallbackHandler:
    """Count callback-level reasoning events without logging reasoning text."""

    def __init__(
        self,
        *,
        logger: Any,
        agent_id: str,
        task_id: Optional[str],
    ) -> None:
        self.logger = logger
        self.agent_id = agent_id
        self.task_id = task_id or "-"
        self.callback_calls = 0
        self.callback_keys: set[str] = set()
        self.raw_event_keys: set[str] = set()
        self.raw_delta_keys: set[str] = set()
        self.raw_reasoning_chunks = 0
        self.raw_reasoning_text_chars = 0
        self.raw_reasoning_signature_chunks = 0
        self.raw_reasoning_redacted_chunks = 0
        self.normalized_reasoning_events = 0
        self.normalized_reasoning_chars = 0
        self.normalized_reasoning_signature_events = 0
        self.normalized_reasoning_redacted_events = 0
        self.raw_text_chunks = 0
        self.raw_text_chars = 0
        self.normalized_data_events = 0
        self.normalized_data_chars = 0
        self._logged_summary = False

    def __call__(self, **kwargs: Any) -> None:
        self.callback_calls += 1
        self.callback_keys.update(str(key) for key in kwargs.keys())
        self._count_raw_stream_event(kwargs.get("event"))
        self._count_normalized_callback_event(kwargs)

        if kwargs.get("result") is not None:
            self.log_summary()

    def _count_raw_stream_event(self, event: Any) -> None:
        if not isinstance(event, dict):
            return
        self.raw_event_keys.update(str(key) for key in event.keys())
        delta = event.get("contentBlockDelta", {}).get("delta", {})
        if not isinstance(delta, dict):
            return
        self.raw_delta_keys.update(str(key) for key in delta.keys())
        text = delta.get("text")
        if text:
            self.raw_text_chunks += 1
            self.raw_text_chars += len(str(text))

        reasoning = delta.get("reasoningContent")
        if not isinstance(reasoning, dict):
            return
        self.raw_reasoning_chunks += 1
        if reasoning.get("text"):
            self.raw_reasoning_text_chars += len(str(reasoning["text"]))
        if reasoning.get("signature"):
            self.raw_reasoning_signature_chunks += 1
        if reasoning.get("redactedContent"):
            self.raw_reasoning_redacted_chunks += 1

    def _count_normalized_callback_event(self, kwargs: dict[str, Any]) -> None:
        reasoning_text = kwargs.get("reasoningText")
        if reasoning_text:
            self.normalized_reasoning_events += 1
            self.normalized_reasoning_chars += len(str(reasoning_text))
        if kwargs.get("reasoning_signature"):
            self.normalized_reasoning_signature_events += 1
        if kwargs.get("reasoningRedactedContent"):
            self.normalized_reasoning_redacted_events += 1
        data = kwargs.get("data")
        if data:
            self.normalized_data_events += 1
            self.normalized_data_chars += len(str(data))

    def log_summary(self) -> None:
        if self._logged_summary:
            return
        self._logged_summary = True
        log_method = self.logger.info
        if self.raw_reasoning_chunks == 0 and self.normalized_reasoning_events == 0:
            log_method = self.logger.warning
        elif self.raw_reasoning_chunks > 0 and self.normalized_reasoning_events == 0:
            log_method = self.logger.warning

        log_method(
            "[%s] Terminal reasoning diagnostics summary: task_id=%s "
            "callback_calls=%s raw_reasoning_chunks=%s raw_reasoning_text_chars=%s "
            "raw_reasoning_signature_chunks=%s raw_reasoning_redacted_chunks=%s "
            "normalized_reasoning_events=%s normalized_reasoning_chars=%s "
            "normalized_reasoning_signature_events=%s normalized_reasoning_redacted_events=%s "
            "raw_text_chunks=%s raw_text_chars=%s normalized_data_events=%s normalized_data_chars=%s "
            "callback_keys=%s raw_event_keys=%s raw_delta_keys=%s",
            self.agent_id,
            self.task_id,
            self.callback_calls,
            self.raw_reasoning_chunks,
            self.raw_reasoning_text_chars,
            self.raw_reasoning_signature_chunks,
            self.raw_reasoning_redacted_chunks,
            self.normalized_reasoning_events,
            self.normalized_reasoning_chars,
            self.normalized_reasoning_signature_events,
            self.normalized_reasoning_redacted_events,
            self.raw_text_chunks,
            self.raw_text_chars,
            self.normalized_data_events,
            self.normalized_data_chars,
            sorted(self.callback_keys),
            sorted(self.raw_event_keys),
            sorted(self.raw_delta_keys),
        )
