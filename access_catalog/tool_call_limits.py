"""Tool-call budget guardrails for Strands agent invocations."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Callable, Dict, List, Optional

from ua_kernel.tool_presentation_names import CALL_TOOL_NAME
from access_catalog.tool_use_unwrap import (
    NameResolver,
    StreamingToolUseUnwrapper,
    UnwrappedToolUse,
    unwrap_tool_use,
)


def compact_debug_preview(value: Any, *, max_chars: int = 1200) -> str:
    if isinstance(value, str) and len(value) > max_chars:
        # Avoid JSON-escaping an entire large streamed buffer just to keep the first max_chars.
        rendered = json.dumps(value[: max_chars + 16])
        extra = len(value) - max_chars
        return f"{rendered[:max_chars]}...<truncated ~{extra} chars>"
    try:
        rendered = json.dumps(value, sort_keys=True, default=str)
    except (TypeError, ValueError):
        rendered = repr(value)
    if len(rendered) <= max_chars:
        return rendered
    return f"{rendered[:max_chars]}...<truncated {len(rendered) - max_chars} chars>"


def format_tool_count_summary(tool_sequence: List[str]) -> str:
    if not tool_sequence:
        return "none"
    tool_counts = Counter(tool_sequence)
    return ", ".join(
        f"{tool_name} x{count}" for tool_name, count in tool_counts.most_common(5)
    )


def collect_recent_strands_tool_transcript(
    strands_agent: Any,
    *,
    max_blocks: int = 8,
    resolve_name: Optional[NameResolver] = None,
) -> List[Dict[str, Any]]:
    messages = getattr(strands_agent, "messages", None)
    if not messages:
        return []

    blocks: List[Dict[str, Any]] = []
    for message in messages[-12:]:
        role = message.get("role") if isinstance(message, dict) else None
        content_blocks = message.get("content", []) if isinstance(message, dict) else []
        if not isinstance(content_blocks, list):
            continue
        for content_block in content_blocks:
            if not isinstance(content_block, dict):
                continue
            if "toolUse" in content_block and isinstance(content_block["toolUse"], dict):
                tool_use = content_block["toolUse"]
                unwrapped = unwrap_tool_use(tool_use, resolve_name=resolve_name)
                tool_name = unwrapped.name or tool_use.get("name")
                tool_input = unwrapped.inputs if unwrapped.unwrapped and unwrapped.inputs is not None else tool_use.get("input")
                input_keys = sorted(str(key) for key in tool_input.keys()) if isinstance(tool_input, dict) else None
                blocks.append(
                    {
                        "role": role,
                        "event": "toolUse",
                        "name": tool_name,
                        "toolUseId": tool_use.get("toolUseId"),
                        "input_type": type(tool_input).__name__,
                        "input_keys": input_keys,
                        "input_preview": compact_debug_preview(tool_input, max_chars=1200),
                    }
                )
            elif "toolResult" in content_block and isinstance(content_block["toolResult"], dict):
                tool_result = content_block["toolResult"]
                blocks.append(
                    {
                        "role": role,
                        "event": "toolResult",
                        "toolUseId": tool_result.get("toolUseId"),
                        "status": tool_result.get("status"),
                        "content_preview": compact_debug_preview(tool_result.get("content"), max_chars=1200),
                    }
                )
    return blocks[-max_blocks:]


class ToolCallLimitExceeded(RuntimeError):
    """Raised when one Strands invocation exceeds the configured tool-use cap."""

    def __init__(
        self,
        *,
        max_tool_calls: int,
        observed_tool_calls: int,
        tool_sequence: List[str],
        last_attempted_tool: Optional[str],
        recent_tool_uses: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.max_tool_calls = max_tool_calls
        self.observed_tool_calls = observed_tool_calls
        self.tool_sequence = list(tool_sequence)
        self.last_attempted_tool = last_attempted_tool
        self.recent_tool_uses = list(recent_tool_uses or [])
        count_summary = format_tool_count_summary(self.tool_sequence)
        recent_summary = ""
        if self.recent_tool_uses:
            recent_summary = (
                " Recent attempted tools: "
                + compact_debug_preview(self.recent_tool_uses[-3:], max_chars=900)
                + "."
            )
        message = (
            f"Tool call limit exceeded during a single LLM invocation: "
            f"attempted tool call {observed_tool_calls} with limit {max_tool_calls}. "
            f"Last attempted tool: {last_attempted_tool or 'unknown'}. "
            f"Observed tool counts: {count_summary}.{recent_summary}"
        )
        super().__init__(message)


class ToolCallLimitCallbackHandler:
    """Track distinct tool-use events and abort when the cap is exceeded."""

    def __init__(
        self,
        *,
        max_tool_calls: int,
        delegate: Optional[Callable[..., None]] = None,
        raise_on_exceeded: bool = True,
        cancel_callback: Optional[Callable[[], None]] = None,
        resolve_name: Optional[NameResolver] = None,
    ) -> None:
        self.max_tool_calls = max_tool_calls
        self.delegate = delegate
        self.raise_on_exceeded = raise_on_exceeded
        self.cancel_callback = cancel_callback
        self.tool_sequence: List[str] = []
        self.tool_observations: List[Dict[str, Any]] = []
        self._tool_index_by_key: Dict[str, int] = {}
        self._limit_checked: set[str] = set()  # tool keys whose limit check ran (once per call)
        self._limit_error_key: Optional[str] = None
        self._resolve_name = resolve_name
        self._unwrapper = StreamingToolUseUnwrapper(resolve_name=resolve_name)
        self.limit_error: Optional[ToolCallLimitExceeded] = None
        self.last_budget_warning_level: int = 0

    @staticmethod
    def _tool_key(current_tool_use: Dict[str, Any]) -> str:
        tool_use_id = current_tool_use.get("toolUseId")
        if tool_use_id:
            return f"id:{tool_use_id}"
        return f"name:{current_tool_use.get('name') or 'unknown'}"

    @staticmethod
    def _summarize_tool_use(
        current_tool_use: Dict[str, Any],
        *,
        sequence_number: int,
        unwrapped: Optional[UnwrappedToolUse] = None,
    ) -> Dict[str, Any]:
        resolved = unwrapped if unwrapped is not None else unwrap_tool_use(current_tool_use)
        tool_name = resolved.name or str(current_tool_use.get("name") or "unknown")
        tool_input = resolved.inputs if resolved.unwrapped and resolved.inputs is not None else current_tool_use.get("input")
        input_keys = sorted(str(key) for key in tool_input.keys()) if isinstance(tool_input, dict) else None
        return {
            "sequence": sequence_number,
            "name": tool_name,
            "toolUseId": current_tool_use.get("toolUseId"),
            "input_type": type(tool_input).__name__,
            "input_keys": input_keys,
            "input_preview": compact_debug_preview(tool_input, max_chars=1200),
        }

    def __call__(self, **kwargs: Any) -> None:
        if kwargs.get("message") is not None:
            self._unwrapper.reset()
        current_tool_use = kwargs.get("current_tool_use") or {}
        if current_tool_use and current_tool_use.get("name"):
            self._observe_tool_use(current_tool_use)
        if self.delegate is not None:
            self.delegate(**kwargs)

    def _observe_tool_use(self, current_tool_use: Dict[str, Any]) -> None:
        unwrapped = self._unwrapper.unwrap(current_tool_use)
        tool_name = unwrapped.name or str(current_tool_use.get("name") or "unknown")
        tool_key = self._tool_key(current_tool_use)
        existing_index = self._tool_index_by_key.get(tool_key)
        if existing_index is not None:
            self._update_observation(existing_index, tool_key, current_tool_use, unwrapped, tool_name)
        else:
            self.tool_sequence.append(tool_name)
            self._tool_index_by_key[tool_key] = len(self.tool_observations)
            self.tool_observations.append(
                self._summarize_tool_use(
                    current_tool_use,
                    sequence_number=len(self.tool_sequence),
                    unwrapped=unwrapped,
                )
            )
        # A streamed call_tool names its function only once "name" is readable; the stored limit
        # record must name that function, so its check waits for the name or the complete input.
        target_pending = current_tool_use.get("name") == CALL_TOOL_NAME and not unwrapped.name and not unwrapped.complete
        if tool_key not in self._limit_checked and not target_pending:
            self._limit_checked.add(tool_key)
            self._check_limit(tool_key, self._tool_index_by_key[tool_key] + 1, tool_name)

    def _update_observation(
        self,
        existing_index: int,
        tool_key: str,
        current_tool_use: Dict[str, Any],
        unwrapped: UnwrappedToolUse,
        tool_name: str,
    ) -> None:
        name_changed = bool(unwrapped.name and unwrapped.name != self.tool_sequence[existing_index])
        if name_changed and unwrapped.name is not None:
            self.tool_sequence[existing_index] = unwrapped.name
        is_partial_str = isinstance(current_tool_use.get("input"), str) and not unwrapped.complete
        # Only re-summarize when the target name changed or the input completed,
        # avoiding O(N^2) preview rebuilding across thousands of streamed chunks.
        if name_changed or not is_partial_str:
            self.tool_observations[existing_index] = self._summarize_tool_use(
                current_tool_use,
                sequence_number=existing_index + 1,
                unwrapped=unwrapped,
            )
        if name_changed and self._limit_error_key == tool_key and self.limit_error is not None:
            self.limit_error = ToolCallLimitExceeded(
                max_tool_calls=self.max_tool_calls,
                observed_tool_calls=existing_index + 1,
                tool_sequence=self.tool_sequence,
                last_attempted_tool=tool_name,
                recent_tool_uses=self.tool_observations[-8:],
            )

    def _check_limit(self, tool_key: str, observed_tool_calls: int, tool_name: str) -> None:
        """Record and raise the limit error when this call (its 1-based position) is over the cap."""

        if observed_tool_calls <= self.max_tool_calls:
            return
        self._limit_error_key = tool_key
        self.limit_error = ToolCallLimitExceeded(
            max_tool_calls=self.max_tool_calls,
            observed_tool_calls=observed_tool_calls,
            tool_sequence=self.tool_sequence,
            last_attempted_tool=tool_name,
            recent_tool_uses=self.tool_observations[-8:],
        )
        if self.cancel_callback is not None:
            self.cancel_callback()
        if self.raise_on_exceeded:
            raise self.limit_error
