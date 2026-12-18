"""Pure helpers for unwrapping ``call_tool(name, inputs)`` tool uses.

Kept in a leaf module (importing only the stdlib and ``CALL_TOOL_NAME``) so
executors, stream callbacks, turn work notes, context filters and tool-call
limit trackers can import it at module top without pulling in Strands hooks,
runtime guardrails or tool loading.

Security invariant: a model's direct tool name is bounded by the model API,
whereas ``call_tool``'s ``name`` argument is an ordinary string. Every target
name is checked once here against ``is_valid_tool_name`` (ASCII letters,
digits, underscore, hyphen, dot and colon, at most ``MAX_TOOL_NAME_CHARS``).
Any invalid name is rejected without repeating the untrusted text in errors,
and ``unwrap_tool_use`` returns ``name=None`` so every stream, note, and log
reader falls back to ``call_tool``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ua_kernel.tool_presentation_names import CALL_TOOL_NAME

NameResolver = Callable[[str], str]

MAX_TOOL_NAME_CHARS = 128
_VALID_TOOL_NAME = re.compile(rf"[A-Za-z0-9_.:-]{{1,{MAX_TOOL_NAME_CHARS}}}")
_JSON_DECODER = json.JSONDecoder()
# Key in Strands invocation_state mapping rewritten call_tool dicts (and their
# input dicts) back to the original assistant message block dict.
ORIGINAL_TOOL_USES_STATE_KEY = "_ua_original_tool_uses"


def record_original_tool_use(
    invocation_state: Any,
    rewritten: Mapping[str, Any],
    original_tool_use: Any,
) -> None:
    """Remember the original assistant message block behind a ``call_tool`` rewrite.

    Strands passes ``rewritten`` directly to ``BeforeToolCallEvent`` hooks and
    passes a shallow copy ``dict(rewritten)`` (sharing ``rewritten["input"]``
    by reference) into the tool's ``ToolContext``. Indexing both ``id(rewritten)``
    and ``id(rewritten["input"])`` with a ``(key_obj, original)`` identity guard
    lets hooks and tools (``run_tool_script``, timed waits) locate the exact
    message block even when sibling calls share a ``toolUseId``.
    """

    if not isinstance(invocation_state, dict):
        return
    originals = invocation_state.setdefault(ORIGINAL_TOOL_USES_STATE_KEY, {})
    if not isinstance(originals, dict):
        return
    originals[id(rewritten)] = (rewritten, original_tool_use)
    rewritten_input = rewritten.get("input")
    if isinstance(rewritten_input, Mapping):
        originals[id(rewritten_input)] = (rewritten_input, original_tool_use)


def discard_original_tool_use(invocation_state: Any, tool_use: Any) -> None:
    """Remove recorded rewrite entries for ``tool_use`` once its call finishes."""

    if not isinstance(invocation_state, dict) or tool_use is None:
        return
    originals = invocation_state.get(ORIGINAL_TOOL_USES_STATE_KEY)
    if not isinstance(originals, dict):
        return
    _pop_if_same(originals, tool_use)
    if isinstance(tool_use, Mapping):
        tool_input = tool_use.get("input")
        if isinstance(tool_input, Mapping):
            _pop_if_same(originals, tool_input)


def clear_original_tool_uses(invocation_state: Any) -> None:
    """Drop remaining rewrite mappings when an invocation ends (e.g. on interrupt)."""

    if isinstance(invocation_state, dict):
        invocation_state.pop(ORIGINAL_TOOL_USES_STATE_KEY, None)


def _pop_if_same(originals: dict[Any, Any], key_obj: Any) -> None:
    entry = originals.get(id(key_obj))
    if isinstance(entry, tuple) and len(entry) == 2 and entry[0] is key_obj:
        originals.pop(id(key_obj), None)


def _unwrap_recorded_original(entry: Any, expected_key: Any) -> Any | None:
    if isinstance(entry, tuple) and len(entry) == 2:
        key_obj, original = entry
        return original if key_obj is expected_key else None
    return None


def original_tool_use_for(tool_use: Any, invocation_state: Any) -> Any:
    """Return the pre-rewrite ``call_tool`` block dict for ``tool_use`` (or a shallow copy of it), else ``tool_use``."""

    if not isinstance(invocation_state, Mapping) or tool_use is None:
        return tool_use
    originals = invocation_state.get(ORIGINAL_TOOL_USES_STATE_KEY)
    if not isinstance(originals, Mapping):
        return tool_use
    found = _unwrap_recorded_original(originals.get(id(tool_use)), tool_use)
    if found is not None:
        return found
    if isinstance(tool_use, Mapping):
        tool_input = tool_use.get("input")
        if isinstance(tool_input, Mapping):
            found = _unwrap_recorded_original(originals.get(id(tool_input)), tool_input)
            if found is not None:
                return found
    return tool_use


def _default_group_target(name: str) -> str:
    """Resolve a catalog single-function group id when no agent-bound resolver was passed."""

    if ":" not in name:
        return name
    from access_catalog.default_tools import builtin_tool_catalog

    return builtin_tool_catalog().single_function_group_target(name)


def _apply_name_resolver(name: str, resolve_name: NameResolver | None, *, default_catalog: bool) -> str:
    if resolve_name is not None:
        return resolve_name(name)
    return _default_group_target(name) if default_catalog else name


def is_valid_tool_name(name: str) -> bool:
    """Whether ``name`` has the safe shape of a tool function name (single line, bounded length)."""

    return bool(name and _VALID_TOOL_NAME.fullmatch(name))


def checked_target_name(tool_use: Any) -> str:
    """Return the validated ``call_tool`` target name, or empty when absent or invalid."""

    if not isinstance(tool_use, Mapping):
        return ""
    raw_input = tool_use.get("input")
    if not isinstance(raw_input, Mapping):
        return ""
    raw_target = raw_input.get("name")
    if not isinstance(raw_target, str):
        return ""
    candidate = raw_target.strip(" \t")
    return candidate if is_valid_tool_name(candidate) else ""


@dataclass(frozen=True)
class ResolvedCall:
    """The real function call behind a model tool use (unwrapped if it came through ``call_tool``)."""

    name: str
    inputs: dict[str, Any]
    unwrapped: bool
    error: str | None = None
    inputs_parsed_from_json: bool = False


@dataclass(frozen=True)
class UnwrappedToolUse:
    """Best-effort view of a history or streamed tool use (never raises on partial or malformed data)."""

    name: str | None
    inputs: Any
    unwrapped: bool
    complete: bool


def _parse_inner_inputs(target_name: str, raw_inner: Any) -> tuple[dict[str, Any], str | None, bool]:
    """Validate ``inputs`` of a ``call_tool`` call: mapping, None (empty), or JSON string decoding to a mapping."""

    if raw_inner is None:
        return {}, None, False
    if isinstance(raw_inner, Mapping):
        return dict(raw_inner), None, False
    if isinstance(raw_inner, str):
        try:
            parsed = json.loads(raw_inner)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, Mapping):
            return dict(parsed), None, True
    return (
        {},
        f"call_tool 'inputs' for {target_name} must be an object (dictionary) of named arguments.",
        False,
    )


def resolve_tool_use(tool_use: Any, *, resolve_name: NameResolver | None = None) -> ResolvedCall:
    """Resolve what function a tool use really calls; total over any input type and never raises."""

    if not isinstance(tool_use, Mapping):
        return ResolvedCall(name="", inputs={}, unwrapped=False, error="Malformed tool call.")
    raw_name = tool_use.get("name")
    outer_name = raw_name.strip() if isinstance(raw_name, str) else ""
    raw_input = tool_use.get("input")
    if outer_name != CALL_TOOL_NAME:
        inputs = dict(raw_input) if isinstance(raw_input, Mapping) else {}
        return ResolvedCall(name=outer_name, inputs=inputs, unwrapped=False)
    if not isinstance(raw_input, Mapping):
        return ResolvedCall(
            name="",
            inputs={},
            unwrapped=True,
            error="call_tool requires an object input with 'name' and optional 'inputs'.",
        )
    raw_target = raw_input.get("name")
    if not isinstance(raw_target, str) or not raw_target.strip(" \t"):
        return ResolvedCall(
            name="",
            inputs={},
            unwrapped=True,
            error="call_tool requires a non-empty string 'name' naming the tool function to call.",
        )
    target_name = raw_target.strip(" \t")
    if not is_valid_tool_name(target_name):
        return ResolvedCall(
            name="",
            inputs={},
            unwrapped=True,
            error="call_tool 'name' must be a tool function name.",
        )
    resolved_target = _apply_name_resolver(target_name, resolve_name, default_catalog=False)
    inner_inputs, error, parsed_from_json = _parse_inner_inputs(resolved_target, raw_input.get("inputs"))
    return ResolvedCall(
        name=resolved_target,
        inputs=inner_inputs,
        unwrapped=True,
        error=error,
        inputs_parsed_from_json=parsed_from_json,
    )


def _skip_whitespace(text: str, pos: int) -> int:
    length = len(text)
    while pos < length and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _decode_json_at(text: str, pos: int) -> tuple[Any, int] | None:
    pos = _skip_whitespace(text, pos)
    if pos >= len(text):
        return None
    try:
        return _JSON_DECODER.raw_decode(text, pos)
    except ValueError:
        return None


def _expect_char(text: str, pos: int, ch: str) -> int | None:
    pos = _skip_whitespace(text, pos)
    return pos + 1 if pos < len(text) and text[pos] == ch else None


def _extract_top_level_json_string_field_state(text: str, field_name: str) -> tuple[str | None, bool]:
    """Read one complete top-level string field from partial JSON; also report if that field's value is truncated."""

    pos = _expect_char(text, 0, "{")
    while pos is not None:
        key_pair = _decode_json_at(text, pos)
        if key_pair is None or not isinstance(key_pair[0], str):
            return None, False
        after_colon = _expect_char(text, key_pair[1], ":")
        if after_colon is None:
            return None, key_pair[0] == field_name
        value_pair = _decode_json_at(text, after_colon)
        if value_pair is None:
            return None, key_pair[0] == field_name
        if key_pair[0] == field_name:
            return (value_pair[0].strip(" \t") or None if isinstance(value_pair[0], str) else None), False
        pos = _expect_char(text, value_pair[1], ",")
    return None, False


def _extract_top_level_json_string_field(text: str, field_name: str) -> str | None:
    """Read one complete top-level string field from a possibly partial JSON object without matching nested keys."""

    value, _truncated = _extract_top_level_json_string_field_state(text, field_name)
    return value


def _ends_with_closing_brace(text: str) -> bool:
    """O(1) check whether a streamed JSON buffer currently ends with ``}`` (ignoring trailing whitespace)."""

    idx = len(text) - 1
    while idx >= 0 and text[idx] in " \t\r\n":
        idx -= 1
    return idx >= 0 and text[idx] == "}"


def _unwrap_mapping_input(
    raw_input: Mapping[str, Any], *, resolve_name: NameResolver | None = None
) -> UnwrappedToolUse:
    resolved = resolve_tool_use({"name": CALL_TOOL_NAME, "input": raw_input})
    if resolved.name:
        target = _apply_name_resolver(resolved.name, resolve_name, default_catalog=True)
        inputs = raw_input.get("inputs") if resolved.error else resolved.inputs
        return UnwrappedToolUse(name=target, inputs=inputs, unwrapped=True, complete=True)
    return UnwrappedToolUse(name=None, inputs=None, unwrapped=True, complete=True)


def _validated_partial_name(
    text: str, *, resolve_name: NameResolver | None = None
) -> tuple[str | None, bool]:
    partial_name, awaiting = _extract_top_level_json_string_field_state(text, "name")
    if partial_name is not None:
        if not is_valid_tool_name(partial_name):
            partial_name = None
        else:
            partial_name = _apply_name_resolver(partial_name, resolve_name, default_catalog=True)
    return partial_name, awaiting


def unwrap_tool_use(tool_use: Any, *, resolve_name: NameResolver | None = None) -> UnwrappedToolUse:
    """Read the real function name and inputs from history or streaming ``tool_use`` data; never raises."""

    if not isinstance(tool_use, Mapping):
        return UnwrappedToolUse(name=None, inputs=None, unwrapped=False, complete=True)
    raw_name = tool_use.get("name")
    outer_name = raw_name.strip() if isinstance(raw_name, str) else ""
    if not outer_name:
        return UnwrappedToolUse(name=None, inputs=None, unwrapped=False, complete=True)
    raw_input = tool_use.get("input")
    if outer_name != CALL_TOOL_NAME:
        return UnwrappedToolUse(name=outer_name, inputs=raw_input, unwrapped=False, complete=True)
    if isinstance(raw_input, Mapping):
        return _unwrap_mapping_input(raw_input, resolve_name=resolve_name)
    if isinstance(raw_input, str):
        if _ends_with_closing_brace(raw_input):
            try:
                parsed = json.loads(raw_input)
            except (TypeError, ValueError):
                parsed = None
            else:
                if isinstance(parsed, Mapping):
                    return _unwrap_mapping_input(parsed, resolve_name=resolve_name)
                return UnwrappedToolUse(name=None, inputs=None, unwrapped=True, complete=True)
        partial_name, _awaiting = _validated_partial_name(raw_input, resolve_name=resolve_name)
        return UnwrappedToolUse(name=partial_name, inputs=None, unwrapped=True, complete=False)
    return UnwrappedToolUse(name=None, inputs=None, unwrapped=True, complete=True)


_STREAM_HEAD_CHARS = 64
_MAX_STREAM_CACHE_ENTRIES = 32


@dataclass
class _StreamEntry:
    last_len: int
    head: str
    partial_name: str | None = None
    awaiting_name_value: bool = False
    complete_result: UnwrappedToolUse | None = None


class StreamingToolUseUnwrapper:
    """Stateful O(1)-per-chunk ``unwrap_tool_use`` for streaming callback handlers.

    Skips ``json.loads`` on partial pieces that do not end with ``}`` and caches
    the first readable top-level ``name`` per ``toolUseId`` so streaming a large
    ``call_tool`` input does not re-parse the growing buffer on every chunk.
    Parses once at completion (``}`` or ``Mapping``), where Python's JSON parser
    resolves duplicate ``name`` keys to the last occurrence (the function that
    actually runs).
    """

    def __init__(self, *, resolve_name: NameResolver | None = None) -> None:
        self._entries: dict[str, _StreamEntry] = {}
        self._resolve_name = resolve_name

    def reset(self) -> None:
        self._entries.clear()

    def unwrap(self, tool_use: Any) -> UnwrappedToolUse:
        if not isinstance(tool_use, Mapping):
            return UnwrappedToolUse(name=None, inputs=None, unwrapped=False, complete=True)
        raw_name = tool_use.get("name")
        outer_name = raw_name.strip() if isinstance(raw_name, str) else ""
        if not outer_name:
            return UnwrappedToolUse(name=None, inputs=None, unwrapped=False, complete=True)
        raw_input = tool_use.get("input")
        if outer_name != CALL_TOOL_NAME:
            return UnwrappedToolUse(name=outer_name, inputs=raw_input, unwrapped=False, complete=True)
        if isinstance(raw_input, Mapping):
            return _unwrap_mapping_input(raw_input, resolve_name=self._resolve_name)
        if not isinstance(raw_input, str):
            return UnwrappedToolUse(name=None, inputs=None, unwrapped=True, complete=True)
        tool_use_id = tool_use.get("toolUseId")
        if not tool_use_id:
            return unwrap_tool_use(tool_use, resolve_name=self._resolve_name)
        return self._unwrap_str_stream(str(tool_use_id), raw_input)

    def _unwrap_str_stream(self, key: str, raw_input: str) -> UnwrappedToolUse:
        entry = self._entries.get(key)
        text_len = len(raw_input)
        same_stream = (
            entry is not None
            and text_len >= entry.last_len
            and raw_input[: len(entry.head)] == entry.head
        )
        if same_stream and entry is not None and text_len == entry.last_len and entry.complete_result is not None:
            return entry.complete_result

        completed = self._try_complete(key, raw_input, text_len)
        if completed is not None:
            return completed

        if same_stream and entry is not None:
            return self._advance_partial(entry, raw_input, text_len)

        partial_name, awaiting = (
            _validated_partial_name(raw_input, resolve_name=self._resolve_name)
            if '"name"' in raw_input
            else (None, False)
        )
        self._store(
            key,
            _StreamEntry(
                last_len=text_len,
                head=raw_input[:_STREAM_HEAD_CHARS],
                partial_name=partial_name,
                awaiting_name_value=awaiting,
            ),
        )
        return UnwrappedToolUse(name=partial_name, inputs=None, unwrapped=True, complete=False)

    def _try_complete(self, key: str, raw_input: str, text_len: int) -> UnwrappedToolUse | None:
        if not _ends_with_closing_brace(raw_input):
            return None
        try:
            parsed = json.loads(raw_input)
        except (TypeError, ValueError):
            return None
        result = (
            _unwrap_mapping_input(parsed, resolve_name=self._resolve_name)
            if isinstance(parsed, Mapping)
            else UnwrappedToolUse(name=None, inputs=None, unwrapped=True, complete=True)
        )
        self._store(
            key,
            _StreamEntry(
                last_len=text_len,
                head=raw_input[:_STREAM_HEAD_CHARS],
                partial_name=result.name,
                complete_result=result,
            ),
        )
        return result

    def _advance_partial(self, entry: _StreamEntry, raw_input: str, text_len: int) -> UnwrappedToolUse:
        prev_len = entry.last_len
        entry.last_len = text_len
        if len(entry.head) < _STREAM_HEAD_CHARS:
            entry.head = raw_input[:_STREAM_HEAD_CHARS]
        if entry.partial_name is None:
            should_scan = (
                '"name"' in raw_input[max(0, prev_len - 6) :]
                or (entry.awaiting_name_value and '"' in raw_input[prev_len:])
            )
            if should_scan:
                entry.partial_name, entry.awaiting_name_value = _validated_partial_name(
                    raw_input, resolve_name=self._resolve_name
                )
        return UnwrappedToolUse(name=entry.partial_name, inputs=None, unwrapped=True, complete=False)

    def _store(self, key: str, entry: _StreamEntry) -> None:
        if key not in self._entries and len(self._entries) >= _MAX_STREAM_CACHE_ENTRIES:
            self._entries.pop(next(iter(self._entries)))
        self._entries[key] = entry


__all__ = [
    "CALL_TOOL_NAME",
    "MAX_TOOL_NAME_CHARS",
    "NameResolver",
    "ORIGINAL_TOOL_USES_STATE_KEY",
    "ResolvedCall",
    "StreamingToolUseUnwrapper",
    "UnwrappedToolUse",
    "checked_target_name",
    "clear_original_tool_uses",
    "discard_original_tool_use",
    "is_valid_tool_name",
    "original_tool_use_for",
    "record_original_tool_use",
    "resolve_tool_use",
    "unwrap_tool_use",
]
