"""Pure tool signature formatting and error-signature hints for index and direct calls.

Kept as a leaf module (importing only the Python standard library) so
``custom_agents.tool_index``, ``custom_agents.tool_loading``, and
``custom_agents.tool_calling`` can all share signature formatting and the
error-result full-signature hint without introducing import cycles.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

# Index lines carry a compact signature so the model can call through call_tool without
# describe_tools: the required inputs (short enums inlined as a|b|c, at most COMPACT_SIGNATURE_MAX_ENUM
# values; lists marked [] and objects {}), optional key_inputs marked '?', and a count of the
# remaining optional ones ("+N optional").
# Full typed signatures on every line cost the team lead ~59% of full definitions (budget is 50%).
# Optional names without their allowed values made models guess them in the live comparison
# (calculator(mode='exact'), get_self_status(info_type='basic'), refused and retried every run).
COMPACT_SIGNATURE_MAX_ENUM = 6

_JSON_TYPES = {"string": "str", "integer": "int", "number": "float", "boolean": "bool", "object": "dict", "null": "None"}


def _schema_of(tool: Any) -> Mapping[str, Any]:
    spec = getattr(tool, "tool_spec", None) or {}
    schema = spec.get("inputSchema") or {}
    return schema.get("json", schema) if isinstance(schema, Mapping) else {}


def _type_of(schema: Mapping[str, Any]) -> str:
    """A Python-style type for one JSON schema (best effort; the description carries the details)."""

    if "enum" in schema:
        return "Literal[" + ", ".join(repr(value) for value in schema["enum"]) + "]"
    for key in ("anyOf", "oneOf"):
        if key in schema:
            parts = [_type_of(option) for option in schema[key] if isinstance(option, Mapping)]
            return " | ".join(dict.fromkeys(parts)) or "Any"
    kind = schema.get("type")
    if isinstance(kind, list):
        return " | ".join(_JSON_TYPES.get(str(item), "Any") for item in kind)
    if kind == "array":
        items = schema.get("items")
        return f"list[{_type_of(items) if isinstance(items, Mapping) else 'Any'}]"
    return _JSON_TYPES.get(str(kind), "Any")


def _compact_arg(argument: str, prop: Mapping[str, Any], *, optional: bool = False) -> str:
    """Format one argument for a compact index signature (short enum choices inline, list/object marked)."""

    suffix = "?" if optional else ""
    enum_values = prop.get("enum")
    if (
        isinstance(enum_values, list)
        and 1 <= len(enum_values) <= COMPACT_SIGNATURE_MAX_ENUM
        and all(isinstance(v, (str, int, float, bool)) for v in enum_values)
    ):
        return f"{argument}{suffix}={'|'.join(str(v) for v in enum_values)}"
    # A list or object is marked ([] or {}) so the model does not send it as text;
    # Strands' input validation does not turn a string into a list or a dict.
    kind = _type_of(prop)
    marker = "[]" if kind.startswith("list[") else "{}" if kind.startswith("dict") else ""
    return f"{argument}{marker}{suffix}"


def _compact_signature(name: str, tool: Any, *, key_inputs: Iterable[str] = ()) -> str:
    """Compact signature for index lines: required args, key optional args ('?'), then '+N optional'."""

    schema = _schema_of(tool)
    properties: Mapping[str, Any] = schema.get("properties") or {}
    required = set(schema.get("required") or ())
    shown = [
        _compact_arg(argument, prop if isinstance(prop, Mapping) else {})
        for argument, prop in properties.items()
        if argument in required
    ]
    shown_names_set = set(required) & set(properties)
    for argument in key_inputs:
        if argument in properties and argument not in shown_names_set:
            prop = properties[argument]
            shown.append(_compact_arg(argument, prop if isinstance(prop, Mapping) else {}, optional=True))
            shown_names_set.add(argument)
    optional = len(properties) - len(shown_names_set)
    return f"{name}({', '.join([*shown, *([f'+{optional} optional'] if optional else [])])})"


def signature(name: str, tool: Any, *, compact: bool = False, key_inputs: Iterable[str] = ()) -> str:
    """A Python-style signature from the tool's input schema: required inputs first, then optional ones.

    With ``compact=True``, omits types and defaults, inlines short enums (up to
    ``COMPACT_SIGNATURE_MAX_ENUM`` values), renders ``key_inputs`` optional args
    with a trailing ``?``, and counts the remaining optional inputs
    (``+N optional``).
    """

    if compact:
        return _compact_signature(name, tool, key_inputs=key_inputs)
    schema = _schema_of(tool)
    properties: Mapping[str, Any] = schema.get("properties") or {}
    required = set(schema.get("required") or ())
    first: list[str] = []
    rest: list[str] = []
    for argument, prop in properties.items():
        prop = prop if isinstance(prop, Mapping) else {}
        text = f"{argument}: {_type_of(prop)}"
        if argument in required:
            first.append(text)
        else:
            rest.append(f"{text} = {prop.get('default')!r}")
    return f"{name}({', '.join(first + rest)})"


def _append_text_block(result: Any, text: str) -> Any:
    if not isinstance(result, Mapping):
        return result
    content = list(result.get("content") or []) if isinstance(result.get("content"), list) else []
    content.append({"text": text})
    updated = dict(result)
    updated["content"] = content
    return updated


def append_signature_hint_on_error(
    agent: Any,
    event: Any,
    tracked: tuple[str, Any] | None,
    *,
    tool_use_id: str,
    log_event: str,
) -> None:
    """Append ``Full signature for <name>: ...`` when a call whose definition was not shown returns an error."""

    if tracked is None:
        return
    if getattr(event, "cancel_message", None) is not None or getattr(event, "selected_tool", None) is None:
        return
    result = getattr(event, "result", None)
    if not isinstance(result, Mapping) or result.get("status") != "error":
        return
    target_name, tool = tracked
    try:
        full_sig = signature(target_name, tool)
        event.result = _append_text_block(result, f"Full signature for {target_name}: {full_sig}")
    except Exception:  # noqa: BLE001 - signature hint is best effort; keep the tool's own error result
        logger.exception(
            "Could not append full signature to a failed tool result. "
            "event=%s agent_id=%s target=%s tool_use_id=%s",
            log_event,
            getattr(agent, "id", None),
            target_name,
            tool_use_id,
        )


__all__ = [
    "COMPACT_SIGNATURE_MAX_ENUM",
    "append_signature_hint_on_error",
    "signature",
]
