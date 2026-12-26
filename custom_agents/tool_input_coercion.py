"""Convert JSON-encoded string arguments into lists or objects before access checks and tool validation.

Models calling tools directly (especially when only a compact index signature was
shown) occasionally serialize list or object parameters as JSON text, for example
``urls='["https://example.com"]'`` or ``crawler_config='{"wait_for": "css:article"}'``.
Strands' input validation and MCP servers reject those string values.

``ToolInputCoercionHook`` runs on ``BeforeToolCallEvent`` after ``CallToolHook``
(``-200.0``) and ``OnRequestToolHook`` (``-10.0``) so ``event.selected_tool`` is
already resolved for direct calls, ``call_tool`` calls, on-request loaded tools,
and indexed MCP tools, and before ``RuntimeSteeringPlugin`` (``0.0``) and
``AccessDecisionHook`` (``+inf``) so access checks, backing-check validation, and
tool execution all observe the same structured values.

Invariants:
- Never coerce a parameter whose schema accepts ``string`` (even in a union such
  as ``anyOf: [string, object]``), so intentional string inputs stay untouched.
- Never wrap non-JSON plain text (such as a bare URL string) into a list; only
  valid JSON text whose decoded type matches the expected ``array`` or ``object``
  is converted.
- Never mutate ``event.tool_use`` or ``agent.messages`` in place: allocate a fresh
  ``tool_use`` dict and preserve ``record_original_tool_use`` so prompt-cache
  prefixes, interrupt resumes, and ``call_operation_id`` stay intact.
- Log every conversion with ``event=tool_input_json_coerced`` and field names
  only (never raw values).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

from strands.hooks import (
    AfterInvocationEvent,
    AfterToolCallEvent,
    BeforeToolCallEvent,
    HookProvider,
    HookRegistry,
)
from strands.types.tools import ToolUse

from access_catalog.tool_use_unwrap import (
    clear_original_tool_uses,
    discard_original_tool_use,
    original_tool_use_for,
    record_original_tool_use,
)

logger = logging.getLogger(__name__)

# After CallToolHook (-200.0) and OnRequestToolHook (-10.0), before RuntimeSteeringPlugin (0.0) and AccessDecisionHook (+inf).
TOOL_INPUT_COERCION_HOOK_ORDER = -5.0
_MAX_COERCE_DEPTH = 8


def _tool_input_schema(tool: Any) -> Mapping[str, Any]:
    spec = getattr(tool, "tool_spec", None)
    if not isinstance(spec, Mapping):
        return {}
    schema = spec.get("inputSchema")
    if not isinstance(schema, Mapping):
        return {}
    inner = schema.get("json", schema)
    return inner if isinstance(inner, Mapping) else {}


def _resolve_local_ref(ref: str, root_schema: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if not ref.startswith("#/"):
        return None
    current: Any = root_schema
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current if isinstance(current, Mapping) else None


def _combiner_branches(schema: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    result: list[Mapping[str, Any]] = []
    for combiner in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(combiner)
        if isinstance(branches, list):
            result.extend(branch for branch in branches if isinstance(branch, Mapping))
    return result


def _deref_schema(
    schema: Mapping[str, Any],
    root_schema: Mapping[str, Any],
    seen_refs: frozenset[str],
) -> tuple[Mapping[str, Any] | None, frozenset[str]]:
    ref = schema.get("$ref")
    if not isinstance(ref, str) or ref in seen_refs:
        return None, seen_refs
    return _resolve_local_ref(ref, root_schema), seen_refs | {ref}


def _direct_schema_types(schema: Mapping[str, Any]) -> set[str]:
    raw_type = schema.get("type")
    if isinstance(raw_type, str):
        return {raw_type}
    if isinstance(raw_type, list):
        return {item for item in raw_type if isinstance(item, str)}
    return set()


def _inferred_structural_types(schema: Mapping[str, Any]) -> set[str]:
    types: set[str] = set()
    if isinstance(schema.get("properties"), Mapping) or "additionalProperties" in schema:
        types.add("object")
    if isinstance(schema.get("items"), Mapping):
        types.add("array")
    return types


def _expected_types(
    schema: Mapping[str, Any],
    root_schema: Mapping[str, Any],
    *,
    seen_refs: frozenset[str] = frozenset(),
) -> set[str]:
    types = _direct_schema_types(schema)
    target, next_seen = _deref_schema(schema, root_schema, seen_refs)
    if target is not None:
        types.update(_expected_types(target, root_schema, seen_refs=next_seen))
    for branch in _combiner_branches(schema):
        types.update(_expected_types(branch, root_schema, seen_refs=seen_refs))
    return types or _inferred_structural_types(schema)


def _matches_schema_kind(schema: Mapping[str, Any], kind: str) -> bool:
    if kind in _direct_schema_types(schema):
        return True
    if kind == "object" and isinstance(schema.get("properties"), Mapping):
        return True
    return kind == "array" and isinstance(schema.get("items"), Mapping)


def _find_branch_schema(
    schema: Mapping[str, Any],
    root_schema: Mapping[str, Any],
    *,
    kind: str,
    seen_refs: frozenset[str] = frozenset(),
) -> Mapping[str, Any] | None:
    target, next_seen = _deref_schema(schema, root_schema, seen_refs)
    if target is not None:
        found = _find_branch_schema(target, root_schema, kind=kind, seen_refs=next_seen)
        if found is not None:
            return found
    if _matches_schema_kind(schema, kind):
        return schema
    for branch in _combiner_branches(schema):
        found = _find_branch_schema(branch, root_schema, kind=kind, seen_refs=seen_refs)
        if found is not None:
            return found
    return None


def _try_parse_json_container(value: str, *, allow_array: bool, allow_object: bool) -> tuple[Any, bool]:
    stripped = value.strip()
    if not stripped:
        return value, False
    if stripped[0] == "[" and not allow_array:
        return value, False
    if stripped[0] == "{" and not allow_object:
        return value, False
    if stripped[0] not in "[{":
        return value, False
    try:
        parsed = json.loads(stripped)
    except (TypeError, ValueError, RecursionError):
        return value, False
    if allow_array and isinstance(parsed, list):
        return parsed, True
    if allow_object and isinstance(parsed, dict):
        return parsed, True
    return value, False


def _coerce_value(
    value: Any,
    schema: Mapping[str, Any],
    root_schema: Mapping[str, Any],
    *,
    field_path: str,
    coerced_fields: list[str],
    depth: int,
) -> Any:
    if depth > _MAX_COERCE_DEPTH:
        return value

    accepted = _expected_types(schema, root_schema)
    if isinstance(value, str):
        if "string" in accepted:
            return value
        allow_array = "array" in accepted
        allow_object = "object" in accepted
        if not (allow_array or allow_object):
            return value
        parsed, changed = _try_parse_json_container(
            value,
            allow_array=allow_array,
            allow_object=allow_object,
        )
        if not changed:
            return value
        coerced_fields.append(field_path)
        value = parsed

    if isinstance(value, Mapping):
        return _coerce_mapping(value, schema, root_schema, prefix=field_path, coerced_fields=coerced_fields, depth=depth)
    if isinstance(value, list):
        return _coerce_list(value, schema, root_schema, prefix=field_path, coerced_fields=coerced_fields, depth=depth)
    return value


def _coerce_mapping(
    value: Mapping[str, Any],
    schema: Mapping[str, Any],
    root_schema: Mapping[str, Any],
    *,
    prefix: str,
    coerced_fields: list[str],
    depth: int,
) -> dict[str, Any]:
    obj_schema = _find_branch_schema(schema, root_schema, kind="object")
    if obj_schema is None:
        return dict(value)
    properties = obj_schema.get("properties")
    prop_map = properties if isinstance(properties, Mapping) else {}
    additional = obj_schema.get("additionalProperties")
    additional_schema = additional if isinstance(additional, Mapping) else None

    result: dict[str, Any] = {}
    for key, item in value.items():
        child_schema = prop_map.get(key) if isinstance(prop_map.get(key), Mapping) else additional_schema
        if child_schema is None:
            result[key] = item
            continue
        child_path = f"{prefix}.{key}" if prefix else str(key)
        result[key] = _coerce_value(
            item,
            child_schema,
            root_schema,
            field_path=child_path,
            coerced_fields=coerced_fields,
            depth=depth + 1,
        )
    return result


def _coerce_list(
    value: list[Any],
    schema: Mapping[str, Any],
    root_schema: Mapping[str, Any],
    *,
    prefix: str,
    coerced_fields: list[str],
    depth: int,
) -> list[Any]:
    arr_schema = _find_branch_schema(schema, root_schema, kind="array")
    items_schema = arr_schema.get("items") if isinstance(arr_schema, Mapping) else None
    if not isinstance(items_schema, Mapping):
        return list(value)
    return [
        _coerce_value(
            item,
            items_schema,
            root_schema,
            field_path=f"{prefix}[{idx}]",
            coerced_fields=coerced_fields,
            depth=depth + 1,
        )
        for idx, item in enumerate(value)
    ]


def coerce_json_string_inputs(
    raw_input: Mapping[str, Any],
    root_schema: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Convert JSON-encoded string fields expected to be arrays/objects.

    Returns ``(coerced_inputs, coerced_field_paths)`` without mutating ``raw_input``.
    """

    if not isinstance(raw_input, Mapping) or not isinstance(root_schema, Mapping):
        return dict(raw_input) if isinstance(raw_input, Mapping) else {}, []
    coerced_fields: list[str] = []
    coerced = _coerce_mapping(
        raw_input,
        root_schema,
        root_schema,
        prefix="",
        coerced_fields=coerced_fields,
        depth=0,
    )
    return coerced, coerced_fields


def _is_structured_output_tool(selected_tool: Any) -> bool:
    return (
        getattr(selected_tool, "tool_type", None) == "structured_output"
        or type(selected_tool).__name__ == "StructuredOutputTool"
    )


class ToolInputCoercionHook(HookProvider):
    """Convert JSON-encoded string list/object tool arguments before access checks and execution."""

    name = "tool_input_coercion"

    def __init__(self, agent: Any) -> None:
        self.agent = agent

    def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self.before_tool_call, order=TOOL_INPUT_COERCION_HOOK_ORDER)
        registry.add_callback(AfterToolCallEvent, self.after_tool_call)
        registry.add_callback(AfterInvocationEvent, self.after_invocation)

    def before_tool_call(self, event: BeforeToolCallEvent) -> None:
        if getattr(event, "cancel_tool", False):
            return
        selected_tool = getattr(event, "selected_tool", None)
        if selected_tool is None or _is_structured_output_tool(selected_tool):
            return
        if not isinstance(event.tool_use, Mapping):
            return
        raw_input = event.tool_use.get("input")
        if not isinstance(raw_input, Mapping) or not raw_input:
            return

        schema = _tool_input_schema(selected_tool)
        if not schema:
            return
        coerced, coerced_fields = coerce_json_string_inputs(raw_input, schema)
        if not coerced_fields:
            return

        original = original_tool_use_for(event.tool_use, event.invocation_state)
        rewritten: ToolUse = {
            "toolUseId": str(event.tool_use.get("toolUseId") or ""),
            "name": str(event.tool_use.get("name") or ""),
            "input": coerced,
        }
        event.tool_use = rewritten
        record_original_tool_use(event.invocation_state, rewritten, original)
        logger.warning(
            "Converted JSON-encoded string tool input(s) to structured value(s) before access check. "
            "event=tool_input_json_coerced agent_id=%s tool=%s tool_use_id=%s fields=%s",
            getattr(self.agent, "id", None),
            rewritten.get("name"),
            rewritten.get("toolUseId") or None,
            ",".join(coerced_fields),
        )

    def after_tool_call(self, event: AfterToolCallEvent) -> None:
        discard_original_tool_use(event.invocation_state, event.tool_use)

    def after_invocation(self, event: AfterInvocationEvent) -> None:
        clear_original_tool_uses(getattr(event, "invocation_state", None))


__all__ = [
    "TOOL_INPUT_COERCION_HOOK_ORDER",
    "ToolInputCoercionHook",
    "coerce_json_string_inputs",
]
