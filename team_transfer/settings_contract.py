"""Additive-safe compatibility checks for the team transfer ``settings`` section.

``SettingsSection`` exports only leaf settings that differ from defaults, and
imports them onto the destination release's default configuration. Adding a new
optional setting with a default therefore never breaks older exports, so it
should not require bumping ``SettingsSection.schema_version``.

To allow additive optional settings while still catching breaking changes:

- ``extract_settings_contract`` walks ``GatewayInstanceConfig``'s JSON Schema
  (resolving ``$ref`` against ``$defs`` and descending into object properties,
  object mappings via ``*``, and arrays of objects via ``[]``) and records a
  canonical structural signature per dotted path, stripping non-wire metadata
  (``title``, ``description``, ``default``, ``examples``).
- ``check_settings_contract_compatibility`` enforces two conservative rules
  against the frozen baseline for ``settings/<version>``:
  1. Every baseline path must still exist with an identical normalized
     structural node (catching removals, renames, optional->required flips,
     type changes, enum/const changes, and constraint changes).
  2. Any newly added path must be optional (``required`` is False).

Note: runtime Pydantic validators (``field_validator`` / ``model_validator``)
are not represented in JSON Schema; incompatible values on import are caught
and refused record by record by ``team_transfer.settings._valid_candidate``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Final

_IGNORED_METADATA_KEYS: Final = frozenset({"title", "description", "default", "examples"})
_ARRAY_CONSTRAINT_KEYS: Final = ("minItems", "maxItems", "uniqueItems")


def _resolve_ref(node: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    """Follow a ``$ref`` into ``$defs`` and merge any sibling keywords."""

    if "$ref" not in node:
        return node
    target_name = str(node["$ref"]).rsplit("/", 1)[-1]
    resolved = dict(defs[target_name])
    for key, value in node.items():
        if key != "$ref":
            resolved[key] = value
    return resolved


def _is_object_with_properties(node: dict[str, Any]) -> bool:
    return isinstance(node.get("properties"), dict)


def _normalize_value(value: Any, defs: dict[str, Any], seen: frozenset[str]) -> Any:
    """Recursively resolve ``$ref`` and strip non-wire metadata from a schema fragment."""

    if isinstance(value, list):
        return [_normalize_value(item, defs, seen) for item in value]
    if not isinstance(value, dict):
        return value
    if "$ref" in value:
        target_name = str(value["$ref"]).rsplit("/", 1)[-1]
        if target_name in seen:
            return {"$cycle": target_name}
        merged = _resolve_ref(value, defs)
        return _normalize_value(merged, defs, seen | {target_name})
    normalized: dict[str, Any] = {}
    for key in sorted(value):
        if key in _IGNORED_METADATA_KEYS or key == "$defs":
            continue
        item = value[key]
        if key == "required" and isinstance(item, list):
            normalized[key] = sorted(str(name) for name in item)
        else:
            normalized[key] = _normalize_value(item, defs, seen)
    return normalized


def _extract_object_properties(
    node: dict[str, Any],
    defs: dict[str, Any],
    prefix: tuple[str, ...],
    out: dict[str, dict[str, Any]],
    seen: frozenset[str],
) -> None:
    required_names = set(node.get("required") or ())
    for prop_name in sorted(node["properties"]):
        _walk_node(
            node["properties"][prop_name],
            defs,
            (*prefix, prop_name),
            prop_name in required_names,
            out,
            seen,
        )


def _record_object_node(
    node: dict[str, Any],
    is_required: bool,
    prefix: tuple[str, ...],
    out: dict[str, dict[str, Any]],
) -> None:
    if not prefix:
        return
    entry: dict[str, Any] = {"kind": "object", "required": is_required}
    if isinstance(node.get("additionalProperties"), bool):
        entry["additionalProperties"] = node["additionalProperties"]
    out[".".join(prefix)] = entry


def _walk_node(
    raw: dict[str, Any],
    defs: dict[str, Any],
    prefix: tuple[str, ...],
    is_required: bool,
    out: dict[str, dict[str, Any]],
    seen: frozenset[str],
) -> None:
    next_seen = seen
    if "$ref" in raw:
        target_name = str(raw["$ref"]).rsplit("/", 1)[-1]
        if target_name in seen:
            out[".".join(prefix)] = {"kind": "leaf", "required": is_required, "schema": {"$cycle": target_name}}
            return
        next_seen = seen | {target_name}
    node = _resolve_ref(raw, defs)

    if _is_object_with_properties(node):
        _record_object_node(node, is_required, prefix, out)
        _extract_object_properties(node, defs, prefix, out, next_seen)
        return

    additional = node.get("additionalProperties")
    if isinstance(additional, dict):
        resolved_value = _resolve_ref(additional, defs)
        if _is_object_with_properties(resolved_value):
            out[".".join(prefix)] = {"kind": "mapping", "required": is_required}
            _walk_node(additional, defs, (*prefix, "*"), False, out, next_seen)
            return

    items = node.get("items")
    if node.get("type") == "array" and isinstance(items, dict):
        resolved_item = _resolve_ref(items, defs)
        if _is_object_with_properties(resolved_item):
            array_entry: dict[str, Any] = {"kind": "array_of_objects", "required": is_required}
            for key in _ARRAY_CONSTRAINT_KEYS:
                if key in node:
                    array_entry[key] = node[key]
            out[".".join(prefix)] = array_entry
            _walk_node(items, defs, (*prefix, "[]"), False, out, next_seen)
            return

    out[".".join(prefix)] = {
        "kind": "leaf",
        "required": is_required,
        "schema": _normalize_value(node, defs, next_seen),
    }


def extract_settings_contract(schema: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract a canonical path-indexed contract from ``GatewayInstanceConfig`` JSON Schema."""

    defs = schema.get("$defs")
    defs_map = defs if isinstance(defs, dict) else {}
    paths: dict[str, dict[str, Any]] = {}
    _walk_node(schema, defs_map, (), False, paths, frozenset())
    return dict(sorted(paths.items()))


def check_settings_contract_compatibility(
    baseline_paths: dict[str, dict[str, Any]],
    current_paths: dict[str, dict[str, Any]],
) -> list[str]:
    """Return breaking incompatibilities between a frozen baseline and the current contract."""

    problems: list[str] = []
    for path, baseline_spec in sorted(baseline_paths.items()):
        if path not in current_paths:
            problems.append(f"{path}: removed or renamed from baseline")
            continue
        current_spec = current_paths[path]
        if current_spec != baseline_spec:
            problems.append(
                f"{path}: contract changed (baseline={baseline_spec!r}, current={current_spec!r})"
            )
    for path, current_spec in sorted(current_paths.items()):
        if path not in baseline_paths and current_spec.get("required") is True:
            problems.append(f"{path}: newly added required setting without a default")
    return problems


def setting_record_schema_digest(record_schema: dict[str, Any]) -> str:
    """Deterministic SHA-256 digest of the ``SettingV1`` record envelope JSON Schema."""

    payload = json.dumps(record_schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "check_settings_contract_compatibility",
    "extract_settings_contract",
    "setting_record_schema_digest",
]
