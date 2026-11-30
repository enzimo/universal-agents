"""Additive-safe compatibility checks for the team transfer ``settings`` section.

``SettingsSection`` exports only leaf settings that differ from defaults, and
imports them onto the destination release's default configuration. Adding a new
optional setting with a default therefore never breaks older exports, so it
should not require bumping ``SettingsSection.schema_version``.

To allow additive optional settings while protecting every carried setting
(including settings added after the initial version freeze):

- ``extract_settings_contract`` walks ``GatewayInstanceConfig``'s JSON Schema
  (resolving ``$ref`` against ``$defs`` and descending into plain object
  properties, nullable nested models ``anyOf: [object, null]``, object mappings
  via ``*``, and arrays of objects via ``[]``) and records a canonical
  structural signature per dotted path, stripping non-wire metadata
  (``title``, ``description``, ``default``, ``examples``).
- ``data/schemas/team-transfer/settings-contracts.json`` is an append-only
  per-version ledger (keyed by ``settings/<version>``).
- ``check_settings_contract_compatibility`` enforces that:
  1. Every recorded path still exists with an identical normalized structural
     node (catching removals, renames, optional->required flips, type changes,
     enum/const changes, and constraint changes).
  2. Any newly added path is additive-safe: either optional (``required`` is
     False) or nested under a newly added optional ancestor absent from the
     baseline (such as a new optional submodel, mapping, or array of objects
     whose inner model has required fields).
- ``unrecorded_optional_settings`` lists newly added additive-safe paths not
  yet appended to the ledger so operators explicitly record them via
  ``scripts/export_team_transfer_schemas.py --record-settings-additions`` and
  lock them against future breaking edits.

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


def _nullable_object_branch(
    node: dict[str, Any], defs: dict[str, Any]
) -> tuple[dict[str, Any], str | None] | None:
    """Match ``anyOf: [object_with_properties, {type: 'null'}]`` (``Optional[Model]``)."""

    branches = node.get("anyOf")
    if not isinstance(branches, list) or len(branches) != 2:
        return None
    null_branches = [branch for branch in branches if branch == {"type": "null"}]
    other_branches = [branch for branch in branches if branch != {"type": "null"}]
    if len(null_branches) != 1 or len(other_branches) != 1 or not isinstance(other_branches[0], dict):
        return None
    branch = other_branches[0]
    ref_name = str(branch["$ref"]).rsplit("/", 1)[-1] if "$ref" in branch else None
    resolved = _resolve_ref(branch, defs)
    if not _is_object_with_properties(resolved):
        return None
    return resolved, ref_name


def _normalize_mapping(value: dict[str, Any], defs: dict[str, Any], seen: frozenset[str]) -> dict[str, Any]:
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
        return _normalize_value(_resolve_ref(value, defs), defs, seen | {target_name})
    return _normalize_mapping(value, defs, seen)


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
    *,
    nullable: bool = False,
) -> None:
    if not prefix:
        return
    entry: dict[str, Any] = {"kind": "object", "required": is_required}
    if nullable:
        entry["nullable"] = True
    if isinstance(node.get("additionalProperties"), bool):
        entry["additionalProperties"] = node["additionalProperties"]
    out[".".join(prefix)] = entry


def _walk_nullable_object(
    node: dict[str, Any],
    defs: dict[str, Any],
    prefix: tuple[str, ...],
    is_required: bool,
    out: dict[str, dict[str, Any]],
    seen: frozenset[str],
) -> bool:
    nullable_object = _nullable_object_branch(node, defs)
    if nullable_object is None:
        return False
    resolved_obj, ref_name = nullable_object
    if ref_name is not None and ref_name in seen:
        out[".".join(prefix)] = {
            "kind": "leaf",
            "required": is_required,
            "schema": {"$cycle": ref_name, "nullable": True},
        }
        return True
    branch_seen = seen | ({ref_name} if ref_name is not None else set())
    _record_object_node(resolved_obj, is_required, prefix, out, nullable=True)
    _extract_object_properties(resolved_obj, defs, prefix, out, branch_seen)
    return True


def _walk_container_node(
    node: dict[str, Any],
    defs: dict[str, Any],
    prefix: tuple[str, ...],
    is_required: bool,
    out: dict[str, dict[str, Any]],
    seen: frozenset[str],
) -> bool:
    additional = node.get("additionalProperties")
    if isinstance(additional, dict) and _is_object_with_properties(_resolve_ref(additional, defs)):
        out[".".join(prefix)] = {"kind": "mapping", "required": is_required}
        _walk_node(additional, defs, (*prefix, "*"), False, out, seen)
        return True

    items = node.get("items")
    if node.get("type") == "array" and isinstance(items, dict) and _is_object_with_properties(_resolve_ref(items, defs)):
        array_entry: dict[str, Any] = {"kind": "array_of_objects", "required": is_required}
        for key in _ARRAY_CONSTRAINT_KEYS:
            if key in node:
                array_entry[key] = node[key]
        out[".".join(prefix)] = array_entry
        _walk_node(items, defs, (*prefix, "[]"), False, out, seen)
        return True
    return False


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
    if _walk_nullable_object(node, defs, prefix, is_required, out, next_seen):
        return
    if _walk_container_node(node, defs, prefix, is_required, out, next_seen):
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


def _has_new_optional_ancestor(
    path: str,
    baseline_paths: dict[str, dict[str, Any]],
    current_paths: dict[str, dict[str, Any]],
) -> bool:
    """Whether ``path`` sits under a newly added optional ancestor absent from ``baseline_paths``.

    Walking top-down ensures a newly added required parent (for example a new
    required mapping whose synthetic ``*`` item is marked non-required) cannot
    mask its required descendants as additive-safe.
    """

    parts = path.split(".")
    for end in range(1, len(parts)):
        ancestor = ".".join(parts[:end])
        if ancestor in baseline_paths:
            continue
        spec = current_paths.get(ancestor)
        if spec is None:
            continue
        return spec.get("required") is not True
    return False


def _is_additive_new_path(
    path: str,
    baseline_paths: dict[str, dict[str, Any]],
    current_paths: dict[str, dict[str, Any]],
) -> bool:
    if path in baseline_paths:
        return False
    if current_paths[path].get("required") is not True:
        return True
    return _has_new_optional_ancestor(path, baseline_paths, current_paths)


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
    for path in sorted(current_paths):
        if path not in baseline_paths and not _is_additive_new_path(path, baseline_paths, current_paths):
            problems.append(f"{path}: newly added required setting without a default")
    return problems


def unrecorded_optional_settings(
    baseline_paths: dict[str, dict[str, Any]],
    current_paths: dict[str, dict[str, Any]],
) -> list[str]:
    """Return newly added additive-safe paths not yet recorded in the append-only ledger."""

    return sorted(
        path
        for path in current_paths
        if _is_additive_new_path(path, baseline_paths, current_paths)
    )


def setting_record_schema_digest(record_schema: dict[str, Any]) -> str:
    """Deterministic SHA-256 digest of the ``SettingV1`` record envelope JSON Schema."""

    payload = json.dumps(record_schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "check_settings_contract_compatibility",
    "extract_settings_contract",
    "setting_record_schema_digest",
    "unrecorded_optional_settings",
]
