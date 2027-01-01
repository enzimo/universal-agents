"""Shared primitive argument parsers for multi-decision agent tools."""

from __future__ import annotations

import json
from typing import Any


def parse_bool_arg(value: Any, *, default: bool = False) -> bool:
    """Coerce a tool boolean argument the same way Strands / Pydantic schemas do.

    Crucially, string ``"false"`` / ``"0"`` / ``"no"`` / ``"off"`` / ``""``
    return ``False`` rather than Python's ``bool("false") == True``.
    """

    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on", "t", "y"}:
            return True
        if normalized in {"0", "false", "no", "off", "f", "n", ""}:
            return False
        return default
    return bool(value)


def parse_json_string_list(value: Any, *, field_name: str = "paths_json") -> tuple[str, ...]:
    """Parse a JSON-encoded list of strings, shared by SSH bundle tools and the access planner."""

    if not str(value or "").strip():
        return ()
    parsed = json.loads(str(value))
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError(f"{field_name} must be a JSON list of strings.")
    return tuple(parsed)


def validate_start_char(value: Any) -> int:
    """Validate a 0-based character offset; rejects booleans, non-ints, and negatives."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("start_char must be a non-negative integer.")
    return value


__all__ = [
    "parse_bool_arg",
    "parse_json_string_list",
    "validate_start_char",
]
