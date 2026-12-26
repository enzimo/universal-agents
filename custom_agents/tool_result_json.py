"""Pure JSON path parsing, field extraction, and bounded structure outlines for saved tool results.

Kept as a stdlib-only leaf module so ``custom_agents.tool_result_offloader``,
``custom_agents.tool_result_hygiene``, and
``custom_tools.tool_result_artifact_tools`` can share one canonical path syntax
and outline format without import cycles.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Sequence
from typing import Any

MAX_JSON_PARSE_BYTES = 50 * 1024 * 1024
DEFAULT_OUTLINE_MAX_ENTRIES = 50
DEFAULT_OUTLINE_MAX_DEPTH = 5
DEFAULT_OUTLINE_MAX_KEYS_PER_OBJECT = 30
_MAX_AVAILABLE_KEYS_IN_ERROR = 25
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DOT_IDENT_RE = re.compile(r"[A-Za-z0-9_-]+")


def json_value_type(value: Any) -> str:
    """Return the JSON type name for a Python value."""

    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def parse_json_text(text: str, *, max_bytes: int = MAX_JSON_PARSE_BYTES) -> tuple[bool, Any]:
    """Parse ``text`` as a JSON object or array, returning ``(ok, value)``."""

    if not isinstance(text, str):
        return False, None
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return False, None
    if len(stripped) > max_bytes:
        return False, None
    if len(stripped.encode("utf-8", errors="ignore")) > max_bytes:
        return False, None
    try:
        parsed = json.loads(stripped)
    except (TypeError, ValueError, RecursionError):
        return False, None
    if not isinstance(parsed, (dict, list)):
        return False, None
    return True, parsed


def format_json_path(segments: Sequence[str | int]) -> str:
    """Render path segments into the canonical ``json_path`` string accepted by ``parse_json_path``."""

    if not segments:
        return "$"
    parts: list[str] = []
    for segment in segments:
        if isinstance(segment, int):
            parts.append(f"[{segment}]")
        elif _IDENT_RE.match(segment):
            parts.append(f".{segment}" if parts else segment)
        else:
            parts.append(f"[{json.dumps(segment, ensure_ascii=False)}]")
    return "".join(parts)


def _read_bracket_segment(path: str, index: int) -> tuple[str | int | None, int, str | None]:
    length = len(path)
    cursor = index + 1
    while cursor < length and path[cursor].isspace():
        cursor += 1
    if cursor >= length:
        return None, cursor, "Unclosed '[' in json_path."

    if path[cursor] in ('"', "'"):
        return _read_quoted_bracket_key(path, cursor)

    end = path.find("]", cursor)
    if end == -1:
        return None, length, "Unclosed '[' in json_path."
    raw = path[cursor:end].strip()
    if not raw:
        return None, end + 1, "Empty '[]' segment in json_path."
    try:
        return int(raw), end + 1, None
    except ValueError:
        return None, end + 1, f"Expected integer index or quoted key inside brackets, got {raw!r}."


def _skip_ws_and_expect_close_bracket(path: str, cursor: int) -> tuple[int, str | None]:
    length = len(path)
    while cursor < length and path[cursor].isspace():
        cursor += 1
    if cursor >= length or path[cursor] != "]":
        return cursor, "Expected ']' after quoted key in json_path."
    return cursor + 1, None


def _read_double_quoted_key(path: str, quote_index: int) -> tuple[str | None, int, str | None]:
    try:
        decoded, cursor = json.JSONDecoder().raw_decode(path, quote_index)
    except ValueError:
        return None, len(path), "Invalid double-quoted key in json_path."
    if not isinstance(decoded, str):
        return None, cursor, "Expected string key inside brackets in json_path."
    next_cursor, error = _skip_ws_and_expect_close_bracket(path, cursor)
    if error is not None:
        return None, next_cursor, error
    return decoded, next_cursor, None


def _read_single_quoted_key(path: str, quote_index: int) -> tuple[str | None, int, str | None]:
    length = len(path)
    cursor = quote_index + 1
    chars: list[str] = []
    while cursor < length:
        ch = path[cursor]
        if ch == "\\" and cursor + 1 < length:
            nxt = path[cursor + 1]
            chars.append(nxt if nxt in ("'", "\\") else f"\\{nxt}")
            cursor += 2
            continue
        if ch == "'":
            next_cursor, error = _skip_ws_and_expect_close_bracket(path, cursor + 1)
            return (None, next_cursor, error) if error is not None else ("".join(chars), next_cursor, None)
        chars.append(ch)
        cursor += 1
    return None, length, "Unclosed quoted key in json_path."


def _read_quoted_bracket_key(path: str, quote_index: int) -> tuple[str | None, int, str | None]:
    if path[quote_index] == '"':
        return _read_double_quoted_key(path, quote_index)
    return _read_single_quoted_key(path, quote_index)


def _strip_root_prefix(path: str) -> str:
    raw = str(path or "").strip()
    if raw in ("", "$", "."):
        return ""
    if raw.startswith("$."):
        return raw[2:]
    if raw[0] in ("$", "."):
        return raw[1:]
    return raw


def _read_next_path_segment(
    raw: str,
    cursor: int,
    *,
    has_segments: bool,
    original_path: str,
) -> tuple[str | int | None, int, str | None]:
    ch = raw[cursor]
    if ch == ".":
        if not has_segments or cursor + 1 >= len(raw) or raw[cursor + 1] in (".", "["):
            return None, cursor, f"Invalid dot placement in json_path at position {cursor}: {original_path!r}"
        return None, cursor + 1, None
    if ch == "[":
        return _read_bracket_segment(raw, cursor)
    match = _DOT_IDENT_RE.match(raw, cursor)
    if match is None:
        return None, cursor, (
            f"Unexpected character {ch!r} in json_path at position {cursor}. "
            'Quote keys with special characters as ["key"].'
        )
    return match.group(0), match.end(), None


def parse_json_path(path: str) -> tuple[list[str | int], str | None]:
    """Parse a JSON path such as ``results[0].markdown.raw_markdown`` or ``meta["content.type"]``."""

    raw = _strip_root_prefix(path)
    if not raw:
        return [], None

    segments: list[str | int] = []
    cursor = 0
    while cursor < len(raw):
        segment, cursor, error = _read_next_path_segment(
            raw,
            cursor,
            has_segments=bool(segments),
            original_path=path,
        )
        if error is not None:
            return [], error
        if segment is not None:
            segments.append(segment)
    return segments, None


def _resolve_index_segment(current: Any, segment: int, location: str) -> tuple[bool, Any, str | None]:
    if not isinstance(current, list):
        return False, None, f"Expected array at {location!r}, got {json_value_type(current)}."
    if segment < -len(current) or segment >= len(current):
        return False, None, f"Index {segment} out of range at {location!r} (length {len(current)})."
    return True, current[segment], None


def _resolve_key_segment(current: Any, segment: str, location: str) -> tuple[bool, Any, str | None]:
    if not isinstance(current, dict):
        return False, None, f"Expected object at {location!r}, got {json_value_type(current)}."
    if segment not in current:
        keys = list(current.keys())
        shown = ", ".join(repr(k) for k in keys[:_MAX_AVAILABLE_KEYS_IN_ERROR])
        extra = (
            f", ... (+{len(keys) - _MAX_AVAILABLE_KEYS_IN_ERROR} more)"
            if len(keys) > _MAX_AVAILABLE_KEYS_IN_ERROR
            else ""
        )
        return False, None, f"Key {segment!r} not found at {location!r}. Available keys: [{shown}{extra}]."
    return True, current[segment], None


def resolve_json_path(data: Any, path: str) -> tuple[bool, Any, str | None]:
    """Resolve ``path`` inside decoded JSON ``data``, returning ``(ok, value, error)``."""

    segments, error = parse_json_path(path)
    if error is not None:
        return False, None, error

    current = data
    traversed: list[str | int] = []
    for segment in segments:
        location = format_json_path(traversed)
        if isinstance(segment, int):
            ok, current, step_error = _resolve_index_segment(current, segment, location)
        else:
            ok, current, step_error = _resolve_key_segment(current, segment, location)
        if not ok:
            return False, None, step_error
        traversed.append(segment)
    return True, current, None


def _describe_value(value: Any) -> str:
    if isinstance(value, str):
        return f"string ({len(value)} chars)"
    if isinstance(value, list):
        unit = "item" if len(value) == 1 else "items"
        return f"array ({len(value)} {unit})"
    if isinstance(value, dict):
        unit = "key" if len(value) == 1 else "keys"
        return f"object ({len(value)} {unit})"
    return json_value_type(value)


def _is_empty_or_null(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (str, list, dict)):
        return len(value) == 0
    return False


def _enqueue_children(
    queue: deque[tuple[list[str | int], Any, int]],
    *,
    segments: list[str | int],
    value: Any,
    depth: int,
    max_depth: int,
    max_keys_per_object: int,
) -> bool:
    if depth >= max_depth:
        return isinstance(value, (dict, list)) and bool(value)

    if isinstance(value, dict):
        # Visit populated keys before null/empty fields (preserving relative order
        # within each group) so large payloads like crawl4ai results surface
        # populated fields (e.g. markdown.raw_markdown) ahead of empty slots.
        keys = sorted(value.keys(), key=lambda key: _is_empty_or_null(value[key]))
        for key in keys[:max_keys_per_object]:
            queue.append(([*segments, str(key)], value[key], depth + 1))
        return len(keys) > max_keys_per_object

    if isinstance(value, list):
        item_limit = 3 if depth <= 1 else 1
        for idx in range(min(len(value), item_limit)):
            queue.append(([*segments, idx], value[idx], depth + 1))
        return len(value) > item_limit

    return False


def build_json_outline(
    data: Any,
    *,
    max_entries: int = DEFAULT_OUTLINE_MAX_ENTRIES,
    max_depth: int = DEFAULT_OUTLINE_MAX_DEPTH,
    max_keys_per_object: int = DEFAULT_OUTLINE_MAX_KEYS_PER_OBJECT,
    max_chars_budget: int | None = None,
) -> tuple[dict[str, str], bool]:
    """Build a bounded breadth-first map of ``json_path -> type and size``."""

    outline: dict[str, str] = {}
    truncated = False
    used_chars = 0
    queue: deque[tuple[list[str | int], Any, int]] = deque()

    if isinstance(data, list):
        root_desc = _describe_value(data)
        outline["$"] = root_desc
        used_chars += len("$") + len(root_desc) + 10
        if _enqueue_children(
            queue,
            segments=[],
            value=data,
            depth=0,
            max_depth=max_depth,
            max_keys_per_object=max_keys_per_object,
        ):
            truncated = True
    elif isinstance(data, dict):
        if _enqueue_children(
            queue,
            segments=[],
            value=data,
            depth=0,
            max_depth=max_depth,
            max_keys_per_object=max_keys_per_object,
        ):
            truncated = True
    else:
        return {"$": _describe_value(data)}, False

    while queue:
        segments, value, depth = queue.popleft()
        path_text = format_json_path(segments)
        summary = _describe_value(value)
        entry_cost = len(path_text) + len(summary) + 10
        if len(outline) >= max_entries or (
            max_chars_budget is not None and outline and used_chars + entry_cost > max_chars_budget
        ):
            truncated = True
            break
        outline[path_text] = summary
        used_chars += entry_cost
        if _enqueue_children(
            queue,
            segments=segments,
            value=value,
            depth=depth,
            max_depth=max_depth,
            max_keys_per_object=max_keys_per_object,
        ):
            truncated = True

    return outline, truncated


def summarize_json_text(
    text: str,
    *,
    max_entries: int = DEFAULT_OUTLINE_MAX_ENTRIES,
    max_depth: int = DEFAULT_OUTLINE_MAX_DEPTH,
    max_chars_budget: int | None = None,
) -> tuple[dict[str, str], bool] | None:
    """Return ``(outline, truncated)`` when ``text`` is a JSON object or array, else ``None``."""

    ok, parsed = parse_json_text(text)
    if not ok:
        return None
    outline, truncated = build_json_outline(
        parsed,
        max_entries=max_entries,
        max_depth=max_depth,
        max_chars_budget=max_chars_budget,
    )
    if not outline:
        return None
    return outline, truncated


def serialize_json_field_value(value: Any) -> str:
    """Render a selected JSON field value as readable text (strings decoded verbatim)."""

    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, indent=2, ensure_ascii=False)
    return json.dumps(value)


__all__ = [
    "DEFAULT_OUTLINE_MAX_DEPTH",
    "DEFAULT_OUTLINE_MAX_ENTRIES",
    "DEFAULT_OUTLINE_MAX_KEYS_PER_OBJECT",
    "MAX_JSON_PARSE_BYTES",
    "build_json_outline",
    "format_json_path",
    "json_value_type",
    "parse_json_path",
    "parse_json_text",
    "resolve_json_path",
    "serialize_json_field_value",
    "summarize_json_text",
]
