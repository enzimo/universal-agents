"""Explicitly named timestamp, JSON, and batching codecs shared across storage repositories.

Distinct wire and storage formats are intentionally kept separate so repositories
never mix fixed-width ``...%fZ`` timestamps with variable-width ``isoformat()``
timestamps or change JSON separator/ASCII rules that stored digests depend on.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from typing import Any, TypeVar

_ItemT = TypeVar("_ItemT")

FIXED_UTC_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


def utc_now() -> datetime:
    """Return the current UTC timestamp."""

    return datetime.now(timezone.utc)


def as_utc(value: datetime) -> datetime:
    """Normalize ``value`` to UTC, interpreting naive datetimes as UTC."""

    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def utc_now_iso() -> str:
    """Current UTC timestamp formatted with ``datetime.isoformat()`` (``+00:00``)."""

    return datetime.now(timezone.utc).isoformat()


def utc_now_fixed() -> str:
    """Current UTC timestamp in fixed-width ``%Y-%m-%dT%H:%M:%S.%fZ`` format for SQL string ordering."""

    return datetime.now(timezone.utc).strftime(FIXED_UTC_FORMAT)


def iso_utc_isoformat(value: datetime) -> str:
    """Format ``value`` in UTC using ``datetime.isoformat()`` (naive values treated as UTC)."""

    return as_utc(value).isoformat()


def opt_iso_utc_isoformat(value: datetime | None) -> str | None:
    """Format an optional datetime with ``iso_utc_isoformat``."""

    return None if value is None else iso_utc_isoformat(value)


def iso_utc_fixed(value: datetime) -> str:
    """Format ``value`` in UTC using fixed-width ``%Y-%m-%dT%H:%M:%S.%fZ`` (naive values treated as UTC)."""

    return as_utc(value).strftime(FIXED_UTC_FORMAT)


def opt_iso_utc_fixed(value: datetime | None) -> str | None:
    """Format an optional datetime with ``iso_utc_fixed``."""

    return None if value is None else iso_utc_fixed(value)


def iso_utc_strict(value: datetime) -> str:
    """Format an aware datetime in UTC using ``isoformat()``, rejecting naive datetimes."""

    if value.tzinfo is None:
        raise ValueError("Timestamp must be timezone-aware.")
    return value.astimezone(timezone.utc).isoformat()


def parse_utc(value: str | datetime) -> datetime:
    """Parse an ISO-8601 timestamp string or datetime into UTC; raises ``ValueError`` on invalid input."""

    if isinstance(value, datetime):
        return as_utc(value)
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return as_utc(datetime.fromisoformat(text))


def opt_parse_utc(value: str | datetime | None) -> datetime | None:
    """Parse an optional ISO-8601 timestamp with ``parse_utc``."""

    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return parse_utc(value)


def parse_utc_optional(value: Any) -> datetime | None:
    """Leniently parse a stored timestamp value into UTC, returning ``None`` for empty or invalid values."""

    if isinstance(value, datetime):
        return as_utc(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return as_utc(datetime.fromisoformat(text))
    except ValueError:
        return None


def json_dumps_sorted(value: Any) -> str:
    """Serialize ``value`` as deterministic JSON with ``sort_keys=True`` and default separators."""

    return json.dumps(value, sort_keys=True)


def json_dumps_compact(value: Any) -> str:
    """Serialize ``value`` as compact deterministic JSON (``sort_keys=True, separators=(',', ':')``)."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def json_dumps_compact_unicode(value: Any) -> str:
    """Serialize ``value`` as compact deterministic JSON preserving Unicode (``ensure_ascii=False``)."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def json_loads_dict(raw: Any) -> dict[str, Any]:
    """Decode a stored JSON object into a dict, returning ``{}`` when empty, non-dict, or invalid JSON."""

    if isinstance(raw, dict):
        return dict(raw)
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def json_loads_list(raw: Any) -> list[Any]:
    """Decode a stored JSON array into a list, returning ``[]`` when empty, non-list, or invalid JSON."""

    if isinstance(raw, list):
        return list(raw)
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def chunks(items: Sequence[_ItemT], size: int = 200) -> Iterator[Sequence[_ItemT]]:
    """Yield contiguous slices of ``items`` of at most ``size`` elements."""

    step = max(1, int(size))
    for i in range(0, len(items), step):
        yield items[i : i + step]


__all__ = [
    "FIXED_UTC_FORMAT",
    "as_utc",
    "chunks",
    "iso_utc_fixed",
    "iso_utc_isoformat",
    "iso_utc_strict",
    "json_dumps_compact",
    "json_dumps_compact_unicode",
    "json_dumps_sorted",
    "json_loads_dict",
    "json_loads_list",
    "opt_iso_utc_fixed",
    "opt_iso_utc_isoformat",
    "opt_parse_utc",
    "parse_utc",
    "parse_utc_optional",
    "utc_now",
    "utc_now_fixed",
    "utc_now_iso",
]
