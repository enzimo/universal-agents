"""Explicitly named timestamp, JSON, and batching codecs shared across storage repositories.

Distinct wire and storage formats are intentionally kept separate so repositories
never mix fixed-width ``...%fZ`` timestamps with variable-width ``isoformat()``
timestamps, never mix naive-as-UTC with naive-as-local parsing, and never change
JSON separator or ASCII rules that stored digests depend on.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from typing import Any, TypeVar

_ItemT = TypeVar("_ItemT")

FIXED_UTC_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


def as_utc(value: datetime) -> datetime:
    """Normalize ``value`` to UTC, interpreting naive datetimes as UTC."""

    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def utc_now_iso() -> str:
    """Current UTC timestamp formatted with ``datetime.isoformat()`` (``+00:00``)."""

    return datetime.now(timezone.utc).isoformat()


def iso_utc_fixed(value: datetime) -> str:
    """Format ``value`` in UTC using fixed-width ``%Y-%m-%dT%H:%M:%S.%fZ`` (naive values treated as UTC)."""

    return as_utc(value).strftime(FIXED_UTC_FORMAT)


def opt_iso_utc_fixed(value: datetime | None) -> str | None:
    """Format an optional datetime with ``iso_utc_fixed``."""

    return None if value is None else iso_utc_fixed(value)


def parse_utc(value: str | datetime) -> datetime:
    """Parse an ISO-8601 timestamp string or datetime into UTC (naive interpreted as UTC); raises ``ValueError`` on invalid input."""

    if isinstance(value, datetime):
        return as_utc(value)
    return as_utc(datetime.fromisoformat(str(value).replace("Z", "+00:00")))


def parse_utc_naive_local(value: str) -> datetime:
    """Parse an ISO-8601 timestamp string into UTC, matching ``datetime.fromisoformat(...).astimezone(timezone.utc)``."""

    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)


def opt_parse_utc_naive_local(value: Any) -> datetime | None:
    """Parse an optional ISO-8601 timestamp with ``parse_utc_naive_local``; raises ``ValueError`` on non-None invalid values."""

    return None if value is None else parse_utc_naive_local(str(value))


def parse_utc_str_optional(value: Any) -> datetime | None:
    """Leniently parse an ISO-8601 string into UTC (naive as UTC), returning ``None`` for non-strings, blanks, or invalid text."""

    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return as_utc(dt)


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
    """Decode a stored JSON object into a dict, returning ``{}`` when falsy, non-dict, or invalid JSON."""

    if not raw:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    try:
        parsed = json.loads(str(raw))
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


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
    "json_dumps_compact",
    "json_dumps_compact_unicode",
    "json_dumps_sorted",
    "json_loads_dict",
    "opt_iso_utc_fixed",
    "opt_parse_utc_naive_local",
    "parse_utc",
    "parse_utc_naive_local",
    "parse_utc_str_optional",
    "utc_now_iso",
]
