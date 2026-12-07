"""Shared small wire-formatting and contract-pattern helpers for ``team_services``."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.values import parse_timestamp

AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
AGENT_TYPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,23}$")
RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")

DEFAULT_MESSAGE_MAX_CHARS = 500
DEFAULT_EMPTY_MESSAGE_FALLBACK = "Request could not be completed."


def utc(moment: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""

    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def short_text(
    value: Any,
    *,
    max_len: int = DEFAULT_MESSAGE_MAX_CHARS,
    fallback: str = "",
) -> str:
    """Collapse whitespace and bound text to ``max_len`` characters (ellipsis when truncated)."""

    collapsed = " ".join(str(value or "").split()).strip()
    if not collapsed:
        return fallback
    if len(collapsed) <= max_len:
        return collapsed
    if max_len <= 1:
        return collapsed[:max_len]
    return collapsed[: max_len - 1] + "…"


def message_reply(outcome: str, message: str, **extra: Any) -> dict[str, Any]:
    """Build a standard contract reply carrying ``outcome``, bounded non-empty ``message``, and extra fields."""

    reply: dict[str, Any] = {
        "outcome": outcome,
        "message": short_text(
            message,
            max_len=DEFAULT_MESSAGE_MAX_CHARS,
            fallback=DEFAULT_EMPTY_MESSAGE_FALLBACK,
        ),
    }
    reply.update(extra)
    return reply


def valid_record_id(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and RECORD_ID_RE.fullmatch(text) else None


def valid_agent_id(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and AGENT_ID_RE.fullmatch(text) else None


def valid_agent_type(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and AGENT_TYPE_RE.fullmatch(text) else None


def record_busy_reply(details: Mapping[str, Any], message: str) -> Optional[dict[str, Any]]:
    """Build a schema-valid ``record_busy`` reply from ``ChangeRefused.details``, or ``None`` if ``retry_at`` is invalid."""

    raw_retry = details.get("retry_at")
    if isinstance(raw_retry, datetime):
        retry_at = format_timestamp(utc(raw_retry))
    elif isinstance(raw_retry, str) and raw_retry.strip():
        try:
            retry_at = format_timestamp(utc(parse_timestamp(raw_retry.strip())))
        except Exception:
            return None
    else:
        return None
    reply: dict[str, Any] = {
        "outcome": "record_busy",
        "retry_at": retry_at,
        "message": short_text(message, max_len=DEFAULT_MESSAGE_MAX_CHARS, fallback="That record is currently claimed."),
    }
    claim = details.get("claim")
    if isinstance(claim, dict):
        reply["claim"] = claim
    return reply


__all__ = [
    "AGENT_ID_RE",
    "AGENT_TYPE_RE",
    "DEFAULT_EMPTY_MESSAGE_FALLBACK",
    "DEFAULT_MESSAGE_MAX_CHARS",
    "RECORD_ID_RE",
    "message_reply",
    "record_busy_reply",
    "short_text",
    "utc",
    "valid_agent_id",
    "valid_agent_type",
    "valid_record_id",
]
