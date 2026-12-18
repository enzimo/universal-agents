"""Shared wire-text and identifier formatting helpers for protocol 1 models and services (C42)."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

from custom_messages.wire.ids import AGENT_ID

AGENT_ID_RE = re.compile(rf"\A[A-Za-z0-9][A-Za-z0-9_-]{{0,{AGENT_ID.cap - 1}}}\Z")
DEFAULT_MESSAGE_MAX_CHARS = 500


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


__all__ = [
    "AGENT_ID_RE",
    "DEFAULT_MESSAGE_MAX_CHARS",
    "short_text",
    "utc",
]
