"""Input-validation rules and broker constants for ``set_up_tools``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from custom_messages.contracts.access_v2 import AccessLevel

TOOL_SETUP_BROKER_PROVIDER = "tool_setup"
TOOL_SETUP_BROKER_ACTION = "status"
TOOL_SETUP_MAX_TOOLS = 12


def normalize_tool_setup_ids(tool_ids: Any) -> list[str]:
    """Deduplicate and trim ``set_up_tools(tool_ids=...)`` entries, returning ``[]`` if unusable."""

    if not tool_ids or isinstance(tool_ids, (str, bytes, Mapping)):
        return []
    try:
        return list(dict.fromkeys(str(item or "").strip() for item in tool_ids if str(item or "").strip()))
    except TypeError:
        return []


def parse_tool_setup_level(level: Any) -> AccessLevel:
    """Validate ``set_up_tools(level=...)`` (empty/None defaults to ``read``)."""

    try:
        return AccessLevel(str(level or "read").strip().lower())
    except ValueError as exc:
        raise ValueError("level is read, write or full.") from exc


__all__ = [
    "TOOL_SETUP_BROKER_ACTION",
    "TOOL_SETUP_BROKER_PROVIDER",
    "TOOL_SETUP_MAX_TOOLS",
    "normalize_tool_setup_ids",
    "parse_tool_setup_level",
]
