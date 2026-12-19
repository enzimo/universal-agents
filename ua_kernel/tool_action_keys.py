"""Pure tool-call action key helper shared between access checks and steering holds (DK)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def tool_call_action_key(event: Any) -> str:
    """Return a stable action identifier shared between ``BeforeToolCallEvent`` and ``AfterToolCallEvent``."""

    tool_use = getattr(event, "tool_use", None)
    if isinstance(tool_use, Mapping):
        tool_use_id = str(tool_use.get("toolUseId") or "").strip()
        if tool_use_id:
            return tool_use_id
    return f"call:{id(tool_use)}"


__all__ = ["tool_call_action_key"]
