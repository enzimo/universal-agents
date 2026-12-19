"""Canonical names for tool-index presentation helper functions (DK layer)."""

from __future__ import annotations

CALL_TOOL_NAME = "call_tool"
DESCRIBE_TOOLS_NAME = "describe_tools"
NOTIFY_USER_NAME = "notify_user"
# Index-setup helpers kept available whenever a non-empty operator allowlist is used with the tool index,
# and withheld in full_definitions where every shown tool already carries its full schema.
INDEX_MECHANISM_TOOLS: frozenset[str] = frozenset({CALL_TOOL_NAME, DESCRIBE_TOOLS_NAME})

__all__ = [
    "CALL_TOOL_NAME",
    "DESCRIBE_TOOLS_NAME",
    "INDEX_MECHANISM_TOOLS",
    "NOTIFY_USER_NAME",
]
