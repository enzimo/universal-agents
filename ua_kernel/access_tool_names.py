"""Canonical names of the built-in agent access tools."""

from __future__ import annotations

ACCESS_TOOL_NAMES: frozenset[str] = frozenset(
    (
        "list_my_access",
        "request_access",
        "restrict_access",
        "revoke_access",
        "withdraw_access_request",
    )
)

__all__ = ["ACCESS_TOOL_NAMES"]
