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

# Tool name exposed only when authorization is on (hidden otherwise by custom_agents.team_config_helpers).
WORKFLOW_BATCH_TOOL_NAME = "request_access_workflow_approvals"
AUTHORIZATION_ONLY_WORKFLOW_TOOL_NAMES: frozenset[str] = frozenset((WORKFLOW_BATCH_TOOL_NAME,))

__all__ = [
    "ACCESS_TOOL_NAMES",
    "AUTHORIZATION_ONLY_WORKFLOW_TOOL_NAMES",
    "WORKFLOW_BATCH_TOOL_NAME",
]
