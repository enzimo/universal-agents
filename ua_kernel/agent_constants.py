"""Shared release definition root and prompt-placeholder constants (CP6a)."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

RELEASE_DEFINITION_ROOT = Path(__file__).resolve().parents[1] / "ua_definitions"


class MESSAGE_FILL_NAME(StrEnum):
    SELF_AGENT_STATUS = "{{self_agent_status}}"
    AGENT_LIST = "{{agent_list}}"
    TEAM_ID = "{{team_id_undefined}}"


# What default tools mean, for the agent types TeamLead reads about
# (get_available_agent_types and the agent-instantiation skill).
DEFAULT_TOOLS_WITH_AUTHORIZATION = (
    "Access follows the work: the agent starts with its role's standard tools, and "
    "each task it is given gets a default tool when it needs it, from what TeamLead "
    "may hand on for the person the task works for (TeamLead asks for that with "
    "request_access and hand_on=true); otherwise the agent asks with request_access. "
    "Access is usable on its next model call, with no restart."
)
DEFAULT_TOOLS_WITHOUT_AUTHORIZATION = (
    "Authorization is off: the agent has these tools and its role's standard tools."
)


__all__ = [
    "DEFAULT_TOOLS_WITHOUT_AUTHORIZATION",
    "DEFAULT_TOOLS_WITH_AUTHORIZATION",
    "MESSAGE_FILL_NAME",
    "RELEASE_DEFINITION_ROOT",
]
