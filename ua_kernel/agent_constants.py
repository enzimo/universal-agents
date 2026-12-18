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

# Canonical Cedar/catalog agent role names shared by access_control and agent_catalog.
AGENT_ROLE_TEAM_LEAD = "team_lead"
AGENT_ROLE_WORKER = "worker"
AGENT_ROLE_SYSTEM = "system"

# Standard tool-set identifiers shared by access_control.standard_grants and custom_agents.agent_catalog.
AGENT_RUNTIME_SET = "agent_runtime"
TEAM_LEAD_RUNTIME_SET = "team_lead_runtime"
SYSTEM_DUTIES_SET = "system_duties"
INTERNET_SET = "internet"
STANDARD_SET = "standard"
SANDBOXED_CODE_SET = "sandboxed_code"
MCP_SERVERS_SET = "mcp_servers"
KNOWLEDGE_REVIEW_SET = "knowledge_review"
KNOWLEDGE_PUBLISHING_SET = "knowledge_publishing"
STANDARD_TOOL_SETS_BY_ROLE: dict[str, tuple[str, ...]] = {
    AGENT_ROLE_WORKER: (AGENT_RUNTIME_SET,),
    AGENT_ROLE_TEAM_LEAD: (AGENT_RUNTIME_SET, TEAM_LEAD_RUNTIME_SET),
    AGENT_ROLE_SYSTEM: (AGENT_RUNTIME_SET, SYSTEM_DUTIES_SET, SANDBOXED_CODE_SET),
    "member": (
        AGENT_RUNTIME_SET,
        TEAM_LEAD_RUNTIME_SET,
        STANDARD_SET,
        SANDBOXED_CODE_SET,
        MCP_SERVERS_SET,
        KNOWLEDGE_REVIEW_SET,
        KNOWLEDGE_PUBLISHING_SET,
    ),
}

# Archive-time cleanup modes shared between task_custody and access_runtime.
ARCHIVE_CLEANUP_NONE = "none"
ARCHIVE_CLEANUP_TASK_ENDED = "task_ended"
ARCHIVE_CLEANUP_TASK_MOVED = "task_moved"

# Steering-hold continuation note shared by worker_steering_hold and sdk.strands.turn.
HOLD_ENDED_WITHOUT_WORD_NOTE = (
    "Hold ended without word from the team lead; continuing local read-only work only "
    "while holding outward and state-changing actions until steering or release arrives."
)

# Protocol 1 delegation long-text cap shared by protocol1_delegation and structured_llm_messages.
LONG_TEXT_MAX = 32768


__all__ = [
    "AGENT_ROLE_SYSTEM",
    "AGENT_ROLE_TEAM_LEAD",
    "AGENT_ROLE_WORKER",
    "AGENT_RUNTIME_SET",
    "ARCHIVE_CLEANUP_NONE",
    "ARCHIVE_CLEANUP_TASK_ENDED",
    "ARCHIVE_CLEANUP_TASK_MOVED",
    "DEFAULT_TOOLS_WITHOUT_AUTHORIZATION",
    "DEFAULT_TOOLS_WITH_AUTHORIZATION",
    "HOLD_ENDED_WITHOUT_WORD_NOTE",
    "INTERNET_SET",
    "KNOWLEDGE_PUBLISHING_SET",
    "KNOWLEDGE_REVIEW_SET",
    "LONG_TEXT_MAX",
    "MCP_SERVERS_SET",
    "MESSAGE_FILL_NAME",
    "RELEASE_DEFINITION_ROOT",
    "SANDBOXED_CODE_SET",
    "STANDARD_SET",
    "STANDARD_TOOL_SETS_BY_ROLE",
    "SYSTEM_DUTIES_SET",
    "TEAM_LEAD_RUNTIME_SET",
]
