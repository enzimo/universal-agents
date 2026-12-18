"""Shared release definition root, prompt-placeholder, and standard access constants."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType

from ua_kernel.person_roles import PERSON_ROLE_MEMBER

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

# Standard tool-set identifiers shared by access_control.standard_grants,
# access_catalog.catalog, and custom_agents.agent_catalog.
AGENT_RUNTIME_SET = "agent_runtime"
TEAM_LEAD_RUNTIME_SET = "team_lead_runtime"
SYSTEM_DUTIES_SET = "system_duties"
INTERNET_SET = "internet"
STANDARD_SET = "standard"
# Shell and Python in the sandbox, never unconfined (owner's decision
# 2026-09-25): members hold it so they can authorize it for their own work,
# and the Trusted starter profile gives it to TeamLead.
SANDBOXED_CODE_SET = "sandboxed_code"
# Every installed MCP server's tool joins this set (declared in functions.yaml;
# members hold it as a standard set, access_control.standard_grants).
MCP_SERVERS_TOOL_SET = "mcp_servers"
# Installed MCP servers (access plan 7d): members hold them like other team
# tools. Installing a server is an administrator's decision; once installed,
# a person still authorizes agents for their own work (grants on mcp:<name>,
# decision D13), and which credential a call uses comes from account links
# (the person's own first, then the team's), never from this set.
MCP_SERVERS_SET = MCP_SERVERS_TOOL_SET
# Publishing or rejecting a person's proposed team knowledge changes
# (fn:knowledge_curation): only the curator's agent type and people hold it
# (owner's decision 2026-10-10). Other system duties do not authorize publication.
KNOWLEDGE_REVIEW_SET = "knowledge_review"
# Advance approval for team knowledge changes (fn:knowledge_publish): members
# hold it so they can give it to agents for their own work; no agent role or
# type holds it by default (owner's decision 2026-12-08).
KNOWLEDGE_PUBLISHING_SET = "knowledge_publishing"
STANDARD_TOOL_SETS_BY_ROLE: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        AGENT_ROLE_WORKER: (AGENT_RUNTIME_SET,),
        AGENT_ROLE_TEAM_LEAD: (AGENT_RUNTIME_SET, TEAM_LEAD_RUNTIME_SET),
        # Built-in system agents (MemReviewAgent, InternalImprovementAgent) also
        # hold sandboxed code (access plan 7c): building team CLIs and skills is
        # InternalImprovementAgent's job, and with no person behind a task the
        # sandbox reaches only the shared agents/ and team/ folders. In work for a
        # person the person side still applies, as for every agent.
        AGENT_ROLE_SYSTEM: (AGENT_RUNTIME_SET, SYSTEM_DUTIES_SET, SANDBOXED_CODE_SET),
        PERSON_ROLE_MEMBER: (
            AGENT_RUNTIME_SET,
            TEAM_LEAD_RUNTIME_SET,
            STANDARD_SET,
            SANDBOXED_CODE_SET,
            MCP_SERVERS_SET,
            KNOWLEDGE_REVIEW_SET,
            KNOWLEDGE_PUBLISHING_SET,
        ),
    }
)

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
    "DEFAULT_TOOLS_WITHOUT_AUTHORIZATION",
    "DEFAULT_TOOLS_WITH_AUTHORIZATION",
    "HOLD_ENDED_WITHOUT_WORD_NOTE",
    "INTERNET_SET",
    "KNOWLEDGE_PUBLISHING_SET",
    "KNOWLEDGE_REVIEW_SET",
    "LONG_TEXT_MAX",
    "MCP_SERVERS_SET",
    "MCP_SERVERS_TOOL_SET",
    "MESSAGE_FILL_NAME",
    "RELEASE_DEFINITION_ROOT",
    "SANDBOXED_CODE_SET",
    "STANDARD_SET",
    "STANDARD_TOOL_SETS_BY_ROLE",
    "SYSTEM_DUTIES_SET",
    "TEAM_LEAD_RUNTIME_SET",
]
