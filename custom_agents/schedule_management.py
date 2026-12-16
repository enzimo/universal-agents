"""Agent-runtime schedule permit authority helper.

Pure permit types, digests, and enforcement live in
``custom_messages.schedule_permits``. This module holds only the runtime
helper that reads an agent's active access mode.
"""

from __future__ import annotations

from typing import Any

from custom_messages.schedule_permits import ScheduleMutationAuthorityMode


def agent_tool_authority_mode(agent: Any) -> ScheduleMutationAuthorityMode:
    """The permit mode for an agent tool the access hook already allowed.

    With authorization on the hook decided the call for the agent and its
    person (``held_access``); with it off the person's conversational
    agreement stands in (``agreement``, decision D8).
    """

    from custom_agents.access_runtime import runtime_access

    return (
        ScheduleMutationAuthorityMode.HELD_ACCESS
        if runtime_access(agent).enabled
        else ScheduleMutationAuthorityMode.AGREEMENT
    )


__all__ = ["agent_tool_authority_mode"]
