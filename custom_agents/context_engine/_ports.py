"""DP2t port Protocol and PortSlot for ``custom_agents.filtered_tool_result_context`` (C58).

Lives in ``custom_agents.context_engine`` (DP2t) so ``create_filtered_tool_result_manager``
returns Strands' concrete ``ConversationManager | None`` without importing Strands into
``ua_kernel``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional, Protocol

if TYPE_CHECKING:
    from strands.agent.conversation_manager.conversation_manager import ConversationManager

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.agent_tools_runtime import WorkspaceArtifactStorageHandle
from ua_kernel.ports.errors import ProcessKind


class FilteredToolResultContextPort(Protocol):
    """Port implemented by ``custom_agents.filtered_tool_result_context`` (DP7a) for inner-loop context filtering."""

    def merge_inner_loop_context_config(self, config: Optional[dict[str, Any]]) -> dict[str, Any]: ...

    def create_filtered_tool_result_manager(
        self,
        *,
        config: Optional[dict[str, Any]] = None,
        storage: WorkspaceArtifactStorageHandle,
        logger_: Optional[logging.Logger] = None,
        model: Any = None,
    ) -> ConversationManager | None: ...


FILTERED_TOOL_RESULT_CONTEXT_PORT: PortSlot[FilteredToolResultContextPort] = PortSlot(
    "custom_agents.filtered_tool_result_context",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.CLI,
            ProcessKind.EXECUTION_CONTROLLER,
            ProcessKind.GATEWAY,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
            ProcessKind.TEAM_SERVICES,
            ProcessKind.TEAM_TRANSFER,
            ProcessKind.UPGRADE_CHILD,
        }
    ),
)

__all__ = [
    "FILTERED_TOOL_RESULT_CONTEXT_PORT",
    "FilteredToolResultContextPort",
]
