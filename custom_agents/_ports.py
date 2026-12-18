"""Consumer-layer fail-closed PortSlots owned by ``custom_agents`` (DP9c)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.model_runtime import ModelRuntimeRefreshPort
from ua_kernel.ports.turn_context import (
    ToolCallScopePort,
    TurnContextPort,
    WorkspaceScopePort,
)

MODEL_RUNTIME_REFRESH_PORT: PortSlot[ModelRuntimeRefreshPort] = PortSlot(
    "custom_agents.model_runtime_refresh",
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

TURN_CONTEXT_PORT: PortSlot[TurnContextPort] = PortSlot(
    "custom_agents.turn_context",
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

TOOL_CALL_SCOPE_PORT: PortSlot[ToolCallScopePort] = PortSlot(
    "custom_agents.tool_call_scope",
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

WORKSPACE_SCOPE_PORT: PortSlot[WorkspaceScopePort] = PortSlot(
    "custom_agents.workspace_scope",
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
    "MODEL_RUNTIME_REFRESH_PORT",
    "TOOL_CALL_SCOPE_PORT",
    "TURN_CONTEXT_PORT",
    "WORKSPACE_SCOPE_PORT",
]
