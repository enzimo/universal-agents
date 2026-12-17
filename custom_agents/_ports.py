"""Consumer-layer fail-closed PortSlots owned by ``custom_agents`` (DP2t)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.model_runtime import ModelRuntimeRefreshPort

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
