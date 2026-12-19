"""Consumer-layer fail-closed PortSlots owned by ``secure_tool_broker`` (DP6)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.sandbox import CodeSandboxPort
from ua_kernel.ports.team_transfer import TeamTransferBrokerPort

CODE_SANDBOX_PORT: PortSlot[CodeSandboxPort] = PortSlot(
    "secure_tool_broker.code_sandbox",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.BROKER,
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

TEAM_TRANSFER_BROKER_PORT: PortSlot[TeamTransferBrokerPort] = PortSlot(
    "secure_tool_broker.team_transfer_broker",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.BROKER,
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
