"""Consumer-layer fail-closed PortSlots owned by ``runtime_hosting`` (DP7s)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.credentials import BrokerCredentialResolutionPort
from ua_kernel.ports.errors import ProcessKind

BROKER_CREDENTIAL_RESOLUTION_PORT: PortSlot[BrokerCredentialResolutionPort] = PortSlot(
    "runtime_hosting.broker_credential_resolution",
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
