"""Consumer-layer fail-closed PortSlots owned by ``custom_tools`` (DP7s, C39)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.agent_catalog import AgentCatalogLookup, AgentTypeSource
from ua_kernel.ports.errors import ProcessKind

AGENT_CATALOG_LOOKUP_PORT: PortSlot[AgentCatalogLookup] = PortSlot(
    "custom_tools.agent_catalog_lookup",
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
    unwired_message=(
        "Agent catalog lookup is not configured; wire runtime_wiring.wire_*_ports() "
        "before invoking catalog-dependent tools."
    ),
)

AGENT_TYPE_SOURCE_PORT: PortSlot[AgentTypeSource] = PortSlot(
    "custom_tools.agent_type_source",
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
    unwired_message=(
        "Agent types are not configured; wire runtime_wiring.wire_*_ports() "
        "before invoking team-dependent tools."
    ),
)

__all__ = [
    "AGENT_CATALOG_LOOKUP_PORT",
    "AGENT_TYPE_SOURCE_PORT",
]
