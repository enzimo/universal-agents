"""Consumer-layer fail-closed PortSlots owned by ``installation_authority`` (DP11)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.catalog import InstanceAgentCatalogPort
from ua_kernel.ports.errors import ProcessKind

INSTANCE_AGENT_CATALOG_PORT: PortSlot[InstanceAgentCatalogPort] = PortSlot(
    "installation_authority.instance_agent_catalog",
    required_for=frozenset(
        {
            ProcessKind.AGENT,
            ProcessKind.AUTHORITY,
            ProcessKind.CLI,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
        }
    ),
)
