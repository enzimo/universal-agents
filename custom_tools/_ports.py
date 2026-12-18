"""Consumer-layer fail-closed PortSlots owned by ``custom_tools`` (DP7s, C39, CP5)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.agent_catalog import AgentCatalogLookup, AgentTypeSource
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.shared_work import RecordBusyEnrichmentPort
from ua_kernel.ports.tool_stop import ToolStopPort
from ua_kernel.ports.turn_context import TurnContextPort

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
)

TOOLS_TURN_CONTEXT_PORT: PortSlot[TurnContextPort] = PortSlot(
    "custom_tools.turn_context",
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

TOOLS_TOOL_STOP_PORT: PortSlot[ToolStopPort] = PortSlot(
    "custom_tools.tool_stop",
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

RECORD_BUSY_ENRICHMENT_PORT: PortSlot[RecordBusyEnrichmentPort] = PortSlot(
    "custom_tools.record_busy_enrichment",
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
    "AGENT_CATALOG_LOOKUP_PORT",
    "AGENT_TYPE_SOURCE_PORT",
    "RECORD_BUSY_ENRICHMENT_PORT",
    "TOOLS_TOOL_STOP_PORT",
    "TOOLS_TURN_CONTEXT_PORT",
]
