"""Consumer-layer fail-closed PortSlots owned by ``runtime_settings`` (DP9c)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.catalog import AccessCatalogPort
from ua_kernel.ports.config_providers import InteractiveAppsCatalogPort, TeamCompositionPort
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.mcp_registry import McpRecordPathsPort
from ua_kernel.ports.team_transfer import TeamImportGuardPort

ACCESS_CATALOG_PORT: PortSlot[AccessCatalogPort] = PortSlot(
    "runtime_settings.access_catalog",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.AUTHORITY,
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

INTERACTIVE_APPS_CATALOG_PORT: PortSlot[InteractiveAppsCatalogPort] = PortSlot(
    "runtime_settings.interactive_apps_catalog",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.AUTHORITY,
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

TEAM_COMPOSITION_PORT: PortSlot[TeamCompositionPort] = PortSlot(
    "runtime_settings.team_composition",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.AUTHORITY,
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

TEAM_IMPORT_GUARD_PORT: PortSlot[TeamImportGuardPort] = PortSlot(
    "runtime_settings.team_import_guard",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.AUTHORITY,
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

MCP_RECORD_PATHS_PORT: PortSlot[McpRecordPathsPort] = PortSlot(
    "runtime_settings.mcp_record_paths",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.AUTHORITY,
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
