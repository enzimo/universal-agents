"""DPc lazy-delegating singleton adapters for ``storage`` and ``runtime_settings`` ports."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from runtime_settings._ports import (
    ACCESS_CATALOG_PORT,
    INTERACTIVE_APPS_CATALOG_PORT,
    MCP_REGISTRY_PORT,
    TEAM_COMPOSITION_PORT,
    TEAM_IMPORT_GUARD_PORT,
)
from storage._ports import AUTHORITY_VERIFIER_PORT
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.config_providers import (
    ChannelSecretEntry,
    StartupAgentEntry,
    StartupAgentsSnapshot,
)
from ua_kernel.ports.identity import AuthorityTokenVerifierProtocol


class _AuthorityVerifierAdapter:
    """Lazy-delegating DPc adapter for P33a ``AuthorityVerifierPort``."""

    def get_process_verifier(self) -> AuthorityTokenVerifierProtocol | None:
        from access_control.authority_verifier import get_process_verifier

        return get_process_verifier()

    def default_verifier(self) -> AuthorityTokenVerifierProtocol:
        from access_control.authority_verifier import AuthorityTokenVerifier

        return AuthorityTokenVerifier(None)


class _AccessCatalogAdapter:
    """Lazy-delegating DPc adapter for P17a ``AccessCatalogPort``."""

    def builtin_tool_function_names(self) -> frozenset[str]:
        from access_catalog.catalog import load_catalog

        catalog = load_catalog(None)
        return frozenset(catalog.functions) | frozenset(catalog.function_dispatchers)


class _InteractiveAppsCatalogAdapter:
    """Lazy-delegating DPc adapter for P29c ``InteractiveAppsCatalogPort``."""

    def enabled_channel_secret_entries(self, config: Any) -> tuple[ChannelSecretEntry, ...]:
        from assistant_gateway.interactive_apps.builtin_registry import build_interactive_app_registry
        from assistant_gateway.interactive_apps.catalog import build_interactive_app_catalog

        catalog = build_interactive_app_catalog(
            config.interactive_apps,
            build_interactive_app_registry(config),
        )
        return tuple(
            ChannelSecretEntry(
                display_name=str(entry.display_name),
                secret_reference_names=tuple(entry.secret_reference_names),
            )
            for entry in catalog
            if entry.configured_enabled
        )


class _TeamCompositionAdapter:
    """Lazy-delegating DPc adapter for P29d ``TeamCompositionPort``."""

    def load_startup_agents(self, composition_path: Path) -> StartupAgentsSnapshot:
        from custom_agents.team_composition import load_team_composition

        composition = load_team_composition(composition_path)
        return StartupAgentsSnapshot(
            mode=str(composition.startup_agents.mode),
            agents=tuple(
                StartupAgentEntry(
                    named_agent_type=str(agent.named_agent_type),
                    count=int(agent.count),
                    enabled=bool(agent.enabled),
                )
                for agent in composition.startup_agents.agents
            ),
        )


class _TeamImportGuardAdapter:
    """Lazy-delegating DPc adapter for P31 ``TeamImportGuardPort``."""

    def require_finished_import(self, layout: InstanceLayout) -> None:
        from team_transfer.runtime_guard import require_finished_import

        require_finished_import(layout)


class _McpRegistryAdapter:
    """Lazy-delegating DPc adapter for P35b ``McpRegistryPort``."""

    def records_dir(self, instance_root: Path) -> Path:
        from mcp_control.registry import resolve_mcp_connection_paths

        return resolve_mcp_connection_paths(instance_root).records

    def rebuild_connection_record_json(self, payload: Mapping[str, Any]) -> str:
        from mcp_control.registry import MCPConnectionRecordV1

        record = MCPConnectionRecordV1.build(**dict(payload))
        return (
            json.dumps(
                record.model_dump(mode="json", exclude_none=True),
                indent=2,
                sort_keys=True,
                default=str,
            )
            + "\n"
        )


# Stable process-lifetime singletons so repeated wire_*_ports() calls pass the identical
# object to strict PortSlot.bind() (C10, C13).
_AUTHORITY_VERIFIER_ADAPTER = _AuthorityVerifierAdapter()
_ACCESS_CATALOG_ADAPTER = _AccessCatalogAdapter()
_INTERACTIVE_APPS_CATALOG_ADAPTER = _InteractiveAppsCatalogAdapter()
_TEAM_COMPOSITION_ADAPTER = _TeamCompositionAdapter()
_TEAM_IMPORT_GUARD_ADAPTER = _TeamImportGuardAdapter()
_MCP_REGISTRY_ADAPTER = _McpRegistryAdapter()

LOWER_STACK_PORT_SLOTS: tuple[PortSlot[Any], ...] = (
    AUTHORITY_VERIFIER_PORT,
    ACCESS_CATALOG_PORT,
    INTERACTIVE_APPS_CATALOG_PORT,
    TEAM_COMPOSITION_PORT,
    TEAM_IMPORT_GUARD_PORT,
    MCP_REGISTRY_PORT,
)


def wire_lower_stack_ports() -> None:
    """Bind all ``storage`` and ``runtime_settings`` consumer ports with stable singletons."""
    AUTHORITY_VERIFIER_PORT.bind(_AUTHORITY_VERIFIER_ADAPTER)
    ACCESS_CATALOG_PORT.bind(_ACCESS_CATALOG_ADAPTER)
    INTERACTIVE_APPS_CATALOG_PORT.bind(_INTERACTIVE_APPS_CATALOG_ADAPTER)
    TEAM_COMPOSITION_PORT.bind(_TEAM_COMPOSITION_ADAPTER)
    TEAM_IMPORT_GUARD_PORT.bind(_TEAM_IMPORT_GUARD_ADAPTER)
    MCP_REGISTRY_PORT.bind(_MCP_REGISTRY_ADAPTER)
