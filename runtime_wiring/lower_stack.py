"""DPc lazy-delegating singleton adapters for lower-stack cross-layer ports."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from access_catalog._ports import MCP_ACTIVE_CONNECTIONS_PORT
from access_control._ports import MCP_RECORD_VALIDATION_PORT
from custom_agents._ports import MODEL_RUNTIME_REFRESH_PORT
from installation_authority._ports import INSTANCE_AGENT_CATALOG_PORT
from runtime_hosting._ports import BROKER_CREDENTIAL_RESOLUTION_PORT
from runtime_settings._ports import (
    ACCESS_CATALOG_PORT,
    INTERACTIVE_APPS_CATALOG_PORT,
    MCP_RECORD_PATHS_PORT,
    TEAM_COMPOSITION_PORT,
    TEAM_IMPORT_GUARD_PORT,
)
from secure_tool_broker._ports import CODE_SANDBOX_PORT, TEAM_TRANSFER_BROKER_PORT
from secure_tools._ports import INSTALLED_CLI_RUNNER_PORT
from secure_tools.providers import ToolContext, ToolResult, ValidatedAction
from storage._ports import AUTHORITY_VERIFIER_PORT
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.mcp_contracts import MCPConnectionLifecycle
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.config_providers import (
    ChannelSecretEntry,
    StartupAgentEntry,
    StartupAgentsSnapshot,
)
from ua_kernel.ports.identity import AuthorityTokenVerifierProtocol
from ua_kernel.ports.mcp_registry import (
    McpConnectionDescriptorProtocol,
    McpConnectionRecordProtocol,
)
from ua_kernel.ports.sandbox import SandboxedCommandProtocol
from ua_kernel.ports.team_transfer import TransferSectionSummary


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


class _InstanceAgentCatalogAdapter:
    """Lazy-delegating DPc adapter for P17 ``InstanceAgentCatalogPort``."""

    def agent_types(
        self,
        instance_root: str,
        definition_paths: Sequence[str],
    ) -> Mapping[str, Any]:
        from custom_agents.agent_catalog import instance_agent_catalog

        catalog = instance_agent_catalog(instance_root, definition_paths)
        return catalog.agent_types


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


class _TeamTransferBrokerAdapter:
    """Lazy-delegating DPc adapter for P31 ``TeamTransferBrokerPort``."""

    def upgrade_broker_credential_records(
        self,
        document: Any,
        target_version: int,
    ) -> list[dict[str, Any]]:
        import team_transfer.broker_credentials  # noqa: F401 - registers broker_credentials SECTION_UPGRADES
        from team_transfer.sections import upgrade_records

        return upgrade_records(document, target_version)

    def transfer_sections(self) -> tuple[TransferSectionSummary, ...]:
        from team_transfer.registry import TRANSFER_SECTIONS

        return tuple(
            TransferSectionSummary(name=str(section.name), encrypted=bool(section.encrypted))
            for section in TRANSFER_SECTIONS
        )


class _McpRecordPathsAdapter:
    """Lazy-delegating DPc adapter for P35b ``McpRecordPathsPort``."""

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


class _McpActiveConnectionsAdapter:
    """Lazy-delegating DPc adapter for P35b ``McpActiveConnectionsPort``."""

    def records_dir(self, instance_root: Path) -> Path:
        from mcp_control.registry import resolve_mcp_connection_paths

        return resolve_mcp_connection_paths(instance_root).records

    def operation_levels_dir(self, instance_root: Path) -> Path:
        from mcp_control.operation_levels import operation_levels_dir
        from mcp_control.registry import resolve_mcp_connection_paths

        return operation_levels_dir(resolve_mcp_connection_paths(instance_root))

    def iter_active_connections(
        self,
        instance_root: Path,
    ) -> tuple[tuple[McpConnectionRecordProtocol, Mapping[str, Any]], ...]:
        from mcp_control.operation_levels import load_operation_levels
        from mcp_control.registry import MCPConnectionRecordV1, resolve_mcp_connection_paths

        paths = resolve_mcp_connection_paths(instance_root)
        records_dir = paths.records
        if not records_dir.is_dir():
            return ()
        active: list[tuple[McpConnectionRecordProtocol, Mapping[str, Any]]] = []
        for record_path in sorted(records_dir.glob("mcp_conn_*.json")):
            record = MCPConnectionRecordV1.model_validate_json(
                record_path.read_text(encoding="utf-8")
            )
            if record.lifecycle is not MCPConnectionLifecycle.ACTIVE:
                continue
            levels = load_operation_levels(paths, record.connection_id).operations
            active.append((record, levels))
        return tuple(active)


class _McpRecordValidationAdapter:
    """Lazy-delegating DPc adapter for P35b ``McpRecordValidationPort``."""

    def validate_descriptor_endpoint(self, descriptor: McpConnectionDescriptorProtocol) -> None:
        from typing import cast

        from mcp_control.registry import MCPConnectionDescriptorV1, validate_mcp_descriptor_endpoint

        validate_mcp_descriptor_endpoint(cast(MCPConnectionDescriptorV1, descriptor))

    def validate_connection_record(self, raw: Mapping[str, Any]) -> McpConnectionRecordProtocol:
        from mcp_control.registry import MCPConnectionRecordV1

        return MCPConnectionRecordV1.model_validate(raw)


class _BrokerCredentialResolutionAdapter:
    """Lazy-delegating DPc adapter for P33c ``BrokerCredentialResolutionPort``."""

    def resolve_ssh_secret_field(
        self,
        credential_key: str,
        field_name: str,
        *,
        owner_scope_kind: str,
        owner_id: str,
        team_id: str,
    ) -> str | None:
        from secure_tool_broker.credential_catalog import (
            ResolvedCredentialField,
            resolve_secret_field,
        )
        from ua_kernel.credential_scopes import CredentialOwnerScope
        from secure_tools.providers import ToolResult

        scope = (
            CredentialOwnerScope.user(owner_id)
            if owner_scope_kind == "user"
            else CredentialOwnerScope.team(team_id)
        )
        resolved = resolve_secret_field(
            credential_key,
            field_name,
            scope=scope,
        )
        if isinstance(resolved, ToolResult):
            error_code = (
                (resolved.content or {}).get("error_code")
                if isinstance(resolved.content, dict)
                else None
            )
            if error_code == "credential_field_missing":
                return None
            raise PermissionError(
                f"Could not resolve SSH credential {credential_key!r}.{field_name}: "
                f"{resolved.error or error_code}"
            )
        assert isinstance(resolved, ResolvedCredentialField)
        return resolved.value or None


class _InstalledCliRunnerAdapter:
    """Lazy-delegating DPc adapter for ``InstalledCliRunnerPort``."""

    def run_installed_cli(
        self,
        tool: Any,
        policy: Any,
        action: ValidatedAction,
        context: ToolContext,
    ) -> ToolResult:
        from secure_tool_broker.installed_clis import run_installed_cli

        return run_installed_cli(tool, policy, action, context)


class _CodeSandboxAdapter:
    """Lazy-delegating DPc adapter for P19 ``CodeSandboxPort``."""

    def prepare_sandboxed_command(
        self,
        argv: Sequence[str],
        *,
        task_roots: Sequence[Any],
        env: Mapping[str, str],
        settings_env: Mapping[str, str],
        network: bool,
        scratch_dir: str,
    ) -> SandboxedCommandProtocol:
        from custom_tools.code_sandbox import prepare_sandboxed_command

        return prepare_sandboxed_command(
            tuple(argv),
            task_roots=tuple(task_roots),
            env=dict(env),
            settings_env=settings_env,
            network=network,
            scratch_dir=scratch_dir,
        )


class _ModelRuntimeRefreshAdapter:
    """Lazy-delegating DPc adapter for P34b ``ModelRuntimeRefreshPort``."""

    def refresh_team_endpoint(self, agent: Any) -> bool:
        from custom_agents.endpoint_refresh import refresh_team_endpoint

        return refresh_team_endpoint(agent)


# Stable process-lifetime singletons so repeated wire_*_ports() calls pass the identical
# object to strict PortSlot.bind() (C10, C13).
_AUTHORITY_VERIFIER_ADAPTER = _AuthorityVerifierAdapter()
_ACCESS_CATALOG_ADAPTER = _AccessCatalogAdapter()
_INSTANCE_AGENT_CATALOG_ADAPTER = _InstanceAgentCatalogAdapter()
_INTERACTIVE_APPS_CATALOG_ADAPTER = _InteractiveAppsCatalogAdapter()
_TEAM_COMPOSITION_ADAPTER = _TeamCompositionAdapter()
_TEAM_IMPORT_GUARD_ADAPTER = _TeamImportGuardAdapter()
_TEAM_TRANSFER_BROKER_ADAPTER = _TeamTransferBrokerAdapter()
_MCP_RECORD_PATHS_ADAPTER = _McpRecordPathsAdapter()
_MCP_ACTIVE_CONNECTIONS_ADAPTER = _McpActiveConnectionsAdapter()
_MCP_RECORD_VALIDATION_ADAPTER = _McpRecordValidationAdapter()
_BROKER_CREDENTIAL_RESOLUTION_ADAPTER = _BrokerCredentialResolutionAdapter()
_INSTALLED_CLI_RUNNER_ADAPTER = _InstalledCliRunnerAdapter()
_CODE_SANDBOX_ADAPTER = _CodeSandboxAdapter()
_MODEL_RUNTIME_REFRESH_ADAPTER = _ModelRuntimeRefreshAdapter()

LOWER_STACK_PORT_SLOTS: tuple[PortSlot[Any], ...] = (
    AUTHORITY_VERIFIER_PORT,
    ACCESS_CATALOG_PORT,
    INSTANCE_AGENT_CATALOG_PORT,
    INTERACTIVE_APPS_CATALOG_PORT,
    TEAM_COMPOSITION_PORT,
    TEAM_IMPORT_GUARD_PORT,
    TEAM_TRANSFER_BROKER_PORT,
    MCP_RECORD_PATHS_PORT,
    MCP_ACTIVE_CONNECTIONS_PORT,
    MCP_RECORD_VALIDATION_PORT,
    BROKER_CREDENTIAL_RESOLUTION_PORT,
    INSTALLED_CLI_RUNNER_PORT,
    CODE_SANDBOX_PORT,
    MODEL_RUNTIME_REFRESH_PORT,
)


def wire_lower_stack_ports() -> None:
    """Bind all lower-stack consumer ports with stable singletons."""
    AUTHORITY_VERIFIER_PORT.bind(_AUTHORITY_VERIFIER_ADAPTER)
    ACCESS_CATALOG_PORT.bind(_ACCESS_CATALOG_ADAPTER)
    INSTANCE_AGENT_CATALOG_PORT.bind(_INSTANCE_AGENT_CATALOG_ADAPTER)
    INTERACTIVE_APPS_CATALOG_PORT.bind(_INTERACTIVE_APPS_CATALOG_ADAPTER)
    TEAM_COMPOSITION_PORT.bind(_TEAM_COMPOSITION_ADAPTER)
    TEAM_IMPORT_GUARD_PORT.bind(_TEAM_IMPORT_GUARD_ADAPTER)
    TEAM_TRANSFER_BROKER_PORT.bind(_TEAM_TRANSFER_BROKER_ADAPTER)
    MCP_RECORD_PATHS_PORT.bind(_MCP_RECORD_PATHS_ADAPTER)
    MCP_ACTIVE_CONNECTIONS_PORT.bind(_MCP_ACTIVE_CONNECTIONS_ADAPTER)
    MCP_RECORD_VALIDATION_PORT.bind(_MCP_RECORD_VALIDATION_ADAPTER)
    BROKER_CREDENTIAL_RESOLUTION_PORT.bind(_BROKER_CREDENTIAL_RESOLUTION_ADAPTER)
    INSTALLED_CLI_RUNNER_PORT.bind(_INSTALLED_CLI_RUNNER_ADAPTER)
    CODE_SANDBOX_PORT.bind(_CODE_SANDBOX_ADAPTER)
    MODEL_RUNTIME_REFRESH_PORT.bind(_MODEL_RUNTIME_REFRESH_ADAPTER)
