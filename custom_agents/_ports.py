"""Consumer-layer fail-closed PortSlots owned by ``custom_agents`` (DP9c)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.agent_tools_runtime import (
    DefaultToolsCatalogPort,
    ExecutionControlServiceFactoryPort,
    ExecutionLanesRuntimePort,
    FilteredToolResultContextPort,
    McpServerLoaderPort,
    SentFilesPort,
    SkillCatalogRuntimePort,
    ToolSetupRunPort,
)
from ua_kernel.ports.conversation import (
    ConversationAttachmentsPort,
    ConversationFinalizePort,
    HistoryCleanupPort,
)
from ua_kernel.ports.credentials import BrokerCredentialMetadataPort
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.folder_sandbox import FolderPolicyPort, SandboxWorkspaceIOPort
from ua_kernel.ports.gateway_attachments import GatewayAttachmentReaderPort
from ua_kernel.ports.model_runtime import ModelRuntimeRefreshPort
from ua_kernel.ports.observation import (
    ContextDumpMaintenancePort,
    RuntimeTracingPort,
    TeamViewReaderFactoryPort,
    TurnCallbackFactoryPort,
)
from ua_kernel.ports.protocol1_hooks import (
    Protocol1AccessDecisionPort,
    Protocol1RecoveryHooksPort,
    Protocol1TaskSteeringPort,
    Protocol1TaskStopPort,
    Protocol1ToolSetupExpiryPort,
    Protocol1WorkHooksPort,
)
from ua_kernel.ports.skill_repository import SkillRepositoryPort
from ua_kernel.ports.team_transfer import TeamImportReviewCleanupPort
from ua_kernel.ports.tool_catalog import KnowledgeToolProviderPort, ToolCatalogPort
from ua_kernel.ports.tool_stop import ToolStopPort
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

TOOL_STOP_PORT: PortSlot[ToolStopPort] = PortSlot(
    "custom_agents.tool_stop",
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

FOLDER_POLICY_PORT: PortSlot[FolderPolicyPort] = PortSlot(
    "custom_agents.folder_policy",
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

SANDBOX_WORKSPACE_IO_PORT: PortSlot[SandboxWorkspaceIOPort] = PortSlot(
    "custom_agents.sandbox_workspace_io",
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

TOOL_CATALOG_PORT: PortSlot[ToolCatalogPort] = PortSlot(
    "custom_agents.tool_catalog",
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

KNOWLEDGE_TOOL_PROVIDER_PORT: PortSlot[KnowledgeToolProviderPort] = PortSlot(
    "custom_agents.knowledge_tool_provider",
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

GATEWAY_ATTACHMENT_READER_PORT: PortSlot[GatewayAttachmentReaderPort] = PortSlot(
    "custom_agents.gateway_attachment_reader",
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

TEAM_IMPORT_REVIEW_CLEANUP_PORT: PortSlot[TeamImportReviewCleanupPort] = PortSlot(
    "custom_agents.team_import_review_cleanup",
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

PROTOCOL1_TASK_STOP_PORT: PortSlot[Protocol1TaskStopPort] = PortSlot(
    "custom_agents.protocol1_task_stop",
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

PROTOCOL1_ACCESS_DECISION_PORT: PortSlot[Protocol1AccessDecisionPort] = PortSlot(
    "custom_agents.protocol1_access_decision",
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

PROTOCOL1_TASK_STEERING_PORT: PortSlot[Protocol1TaskSteeringPort] = PortSlot(
    "custom_agents.protocol1_task_steering",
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

PROTOCOL1_TOOL_SETUP_EXPIRY_PORT: PortSlot[Protocol1ToolSetupExpiryPort] = PortSlot(
    "custom_agents.protocol1_tool_setup_expiry",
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

PROTOCOL1_WORK_HOOKS_PORT: PortSlot[Protocol1WorkHooksPort] = PortSlot(
    "custom_agents.protocol1_work_hooks",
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

PROTOCOL1_RECOVERY_HOOKS_PORT: PortSlot[Protocol1RecoveryHooksPort] = PortSlot(
    "custom_agents.protocol1_recovery_hooks",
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

BROKER_CREDENTIAL_METADATA_PORT: PortSlot[BrokerCredentialMetadataPort] = PortSlot(
    "custom_agents.broker_credential_metadata",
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

RUNTIME_TRACING_PORT: PortSlot[RuntimeTracingPort] = PortSlot(
    "custom_agents.runtime_tracing",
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

CONTEXT_DUMP_MAINTENANCE_PORT: PortSlot[ContextDumpMaintenancePort] = PortSlot(
    "custom_agents.context_dump_maintenance",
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

TURN_CALLBACK_FACTORY_PORT: PortSlot[TurnCallbackFactoryPort] = PortSlot(
    "custom_agents.turn_callback_factory",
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

TEAM_VIEW_READER_FACTORY_PORT: PortSlot[TeamViewReaderFactoryPort] = PortSlot(
    "custom_agents.team_view_reader_factory",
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

CONVERSATION_ATTACHMENTS_PORT: PortSlot[ConversationAttachmentsPort] = PortSlot(
    "custom_agents.conversation_attachments",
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

CONVERSATION_FINALIZE_PORT: PortSlot[ConversationFinalizePort] = PortSlot(
    "custom_agents.conversation_finalize",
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

HISTORY_CLEANUP_PORT: PortSlot[HistoryCleanupPort] = PortSlot(
    "custom_agents.history_cleanup",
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

DEFAULT_TOOLS_CATALOG_PORT: PortSlot[DefaultToolsCatalogPort] = PortSlot(
    "custom_agents.default_tools_catalog",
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

SKILL_REPOSITORY_PORT: PortSlot[SkillRepositoryPort] = PortSlot(
    "custom_agents.skill_repository",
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

EXECUTION_LANES_RUNTIME_PORT: PortSlot[ExecutionLanesRuntimePort] = PortSlot(
    "custom_agents.execution_lanes_runtime",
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

TOOL_SETUP_RUN_PORT: PortSlot[ToolSetupRunPort] = PortSlot(
    "custom_agents.tool_setup_run",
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

SKILL_CATALOG_RUNTIME_PORT: PortSlot[SkillCatalogRuntimePort] = PortSlot(
    "custom_agents.skill_catalog_runtime",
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

FILTERED_TOOL_RESULT_CONTEXT_PORT: PortSlot[FilteredToolResultContextPort] = PortSlot(
    "custom_agents.filtered_tool_result_context",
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

SENT_FILES_PORT: PortSlot[SentFilesPort] = PortSlot(
    "custom_agents.sent_files",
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

MCP_SERVER_LOADER_PORT: PortSlot[McpServerLoaderPort] = PortSlot(
    "custom_agents.mcp_server_loader",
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

EXECUTION_CONTROL_SERVICE_FACTORY_PORT: PortSlot[ExecutionControlServiceFactoryPort] = PortSlot(
    "custom_agents.execution_control_service_factory",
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
    "BROKER_CREDENTIAL_METADATA_PORT",
    "CONTEXT_DUMP_MAINTENANCE_PORT",
    "CONVERSATION_ATTACHMENTS_PORT",
    "CONVERSATION_FINALIZE_PORT",
    "DEFAULT_TOOLS_CATALOG_PORT",
    "EXECUTION_CONTROL_SERVICE_FACTORY_PORT",
    "EXECUTION_LANES_RUNTIME_PORT",
    "FILTERED_TOOL_RESULT_CONTEXT_PORT",
    "FOLDER_POLICY_PORT",
    "GATEWAY_ATTACHMENT_READER_PORT",
    "HISTORY_CLEANUP_PORT",
    "KNOWLEDGE_TOOL_PROVIDER_PORT",
    "MCP_SERVER_LOADER_PORT",
    "MODEL_RUNTIME_REFRESH_PORT",
    "PROTOCOL1_ACCESS_DECISION_PORT",
    "PROTOCOL1_RECOVERY_HOOKS_PORT",
    "PROTOCOL1_TASK_STEERING_PORT",
    "PROTOCOL1_TASK_STOP_PORT",
    "PROTOCOL1_TOOL_SETUP_EXPIRY_PORT",
    "PROTOCOL1_WORK_HOOKS_PORT",
    "RUNTIME_TRACING_PORT",
    "SANDBOX_WORKSPACE_IO_PORT",
    "SENT_FILES_PORT",
    "SKILL_CATALOG_RUNTIME_PORT",
    "SKILL_REPOSITORY_PORT",
    "TEAM_IMPORT_REVIEW_CLEANUP_PORT",
    "TEAM_VIEW_READER_FACTORY_PORT",
    "TOOL_CALL_SCOPE_PORT",
    "TOOL_CATALOG_PORT",
    "TOOL_SETUP_RUN_PORT",
    "TOOL_STOP_PORT",
    "TURN_CALLBACK_FACTORY_PORT",
    "TURN_CONTEXT_PORT",
    "WORKSPACE_SCOPE_PORT",
]
