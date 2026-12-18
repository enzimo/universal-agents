"""Consumer-layer fail-closed PortSlots owned by ``custom_agents`` (DP9c)."""

from __future__ import annotations

from custom_agents._agent_service_ports import (
    GeneratedAgentProvisioningPort,
    InternalImprovementSchedulePort,
    McpHostingAdminFactoryPort,
    ModelEndpointsQueryPort,
    ModelOverrideApplierPort,
    PersonModelBundlePort,
    ToolFunctionsCatalogPort,
    ToolTelemetryCapturePort,
    TurnLoopDispatchPort,
    VerifiedSenderAccessPort,
    WorkerLimitsQueryPort,
)
from custom_agents._coordination_ports import (
    AgentLivenessPort,
    AgentRequestsPort,
    CustodyLossPort,
    DelegatedWorkRuntimePort,
    DelegationProbePort,
    HeartbeatStorePort,
    PoolIntakeCooldownPort,
    Protocol1ControlWorkPort,
    Protocol1DelegationPort,
    Protocol1RoutingPort,
    Protocol1WorkPort,
    RuntimeRecoveryPort,
    SubtaskWatchdogRuntimePort,
    TaskCustodyPort,
    TaskResumeRuntimePort,
    TaskSteeringStatePort,
    WorkerMediationPort,
    WorkerPoolLimitsPort,
    WorkerSteeringHoldPort,
    WorkingRequestsPort,
    WorkLedgerFactoryPort,
)
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.agent_tools_runtime import (
    DefaultToolsCatalogPort,
    ExecutionLanesRuntimePort,
    McpServerLoaderPort,
    SentFilesPort,
    SkillCatalogRuntimePort,
    ToolSetupRunPort,
)
from ua_kernel.ports.conversation import (
    ConversationAttachmentsPort,
    ConversationFinalizePort,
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

TOOL_FUNCTIONS_CATALOG_PORT: PortSlot[ToolFunctionsCatalogPort] = PortSlot(
    "custom_agents.tool_functions_catalog",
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

VERIFIED_SENDER_ACCESS_PORT: PortSlot[VerifiedSenderAccessPort] = PortSlot(
    "custom_agents.verified_sender_access",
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

TOOL_TELEMETRY_CAPTURE_PORT: PortSlot[ToolTelemetryCapturePort] = PortSlot(
    "custom_agents.tool_telemetry_capture",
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

MCP_HOSTING_ADMIN_FACTORY_PORT: PortSlot[McpHostingAdminFactoryPort] = PortSlot(
    "custom_agents.mcp_hosting_admin_factory",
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

MODEL_ENDPOINTS_QUERY_PORT: PortSlot[ModelEndpointsQueryPort] = PortSlot(
    "custom_agents.model_endpoints_query",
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

PERSON_MODEL_BUNDLE_PORT: PortSlot[PersonModelBundlePort] = PortSlot(
    "custom_agents.person_model_bundle",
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

TURN_LOOP_DISPATCH_PORT: PortSlot[TurnLoopDispatchPort] = PortSlot(
    "custom_agents.turn_loop_dispatch",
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

GENERATED_AGENT_PROVISIONING_PORT: PortSlot[GeneratedAgentProvisioningPort] = PortSlot(
    "custom_agents.generated_agent_provisioning",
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

INTERNAL_IMPROVEMENT_SCHEDULE_PORT: PortSlot[InternalImprovementSchedulePort] = PortSlot(
    "custom_agents.internal_improvement_schedule",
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

MODEL_OVERRIDE_APPLIER_PORT: PortSlot[ModelOverrideApplierPort] = PortSlot(
    "custom_agents.model_override_applier",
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

WORKER_LIMITS_QUERY_PORT: PortSlot[WorkerLimitsQueryPort] = PortSlot(
    "custom_agents.worker_limits_query",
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

AGENT_REQUESTS_PORT: PortSlot[AgentRequestsPort] = PortSlot(
    "custom_agents.agent_requests",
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

PROTOCOL1_CONTROL_WORK_PORT: PortSlot[Protocol1ControlWorkPort] = PortSlot(
    "custom_agents.protocol1_control_work",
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

TASK_CUSTODY_PORT: PortSlot[TaskCustodyPort] = PortSlot(
    "custom_agents.task_custody",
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

WORKER_STEERING_HOLD_PORT: PortSlot[WorkerSteeringHoldPort] = PortSlot(
    "custom_agents.worker_steering_hold",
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

WORKER_POOL_LIMITS_PORT: PortSlot[WorkerPoolLimitsPort] = PortSlot(
    "custom_agents.worker_pool_limits",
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

POOL_INTAKE_COOLDOWN_PORT: PortSlot[PoolIntakeCooldownPort] = PortSlot(
    "custom_agents.pool_intake_cooldown",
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

WORK_LEDGER_FACTORY_PORT: PortSlot[WorkLedgerFactoryPort] = PortSlot(
    "custom_agents.work_ledger_factory",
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

DELEGATED_WORK_RUNTIME_PORT: PortSlot[DelegatedWorkRuntimePort] = PortSlot(
    "custom_agents.delegated_work_runtime",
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

PROTOCOL1_WORK_PORT: PortSlot[Protocol1WorkPort] = PortSlot(
    "custom_agents.protocol1_work",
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

TASK_STEERING_STATE_PORT: PortSlot[TaskSteeringStatePort] = PortSlot(
    "custom_agents.task_steering_state",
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

DELEGATION_PROBE_PORT: PortSlot[DelegationProbePort] = PortSlot(
    "custom_agents.delegation_probe",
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

HEARTBEAT_STORE_PORT: PortSlot[HeartbeatStorePort] = PortSlot(
    "custom_agents.heartbeat_store",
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

WORKER_MEDIATION_PORT: PortSlot[WorkerMediationPort] = PortSlot(
    "custom_agents.worker_mediation",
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

AGENT_LIVENESS_PORT: PortSlot[AgentLivenessPort] = PortSlot(
    "custom_agents.agent_liveness",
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

PROTOCOL1_DELEGATION_PORT: PortSlot[Protocol1DelegationPort] = PortSlot(
    "custom_agents.protocol1_delegation",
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

CUSTODY_LOSS_PORT: PortSlot[CustodyLossPort] = PortSlot(
    "custom_agents.custody_loss",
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

WORKING_REQUESTS_PORT: PortSlot[WorkingRequestsPort] = PortSlot(
    "custom_agents.working_requests",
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

PROTOCOL1_ROUTING_PORT: PortSlot[Protocol1RoutingPort] = PortSlot(
    "custom_agents.protocol1_routing",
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

SUBTASK_WATCHDOG_RUNTIME_PORT: PortSlot[SubtaskWatchdogRuntimePort] = PortSlot(
    "custom_agents.subtask_watchdog_runtime",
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

TASK_RESUME_RUNTIME_PORT: PortSlot[TaskResumeRuntimePort] = PortSlot(
    "custom_agents.task_resume_runtime",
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

RUNTIME_RECOVERY_PORT: PortSlot[RuntimeRecoveryPort] = PortSlot(
    "custom_agents.runtime_recovery",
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
    "AGENT_LIVENESS_PORT",
    "AGENT_REQUESTS_PORT",
    "BROKER_CREDENTIAL_METADATA_PORT",
    "CONTEXT_DUMP_MAINTENANCE_PORT",
    "CONVERSATION_ATTACHMENTS_PORT",
    "CONVERSATION_FINALIZE_PORT",
    "CUSTODY_LOSS_PORT",
    "DEFAULT_TOOLS_CATALOG_PORT",
    "DELEGATED_WORK_RUNTIME_PORT",
    "DELEGATION_PROBE_PORT",
    "EXECUTION_LANES_RUNTIME_PORT",
    "FOLDER_POLICY_PORT",
    "GATEWAY_ATTACHMENT_READER_PORT",
    "GENERATED_AGENT_PROVISIONING_PORT",
    "HEARTBEAT_STORE_PORT",
    "INTERNAL_IMPROVEMENT_SCHEDULE_PORT",
    "KNOWLEDGE_TOOL_PROVIDER_PORT",
    "MCP_HOSTING_ADMIN_FACTORY_PORT",
    "MCP_SERVER_LOADER_PORT",
    "MODEL_ENDPOINTS_QUERY_PORT",
    "MODEL_OVERRIDE_APPLIER_PORT",
    "MODEL_RUNTIME_REFRESH_PORT",
    "PERSON_MODEL_BUNDLE_PORT",
    "POOL_INTAKE_COOLDOWN_PORT",
    "PROTOCOL1_ACCESS_DECISION_PORT",
    "PROTOCOL1_CONTROL_WORK_PORT",
    "PROTOCOL1_DELEGATION_PORT",
    "PROTOCOL1_RECOVERY_HOOKS_PORT",
    "PROTOCOL1_ROUTING_PORT",
    "PROTOCOL1_TASK_STEERING_PORT",
    "PROTOCOL1_TASK_STOP_PORT",
    "PROTOCOL1_TOOL_SETUP_EXPIRY_PORT",
    "PROTOCOL1_WORK_HOOKS_PORT",
    "PROTOCOL1_WORK_PORT",
    "RUNTIME_RECOVERY_PORT",
    "RUNTIME_TRACING_PORT",
    "SANDBOX_WORKSPACE_IO_PORT",
    "SENT_FILES_PORT",
    "SKILL_CATALOG_RUNTIME_PORT",
    "SUBTASK_WATCHDOG_RUNTIME_PORT",
    "TASK_CUSTODY_PORT",
    "TASK_RESUME_RUNTIME_PORT",
    "TASK_STEERING_STATE_PORT",
    "TEAM_IMPORT_REVIEW_CLEANUP_PORT",
    "TEAM_VIEW_READER_FACTORY_PORT",
    "TOOL_CALL_SCOPE_PORT",
    "TOOL_CATALOG_PORT",
    "TOOL_FUNCTIONS_CATALOG_PORT",
    "TOOL_SETUP_RUN_PORT",
    "TOOL_STOP_PORT",
    "TOOL_TELEMETRY_CAPTURE_PORT",
    "TURN_CALLBACK_FACTORY_PORT",
    "TURN_CONTEXT_PORT",
    "TURN_LOOP_DISPATCH_PORT",
    "VERIFIED_SENDER_ACCESS_PORT",
    "WORKER_LIMITS_QUERY_PORT",
    "WORKER_MEDIATION_PORT",
    "WORKER_POOL_LIMITS_PORT",
    "WORKER_STEERING_HOLD_PORT",
    "WORKING_REQUESTS_PORT",
    "WORKSPACE_SCOPE_PORT",
    "WORK_LEDGER_FACTORY_PORT",
]
