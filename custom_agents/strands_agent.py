"""
Universal Strands-backed agent runtime.

This module provides the UniversalAgent class, which:
- Connects to the configured message broker for asynchronous message handling
- Uses Strands Agent for LLM reasoning and tool execution
- Preserves the structured message protocol from the original system
- Supports the hub-and-spoke multi-agent architecture
"""

from custom_agents.contract_drain_state import is_contract_draining
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.lease_loss_wind_down import is_winding_down
from custom_agents.task_queue_notifications import QueuePressureNotifications
from custom_agents.task_context_runtime import sign_memory_review
from custom_agents.delegated_work_runtime import send_rejection_claim
from custom_agents import task_steering_runtime
from runtime_hosting.blocking_io import BlockingIOLane
from runtime_hosting.agent_execution import MAIN_LANE, AgentExecutionLanes
from custom_agents.sdk.strands.turn_ports import (
    TurnRuntimeSettings,
    TurnRuntimeEffects,
    TurnTaskOperations,
)
from custom_agents.task_runtime_ports import RuntimeMailboxDispatch
import asyncio
import contextlib
import copy
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Annotated, Any, AsyncIterator, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import randomname
from default_values import (
    ACTIVITY_COLLECTOR_DEFAULTS,
    AGENT_DEFAULTS,
    CONVERSATION_COMPACTION_DEFAULTS,
    EMBEDDING_DEFAULTS,
    LLM_DEFAULTS,
    OTEL_DEFAULTS,
    TOOL_POLICY_DEFAULTS,
    TRANSPORT_DEFAULTS,
)
from custom_messages.contracts.runtime_v1 import (
    MEM_REVIEW_AGENT_TYPE,
    TEAM_ARCHITECT_AGENT_TYPE,
)
from custom_agents.deferred_message_runtime import (
    DeferredHandoff,
    DeferredInboxOwner,
    DeferredMessageInbox,
    pending_deferred_handoff,
)
from custom_agents.agent_team_runtime import LocalAgentTeamRuntime, unregister_local_worker
from custom_agents.custody_loss import install_custody_listeners
from custom_agents.liveness_observation import LivenessObservation, SELF_REFRESH_SECONDS
from custom_agents.agent_liveness import own_process_identity
from storage.runtime_custody import DeferredMessageClaim, RuntimeCustodyLost
from runtime_settings.repeated_call_guard_contract import DEFAULT_REPEATED_CALL_GUARD
from runtime_settings.runtime_paths import (
    agent_layout,
    fill_missing_instance_paths,
    infer_instance_root,
)
from custom_agents.model_runtime_profile import (
    RuntimeLLMProfile,
    runtime_llm_profile_from_agent,
)
from ua_kernel.model_request_options import (
    MODEL_CAPABILITY_FIELDS,
    MODEL_TUNING_FIELDS,
)
from env_secrets import get_env_with_file_fallback
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SkipValidation, TypeAdapter
from strands import Agent
from strands.agent.agent_result import AgentResult

from custom_agents.activity_client import (
    ActivityCollectorClient,
    ActivityCollectorClientSettings,
)
from config_loader import (
    load_persistent_llm_override,
    lookup_configured_model_capabilities,
    lookup_configured_model_request_constraints,
)
from custom_agents.person_model_runtime import (
    select_turn_model,
    turn_context_window,
    turn_settings_with_person_model,
)
from custom_agents.status_findings import agent_status_findings
from custom_agents.memory_review_runtime import (
    DISPATCHED_MEMORY_REVIEW_PLUGIN_IDS,
    enqueue_pre_compaction_review_job,
    memory_review_dispatch_conversation,
    memory_review_task_problem_statement,
)
from custom_agents.memory_plugins.manager import MemoryPluginManager
from runtime_settings.governance import MAX_RETENTION_DAYS
from runtime_settings.memory import MemoryConfig
from runtime_settings.timed_waits import TimedWaitLimits
from ua_kernel.agent_constants import MESSAGE_FILL_NAME
from custom_agents.agent_result_transformers import load_agent_result_transformer
from custom_agents.agent_state_store import AgentStateStore
from custom_agents.conversation_runtime import (
    background_compaction_scheduler_for_agent,
    build_conversation_prompt_context,
    cancel_agent_background_compactions,
    finalize_conversation_turn,
)
from custom_agents.system1_post_turn_tagger import cancel_agent_post_turn_tagger
from custom_agents.conversation_summary import (
    ConversationSummaryConfig,
    build_conversation_summary_generator,
)
from custom_agents.memory_review_store import MemoryReviewStore
from custom_agents.saved_output_retention import SavedOutputRetention
from custom_agents.manager_bootstrap_runtime import resume_manager_data_cleanups, run_manager_bootstrap
from custom_agents.sdk.strands.skills import (
    is_agent_skills_plugin,
    list_agent_skill_names,
    refresh_skills_plugin,
)
from custom_agents.skill_catalog_runtime import (
    SkillCatalogRuntimeState,
    repair_agent_skill_catalog,
)
from runtime_settings.message_routing import (
    build_outgoing_meta,
    construct_header,
    resolve_outgoing_routing,
)
from custom_agents.request_prompt_context import (
    build_request_conversation_context,
    build_request_time_context,
    effective_default_request_timezone,
    ensure_request_timezone,
)
from custom_agents.otel_runtime import configure_strands_otel, current_trace_context
from custom_agents.prompt_caching import (
    is_upkeep_agent_type,
    resolve_upkeep_reasoning_effort,
)
from custom_agents.runtime_model_switch import probe_strands_model
from access_catalog.tool_call_limits import (
    ToolCallLimitExceeded,
    collect_recent_strands_tool_transcript,
    compact_debug_preview as _compact_debug_preview,
    format_tool_count_summary,
)
from custom_agents.runtime_budget_policy import (
    friendly_budget_reason,
    max_user_guided_pauses_per_task,
    partial_tool_call_budget_multiplier,
    partial_tool_call_limit,
    provider_overload_pause_prompt,
    runtime_budget_policy_config,
    runtime_budget_policy_mode,
    runtime_budget_trigger_enabled,
    runtime_pause_prompt,
    runtime_pause_identity,
)
from custom_agents.worker_limit_handover import build_paused_subtask_answer
from custom_agents.runtime_recovery import (
    recover_runtime_after_restart,
)
from custom_agents.scheduled_runtime import (
    enqueue_fired_scheduled_task,
    scheduler_loop,
)
from custom_agents.control_runtime import (
    _interrupt_active_execution,
    resolve_control_target_task_info,
    send_control_status_response,
    stop_task_execution,
)
from custom_agents.conversation_compaction import (
    ConversationCompactionConfig,
    build_conversation_compactor,
)
from custom_agents.strands_model_factory import (
    StrandsModelFactoryConfig,
    build_strands_model,
    resolve_context_window_tokens,
)
from custom_agents.agent_host import (
    assign_partition_agent_id,
    attach_agent,
    wait_for_initial_identity_settlement,
    detach_agent,
    report_agent_state,
    report_restored_work,
)
from custom_agents.agent_requests import process_host
from custom_agents.conversation_store import ConversationStore
from storage.task_manager_ports import add_task_archive_callback
from custom_agents.context_engine import (
    ContextEngineAdapters,
    DefaultContextEngine,
    TurnFinalizationRequest,
    build_context_engine_plugins,
)
from custom_agents.access_runtime import authorization_enabled, verified_meta_person_id
from custom_agents.changed_records_context import build_changed_records_context_for_agent
from custom_agents.shared_work_context import (
    build_shared_work_context_for_agent,
    refresh_shared_work_count_cache,
)
from custom_agents.team_view_reader import team_view_digest_for_agent
from custom_agents.work_ledger_digest import (
    build_work_ledger_digest_for_agent as _build_work_ledger_digest_for_agent,
)
from custom_agents.context_engine.config import merge_context_engine_config
from custom_agents.context_engine.default import context_engine_kwargs_from_config
from custom_agents.context_engine.ambiguity_router import resolve_ambiguity_route_for_agent
from custom_agents.context_engine.live_efforts import build_ambient_live_efforts_for_agent
from custom_agents.stuck_schedules import not_running as schedule_not_running
from custom_agents.context_engine.thread_references import (
    build_thread_reference_cards_for_agent,
)
from custom_agents.context_debug_dump import (
    ContextDebugDumpPlugin,
    merge_context_debug_dump_config,
)
from custom_agents.filtered_tool_result_context import (
    merge_inner_loop_context_config,
)
from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader
from custom_agents import task_message_runtime
from custom_agents import tool_setup_runtime
from custom_agents.person_role_context import person_role_context
from custom_agents.pending_work_runtime import (
    close_pending_work,
    schedule_pending_work,
    start_owned_task,
)
from runtime_hosting.execution_lanes import lane_for_message
from custom_agents.execution_lanes_runtime import (
    ParallelLanes,
    continue_main_lane,
    lane_of,
    release_lane,
    start_parallel_lanes,
)
from custom_agents.objective_work_completion import prepare_objective_work_completion
from custom_agents.sdk.strands import turn as llm_turn_runtime
from custom_agents import model_failover_runtime
from custom_agents import delegation_runtime
from custom_agents import subtask_watchdog_runtime
from custom_agents import turn_action_outbox_runtime
from ua_kernel.turn_errors import TurnActionRecoveryScheduled
from ua_kernel.turn_errors import TurnActionRefused
from custom_agents.turn_failure_runtime import fail_task_after_turn_error
from ua_kernel.task_wait_limit import MAX_WAITS_PER_TASK
from custom_agents.task_steering_runtime import (
    resume_interrupted_task_turn,
)
from custom_agents.provider_limits import handle_delegated_provider_limit
from custom_agents.scheduled_runtime import PROVIDER_COOLDOWN_RETRY_MARKER
from custom_transport.nats_adapter import NatsTransportAdapter
from custom_transport.unexpected_close import UnexpectedCloseHandler
from custom_agents.task_runtime_coordinator import TaskRuntimeCoordinator
from ua_kernel.task_errors import RuntimeBatchInterrupted
from ua_kernel.ports.agent_state import ScheduleStoreHandle
from custom_agents.schedule_store import ScheduleStore, schedule_claim_scope_for_agent
from custom_agents.structured_llm_messages import (
    TurnAction,
)
from custom_agents.task_manager import TaskInfo, TaskManager
from storage.task_records import task_answer_text
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from custom_messages.contracts.control_v1 import (
    AgentCreationRequest,
    AgentStatus,
    AgentStatusMap,
    ControlInstruction,
)
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SignupAutomationRequest,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.contracts.envelope_v1 import (
    CommsMessage,
    ContentType,
    MessageEnvelope,
)
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.runtime_snapshot_v3 import TURN_ACTION_DONE_STATUSES
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import (
    AfterActionReport,
    Task,
    TaskAnswer,
    TaskHistoryEntry,
    TaskQuery,
)
from custom_messages.enums import (
    ControlType,
    MessageMetaType,
    PlanActionStatus,
    PlanActionType,
    ProgressState,
    RequesterType,
    RoutingType,
    ScheduleManagementClass,
    TaskActivityStage,
    TaskActivityType,
    TaskHistoryImportance,
    TaskHistorySource,
    TaskHistoryType,
    TaskQueryDecision,
    TaskQueryReason,
    SystemScheduleKind,
    RecoverablePauseTrigger,
)
from custom_messages.system_schedules import (
    AFTER_ACTION_REPORT_REVIEW_SCHEDULE_NAME_PREFIX,
    MEMORY_REVIEW_DELIVERY_MODE,
    PROVIDER_OVERLOAD_RETRY_SCHEDULE_NAME_PREFIX,
)
from custom_messages.contracts.delegated_work_v1 import DelegatedTaskClaimedV1
from custom_agents._ports import TOOL_CATALOG_PORT, TURN_CONTEXT_PORT
from ua_kernel.ports.tool_catalog import TeamCommsHandle
from custom_agents.strands_parts import StrandsParts, task_strands_messages, turn_strands_agent
from custom_agents.tool_loading import LoadedTools
from custom_agents.strands_agent_builder import build_strands_parts
from custom_agents.turn_registry import (
    end_turn,
    pin_turn_strands,
    running_turn_task_ids,
    start_turn,
)
from custom_agents.artifact_references import (
    reconcile_durable_stale_artifact_references,
    release_task_artifacts,
)
from storage.artifact_repository import create_artifact_repository
from custom_agents.dream_consolidation_runtime import make_post_compaction_dream_hook
from custom_agents.dream_recall_ranker import DreamRecallRanker
from runtime_settings.memory_config import dream_consolidation_enabled
from storage.dream_topic_repository import create_dream_topic_repository
from storage.pinned_memory_repository import create_pinned_memory_repository
from storage.knowledge_repository import create_knowledge_repository
from runtime_settings.knowledge import KnowledgeSettings, knowledge_settings
from id_generation import new_id

# Configure logging
logging.basicConfig(level=logging.INFO)


DEFAULT_TEAM_ID = AGENT_DEFAULTS.no_team_id.value
_TURN_ACTION_ADAPTER = TypeAdapter(TurnAction)
MARKDOWN_FENCE_PATTERN = re.compile(r"(?<!\\)```")
MARKDOWN_INLINE_CODE_PATTERN = re.compile(r"(?<!\\)`")
MARKDOWN_BOLD_PATTERN = re.compile(r"(?<!\\)\*\*")
MARKDOWN_SINGLE_STAR_PATTERN = re.compile(r"(?<!\\)\*")
MARKDOWN_BULLET_PATTERN = re.compile(r"(?m)^\s*\*\s+")
_UNSET = object()


def _optional_int_from_env(name: str) -> Optional[int]:
    raw_value = get_env_with_file_fallback(name)
    if raw_value in (None, ""):
        return None
    return int(raw_value)


def _has_unbalanced_markdown_delimiter(text: str) -> bool:
    if len(MARKDOWN_FENCE_PATTERN.findall(text)) % 2:
        return True

    without_fences = MARKDOWN_FENCE_PATTERN.sub("", text)
    if len(MARKDOWN_BOLD_PATTERN.findall(without_fences)) % 2:
        return True

    without_bold = MARKDOWN_BOLD_PATTERN.sub("", without_fences)
    without_bullets = MARKDOWN_BULLET_PATTERN.sub("", without_bold)
    stripped_without_bullets = without_bullets.strip()
    single_star_count = len(MARKDOWN_SINGLE_STAR_PATTERN.findall(without_bullets))
    if single_star_count % 2 and (
        stripped_without_bullets.startswith("*")
        or stripped_without_bullets.endswith("*")
    ):
        return True

    return len(MARKDOWN_INLINE_CODE_PATTERN.findall(without_fences)) % 2 == 1


def _terminal_answer_quality_error(
    answer: Union[TaskAnswer, str, None],
) -> Optional[str]:
    text = task_answer_text(answer)
    stripped = text.strip()
    if not stripped:
        return "answer is empty"
    if not any(character.isalnum() for character in stripped):
        return "answer contains only markdown or punctuation"
    if _has_unbalanced_markdown_delimiter(stripped):
        return "answer contains dangling markdown delimiters"
    return None



def _local_named_agent_types(
    runtime: LocalAgentTeamRuntime | None,
    current_named_agent_type: str | None,
) -> tuple[str, ...]:
    """Return configured local types, or the safe direct-construction subset."""
    if runtime is not None:
        return runtime.agent_types()
    return tuple(
        dict.fromkeys(
            named_type
            for named_type in (current_named_agent_type, TEAM_ARCHITECT_AGENT_TYPE)
            if named_type
        )
    )


async def _stop_local_team_members(agent: Any) -> None:
    """The team lead stops the workers it runs as threads before it leaves."""

    if agent.is_team_lead and agent.team_id and agent.protocol1.local_team_runtime is not None:
        await asyncio.to_thread(
            agent.protocol1.local_team_runtime.shutdown_agents,
            agent.team_id,
            agent.id,
            5.0,
        )


class UniversalAgent(BaseModel):
    """An agent that handles broker-delivered messages using the Strands SDK.

    This agent uses a task manager to handle assigned tasks. It can process a single
    top-level task at a time (received from the messaging queue), but this task
    might involve a chain of internal sub-tasks. Manager agents, for instance,
    can generate multiple sub-tasks that are dispatched to other agents for handling.

    This agent uses composition to wrap a Strands Agent internally, providing
    the LLM reasoning and tool execution capabilities while maintaining the
    structured message-handling runtime.
    """

    # Agent identification
    id: str = Field(
        default_factory=lambda: new_id("agent_id"),
        description="Unique agent identifier used for NATS routing",
    )
    name: str = Field(
        default_factory=lambda: f"{randomname.get_name()}",
        description="Name of the agent (default is a random adjective-noun combination)",
    )
    named_agent_type: Optional[str] = Field(
        default=None,
        description="Named type of the agent. Will be used during instantiation requests to look up and set agent's parameters (e.g. role, backstory, tools). Not unique - e.g: CodeWritingAgent",
    )

    # Agent configuration
    system_prompt: str = Field(
        default="",
        description="Combined system prompt including role, goal, and backstory",
    )
    role: str = Field(default="", description="Agent's role description")
    goal: str = Field(default="", description="Agent's goal/objective")
    backstory: str = Field(default="", description="Agent's backstory/context")

    # Team configuration
    team_id: Optional[str] = Field(
        default=DEFAULT_TEAM_ID,
        description="The team ID to which this agent belongs (NO_TEAM is the default)",
    )
    is_team_lead: bool = Field(
        default=False, description="Whether this agent is the team leader"
    )
    access_role: str = Field(
        default="worker",
        description="'system' for built-in maintenance agents (fixed duties, work with no person); otherwise 'worker'",
    )

    # Transport configuration
    transport_type: str = Field(
        default=TRANSPORT_DEFAULTS.type.value,
        description="Messaging transport backend. NATS/JetStream is the only supported runtime transport.",
    )
    nats_url: str = Field(default=TRANSPORT_DEFAULTS.nats_url.value)
    nats_servers: List[str] = Field(
        default_factory=lambda: list(TRANSPORT_DEFAULTS.nats_servers.value)
    )
    nats_name: Optional[str] = Field(default=TRANSPORT_DEFAULTS.nats_name.value)
    nats_jetstream_enabled: bool = Field(
        default=TRANSPORT_DEFAULTS.jetstream_enabled.value
    )
    nats_subject_prefix: str = Field(default=TRANSPORT_DEFAULTS.subject_prefix.value)
    nats_storage: str = Field(default=TRANSPORT_DEFAULTS.storage.value)
    nats_replicas: int = Field(default=TRANSPORT_DEFAULTS.replicas.value)
    nats_ack_wait_seconds: float = Field(
        default=TRANSPORT_DEFAULTS.ack_wait_seconds.value
    )
    nats_max_deliver: int = Field(default=TRANSPORT_DEFAULTS.max_deliver.value)
    nats_duplicate_window_seconds: float = Field(
        default=TRANSPORT_DEFAULTS.duplicate_window_seconds.value
    )
    nats_work_max_age_seconds: Optional[float] = Field(
        default=TRANSPORT_DEFAULTS.work_max_age_seconds.value
    )
    nats_process_consumer_inactive_threshold_seconds: float = Field(
        default=TRANSPORT_DEFAULTS.process_consumer_inactive_threshold_seconds.value,
        gt=0,
    )
    nats_tls: Dict[str, Any] = Field(default_factory=dict)

    # Queue mappings
    named_agent_type_queue_map: Dict[str, str] = Field(
        default_factory=dict,
        description="Map of durable worker routes used when a task targets an agent type instead of a specific agent instance.",
    )
    user_queue_postfix: str = Field(default=AGENT_DEFAULTS.user_queue_postfix.value)
    user_name_postfix: str = Field(default=AGENT_DEFAULTS.user_name_postfix.value)
    user_input_queue_name: Optional[str] = Field(default=None)
    default_request_timezone: Optional[str] = Field(
        default_factory=lambda: os.getenv("DEFAULT_REQUEST_TIMEZONE"),
        description="Optional IANA timezone used for top-level requests that omit request_timezone.",
    )

    # Communication utilities
    team_comms: Annotated[TeamCommsHandle, SkipValidation] = Field(
        default_factory=lambda: TOOL_CATALOG_PORT.require().create_team_comms(),
        description="Team communications object",
    )

    # Agent state management
    paused: bool = Field(
        default=AGENT_DEFAULTS.paused.value,
        description="To handle pausing and resuming the agent",
    )

    # Agent tracking
    known_agents: AgentStatusMap = Field(
        default_factory=AgentStatusMap,
        description="Stores status of other known agents by ID",
    )

    # Task management - use standard Python logger, not AgentLogger which lacks .info()/.warning()/.error() methods
    task_manager: TaskManager = Field(
        default_factory=lambda: TaskManager(logger=logging.getLogger("TaskManager"))
    )

    # Tools configuration - list of @tool decorated functions or tool specs
    tools: List[Any] = Field(
        default_factory=list, description="List of tools available to this agent"
    )
    tool_filter: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "The operator's tool settings (tool_allowlist, tool_blocklist, "
            "skill_installation_enabled), applied again to tools added from grants (custom_agents.tool_sync)."
        ),
    )
    plugins: List[Any] = Field(
        default_factory=list,
        description="List of Strands plugins available to this agent",
    )
    skills_dir: Optional[str] = Field(
        default=None,
        description="Filesystem path passed to the Strands AgentSkills plugin",
    )
    skill_installation_config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Operator-owned quarantine, SkillSpector, and reviewed skill-installation settings.",
    )
    instance_root: Optional[str] = Field(
        default=None,
        description=(
            "Instance root. Control files, databases, runtime records and the agents' "
            "workspaces/ area are derived from it (ua_kernel.instance_layout)."
        ),
    )
    workspace_dir: Optional[str] = Field(
        default=None,
        description=(
            "The agents' area, <instance_root>/workspaces. Each task works in its "
            "person's folder there plus the shared team/ and agents/ folders."
        ),
    )
    instance_config_path: Optional[str] = Field(
        default=None,
        description="Optional onboarded instance_config.yaml path used for structured per-turn context.",
    )
    bootstrap_config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Configuration-only values consumed by manager-owned bootstrap migrations.",
    )
    authorization_config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Operator-owned authorization settings (``authorization`` in config); read by access_runtime.",
    )
    scratch_retention_days: int = Field(
        default=TOOL_POLICY_DEFAULTS.scratch_retention_days.value,
        ge=0,
        description=(
            "``tool_policy.scratch_retention_days``: the manager deletes older files from scratch/ folders "
            "when the internal-improvement maintenance schedule fires (storage.scratch_retention); 0 keeps them."
        ),
    )
    output_retention_days: int = Field(
        default=TOOL_POLICY_DEFAULTS.output_retention_days.value,
        ge=0,
        le=MAX_RETENTION_DAYS,
        description=(
            "``tool_policy.output_retention_days``: the manager deletes saved tool outputs written longer ago "
            "when the internal-improvement maintenance schedule fires, and the tools that read them say an "
            "output was deleted under this period (custom_agents.saved_output_retention); 0 keeps them."
        ),
    )
    row_retention: Dict[str, int] = Field(
        default_factory=dict,
        description=(
            "``retention`` settings (quiet_scheduled_runs_days, audit_history_days, "
            "activity_events_days, execution_records_days); 0 keeps a group forever."
        ),
    )
    llm_override_path: Optional[str] = Field(
        default=None,
        description="Optional explicit path to the persistent LLM override YAML file.",
    )
    team_templates_path: Optional[str] = Field(
        default=None,
        description="Optional explicit path to the workspace-backed team templates YAML file.",
    )
    team_composition_path: Optional[str] = Field(
        default=None,
        description="Optional explicit path to the workspace-backed team composition YAML file.",
    )
    mcp_config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Operator-owned MCP transport, network, reconciliation, and hosting settings.",
    )
    mcp_configured_connection_ids: List[str] = Field(
        default_factory=list,
        description=(
            "Records of the operator's configured MCP servers this agent's configuration lists; with "
            "authorization off it loads the active ones (custom_agents.providers.mcp_connections)."
        ),
    )
    additional_skill_directories: List[str] = Field(
        default_factory=list,
        description="Additional skill directories attached to the Strands AgentSkills plugin",
    )
    skill_exclusions: List[str] = Field(
        default_factory=list,
        description="Skill names hidden from the AgentSkills available-skills menu",
    )
    prompt_skill_description_limit: int = Field(
        default=AGENT_DEFAULTS.prompt_skill_description_limit.value,
        ge=1,
        description="Maximum deduplicated skill descriptions shown in the prompt menu; all skills remain activatable",
    )
    memory_config: MemoryConfig = Field(
        default_factory=lambda: dict(AGENT_DEFAULTS.memory.value),
        description="Memory plugin manager, pinned memory, and domain memory configuration.",
    )
    knowledge_config: Dict[str, Any] = Field(
        default_factory=lambda: KnowledgeSettings().model_dump(),
        description="Knowledge base limits and blocked patterns (runtime_settings.knowledge, agent.knowledge).",
    )
    schedule_workers: Dict[str, Any] = Field(default_factory=lambda: dict(AGENT_DEFAULTS.schedule_workers.value))
    worker_pools: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.worker_pools.value),
        description="Worker pool sizes, scaling, reviews and progress notes (runtime_settings.worker_pools).",
    )
    schedule_maintenance: Dict[str, Any] = Field(
        default_factory=lambda: dict(AGENT_DEFAULTS.schedule_maintenance.value),
        description="Recurring internal maintenance schedule settings.",
    )
    embedding_provider: str = Field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_PROVIDER", EMBEDDING_DEFAULTS.provider.value
        ),
        description="Embedding provider for graph ingestion/retrieval. Supported: local, openai_compatible.",
    )
    embedding_model_id: Optional[str] = Field(
        default_factory=lambda: (
            os.getenv("EMBEDDING_MODEL_ID", EMBEDDING_DEFAULTS.model_id.value or "")
            or None
        ),
        description="Embedding model identifier used when the provider is service-backed.",
    )
    embedding_api_base: Optional[str] = Field(
        default_factory=lambda: (
            os.getenv("EMBEDDING_API_BASE", EMBEDDING_DEFAULTS.api_base.value or "")
            or None
        ),
        description="Base URL for the embedding service when using a service-backed provider.",
    )
    embedding_dimensions: Optional[int] = Field(
        default_factory=lambda: _optional_int_from_env("EMBEDDING_DIMENSIONS"),
        description="Optional target embedding dimensions. Local embeddings default to 48 when unset; service-backed requests only send a dimensions hint when configured.",
    )
    embedding_timeout_seconds: float = Field(
        default_factory=lambda: float(
            os.getenv(
                "EMBEDDING_TIMEOUT_SECONDS",
                str(EMBEDDING_DEFAULTS.timeout_seconds.value),
            )
        ),
        description="HTTP timeout in seconds for embedding service requests.",
    )
    embedding_organization: Optional[str] = Field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_ORGANIZATION", EMBEDDING_DEFAULTS.organization.value
        ),
        description="Optional organization header for compatible embedding services.",
    )
    embedding_extra_headers: Dict[str, str] = Field(
        default_factory=lambda: copy.deepcopy(EMBEDDING_DEFAULTS.extra_headers.value),
        description="Optional extra HTTP headers sent to the embedding service.",
    )

    # LLM configuration
    model_id: str = Field(
        default=LLM_DEFAULTS.model_id.value, description="Model identifier for the LLM"
    )
    model_provider: str = Field(
        default=LLM_DEFAULTS.provider.value,
        description=(
            "LLM provider: 'openai', 'openai-codex', 'xai', 'xai-oauth', "
            "'gemini', 'bedrock', 'anthropic', or 'litellm'"
        ),
    )
    temperature: float = Field(
        default=LLM_DEFAULTS.temperature.value, description="LLM temperature setting"
    )
    reasoning_effort: Optional[str] = Field(
        default=LLM_DEFAULTS.reasoning_effort.value,
        description="Optional reasoning-effort hint translated to the selected provider transport.",
    )
    reasoning_summary: Optional[str] = Field(
        default=LLM_DEFAULTS.reasoning_summary.value,
        description="Optional OpenAI Responses reasoning summary: auto, concise, or detailed.",
    )
    max_output_tokens: Optional[int] = Field(
        default=LLM_DEFAULTS.max_output_tokens.value,
        description="Optional maximum generated tokens for model calls when supported by the provider adapter.",
    )
    stream: Optional[bool] = Field(
        default=LLM_DEFAULTS.stream.value,
        description=(
            "Optional streaming override for the LiteLLM provider adapter. "
            "None keeps the adapter default."
        ),
    )
    litellm_api_mode: str = Field(
        default=LLM_DEFAULTS.litellm_api_mode.value,
        description="LiteLLM proxy transport: chat_completions or responses.",
    )
    request_timeout_seconds: Optional[float] = Field(
        default=LLM_DEFAULTS.request_timeout_seconds.value,
        description=LLM_DEFAULTS.request_timeout_seconds.description,
        gt=0,
    )
    stream_idle_timeout_seconds: float = Field(
        default=LLM_DEFAULTS.stream_idle_timeout_seconds.value,
        description=LLM_DEFAULTS.stream_idle_timeout_seconds.description,
        gt=0,
    )
    model_call_timeout_seconds: float = Field(
        default=LLM_DEFAULTS.model_call_timeout_seconds.value,
        description=LLM_DEFAULTS.model_call_timeout_seconds.description,
        gt=0,
    )
    supports_image_input: Optional[bool] = Field(
        default=LLM_DEFAULTS.supports_image_input.value,
        description="Whether the active provider/model accepts image inputs. None means unknown.",
    )
    supports_audio_input: Optional[bool] = Field(
        default=LLM_DEFAULTS.supports_audio_input.value,
        description="Whether the active provider/model accepts audio inputs. None means unknown.",
    )
    supports_file_input: Optional[bool] = Field(
        default=LLM_DEFAULTS.supports_file_input.value,
        description="Whether the active provider/model accepts native file/document inputs. None means unknown.",
    )
    model_capabilities: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(LLM_DEFAULTS.model_capabilities.value),
        description="Provider/model-specific input capability facts keyed by provider and model id.",
    )
    default_tools: Tuple[str, ...] = Field(
        default=(),
        description=(
            "Catalog tool ids the agent's definition names; they grant nothing, and groups that load on "
            "request stay shown for it when named here (custom_agents.tool_loading)."
        ),
    )
    reasoning_trace_retention_messages: Optional[int] = Field(
        default=LLM_DEFAULTS.reasoning_trace_retention_messages.value,
        description=(
            "Number of later Strands messages to keep full provider reasoning traces for tool-call "
            "continuation. None disables pruning."
        ),
    )
    prompt_caching: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(LLM_DEFAULTS.prompt_caching.value),
        description=LLM_DEFAULTS.prompt_caching.description,
    )
    system1: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(LLM_DEFAULTS.system1.value),
        description=LLM_DEFAULTS.system1.description,
    )
    timed_wait_limits: TimedWaitLimits = Field(
        default_factory=TimedWaitLimits,
        description=(
            "How long one task may pause itself in total with wait and long_wait "
            "(agent.max_wait_minutes_without_approval and agent.max_wait_minutes_with_approval)."
        ),
    )
    subtask_timeout_seconds: Optional[float] = Field(
        default=AGENT_DEFAULTS.subtask_timeout_seconds.value,
        description="Maximum time a delegated subtask may wait for a terminal reply before it is failed locally.",
    )
    subtask_watchdog_interval_seconds: float = Field(
        default=AGENT_DEFAULTS.subtask_watchdog_interval_seconds.value,
        description="Polling interval for overdue delegated-subtask recovery.",
    )
    subtask_status_probe_timeout_seconds: float = Field(
        default=AGENT_DEFAULTS.subtask_status_probe_timeout_seconds.value,
        description="Seconds to wait for a protocol 1 task.probe response before failing an overdue subtask.",
    )
    unreachable_overdue_seconds: int = Field(
        default=AGENT_DEFAULTS.unreachable_overdue_seconds.value,
        description=(
            "Seconds a delegated subtask holder may remain unreachable (without an explicit task "
            "deadline) before its stand-in is marked overdue; capped at 7 days (Decision 45 / 63)."
        ),
    )
    checkpoint_interval_seconds: int = Field(
        default=AGENT_DEFAULTS.checkpoint_interval_seconds.value,
        description=(
            "Maximum seconds between periodic task.progress checkpoints on held tasks "
            "(5 to 300 seconds; Decision 63)."
        ),
    )
    cutoff_deadline_action: str = Field(
        default=AGENT_DEFAULTS.cutoff_deadline_action.value,
        description=(
            "Default action when a held task passes its deadline while cut off: "
            "partial_result, continue, or stop."
        ),
    )
    restart_executing_task_grace_seconds: Optional[float] = Field(
        default=AGENT_DEFAULTS.restart_executing_task_grace_seconds.value,
        description=(
            "Maximum age for an executing runtime snapshot to be retried after restart. "
            "Older in-flight executions are failed during recovery to avoid infinite restart loops. "
            "Set null or <=0 to always retry interrupted executions."
        ),
    )
    same_role_runtime_takeover_enabled: bool = Field(
        default=AGENT_DEFAULTS.same_role_runtime_takeover_enabled.value,
        description=(
            "Allow this agent to claim persisted active/deferred runtime state owned by another "
            "agent ID with the same team_id and named_agent_type. Enabled by default as the "
            "allowed shared-state exception for restart/failover recovery."
        ),
    )
    max_tool_calls_per_task: Optional[int] = Field(
        default=AGENT_DEFAULTS.max_tool_calls_per_task.value,
        description=(
            "Maximum cumulative tool calls across one local task-processing invocation; the "
            "counter does not reset on each model turn. "
            "When exceeded, the runtime records a summary and fails the task to avoid infinite tool loops. "
            "Set null or <=0 to disable the limit."
        ),
    )
    repeated_call_guard: str = Field(
        default=DEFAULT_REPEATED_CALL_GUARD,
        description=(
            "Mode for the repeated identical tool-call guard: 'observe' (default, count and log only), "
            "'enforce' (warn on 3rd identical call, refuse 4th+), or 'off'."
        ),
    )
    max_tool_result_tokens_per_call: Optional[int] = Field(
        default=AGENT_DEFAULTS.max_tool_result_tokens_per_call.value,
        description=(
            "Maximum estimated tokens allowed in one tool result before it is replaced with a compact warning. "
            "Set null or <=0 to disable the per-call limit."
        ),
    )
    runtime_budget_policy: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(
            AGENT_DEFAULTS.runtime_budget_policy.value
        ),
        description="Recoverable runtime budget policy for hard-stop or user-guided pause behavior.",
    )
    turn_action_outbox: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.turn_action_outbox.value),
        description="Runtime action outbox retry and recovery policy.",
    )
    runtime_coordinator: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.runtime_coordinator.value),
        description="Runtime coordinator policy for task-tree leases, mailbox deferral, and state projection.",
    )
    mid_turn_steering: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.mid_turn_steering.value),
        description="Runtime policy for Strands mid-turn interrupts and proactive requester steering.",
    )
    inner_loop_context: Dict[str, Any] = Field(
        default_factory=lambda: merge_inner_loop_context_config(
            AGENT_DEFAULTS.inner_loop_context.value
        ),
        description="Inner-loop Strands transcript filtering and token-budget settings.",
    )
    context_engine: Dict[str, Any] = Field(
        default_factory=lambda: merge_context_engine_config(
            AGENT_DEFAULTS.context_engine.value
        ),
        description="Outer-loop context assembly, budget enforcement, and conversation-thread rendering settings.",
    )
    debug: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.debug.value),
        description="Opt-in debugging artifacts for model-visible context and observable runtime traces.",
    )
    structured_output_failure_threshold: Optional[int] = Field(
        default=AGENT_DEFAULTS.structured_output_failure_threshold.value,
        description=(
            "Consecutive failed structured-output validation tool results before stopping the turn."
        ),
    )
    deferred_message_warning_threshold: int = Field(
        default=AGENT_DEFAULTS.deferred_message_warning_threshold.value,
        description="Warn when the deferred inbound message backlog reaches this many envelopes. Set to 0 to disable.",
    )
    max_deferred_messages: int = Field(
        default=AGENT_DEFAULTS.max_deferred_messages.value, ge=1
    )
    context_window_tokens: Optional[int] = Field(
        default=LLM_DEFAULTS.context_window_tokens.value,
        description="Optional explicit context window token limit used for conversation compaction.",
    )
    compaction_model_provider: Optional[str] = Field(
        default=LLM_DEFAULTS.compaction_model_provider.value,
        description="Optional provider override for conversation compaction.",
    )
    compaction_model_id: Optional[str] = Field(
        default=LLM_DEFAULTS.compaction_model_id.value,
        description="Optional model override for conversation compaction.",
    )
    llm_failover: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(LLM_DEFAULTS.failover.value),
        description="Model-provider failover policy for throttled or overloaded model calls.",
    )
    conversation_compactor_type: str = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.compactor_type.value,
        description="Strategy type used for durable conversation compaction.",
    )
    conversation_summary_generator_type: str = Field(
        default=AGENT_DEFAULTS.conversation_summary_generator_type.value,
        description="Strategy type used for durable per-turn conversation summaries.",
    )

    # Model keys are not fields: custom_agents.model_keys looks them up per call.

    # LiteLLM Proxy configuration
    litellm_api_base: Optional[str] = Field(
        default=LLM_DEFAULTS.litellm_api_base.value,
        description=(
            "OpenAI API-compatible base URL used by the litellm provider path "
            "(for example, OpenRouter or a LiteLLM proxy)."
        ),
    )
    openai_codex: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(LLM_DEFAULTS.openai_codex.value),
        description="OpenAI Codex OAuth provider settings.",
    )
    xai_oauth: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(LLM_DEFAULTS.xai_oauth.value),
        description="xAI Grok OAuth provider settings.",
    )
    agent_result_transformer_spec: Optional[str] = Field(
        default_factory=lambda: os.getenv("AGENT_RESULT_TRANSFORMER"),
        description="Optional module:function hook that can post-process an AgentResult before parsing.",
    )
    context_compaction_trigger_ratio: float = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.trigger_ratio.value,
        description="Compaction trigger threshold as a fraction of the context window.",
    )
    context_compaction_target_ratio: float = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.target_ratio.value,
        description="Compaction target threshold as a fraction of the context window.",
    )
    context_compaction_min_recent_turns: int = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.min_recent_turns.value,
        description="Minimum number of recent raw conversation turns to preserve.",
    )
    context_compaction_max_recent_turns: Optional[int] = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.max_recent_turns.value,
        description="Optional explicit cap on recent raw turns; null lets clarity-capped watermark batch compaction decide.",
    )
    context_compaction_trigger_turn_count: Optional[int] = Field(
        default=None,
        description="Optional turn-count trigger for conversation compaction.",
    )
    context_compaction_trigger_message_count: Optional[int] = Field(
        default=None,
        description="Optional message-count trigger for conversation compaction.",
    )
    context_compaction_workload_profile: str = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.workload_profile.value,
        description="Workload clarity profile for batch compaction watermarks (chat, objective, or coding).",
    )
    context_compaction_workload_profile_explicit: bool = Field(
        default=False,
        description="Whether context_compaction_workload_profile was explicitly configured rather than defaulted.",
    )
    agent_definition_workload_profile: Optional[str] = Field(
        default=None,
        description="Optional workload profile declared on the agent's catalog definition.",
    )
    peer_exchange_ledger: Optional[Any] = Field(
        default=None,
        exclude=True,
        description="Root-scoped Protocol 1.3 peer exchange ledger discarded when each root task closes.",
    )
    context_compaction_max_active_history_tokens: Optional[int] = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.max_active_history_tokens.value,
        description="Optional explicit active-history token ceiling that triggers batch compaction.",
    )
    context_compaction_target_active_history_tokens: Optional[int] = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.target_active_history_tokens.value,
        description="Optional target active-history token budget after batch compaction.",
    )
    context_compaction_target_recent_turns: Optional[int] = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.target_recent_turns.value,
        description="Optional target number of raw recent turns preserved after a compaction batch.",
    )
    context_compaction_min_batch_turns: Optional[int] = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.min_batch_turns.value,
        description="Optional minimum completed turns compacted per batch.",
    )
    context_compaction_warm_compaction_enabled: bool = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.warm_compaction_enabled.value,
        description="Reuse the live interactive prompt prefix cache for compaction when supported.",
    )
    context_compaction_timeout_seconds: float = Field(
        default=CONVERSATION_COMPACTION_DEFAULTS.compaction_timeout_seconds.value,
        description="Maximum total seconds spent on LLM-backed compaction before falling back to heuristic compaction.",
    )
    activity_collector_base_url: Optional[str] = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.base_url.value,
        description="Optional activity collector base URL for best-effort runtime activity submission.",
    )
    activity_collector_connect_timeout_seconds: float = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.connect_timeout_seconds.value,
        description="HTTP connect timeout for the activity collector client.",
    )
    activity_collector_request_timeout_seconds: float = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.request_timeout_seconds.value,
        description="HTTP request timeout for the activity collector client.",
    )
    activity_collector_batch_max_events: int = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.batch_max_events.value,
        description="Maximum number of activity events per collector batch.",
    )
    activity_collector_flush_interval_seconds: float = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.flush_interval_seconds.value,
        description="Periodic flush interval for buffered activity events.",
    )
    activity_collector_max_buffered_events: int = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.max_buffered_events.value,
        description="Maximum buffered activity events before new events are dropped.",
    )
    activity_collector_drop_when_unavailable: bool = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.drop_when_unavailable.value,
        description="Whether activity events should be dropped when the collector is unavailable.",
    )
    activity_collector_ingest_token_env_var: str = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.ingest_token_env_var.value,
        description="Environment variable containing the activity collector ingest token.",
    )
    activity_collector_preview_max_chars: int = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.preview_max_chars.value,
        description="Maximum length of redacted telemetry previews.",
    )
    activity_collector_debug_preview_enabled: bool = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.debug_preview_enabled.value,
        description="Admin opt-in for extended (secret-redacted) telemetry debug previews.",
    )
    activity_collector_debug_preview_max_chars: int = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.debug_preview_max_chars.value,
        description="Maximum length of telemetry debug previews when enabled.",
    )
    activity_collector_otlp_ingest_enabled: bool = Field(
        default=ACTIVITY_COLLECTOR_DEFAULTS.otlp_ingest_enabled.value,
        description="Whether the local collector accepts metadata-only OTLP/HTTP trace ingest.",
    )
    otel_enabled: bool = Field(
        default=OTEL_DEFAULTS.enabled.value,
        description="Enable OpenTelemetry export through Strands and OTLP.",
    )
    otel_enable_traces: bool = Field(
        default=OTEL_DEFAULTS.enable_traces.value,
        description="Enable OTLP trace export when OTEL is enabled.",
    )
    otel_enable_metrics: bool = Field(
        default=OTEL_DEFAULTS.enable_metrics.value,
        description="Enable OTLP metrics export when OTEL is enabled.",
    )
    otel_otlp_endpoint: Optional[str] = Field(
        default=OTEL_DEFAULTS.otlp_endpoint.value,
        description="OTLP endpoint used when OTEL export is enabled.",
    )
    otel_service_name: Optional[str] = Field(
        default=OTEL_DEFAULTS.service_name.value,
        description="Optional OTEL service name override.",
    )
    otel_headers: Dict[str, str] = Field(
        default_factory=lambda: copy.deepcopy(OTEL_DEFAULTS.headers.value),
        description="Optional OTLP exporter headers.",
    )

    # Runtime identity, lifecycle, and typed store state holders (excluded from serialization and repr; C05)
    logger: logging.Logger = Field(
        default_factory=lambda: logging.getLogger("UniversalAgent"),
        exclude=True,
        repr=False,
    )
    started_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        exclude=True,
        repr=False,
    )
    should_exit: asyncio.Event = Field(
        default_factory=asyncio.Event,
        exclude=True,
        repr=False,
    )
    stores: AgentStoreRegistry = Field(
        default_factory=AgentStoreRegistry,
        exclude=True,
        repr=False,
    )
    pending_work: AgentPendingWorkState = Field(
        default_factory=AgentPendingWorkState,
        exclude=True,
        repr=False,
    )
    turn_execution: AgentTurnExecutionState = Field(
        default_factory=lambda: AgentTurnExecutionState(
            execution_lanes=AgentExecutionLanes(),
            parallel_lanes=ParallelLanes(),
        ),
        exclude=True,
        repr=False,
    )
    strands_runtime: AgentStrandsRuntimeState = Field(
        default_factory=lambda: AgentStrandsRuntimeState(
            skill_catalog_runtime_state=SkillCatalogRuntimeState(),
        ),
        exclude=True,
        repr=False,
    )
    protocol1: AgentProtocol1Collaborators = Field(
        default_factory=lambda: AgentProtocol1Collaborators(
            queue_pressure_notifications=QueuePressureNotifications(),
        ),
        exclude=True,
        repr=False,
    )
    worker_pool_state: AgentWorkerPoolState = Field(
        default_factory=AgentWorkerPoolState,
        exclude=True,
        repr=False,
    )
    runtime_housekeeping: AgentRuntimeHousekeepingState = Field(
        default_factory=lambda: AgentRuntimeHousekeepingState(
            liveness_observation=LivenessObservation(),
        ),
        exclude=True,
        repr=False,
    )

    # Private attributes (not serialized by Pydantic)
    _scheduler_task: Optional[asyncio.Task] = PrivateAttr(default=None)
    _local_schedule_task: Optional[asyncio.Task] = PrivateAttr(default=None)
    _self_refresh_task: Optional[asyncio.Task] = PrivateAttr(default=None)
    _conversation_history: List[Dict[str, str]] = PrivateAttr(default_factory=list)
    _deferred_inbox: DeferredMessageInbox | None = PrivateAttr(default=None)
    _agent_result_transformer: Optional[Callable[[Any, Any, Any], Any]] = PrivateAttr(
        default=None
    )
    _llm_turn_executor: Optional[llm_turn_runtime.LLMTurnExecutor] = PrivateAttr(
        default=None
    )
    # This agent's last liveness decision per purpose and owner, so each change
    # is logged once, and senders whose clocks run ahead (agent_liveness).
    _liveness_decisions: Dict[Any, Any] = PrivateAttr(default_factory=dict)
    _status_clock_ahead: set[str] = PrivateAttr(default_factory=set)
    _activity_client: Optional[ActivityCollectorClient] = PrivateAttr(default=None)
    _task_runtime_coordinator: Optional[TaskRuntimeCoordinator] = PrivateAttr(
        default=None
    )
    _runtime_repair_anomaly_counts: Dict[str, int] = PrivateAttr(default_factory=dict)
    _runtime_repair_anomalies: List[Dict[str, Any]] = PrivateAttr(default_factory=list)
    _runtime_repair_anomaly_limit: int = PrivateAttr(default=50)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def is_executing(self) -> bool:
        """Whether any execution lane runs work now (presence and status)."""
        return self.turn_execution.execution_lanes.busy

    @property
    def main_lane_busy(self) -> bool:
        """Whether the main lane, which serves all work but parallel requests, is held."""
        return self.turn_execution.execution_lanes.main_busy

    @contextlib.asynccontextmanager
    async def execution_scope(self, lane: str = MAIN_LANE) -> AsyncIterator[None]:
        nested = self.turn_execution.execution_lanes.owned_by_current_task(lane)
        if self.turn_execution.execution_lanes.lane_busy(lane) and not nested:
            self.logger.info(
                "Waiting for the lane's active execution to finish. "
                "event=agent_execution_waiting agent_id=%s lane=%s running_task_ids=%s",
                self.id,
                lane,
                ",".join(running_turn_task_ids(self)) or "-",
            )
        try:
            async with self.turn_execution.execution_lanes.hold(lane):
                if self.turn_execution.execution_lanes.mark_announced(lane):
                    await self.refresh_self_agent_state()
                yield
        finally:
            if not nested:
                await self.refresh_self_agent_state()

    def __init__(self, **kwargs):
        """
        Initializes the UniversalAgent.

        Sets up agent-specific queue names and populates the map of queues
        for different named agent types, which are used for task submission.
        Creates the internal Strands Agent with the configured system prompt and tools.
        """
        local_team_runtime = kwargs.pop("local_team_runtime", None)
        auto_partition_id = False
        if "id" not in kwargs or not kwargs.get("id"):
            host = process_host()
            target_team = kwargs.get("team_id", DEFAULT_TEAM_ID)
            if host is not None and host.team == target_team and host.usable_partitions():
                try:
                    kwargs["id"] = host.draw_agent_id(prefix="agent")
                    auto_partition_id = True
                except Exception as exc:
                    logging.getLogger(__name__).debug("Could not draw partition agent id for team=%s: %s", target_team, exc)
        super().__init__(**kwargs)
        if auto_partition_id:
            # Keep auto-generated partition IDs out of model_fields_set so _agent_consumer_scope
            # treats them as PROCESS-scoped rather than operator-pinned ROUTE-scoped IDs.
            self.model_fields_set.discard("id")
        self.protocol1.local_team_runtime = local_team_runtime
        # Work saved or freed while another holder had the slot gets a drain
        # pass when that holder lets go (pending_work_runtime).
        self.turn_execution.execution_lanes.on_release = partial(release_lane, self)
        # The team lead receives people's requests: those sent in a parallel
        # thread get lanes of their own (runtime_hosting.execution_lanes).
        self.task_manager.parallel_lanes_enabled = bool(self.is_team_lead)

        self.strands_runtime.configured_model_provider = self.model_provider
        self.strands_runtime.configured_model_id = self.model_id

        # add last 4 digits of ID to the name for easier visual identification
        self.name = f"{self.name}-{self.id[-4:]}"

        # Initialize logger
        self.logger = logging.getLogger(f"UniversalAgent.{self.id}")
        self.logger.info(f"[{self.id}] Agent '{self.name}' created with ID: {self.id}")
        fill_missing_instance_paths(self)
        configure_strands_otel(
            enabled=self.otel_enabled,
            enable_traces=self.otel_enable_traces,
            enable_metrics=self.otel_enable_metrics,
            otlp_endpoint=self.otel_otlp_endpoint,
            service_name=self.otel_service_name,
            headers=self.otel_headers,
            logger=self.logger,
            activity_collector_base_url=self.activity_collector_base_url,
            activity_collector_ingest_token_env_var=self.activity_collector_ingest_token_env_var,
            activity_collector_otlp_ingest_enabled=self.activity_collector_otlp_ingest_enabled,
        )
        from custom_agents.telemetry_capture import (
            TelemetryCaptureSettings,
            build_telemetry_redaction_rules,
        )

        self._telemetry_capture_settings = TelemetryCaptureSettings(
            preview_max_chars=self.activity_collector_preview_max_chars,
            debug_preview_enabled=self.activity_collector_debug_preview_enabled,
            debug_preview_max_chars=self.activity_collector_debug_preview_max_chars,
            rules=build_telemetry_redaction_rules(self.knowledge_config),
        )
        self._agent_result_transformer = load_agent_result_transformer(
            self.agent_result_transformer_spec
        )
        self._activity_client = ActivityCollectorClient(
            ActivityCollectorClientSettings(
                base_url=self.activity_collector_base_url,
                connect_timeout_seconds=self.activity_collector_connect_timeout_seconds,
                request_timeout_seconds=self.activity_collector_request_timeout_seconds,
                batch_max_events=self.activity_collector_batch_max_events,
                flush_interval_seconds=self.activity_collector_flush_interval_seconds,
                max_buffered_events=self.activity_collector_max_buffered_events,
                drop_when_unavailable=self.activity_collector_drop_when_unavailable,
                ingest_token_env_var=self.activity_collector_ingest_token_env_var,
            ),
            logger=self.logger,
        )
        self.task_manager.set_owner_identity(
            self.id, self.name, self.team_id, self.named_agent_type
        )
        self._bind_task_manager_authority_verifier()
        self.task_manager.set_activity_emitter(self.emit_activity_event)
        shared_storage_settings = self.task_manager.storage_settings
        self.stores.artifact_repository = create_artifact_repository(
            shared_storage_settings,
            logger=self.logger,
        )
        self.stores.conversation_store = ConversationStore(
            db_path=self.task_manager.db_path,
            artifacts_dir=agent_layout(self).conversation_artifacts_dir,
            logger=self.logger,
            storage_settings=shared_storage_settings,
        )
        self._install_working_brief_cleanup_hooks()
        self.stores.memory_review_store = MemoryReviewStore(
            db_path=self.task_manager.db_path,
            logger=self.logger,
            storage_settings=shared_storage_settings,
        )
        self.stores.pinned_memory_repository = create_pinned_memory_repository(
            shared_storage_settings,
            logger=self.logger,
        )
        self.stores.dream_topic_repository = create_dream_topic_repository(
            shared_storage_settings,
            logger_=self.logger,
        )
        self.stores.dream_recall_ranker = DreamRecallRanker(
            self.stores.dream_topic_repository,
            logger_=self.logger,
        )
        # The knowledge base shares the manager database with pinned memory;
        # with agent.knowledge.enabled false no store is opened and the tools
        # say the knowledge base is not available.
        if knowledge_settings(self.knowledge_config).enabled:
            self.stores.knowledge_repository = create_knowledge_repository(
                shared_storage_settings,
                logger=self.logger,
            )
        explicit_workload_profile_override = (
            bool(self.context_compaction_workload_profile_explicit)
            if "context_compaction_workload_profile_explicit" in self.model_fields_set
            else ("context_compaction_workload_profile" in self.model_fields_set)
        )
        if not explicit_workload_profile_override:
            from custom_agents.coding_workload_profile import resolve_effective_workload_profile

            self.context_compaction_workload_profile = resolve_effective_workload_profile(
                self.context_compaction_workload_profile,
                named_agent_type=self.named_agent_type,
                is_team_lead=self.is_team_lead,
                explicit_override=False,
                agent_definition_workload_profile=self.agent_definition_workload_profile,
            )
        self.stores.conversation_compactor = build_conversation_compactor(
            self.conversation_compactor_type,
            config=ConversationCompactionConfig(
                context_window_tokens=self.resolved_context_window_tokens(),
                trigger_ratio=self.context_compaction_trigger_ratio,
                target_ratio=self.context_compaction_target_ratio,
                min_recent_turns=self.context_compaction_min_recent_turns,
                max_recent_turns=self.context_compaction_max_recent_turns,
                trigger_turn_count=self.context_compaction_trigger_turn_count,
                trigger_message_count=self.context_compaction_trigger_message_count,
                workload_profile=self.context_compaction_workload_profile,
                max_active_history_tokens=self.context_compaction_max_active_history_tokens,
                target_active_history_tokens=self.context_compaction_target_active_history_tokens,
                target_recent_turns=self.context_compaction_target_recent_turns,
                min_batch_turns=self.context_compaction_min_batch_turns,
                warm_compaction_enabled=self.context_compaction_warm_compaction_enabled,
                compaction_timeout_seconds=self.context_compaction_timeout_seconds,
                compaction_model_provider=self.compaction_model_provider,
                compaction_model_id=self.compaction_model_id,
                default_model_provider=self.model_provider,
                default_model_id=self.model_id,
                temperature=self.temperature,
                reasoning_effort=self.reasoning_effort,
                prompt_caching=self.prompt_caching,
                litellm_api_base=self.litellm_api_base,
                litellm_api_mode=self.litellm_api_mode,
                openai_codex=self.openai_codex,
                xai_oauth=self.xai_oauth,
                instance_root=infer_instance_root(self),
                saved_outputs=SavedOutputRetention.for_agent(self),
                load_valid_memory_ids=self._load_visible_memory_ids_for_compaction,
                pre_compaction_review_hook=self._enqueue_pre_compaction_memory_review,
                post_compaction_dream_hook=(
                    make_post_compaction_dream_hook(
                        self.stores.dream_topic_repository,
                        self.stores.dream_recall_ranker,
                        stores=self.stores,
                        task_manager=self.task_manager,
                        logger_=self.logger,
                    )
                    if dream_consolidation_enabled(self.memory_config)
                    else None
                ),
            ),
            logger=self.logger,
        )
        self.stores.conversation_artifact_offloader = None
        self.stores.conversation_summary_generator = build_conversation_summary_generator(
            self.conversation_summary_generator_type,
            config=self._conversation_summary_config(),
            logger=self.logger,
        )

        # Build system prompt from role/goal/backstory if not provided directly;
        # always attach verified self-identity and generated topology contact_text (11A.2, 11A.6).
        from custom_agents.verified_sender import ensure_agent_identity_and_topology_prompt

        if not self.system_prompt and (self.role or self.goal or self.backstory):
            self.system_prompt = self._build_system_prompt()
        else:
            self.system_prompt = ensure_agent_identity_and_topology_prompt(self, self.system_prompt)

        # Inject self into tools that need agent context
        for tool in self.tools:
            if hasattr(tool, "set_agent"):
                tool.set_agent(self)

        # Set up named agent type queue mappings based on team lead status
        if self.is_team_lead:
            self._setup_team_lead_queues()
        else:
            # If not team lead, just listen to the generic queue for own named_agent_type
            if self.named_agent_type:
                self.named_agent_type_queue_map = {
                    self.named_agent_type: f"{self.team_id}_{self.named_agent_type}",
                    TEAM_ARCHITECT_AGENT_TYPE: f"{self.team_id}_{TEAM_ARCHITECT_AGENT_TYPE}",
                }

        self.team_comms.configure_transport(
            team_id=self.team_id,
            named_agent_type_queue_map=self.named_agent_type_queue_map,
            nats_url=self.nats_url,
            nats_servers=self.nats_servers,
            nats_name=self.nats_name,
            nats_jetstream_enabled=self.nats_jetstream_enabled,
            nats_subject_prefix=self.nats_subject_prefix,
            nats_storage=self.nats_storage,
            nats_replicas=self.nats_replicas,
            nats_ack_wait_seconds=self.nats_ack_wait_seconds,
            nats_max_deliver=self.nats_max_deliver,
            nats_duplicate_window_seconds=self.nats_duplicate_window_seconds,
            nats_work_max_age_seconds=self.nats_work_max_age_seconds,
            nats_process_consumer_inactive_threshold_seconds=(
                self.nats_process_consumer_inactive_threshold_seconds
            ),
            nats_tls=self.nats_tls,
        )

        self.strands_runtime.strands_model = self.configure_model()
        self._create_context_engine()

        # Create the internal Strands Agent
        self.create_strands_agent()

    def _install_working_brief_cleanup_hooks(self) -> None:
        """Delete ephemeral task working briefs and release task artifact refs on archive, with startup reconciliation."""

        conversation_store = getattr(self.stores, "conversation_store", None)
        artifact_repo = getattr(self.stores, "artifact_repository", None)

        def _delete_on_archive(task_id: str, _status_label: str) -> None:
            if not task_id:
                return
            if conversation_store is not None:
                deleter = getattr(conversation_store, "delete_working_briefs_for_task", None)
                if callable(deleter):
                    try:
                        deleter(task_id)
                    except Exception as exc:
                        self.logger.warning(
                            "[%s] Failed to delete working brief on task archive. "
                            "event=working_brief_archive_cleanup_failed task_id=%s error=%s",
                            self.id,
                            task_id,
                            exc,
                        )
            if artifact_repo is not None:
                try:
                    release_task_artifacts(
                        artifact_repo,
                        task_id,
                        team_id=str(getattr(self, "team_id", "") or ""),
                    )
                except Exception as exc:
                    self.logger.warning(
                        "[%s] Failed to release task artifact references on task archive. "
                        "event=artifact_task_release_failed task_id=%s error=%s",
                        self.id,
                        task_id,
                        exc,
                    )

        if conversation_store is not None or artifact_repo is not None:
            add_task_archive_callback(self.task_manager, _delete_on_archive)

        if self.is_team_lead:
            if conversation_store is not None:
                purger = getattr(conversation_store, "purge_terminal_or_orphaned_working_briefs", None)
                if callable(purger):
                    try:
                        purged = purger()
                        if purged:
                            self.logger.info(
                                "[%s] Purged terminal or orphaned task working briefs at startup. "
                                "event=startup_working_briefs_purged count=%s",
                                self.id,
                                purged,
                            )
                    except Exception as exc:
                        self.logger.warning(
                            "[%s] Failed to purge orphaned working briefs at startup. "
                            "event=startup_working_briefs_purge_failed error=%s",
                            self.id,
                            exc,
                        )
            if artifact_repo is not None:
                try:
                    reconciled = reconcile_durable_stale_artifact_references(
                        artifact_repo,
                        team_id=self.team_id,
                    )
                    if reconciled:
                        self.logger.info(
                            "[%s] Reconciled stale artifact references at startup. "
                            "event=startup_artifact_refs_reconciled removed=%s",
                            self.id,
                            reconciled,
                        )
                except Exception as exc:
                    self.logger.warning(
                        "[%s] Failed to reconcile stale artifact references at startup. "
                        "event=startup_artifact_refs_reconcile_failed error=%s",
                        self.id,
                        exc,
                    )

    def _bind_task_manager_authority_verifier(self) -> None:
        """Pass the active agent host's verifier explicitly into TaskManager's runtime repository (C14)."""

        from access_control.authority_verifier import AuthorityTokenVerifier
        from custom_agents.access_runtime import _default_agent_trust_source
        from storage.access_repository import AccessRepository

        if _default_agent_trust_source() is None:
            return
        self.task_manager.runtime_state_store.set_authority_verifier(
            AuthorityTokenVerifier(
                _default_agent_trust_source,
                people=AccessRepository(self.task_manager.storage_settings),
            )
        )

    def adopt_agent_id(self, new_agent_id: str) -> None:
        """Update an auto-generated agent ID before NATS routes subscribe (A3 partition-scoped IDs)."""

        old_id = self.id
        if not new_agent_id or new_agent_id == old_id:
            return
        was_explicit = "id" in self.model_fields_set
        old_suffix = f"-{old_id[-4:]}"
        if old_id and self.name.endswith(old_suffix):
            self.name = f"{self.name[:-len(old_suffix)]}-{new_agent_id[-4:]}"
        self.id = new_agent_id
        if not was_explicit:
            self.model_fields_set.discard("id")
        self.logger = logging.getLogger(f"UniversalAgent.{self.id}")
        self.task_manager.set_owner_identity(
            self.id, self.name, self.team_id, self.named_agent_type
        )
        from custom_agents.verified_sender import ensure_agent_identity_and_topology_prompt

        if hasattr(self, "system_prompt"):
            self.system_prompt = ensure_agent_identity_and_topology_prompt(self, self.system_prompt)
        if self.strands_runtime.context_engine is not None:
            if hasattr(self.strands_runtime.context_engine, "agent_id"):
                self.strands_runtime.context_engine.agent_id = self.id
            if hasattr(self.strands_runtime.context_engine, "system_prompt"):
                self.strands_runtime.context_engine.system_prompt = self.system_prompt
            mpm = getattr(self.strands_runtime.context_engine, "memory_plugin_manager", None)
            if mpm is not None:
                mpm.agent_id = self.id
                for plugin in getattr(mpm, "maintenance_plugins", ()) or ():
                    if hasattr(plugin, "agent_id"):
                        plugin.agent_id = self.id
        if self.strands_runtime.strands_agent is not None:
            self.create_strands_agent()
        self.logger.info(
            "Adopted partition-scoped agent ID. event=agent_id_partition_adopted agent_id=%s previous_agent_id=%s",
            self.id,
            old_id,
        )

    def _create_context_engine(self) -> None:
        """Create the default context engine for outer-loop prompt assembly."""
        context_engine_config = merge_context_engine_config(self.context_engine)
        context_engine_type = (
            str(context_engine_config.get("type") or "default").strip().lower()
        )
        if context_engine_type != "default":
            raise ValueError(
                f"Unsupported context engine type: {context_engine_type!r}"
            )
        context_plugins = build_context_engine_plugins(
            list(context_engine_config.get("plugins") or []),
            diagnostics_dir=agent_layout(self).diagnostics_dir,
            logger=self.logger,
        )
        self.strands_runtime.context_debug_dump_plugin = ContextDebugDumpPlugin(
            config=(self.debug or {}).get("context_dump"),
            output_dir=agent_layout(self).diagnostics_dir / "context_dumps",
            logger=self.logger,
            agent_metadata_provider=self.turn_executor._context_debug_agent_metadata,
            strands_messages_provider=self.turn_executor._context_debug_strands_messages,
            reasoning_artifacts_builder=self.turn_executor._context_debug_reasoning_artifacts,
            task_history_summary_provider=self.turn_executor._context_debug_task_history_summary,
        )
        context_plugins.append(self.strands_runtime.context_debug_dump_plugin)

        # Personal memory and the working-folder line follow the task's verified
        # person, as its tools do (access_runtime.verified_meta_person_id).
        def verified_person_of(meta: Any) -> Optional[str]:
            return verified_meta_person_id(self, meta)

        memory_plugin_manager = None
        if bool(
            ((self.memory_config or {}).get("plugin_manager") or {}).get(
                "enabled", True
            )
        ):
            memory_plugin_manager = MemoryPluginManager(
                agent_id=self.id,
                team_id=self.team_id,
                named_agent_type=self.named_agent_type,
                verified_person_of=verified_person_of,
                is_team_lead=self.is_team_lead,
                agent_definition_workload_profile=self.agent_definition_workload_profile,
                config=dict(self.memory_config or {}),
                logger=self.logger,
                memory_review_store=self.stores.memory_review_store,
                pinned_memory_repository=self.stores.pinned_memory_repository,
                knowledge_repository=self.stores.knowledge_repository,
                conversation_store=self.stores.conversation_store,
                embed_text_fn=None,
                review_job_sink=self._dispatch_memory_review_job,
            )
        from custom_agents.context_engine.kb_catalog import KnowledgeCatalogConfig
        from custom_agents.context_engine.peer_exchange_ledger import PeerExchangeLedger
        from runtime_settings.knowledge import knowledge_settings

        if getattr(self, "peer_exchange_ledger", None) is None:
            self.peer_exchange_ledger = PeerExchangeLedger()
        if self.task_manager is not None:
            self.task_manager.peer_exchange_ledger = self.peer_exchange_ledger

        kb_catalog_cfg = KnowledgeCatalogConfig.from_raw(
            knowledge_settings(self.knowledge_config).catalog.model_dump()
        )
        self.strands_runtime.context_engine = DefaultContextEngine(
            agent_id=self.id,
            logger=self.logger,
            task_manager=self.task_manager,
            conversation_store=self.stores.conversation_store,
            conversation_compactor=self.stores.conversation_compactor,
            system_prompt=self.system_prompt,
            context_window_tokens=self.resolved_context_window_tokens(),
            turn_context_window=lambda: turn_context_window(self),
            model=self.strands_runtime.strands_model,
            knowledge_catalog_config=kb_catalog_cfg,
            **context_engine_kwargs_from_config(context_engine_config),
            plugins=context_plugins,
            inner_loop_context=self.inner_loop_context,
            workspace_dir=self.workspace_dir or ".",
            instance_root=self.instance_root,
            is_team_lead=self.is_team_lead,
            named_agent_type=self.named_agent_type,
            team_id=self.team_id,
            workload_profile=self.context_compaction_workload_profile,
            explicit_workload_profile_override=(
                bool(self.context_compaction_workload_profile_explicit)
                if "context_compaction_workload_profile_explicit" in self.model_fields_set
                else ("context_compaction_workload_profile" in self.model_fields_set)
            ),
            agent_definition_workload_profile=self.agent_definition_workload_profile,
            access_role=getattr(self, "access_role", None),
            peer_exchange_ledger=self.peer_exchange_ledger,
            artifact_repository=self.stores.artifact_repository,
            instance_config_path=self.instance_config_path,
            memory_plugin_manager=memory_plugin_manager,
            saved_outputs=SavedOutputRetention.for_agent(self),
            dream_topic_repository=(
                self.stores.dream_topic_repository if dream_consolidation_enabled(self.memory_config) else None
            ),
            dream_recall_ranker=(
                self.stores.dream_recall_ranker if dream_consolidation_enabled(self.memory_config) else None
            ),
            adapters=ContextEngineAdapters(
                build_request_time_context=lambda meta: build_request_time_context(
                    meta,
                    logger=self.logger,
                    agent_id=self.id,
                ),
                build_request_conversation_context=lambda meta, request_text: (
                    build_request_conversation_context(
                        meta,
                        request_text=request_text,
                    )
                ),
                build_team_routing_prompt_context=self.build_team_routing_prompt_context,
                verified_person_of=verified_person_of,
                build_tool_setup_context=lambda meta: tool_setup_runtime.tool_setup_context(self, meta),
                build_person_role_context=lambda meta: person_role_context(self, meta),
                build_team_view_context=lambda meta: team_view_digest_for_agent(self, meta),
                build_work_ledger_digest=lambda req: _build_work_ledger_digest_for_agent(self, req),
                build_verified_sender_line=self._build_verified_sender_line,
                build_changed_records_context=lambda meta: build_changed_records_context_for_agent(self, meta),
                build_shared_work_context=partial(build_shared_work_context_for_agent, self),
                build_ambient_live_efforts=lambda req, max_tokens: build_ambient_live_efforts_for_agent(
                    self,
                    req,
                    max_tokens=max_tokens,
                    schedule_not_running=schedule_not_running,
                ),
                build_thread_reference_cards=lambda req, max_tokens: build_thread_reference_cards_for_agent(
                    self, req, max_tokens=max_tokens
                ),
            ),
        )

    def _build_verified_sender_line(
        self, content: Any, header: Any, meta: Any, task_id: Optional[str]
    ) -> str:
        from custom_agents.verified_sender import build_verified_sender_line_for_agent

        return build_verified_sender_line_for_agent(
            self, content=content, header=header, meta=meta, task_id=task_id
        )

    def _build_system_prompt(self) -> str:
        """Builds the system prompt from role, goal, and backstory components.

        Performs template substitution for placeholders like:
        - {{team_id_undefined}} -> team_id
        """
        from custom_agents.verified_sender import ensure_agent_identity_and_topology_prompt

        prompt_parts = []
        if self.role:
            prompt_parts.append(f"Your Role: {self.role}")
        if self.goal:
            prompt_parts.append(f"Your Goal: {self.goal}")
        if self.backstory:
            # Perform template substitution
            filled_backstory = self.backstory.replace(
                MESSAGE_FILL_NAME.TEAM_ID, self.team_id
            )
            prompt_parts.append(f"Team Backstory: {filled_backstory}")
        return ensure_agent_identity_and_topology_prompt(self, "\n\n".join(prompt_parts))

    def _format_uptime(self) -> str:
        """Return human-readable uptime since this agent instance started."""
        elapsed = max(
            0, int((datetime.now(timezone.utc) - self.started_at).total_seconds())
        )
        days, remainder = divmod(elapsed, 86400)
        hours, remainder = divmod(remainder, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{days}d {hours}h {minutes}m {seconds}s"

    @property
    def activity_client(self) -> Optional[ActivityCollectorClient]:
        """Public read-only accessor for the agent's activity collector client."""
        return self._activity_client

    @property
    def telemetry_capture_settings(self) -> Optional[Any]:
        """Public read-only accessor for the agent's telemetry capture settings."""
        return self._telemetry_capture_settings

    def emit_telemetry_turn(self, turn: Dict[str, Any]) -> None:
        """Best-effort enqueue of a per-turn telemetry record into the isolated turn buffer."""

        if not self._activity_client or not self._activity_client.enabled:
            return
        self._activity_client.emit_turn(turn)

    def emit_telemetry_action(self, action: Dict[str, Any]) -> None:
        """Best-effort enqueue of a correlated tool-action telemetry record."""

        if not self._activity_client or not self._activity_client.enabled:
            return
        self._activity_client.emit_action(action)

    def _resolve_telemetry_context(
        self,
        *,
        task_id: Optional[str] = None,
        msg_meta: Optional[MessageMeta] = None,
        msg_content: Any = None,
        objective_id: Optional[str] = None,
    ) -> Any:
        from custom_agents.telemetry_capture import resolve_telemetry_context

        return resolve_telemetry_context(
            self,
            task_id=task_id,
            msg_meta=msg_meta,
            msg_content=msg_content,
            objective_id=objective_id,
        )

    def emit_activity_event(
        self,
        *,
        activity_type: TaskActivityType,
        stage: TaskActivityStage,
        summary: str,
        detail: Optional[str] = None,
        task_id: Optional[str] = None,
        parent_task_id: Optional[str] = None,
        top_level_task_id: Optional[str] = None,
        objective_id: Optional[str] = None,
        objective_title: Optional[str] = None,
        meta: Optional[MessageMeta] = None,
        user_visible: bool = True,
        details: Optional[Dict[str, Any]] = None,
        created_at: Optional[str] = None,
        activity_event_id: Optional[str] = None,
    ) -> None:
        if not self._activity_client or not self._activity_client.enabled:
            return

        effective_task_id = task_id or parent_task_id
        task_info = (
            self.task_manager.get_task_info(effective_task_id)
            if effective_task_id
            else None
        )
        parent_info = (
            self.task_manager.get_task_info(parent_task_id) if parent_task_id else None
        )
        effective_meta = (
            meta
            or (task_info.meta if task_info else None)
            or (parent_info.meta if parent_info else None)
        )
        effective_parent_task_id = (
            parent_task_id
            or (task_info.task.parent_task_id if task_info else None)
            or (parent_info.task.parent_task_id if parent_info else None)
        )
        effective_top_level_task_id = (
            top_level_task_id
            or self.task_manager.get_top_level_task_id(
                effective_task_id or effective_parent_task_id
            )
        )
        manager_agent_id, manager_name = delegation_runtime._resolve_manager_identity(self)
        trace_id, span_id = current_trace_context()

        event_kwargs: Dict[str, Any] = {}
        if activity_event_id is not None:
            event_kwargs["activity_event_id"] = activity_event_id
        event = TaskActivityEvent(
            **event_kwargs,
            created_at=created_at or datetime.now(timezone.utc).isoformat(),
            sequence=self._activity_client.next_sequence(),
            team_id=self.team_id,
            manager_agent_id=manager_agent_id,
            manager_name=manager_name,
            top_level_task_id=effective_top_level_task_id,
            task_id=task_id,
            parent_task_id=effective_parent_task_id,
            objective_id=objective_id,
            objective_title=objective_title,
            correlation_id=getattr(effective_meta, "msg_correlation_id", None)
            if effective_meta
            else None,
            conversation_id=getattr(effective_meta, "conversation_id", None)
            if effective_meta
            else None,
            session_key=None,
            agent_id=self.id,
            agent_name=self.name,
            named_agent_type=self.named_agent_type,
            activity_type=activity_type,
            stage=stage,
            summary=summary,
            detail=detail,
            user_visible=user_visible,
            trace_id=trace_id,
            span_id=span_id,
            details=details or {},
        )
        self._activity_client.emit(event)

    def resolved_context_window_tokens(self) -> int:
        return resolve_context_window_tokens(
            provider=self.model_provider,
            model_id=self.model_id,
            explicit_context_window_tokens=self.context_window_tokens,
        )

    def _has_execution_capacity(self) -> bool:
        """Whether the main lane could start a task now (parallel requests have lanes of their own)."""
        return (
            not self.paused
            and not self.main_lane_busy
            and self.task_manager.can_start_new_task()
        )

    def recovery_retry_deadline_seconds(self) -> Optional[float]:
        raw = self.restart_executing_task_grace_seconds
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        if value <= 0:
            return None
        return value

    def resolved_max_tool_calls_per_task(self) -> Optional[int]:
        raw = self.max_tool_calls_per_task
        if raw is None:
            return None
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return None
        if value <= 0:
            return None
        return value

    def _runtime_budget_policy_config(self) -> Dict[str, Any]:
        return runtime_budget_policy_config(self.runtime_budget_policy)

    def _turn_action_outbox_config(self) -> Dict[str, Any]:
        defaults = copy.deepcopy(AGENT_DEFAULTS.turn_action_outbox.value)
        configured = (
            self.turn_action_outbox if isinstance(self.turn_action_outbox, dict) else {}
        )
        merged = copy.deepcopy(defaults)
        merged.update(configured or {})
        return merged

    def _turn_action_outbox_int(self, key: str, default: int) -> int:
        raw = self._turn_action_outbox_config().get(key, default)
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            return default

    def _turn_action_outbox_float(self, key: str, default: float) -> float:
        raw = self._turn_action_outbox_config().get(key, default)
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            return default

    def get_runtime_coordinator(self) -> TaskRuntimeCoordinator:
        if self._task_runtime_coordinator is None:
            self._task_runtime_coordinator = TaskRuntimeCoordinator(
                agent_id=self.id,
                logger=self.logger,
                configuration=lambda: dict(self.runtime_coordinator or {}),
                # Each drain runs in the execution lane of its root task, and
                # the handlers take that lane themselves (runtime_hosting.execution_lanes).
                available=lambda: not (self.paused or self.should_exit.is_set()),
                runtime=self.task_manager.runtime_operations_coordinator,
                operations_runtime=self.task_manager.operations_runtime,
                get_task_info=self.task_manager.get_task_info,
                is_terminal_state=self.task_manager.is_terminal_state,
                dispatch=RuntimeMailboxDispatch(
                    enqueue_fired_scheduled_task=partial(enqueue_fired_scheduled_task, self),
                    fail_subtask_and_reconcile_parent=partial(subtask_watchdog_runtime._fail_subtask_and_reconcile_parent, self),
                    handle_task_response=partial(task_message_runtime._handle_task_response, self),
                    handle_task_query_message=partial(task_message_runtime._handle_task_query_message, self),
                ),
            )
        return self._task_runtime_coordinator

    def _runtime_budget_policy_mode(self) -> str:
        return runtime_budget_policy_mode(
            self.runtime_budget_policy, logger=self.logger, agent_id=self.id
        )

    def _runtime_budget_trigger_enabled(self, trigger: RecoverablePauseTrigger) -> bool:
        return runtime_budget_trigger_enabled(self.runtime_budget_policy, trigger)

    def _max_user_guided_pauses_per_task(self) -> int:
        return max_user_guided_pauses_per_task(self.runtime_budget_policy)

    def _partial_tool_call_budget_multiplier(self) -> float:
        return partial_tool_call_budget_multiplier(self.runtime_budget_policy)

    def _partial_tool_call_limit(self, base_limit: Optional[int]) -> Optional[int]:
        return partial_tool_call_limit(self.runtime_budget_policy, base_limit)

    @staticmethod
    def _runtime_pause_allowed_decisions(
        trigger: Optional[RecoverablePauseTrigger],
    ) -> List[TaskQueryDecision]:
        if trigger == RecoverablePauseTrigger.PROVIDER_OVERLOADED:
            return [
                TaskQueryDecision.RETRY,
                TaskQueryDecision.RETRY_IN_5_MINUTES,
                TaskQueryDecision.RETRY_IN_10_MINUTES,
                TaskQueryDecision.CANCEL,
            ]
        return [
            TaskQueryDecision.RESUME,
            TaskQueryDecision.PARTIAL,
            TaskQueryDecision.CANCEL,
        ]

    def _runtime_pause_prompt(
        self,
        friendly_reason: str,
        *,
        trigger: Optional[RecoverablePauseTrigger] = None,
    ) -> str:
        if trigger == RecoverablePauseTrigger.PROVIDER_OVERLOADED:
            return provider_overload_pause_prompt(friendly_reason)
        return runtime_pause_prompt(friendly_reason)

    def runtime_resume_directive(self, decision: str, trigger: Optional[str]) -> str:
        if decision == TaskQueryDecision.RETRY.value:
            return (
                "Runtime retry instruction: the requester selected option 1 after a provider overload. "
                "Retry the interrupted model work from the current task state. Do not restart completed work "
                "or repeat completed research unless the current task history shows it is necessary."
            )
        if decision == TaskQueryDecision.PARTIAL.value:
            return (
                "Runtime partial-result instruction: the requester selected option 2 after a runtime budget pause. "
                "Use the current execution digest, task history, subtask results, and recorded failure details to "
                "return the best partial result now. Avoid broad new research or exploratory tool use."
            )
        trigger_text = f" Trigger: {trigger}." if trigger else ""
        return (
            "Runtime continuation instruction: the requester selected option 1 after a runtime budget pause. "
            "Continue from the current execution digest, task history, subtask results, and recorded failure details. "
            "Do not restart the task from scratch or repeat completed research; proceed with the next incomplete step."
            f"{trigger_text}"
        )

    @staticmethod
    def _provider_retry_delay_minutes(decision: str) -> Optional[int]:
        if decision == TaskQueryDecision.RETRY_IN_5_MINUTES.value:
            return 5
        if decision == TaskQueryDecision.RETRY_IN_10_MINUTES.value:
            return 10
        return None

    @staticmethod
    def _recoverable_trigger_from_task_history(
        task: Task,
    ) -> Optional[RecoverablePauseTrigger]:
        for entry in reversed(list(task.execution_history or [])):
            details = entry.details if isinstance(entry.details, dict) else {}
            trigger_value = details.get("trigger")
            if not trigger_value:
                continue
            try:
                return RecoverablePauseTrigger(str(trigger_value))
            except ValueError:
                continue
        return None

    def _find_original_task_query(
        self,
        parent_task_id: str,
        task_query_id: str,
    ) -> Optional[TaskQuery]:
        for query in reversed(self.task_manager.get_task_queries(parent_task_id)):
            if (
                query.task_query_id == task_query_id
                and query.query_type == MessageMetaType.REQUEST
            ):
                return query
        return None

    def _friendly_budget_reason(
        self,
        *,
        trigger: RecoverablePauseTrigger,
        msg_content: ContentType,
        limit_error: Optional[ToolCallLimitExceeded] = None,
        detail: Optional[str] = None,
    ) -> str:
        return friendly_budget_reason(
            trigger=trigger,
            named_agent_type=self.named_agent_type,
            limit_error=limit_error,
            detail=detail,
        )

    async def _record_tool_result_budget_events(
        self, *, msg_content: ContentType, result: AgentResult
    ) -> None:
        state = getattr(result, "state", None)
        if not isinstance(state, dict):
            return
        events = state.get(TaskAwareToolResultOffloader._EVENTS_KEY)
        if not isinstance(events, list) or not events:
            return
        history_task_id = self._history_task_id_for_content(msg_content)
        self.logger.warning(
            "[%s] Tool result budget produced %s oversized-result event(s): task_id=%s events=%s",
            self.id,
            len(events),
            history_task_id or "unknown",
            _compact_debug_preview(events[-5:], max_chars=2000),
        )
        if not history_task_id:
            return
        await self.task_manager.operations_runtime.run(
            self.task_manager.append_history_entry,
            history_task_id,
            (
                f"Replaced {len(events)} oversized tool result(s) with compact offload payloads "
                "to protect the active model context."
            ),
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={
                "reason": "tool_result_budget_exceeded",
                "events": events[-10:],
            },
        )

    async def _record_runtime_repair_anomaly(
        self,
        event: str,
        summary: str,
        *,
        severity: str = "warning",
        related_task_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        safe_details = dict(details or {})
        count = self._runtime_repair_anomaly_counts.get(event, 0) + 1
        self._runtime_repair_anomaly_counts[event] = count
        anomaly = {
            "event": event,
            "summary": summary,
            "severity": severity,
            "timestamp": timestamp,
            "related_task_id": related_task_id,
            "count_for_event": count,
            "details": safe_details,
        }
        self._runtime_repair_anomalies.append(anomaly)
        if len(self._runtime_repair_anomalies) > self._runtime_repair_anomaly_limit:
            del self._runtime_repair_anomalies[: -self._runtime_repair_anomaly_limit]

        log_method = self.logger.warning
        if severity == "info":
            log_method = self.logger.info
        elif severity in {"error", "critical"}:
            log_method = self.logger.error
        log_method(
            "[%s] event=runtime_repair_anomaly repair_event=%s severity=%s related_task_id=%s "
            "count=%s summary=%s details=%s",
            self.id,
            event,
            severity,
            related_task_id or "unknown",
            count,
            summary,
            _compact_debug_preview(safe_details, max_chars=1200),
        )

        if not related_task_id:
            return
        try:
            if not await self.task_manager.operations_runtime.run(
                self.task_manager.get_task_info, related_task_id
            ):
                return
            await self.task_manager.operations_runtime.run(
                self.task_manager.append_history_entry,
                related_task_id,
                f"Runtime repair anomaly: {summary}",
                source=TaskHistorySource.SYSTEM,
                entry_type=TaskHistoryType.ERROR_EVENT,
                importance=TaskHistoryImportance.HIGH,
                timestamp=timestamp,
                agent_name=self.name,
                agent_id=self.id,
                details={
                    "event": "runtime_repair_anomaly",
                    "repair_event": event,
                    "severity": severity,
                    "count_for_event": count,
                    **safe_details,
                },
            )
        except Exception as exc:
            self.logger.warning(
                "[%s] event=runtime_repair_history_record_failed repair_event=%s related_task_id=%s error=%s",
                self.id,
                event,
                related_task_id,
                exc,
            )

    def _runtime_repair_anomaly_snapshot(self) -> Dict[str, Any]:
        return {
            "total_count": sum(self._runtime_repair_anomaly_counts.values()),
            "counts_by_event": dict(
                sorted(self._runtime_repair_anomaly_counts.items())
            ),
            "recent": list(self._runtime_repair_anomalies[-10:]),
            "buffered_recent_count": len(self._runtime_repair_anomalies),
            "recent_buffer_limit": self._runtime_repair_anomaly_limit,
        }

    def _history_task_id_for_content(self, msg_content: ContentType) -> Optional[str]:
        if isinstance(msg_content, Task):
            return msg_content.task_id
        if isinstance(msg_content, TaskQuery):
            if (
                msg_content.query_type == MessageMetaType.REQUEST
                and TURN_CONTEXT_PORT.is_bound()
            ):
                work = TURN_CONTEXT_PORT.require().current_task_work()
                if work is not None and work.task_id and work.task_id != msg_content.parent_task_id:
                    from custom_agents.protocol1_delegation import load_trusted_peer_question_metadata

                    if load_trusted_peer_question_metadata(self, question_id=msg_content.task_query_id) is not None:
                        return work.task_id
            return msg_content.parent_task_id
        if isinstance(
            msg_content,
            (
                SecureCredentialCollectionRequest,
                SecureCredentialCollectionResult,
                ToolSetupRequestV1,
                ToolSetupResultV1,
                SignupAutomationRequest,
            ),
        ):
            return msg_content.parent_task_id
        if isinstance(msg_content, AfterActionReport):
            return msg_content.parent_task_id or msg_content.source_task_id
        return None

    def build_team_routing_prompt_context(self) -> str:
        # Worker types come from the current catalog on every turn, so a type
        # created while the team runs is listed at once.
        if not self.is_team_lead:
            return ""
        worker_types = [
            named_type
            for named_type in _local_named_agent_types(self.protocol1.local_team_runtime, self.named_agent_type)
            if named_type != self.named_agent_type
        ]
        if not worker_types:
            return ""

        lines = [
            "When delegating a new Task request, set `target_named_agent_type` to one of these exact values.",
            "The task waits in that type's shared queue until a free worker takes it; the runtime starts workers.",
            "To send a task to one specific running worker instead (it needs context only that worker has, or "
            "only it is set up for the work), also set `target_agent_name` to that worker's name: the task goes "
            "to that worker's own mailbox, waits behind its current work, and is refused if it is not running.",
            "Do not leave both `target_named_agent_type` and `target_agent_name` empty on a Task request.",
            "Do not write raw queue names in the structured response; the runtime resolves the queue.",
            "",
            "Available specialist targets:",
        ]
        lines.extend(f"- `{named_type}`" for named_type in sorted(worker_types))
        return "\n".join(lines)

    def _collect_recent_strands_tool_transcript(
        self, *, max_blocks: int = 8
    ) -> List[Dict[str, Any]]:
        from custom_agents.tool_loading import group_target_resolver

        return collect_recent_strands_tool_transcript(
            turn_strands_agent(self),
            max_blocks=max_blocks,
            resolve_name=group_target_resolver(self),
        )

    async def _record_tool_call_limit_exceeded(
        self,
        *,
        msg_content: ContentType,
        limit_error: ToolCallLimitExceeded,
    ) -> None:
        history_task_id = self._history_task_id_for_content(msg_content)
        count_summary = format_tool_count_summary(limit_error.tool_sequence)
        recent_tool_transcript = self._collect_recent_strands_tool_transcript()
        self.logger.warning(
            f"[{self.id}] Aborting execution after tool-call limit exceeded: "
            f"task_id={history_task_id or 'unknown'} observed={limit_error.observed_tool_calls} "
            f"limit={limit_error.max_tool_calls} last_tool={limit_error.last_attempted_tool or 'unknown'} "
            f"tool_counts={count_summary} recent_attempted_tools="
            f"{_compact_debug_preview(limit_error.recent_tool_uses[-5:], max_chars=1600)} "
            f"recent_tool_transcript={_compact_debug_preview(recent_tool_transcript, max_chars=2000)}"
        )

        if not history_task_id:
            return

        execution_digest = await self.task_manager.operations_runtime.run(
            self.task_manager.render_execution_digest_markdown, history_task_id
        )
        recent_history = await self.task_manager.operations_runtime.run(
            self.task_manager.build_compact_history, history_task_id, max_entries=8
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.append_history_entry,
            history_task_id,
            (
                f"Stopped local execution after exceeding the tool-call limit "
                f"({limit_error.observed_tool_calls} > {limit_error.max_tool_calls}). "
                f"Last attempted tool: {limit_error.last_attempted_tool or 'unknown'}."
            ),
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.CRITICAL,
            details={
                "reason": "tool_call_limit_exceeded",
                "max_tool_calls_per_task": limit_error.max_tool_calls,
                "observed_tool_calls": limit_error.observed_tool_calls,
                "last_attempted_tool": limit_error.last_attempted_tool,
                "tool_counts_summary": count_summary,
                "tool_sequence": limit_error.tool_sequence[:25],
                "recent_attempted_tools": limit_error.recent_tool_uses[-8:],
                "recent_strands_tool_transcript": recent_tool_transcript,
                "execution_digest_markdown": execution_digest,
                "recent_history_markdown": recent_history,
            },
        )

    def _raise_if_stop_requested(self, task_id: Optional[str]) -> None:
        if task_id and task_id in self.runtime_housekeeping.stop_reasons_by_task_id:
            raise asyncio.CancelledError

    def _validate_task_turn_llm_output(
        self,
        *,
        incoming_content: ContentType,
        outgoing_content: ContentType,
    ) -> None:
        if isinstance(incoming_content, Task):
            if isinstance(outgoing_content, ScheduledMessage):
                return
            if isinstance(outgoing_content, Task):
                if (
                    outgoing_content.task_type == MessageMetaType.RESPONSE
                    and not outgoing_content.errors
                ):
                    quality_error = _terminal_answer_quality_error(
                        outgoing_content.answer
                    )
                    if quality_error:
                        answer_preview = _compact_debug_preview(
                            task_answer_text(outgoing_content.answer),
                            max_chars=240,
                        )
                        self.logger.warning(
                            "[%s] Refusing malformed terminal Task response for task %s: %s answer_preview=%s",
                            self.id,
                            incoming_content.task_id,
                            quality_error,
                            answer_preview,
                        )
                        raise RuntimeError(
                            "Terminal Task response answer failed semantic validation: "
                            f"{quality_error}. Return a complete user-visible answer in task.answer."
                        )
                return
            if (
                isinstance(outgoing_content, TaskQuery)
                and outgoing_content.query_type == MessageMetaType.REQUEST
            ):
                return
            if (
                isinstance(outgoing_content, SecureCredentialCollectionRequest)
                and outgoing_content.request_type == MessageMetaType.REQUEST
            ):
                return
            if (
                isinstance(outgoing_content, SignupAutomationRequest)
                and outgoing_content.request_type == MessageMetaType.REQUEST
            ):
                return
            raise RuntimeError(
                f"Unsupported final LLM message type {type(outgoing_content).__name__} while handling "
                f"Task {incoming_content.task_id}. Task turns must end with a Task, TaskQuery request, "
                "or secure credential, tool setup, or signup request."
            )

        if isinstance(incoming_content, TaskQuery):
            if (
                isinstance(outgoing_content, TaskQuery)
                and outgoing_content.query_type == MessageMetaType.RESPONSE
            ):
                return
            raise RuntimeError(
                f"Unsupported final LLM message type {type(outgoing_content).__name__} while handling "
                f"TaskQuery {incoming_content.task_query_id}. TaskQuery turns must end with a TaskQuery response."
            )

    def _validate_outbound_request_routing(
        self,
        *,
        content: ContentType,
        header: MessageHeader,
        meta: Optional[MessageMeta],
        incoming_content: Optional[ContentType] = None,
        structured_output_details: Optional[Dict[str, Any]] = None,
        parsed_comms_snapshot: Optional[Dict[str, Any]] = None,
    ) -> None:
        is_task_request = (
            isinstance(content, Task) and content.task_type == MessageMetaType.REQUEST
        )
        if not is_task_request:
            return
        if header.to_routing_path != RoutingType.NULL_ROUTE.value:
            return

        task_id = content.task_id or "unknown"
        parent_task_id = (
            content.parent_task_id
            or getattr(incoming_content, "task_id", None)
            or "unknown"
        )
        target_named_agent_type = (
            getattr(meta, "to_named_agent_type", None) if meta else None
        )
        target_agent_name = getattr(meta, "to_agent_name", None) if meta else None
        debug_parts = []
        if parsed_comms_snapshot:
            debug_parts.append(
                "Parsed CommsMessage snapshot: "
                + _compact_debug_preview(parsed_comms_snapshot, max_chars=1600)
            )
        if structured_output_details:
            compact_structured_details = dict(structured_output_details)
            compact_structured_details.pop("input_preview", None)
            debug_parts.append(
                "Last structured-output tool input details: "
                + _compact_debug_preview(compact_structured_details, max_chars=1800)
            )
        debug_suffix = (" " + " ".join(debug_parts)) if debug_parts else ""
        raise RuntimeError(
            f"Refusing to dispatch unroutable Task request {task_id} for parent task {parent_task_id}: "
            f"resolved routing path is {RoutingType.NULL_ROUTE.value}. "
            f"LLM routing intent target_named_agent_type={target_named_agent_type or 'missing'} "
            f"target_agent_name={target_agent_name or 'missing'}. "
            "For delegated work, the structured response must set target_named_agent_type or target_agent_name; "
            "for a direct answer, return a Task response instead of a new Task request."
            f"{debug_suffix}"
        )

    def _build_status_metrics(self) -> Dict[str, Any]:
        return {
            "execution_state": "executing" if self.is_executing else "idle",
            "has_execution_capacity": self._has_execution_capacity(),
            "tracked_top_level_task_count": self.task_manager.get_tracked_top_level_task_count(),
            "top_level_queue_depth": self.task_manager.get_runnable_top_level_queue_depth(),
            "waiting_top_level_task_count": self.task_manager.get_waiting_top_level_task_count(),
            "max_queued_top_level_tasks": self.task_manager.get_max_queued_top_level_tasks(),
            "deferred_message_count": len(self.deferred_inbox),
        }

    @property
    def instance_timezone(self) -> Optional[str]:
        """The instance time zone (``user.timezone``, or ``DEFAULT_REQUEST_TIMEZONE``).

        Cron schedules without an owner's time zone run in it (``schedule_store.fill_cron_timezone``).
        """

        return effective_default_request_timezone(self.default_request_timezone, logger=self.logger, agent_id=self.id)

    def ensure_request_timezone(
        self, msg_meta: MessageMeta, *, top_level_request: bool
    ) -> MessageMeta:
        return ensure_request_timezone(
            msg_meta,
            top_level_request=top_level_request,
            default_request_timezone=self.default_request_timezone,
            logger=self.logger,
            agent_id=self.id,
        )

    _agent_state_io: BlockingIOLane = PrivateAttr(default_factory=BlockingIOLane)

    def report_record_state(self) -> None:
        """Tell this process's host the agent's state; kept as a hook so lower runtime modules do not import agent_host."""

        report_agent_state(self)

    async def refresh_self_agent_state(self, *, is_exiting: bool = False) -> None:
        # The host writes the agent's signed record when this changed it (custom_agents.agent_host).
        report_agent_state(self)
        if self.stores.agent_state_store is None:
            return
        try:
            effective_is_exiting = is_exiting or self.should_exit.is_set()
            status = await self.get_self_status_async(is_exiting=effective_is_exiting)
            await self._agent_state_io.run(
                self.stores.agent_state_store.upsert,
                status,
            )
        except Exception as exc:
            # The liveness rules read this row's time; the next refresh, at most
            # SELF_REFRESH_SECONDS later, writes it again.
            self.logger.warning(
                "[%s] Could not refresh the agent's own status row; the next refresh tries again. "
                "event=agent_state_row_refresh_failed agent_id=%s error_type=%s error=%s",
                self.id, self.id, type(exc).__name__, exc,
            )

    async def resume_parent_task_if_ready(self, parent_task_id: str, *args, **kwargs):
        async with self.execution_scope(await lane_of(self, parent_task_id)):
            return await subtask_watchdog_runtime.resume_parent_task_if_ready(
                self, parent_task_id, *args, **kwargs
            )

    async def _recover_runtime_after_restart(self) -> None:
        await recover_runtime_after_restart(self)
        stale_lease_count = await self.task_manager.operations_runtime.run(
            self.get_runtime_coordinator().recover_after_restart
        )
        if stale_lease_count:
            self.logger.warning(
                "[%s] event=runtime_coordinator_recovered_stale_leases count=%s",
                self.id,
                stale_lease_count,
            )

    async def send_task_error_response(
        self,
        task_request: Task,
        msg_header: MessageHeader,
        msg_meta: MessageMeta,
        error_message: str,
        *,
        custody_token: Optional[int] = None,
    ) -> None:
        failed_at = datetime.now(timezone.utc).isoformat()
        error_list = task_message_runtime._task_error_response_errors(
            task_request.errors,
            error_message,
        )
        task_state = list(task_request.task_state or [])
        if not task_state or task_state[-1][0] != ProgressState.FAILED:
            task_state.append((ProgressState.FAILED, failed_at))
        error_task = Task(
            task_id=task_request.task_id,
            parent_task_id=task_request.parent_task_id,
            task_state=task_state,
            task_type=MessageMetaType.RESPONSE,
            problem_statement=task_request.problem_statement,
            errors=error_list,
            answer=error_message,
            failure=task_request.failure,
        )
        error_meta = await build_outgoing_meta(
            llm_meta=MessageMeta(conversation_id=msg_meta.conversation_id,
                                 gateway_context=msg_meta.gateway_context),
            incoming_meta=msg_meta,
            content=error_task,
            from_agent_name=self.name,
        )
        header = await construct_header(
            comms_message=CommsMessage(msg_content=error_task, msg_meta=error_meta),
            explicit_to_path=None,
            route_response_to_self=False,
            agent_id=self.id,
            team_id=self.team_id,
            named_agent_type_queue_map=self.named_agent_type_queue_map,
            agent_id_by_name=self.runtime_housekeeping.agent_id_by_name,
            logger=self.logger,
        )
        routing_key = await resolve_outgoing_routing(
            content=error_task,
            header=header,
            incoming_header=msg_header,
            incoming_meta=msg_meta,
            logger=self.logger,
            agent_id=self.id,
        )
        # Admission failures have no saved task custody. Announce the worker
        # reporting the rejection before its result; a failed send leaves the
        # original delivery available for retry.
        await send_rejection_claim(
            self, task=task_request, header=msg_header, meta=msg_meta, routing_key=routing_key,
        )
        out_envelope = MessageEnvelope(
            msg_content=error_task, msg_meta=error_meta, msg_header=header
        )
        from custom_agents.protocol1_work import send_agent_outbound

        await send_agent_outbound(
            self,
            message=out_envelope,
            routing_key=routing_key,
            custody_token=custody_token,
        )

    def ensure_schedule_store(self) -> ScheduleStoreHandle:
        if self.stores.schedule_store is None:
            self.stores.schedule_store = ScheduleStore(
                db_path=self.task_manager.db_path,
                logger=self.logger,
                storage_settings=self.task_manager.storage_settings,
                default_cron_timezone=self.instance_timezone,
            )
        return self.stores.schedule_store

    async def schedule_provider_cooldown_retry(
        self,
        *,
        task_info: TaskInfo,
        retry_at: datetime,
        marker: str = PROVIDER_COOLDOWN_RETRY_MARKER,
        deferred_handoff: Optional[DeferredHandoff] = None,
    ) -> ScheduledMessage:
        """Store a one-time retry of a task paused by a model provider's limits.

        A delegated task waiting out a provider limit (custom_agents.provider_limits)
        uses the cooldown marker; a person's retry choice
        (``_schedule_provider_overload_retry``) uses its pause or query id.
        """

        schedule = ScheduledMessage(
            schedule_id=new_id("prov_ovld_retry"),
            schedule_name=f"{PROVIDER_OVERLOAD_RETRY_SCHEDULE_NAME_PREFIX}{task_info.task.task_id}:{marker}",
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.PROVIDER_OVERLOAD_RETRY,
            payload=task_info.task.model_copy(deep=True),
            payload_header=task_info.header.model_copy(deep=True),
            payload_meta=task_info.meta.model_copy(deep=True),
            repeat_count=1,
            next_fire_at=retry_at.isoformat(),
        )
        def install_retry() -> None:
            # This insertion completes a delayed-retry decision. Consume its
            # reply in the same transaction, before a shutdown can replay it.
            if deferred_handoff is not None and isinstance(deferred_handoff.failure, RuntimeCustodyLost):
                raise deferred_handoff.failure
            try:
                self.ensure_schedule_store().add(
                    schedule,
                    deferred_message=None if deferred_handoff is None else DeferredMessageClaim(
                        self.id, deferred_handoff.message_id,
                    ),
                    **schedule_claim_scope_for_agent(self, task_local=True),
                )
            except RuntimeCustodyLost as lost:
                if deferred_handoff is not None:
                    deferred_handoff.failure = lost
                raise
            if deferred_handoff is not None:
                # The lane waits through cancellation until this operation
                # finishes, so the inbox also observes a committed handoff.
                deferred_handoff.committed = True

        await self.task_manager.operations_runtime.run(install_retry)
        if self.pending_work.scheduler_wake is not None:
            self.pending_work.scheduler_wake.set()
        return schedule

    async def _schedule_provider_overload_retry(
        self,
        *,
        task_info: TaskInfo,
        delay_minutes: int,
        decision: str,
        pause_id: Optional[str],
        task_query_id: Optional[str],
        timestamp: str,
    ) -> ScheduledMessage:
        retry_at = datetime.now(timezone.utc) + timedelta(minutes=delay_minutes)
        schedule = await self.schedule_provider_cooldown_retry(
            task_info=task_info,
            retry_at=retry_at,
            marker=pause_id or task_query_id or "unknown",
            deferred_handoff=pending_deferred_handoff(),
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.append_history_entry,
            task_info.task.task_id,
            f"Provider-overload retry scheduled for {retry_at.isoformat()}.",
            source=TaskHistorySource.SYSTEM,
            entry_type=TaskHistoryType.QUERY_EVENT,
            importance=TaskHistoryImportance.HIGH,
            timestamp=timestamp,
            related_task_id=task_query_id,
            details={
                "reason": "provider_overload_retry_scheduled",
                "decision": decision,
                "delay_minutes": delay_minutes,
                "retry_at": retry_at.isoformat(),
                "schedule_id": schedule.schedule_id,
                "pause_id": pause_id,
            },
        )
        self.logger.info(
            "[%s] Scheduled provider-overload retry for task %s in %s minutes via %s.",
            self.id,
            task_info.task.task_id,
            delay_minutes,
            schedule.schedule_id,
        )
        return schedule

    async def _send_runtime_pause_query(
        self,
        *,
        task_info: TaskInfo,
        trigger: RecoverablePauseTrigger,
        friendly_reason: str,
        base_tool_call_limit: Optional[int] = None,
        affected_subtask_id: Optional[str] = None,
        affected_agent_id: Optional[str] = None,
        affected_named_agent_type: Optional[str] = None,
    ) -> TaskQuery:
        now_ts = datetime.now(timezone.utc).isoformat()
        allowed_decisions = self._runtime_pause_allowed_decisions(trigger)
        query = TaskQuery(
            query_type=MessageMetaType.REQUEST,
            parent_task_id=task_info.task.task_id,
            message=(
                runtime_pause_identity(
                    task_id=task_info.task.task_id, description=task_info.task.problem_statement,
                    subtask_id=affected_subtask_id, worker=affected_named_agent_type or affected_agent_id,
                )
                + self._runtime_pause_prompt(friendly_reason, trigger=trigger)
            ),
            query_reason=TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE,
            allowed_decisions=allowed_decisions,
            recoverable_pause_trigger=trigger,
        )
        record = await self.task_manager.operations_runtime.run(
            self.task_manager.create_recoverable_pause,
            task_info.task.task_id,
            trigger=trigger,
            friendly_reason=friendly_reason,
            task_query_id=query.task_query_id,
            affected_subtask_id=affected_subtask_id,
            affected_agent_id=affected_agent_id,
            affected_named_agent_type=affected_named_agent_type,
            base_tool_call_limit=base_tool_call_limit,
            partial_tool_call_limit=self._partial_tool_call_limit(base_tool_call_limit),
            timestamp=now_ts,
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.add_task_query,
            task_info.task.task_id,
            query,
            agent_name=self.name,
            agent_id=self.id,
            timestamp=now_ts,
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.update_main_task_state,
            task_info.task.task_id,
            ProgressState.PAUSED,
            now_ts,
        )
        plan_id = await self.task_manager.operations_runtime.run(
            self.task_manager.plan_coordinator.get_task_plan_id, task_info.task.task_id
        )
        if plan_id:
            await self.task_manager.operations_runtime.run(
                self.task_manager.plan_coordinator.record_plan_action,
                task_info.task.task_id,
                PlanActionType.PAUSE_TASK,
                f"Paused task for requester guidance: {friendly_reason}",
                status=PlanActionStatus.PENDING,
                reason=trigger.value,
                related_task_id=affected_subtask_id,
                user_visible=True,
                details={
                    "pause_id": record.pause_id,
                    "task_query_id": query.task_query_id,
                },
                agent_name=self.name,
                agent_id=self.id,
                timestamp=now_ts,
            )

        outgoing_meta = await build_outgoing_meta(
            llm_meta=MessageMeta(conversation_id=task_info.meta.conversation_id),
            incoming_meta=task_info.meta,
            content=query,
            from_agent_name=self.name,
        )
        header = await construct_header(
            comms_message=CommsMessage(msg_content=query, msg_meta=outgoing_meta),
            explicit_to_path=None,
            route_response_to_self=False,
            agent_id=self.id,
            team_id=self.team_id,
            named_agent_type_queue_map=self.named_agent_type_queue_map,
            agent_id_by_name=self.runtime_housekeeping.agent_id_by_name,
            logger=self.logger,
        )
        routing_key = await resolve_outgoing_routing(
            content=query,
            header=header,
            incoming_header=task_info.header,
            incoming_meta=task_info.meta,
            logger=self.logger,
            agent_id=self.id,
        )
        out_envelope = MessageEnvelope(
            msg_content=query, msg_meta=outgoing_meta, msg_header=header
        )
        from custom_agents.protocol1_work import send_agent_outbound

        await send_agent_outbound(
            self,
            message=out_envelope,
            routing_key=routing_key,
        )
        return query

    async def _send_paused_subtask_response(
        self,
        *,
        task_request: Task,
        msg_header: MessageHeader,
        msg_meta: MessageMeta,
        error_message: str,
        trigger: RecoverablePauseTrigger,
        handover: Optional[str] = None,
    ) -> Task:
        paused_at = datetime.now(timezone.utc).isoformat()
        error_list = list(task_request.errors or [])
        if error_message not in error_list:
            error_list.append(error_message)
        task_state = list(task_request.task_state or [])
        task_state.append((ProgressState.PAUSED, paused_at))
        paused_task = Task(
            task_id=task_request.task_id,
            parent_task_id=task_request.parent_task_id,
            task_state=task_state,
            task_type=MessageMetaType.RESPONSE,
            problem_statement=task_request.problem_statement,
            errors=error_list,
            answer=build_paused_subtask_answer(
                error_message,
                handover=handover,
                rules=getattr(getattr(self, "_telemetry_capture_settings", None), "rules", None),
            ),
        )
        paused_task.execution_history.append(
            TaskHistoryEntry(
                summary=error_message,
                entry_type=TaskHistoryType.ERROR_EVENT,
                importance=TaskHistoryImportance.CRITICAL,
                timestamp=paused_at,
                agent_name=self.name,
                agent_id=self.id,
                details={
                    "reason": "recoverable_runtime_pause",
                    "trigger": trigger.value,
                    "named_agent_type": self.named_agent_type,
                },
            )
        )
        outgoing_meta = await build_outgoing_meta(
            llm_meta=MessageMeta(conversation_id=msg_meta.conversation_id),
            incoming_meta=msg_meta,
            content=paused_task,
            from_agent_name=self.name,
        )
        header = await construct_header(
            comms_message=CommsMessage(msg_content=paused_task, msg_meta=outgoing_meta),
            explicit_to_path=None,
            route_response_to_self=False,
            agent_id=self.id,
            team_id=self.team_id,
            named_agent_type_queue_map=self.named_agent_type_queue_map,
            agent_id_by_name=self.runtime_housekeeping.agent_id_by_name,
            logger=self.logger,
        )
        routing_key = await resolve_outgoing_routing(
            content=paused_task,
            header=header,
            incoming_header=msg_header,
            incoming_meta=msg_meta,
            logger=self.logger,
            agent_id=self.id,
        )
        from custom_agents.protocol1_work import send_agent_outbound

        await send_agent_outbound(
            self,
            message=MessageEnvelope(
                msg_content=paused_task, msg_meta=outgoing_meta, msg_header=header
            ),
            routing_key=routing_key,
        )
        return paused_task

    async def _send_after_action_report_followup(
        self,
        *,
        report: AfterActionReport,
        source_task: Task,
        incoming_header: MessageHeader,
        incoming_meta: MessageMeta,
    ) -> bool:
        """Send a non-blocking AfterActionReport follow-up through the reply path."""
        if not source_task.parent_task_id:
            self.logger.warning(
                "[%s] Skipping AfterActionReport %s for top-level task %s; "
                "AAR follow-ups are currently specialist-to-manager messages only.",
                self.id,
                report.report_id,
                source_task.task_id,
            )
            return False
        # The report is about this task: its links come from the task, never
        # from the model, because the delegating agent records it for the
        # person that task's parent works for (after_action_report_identity).
        if (report.source_task_id or source_task.task_id) != source_task.task_id or (
            report.parent_task_id or source_task.parent_task_id
        ) != source_task.parent_task_id:
            self.logger.warning(
                "[%s] AfterActionReport %s named other task links than its own task; using the task's. "
                "event=after_action_report_links_replaced named_source_task_id=%s named_parent_task_id=%s "
                "source_task_id=%s parent_task_id=%s",
                self.id,
                report.report_id,
                report.source_task_id,
                report.parent_task_id,
                source_task.task_id,
                source_task.parent_task_id,
            )
        report.source_task_id = source_task.task_id
        report.parent_task_id = source_task.parent_task_id
        if not report.source_agent_id:
            report.source_agent_id = self.id
        if not report.source_agent_name:
            report.source_agent_name = self.name
        if not report.source_named_agent_type:
            report.source_named_agent_type = self.named_agent_type

        report_comms = CommsMessage(msg_content=report, msg_meta=MessageMeta())
        header = await construct_header(
            comms_message=report_comms,
            explicit_to_path=None,
            route_response_to_self=False,
            agent_id=self.id,
            team_id=self.team_id,
            named_agent_type_queue_map=self.named_agent_type_queue_map,
            agent_id_by_name=self.runtime_housekeeping.agent_id_by_name,
            logger=self.logger,
        )
        meta = await build_outgoing_meta(
            llm_meta=report_comms.msg_meta,
            incoming_meta=incoming_meta,
            content=report,
            from_agent_name=self.name,
        )
        routing_key = await resolve_outgoing_routing(
            content=report,
            header=header,
            incoming_header=incoming_header,
            incoming_meta=incoming_meta,
            logger=self.logger,
            agent_id=self.id,
        )
        if not routing_key or routing_key == RoutingType.NULL_ROUTE.value:
            self.logger.warning(
                "[%s] Could not route AfterActionReport %s for source_task_id=%s parent_task_id=%s.",
                self.id,
                report.report_id,
                report.source_task_id,
                report.parent_task_id,
            )
            return False

        from custom_agents.protocol1_work import send_agent_outbound

        await send_agent_outbound(
            self,
            message=MessageEnvelope(
                msg_content=report, msg_meta=meta, msg_header=header
            ),
            routing_key=routing_key,
        )
        self.logger.info(
            "[%s] Sent AfterActionReport %s for source_task_id=%s parent_task_id=%s to %s.",
            self.id,
            report.report_id,
            report.source_task_id,
            report.parent_task_id,
            routing_key,
        )
        return True

    async def handle_after_action_report(
        self,
        report: AfterActionReport,
        msg_header: MessageHeader,
        msg_meta: MessageMeta,
    ) -> None:
        """Record AAR follow-up context without depending on active task state.

        The report is recorded for the person its work was for, from verified
        identity only (``custom_agents.after_action_report_identity``); a
        report that cannot be tied to them is not recorded (logged there).
        """
        from custom_agents.after_action_report_identity import reported_work_identity

        if not report.source_agent_id:
            report.source_agent_id = msg_header.from_agent_id
        if not report.source_agent_name:
            report.source_agent_name = getattr(msg_meta, "from_agent_name", None)
        target_task_id = report.parent_task_id or report.source_task_id
        parent = (
            await self.task_manager.operations_runtime.run(self.task_manager.get_task_info, target_task_id)
            if target_task_id
            else None
        )
        identity = await asyncio.to_thread(
            reported_work_identity,
            self,
            report=report,
            report_meta=msg_meta,
            parent_meta=parent.meta if parent is not None else None,
        )
        if identity is None:
            return
        recorded = await self.task_manager.operations_runtime.run(
            self.task_manager.after_action_report_coordinator.record_after_action_report,
            report,
            identity=identity,
            agent_name=report.source_agent_name
            or getattr(msg_meta, "from_agent_name", None),
            agent_id=report.source_agent_id or msg_header.from_agent_id,
            timestamp=getattr(msg_header, "timestamp", None),
        )
        if recorded is None:
            self.logger.warning(
                "[%s] AfterActionReport %s could not be associated with active or archived task state "
                "(source_task_id=%s parent_task_id=%s).",
                self.id,
                report.report_id,
                report.source_task_id,
                report.parent_task_id,
            )
            return
        if (
            recorded.accepted
            and recorded.batch is not None
            and (recorded.schedule_required or recorded.batch.scheduled_message_id)
        ):
            await self.schedule_after_action_report_batch_review(recorded.batch)
        self.logger.info(
            "[%s] Recorded AfterActionReport %s for manager review on task %s (accepted=%s stale=%s batch_id=%s).",
            self.id,
            report.report_id,
            report.parent_task_id or report.source_task_id,
            recorded.accepted,
            recorded.stale,
            recorded.batch.batch_id if recorded.batch else None,
        )

    async def schedule_after_action_report_batch_review(self, batch) -> Optional[str]:
        """Schedule the batch's review, owned by the person the reports are about.

        The review schedule is runtime-managed and owned by the batch's person
        (none for work for nobody), so the scheduler signs each review run for
        them (``custom_agents.after_action_report_identity``).
        """
        from custom_agents.after_action_report_identity import review_gateway_context

        gateway_context = review_gateway_context(batch)
        if gateway_context is None:
            self.logger.error(
                "[%s] Not scheduling a review of AAR batch %s: it was saved without a verified person. "
                "event=after_action_review_not_scheduled_unverified",
                self.id,
                batch.batch_id,
            )
            return None
        schedule_id = batch.scheduled_message_id or new_id("sched_aar")
        review_task_id = batch.scheduled_review_task_id or new_id("task_aar_review")
        if self.stores.schedule_store is None:
            self.stores.schedule_store = ScheduleStore(
                db_path=self.task_manager.db_path,
                logger=self.logger,
                storage_settings=self.task_manager.storage_settings,
                default_cron_timezone=self.instance_timezone,
            )
        review_task = await self.task_manager.operations_runtime.run(
            self.task_manager.after_action_report_coordinator.build_after_action_report_batch_review_task,
            batch.batch_id,
            task_id=review_task_id,
        )
        if review_task is None:
            self.logger.warning(
                "[%s] Could not build scheduled AAR review task for batch %s.",
                self.id,
                batch.batch_id,
            )
            return None
        scheduled = ScheduledMessage(
            schedule_id=schedule_id,
            schedule_name=f"{AFTER_ACTION_REPORT_REVIEW_SCHEDULE_NAME_PREFIX}{batch.batch_id}",
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.AFTER_ACTION_REPORT_REVIEW,
            payload=review_task,
            payload_header=MessageHeader(
                from_agent_id=self.id,
                to_routing_path=RoutingType.SELF_ROUTE.value,
                agent_signature="",
                verified_issuer_kind="scheduler",
            ),
            payload_meta=MessageMeta(
                from_agent_name=self.name,
                requester_type=RequesterType.TIMER_REQUESTER,
                is_response_requested=False,
                gateway_context=gateway_context,
            ),
            repeat_count=1,
            next_fire_at=batch.scheduled_review_at,
        )
        await self.task_manager.operations_runtime.run(
            self.stores.schedule_store.add,
            scheduled,
            **schedule_claim_scope_for_agent(self),
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.after_action_report_coordinator.mark_after_action_report_batch_scheduled,
            batch.batch_id,
            scheduled_message_id=schedule_id,
            scheduled_review_task_id=review_task.task_id,
        )
        if self.pending_work.scheduler_wake is not None:
            self.pending_work.scheduler_wake.set()
        self.logger.info(
            "[%s] Scheduled AAR batch review task %s via schedule %s for batch %s at %s.",
            self.id,
            review_task.task_id,
            schedule_id,
            batch.batch_id,
            batch.scheduled_review_at,
        )
        return schedule_id

    async def _complete_task_and_schedule_aar_review(
        self, task_id: str, timestamp: str
    ) -> None:
        from custom_agents.task_terminalization_runtime import run_complete_task

        outcome = await run_complete_task(
            self,
            task_id,
            timestamp,
            post_write_event="task_complete_post_write_error",
            custody_moved_event="task_complete_custody_moved",
        )
        for batch in outcome.aar_batches:
            await self.schedule_after_action_report_batch_review(batch)

    def _setup_team_lead_queues(self):
        """Sets up queue mappings for team lead agents."""
        for named_type in _local_named_agent_types(
            self.protocol1.local_team_runtime,
            self.named_agent_type,
        ):
            self.named_agent_type_queue_map[named_type] = f"{self.team_id}_{named_type}"

        # Also include the user queue
        # user_queue_key = f'{self.team_id}_{self.user_name_postfix}'
        # self.named_agent_type_queue_map[user_queue_key] = user_queue_key

    def create_strands_agent(self, *, keep_loaded_tools: bool = False):
        """Create the main Strands agent (``strands_runtime.strands_agent``) with its tool state.

        ``keep_loaded_tools`` carries the groups loaded for the current task
        over to the new agent, for a model rebuild in the middle of a task.
        """
        try:
            previous = self.strands_runtime.strands_parts
            loaded = previous.loaded if keep_loaded_tools and previous is not None else None
            parts = build_strands_parts(self, agent_class=Agent, loaded=loaded)
            self.strands_runtime.strands_parts = parts
            self.strands_runtime.strands_agent = parts.agent
            self.logger.info(
                f"[{self.id}] Strands Agent created with {len(self.tools)} tools and {len(self.plugins)} plugins"
            )
        except Exception as e:
            self.logger.error(f"[{self.id}] Failed to create Strands Agent: {e}")
            raise

    def apply_runtime_llm_override(
        self,
        provider: str,
        model_id: str,
        *,
        reasoning_effort: Any = _UNSET,
        reasoning_summary: Any = _UNSET,
        litellm_api_mode: Any = _UNSET,
        context_window_tokens: Any = _UNSET,
        supports_image_input: Any = _UNSET,
        supports_audio_input: Any = _UNSET,
        supports_file_input: Any = _UNSET,
        source: str = "persistent_override",
    ) -> None:
        overrides: dict[str, Any] = {
            "provider": provider,
            "model_id": model_id,
        }
        optional_values = {
            "reasoning_effort": reasoning_effort,
            "reasoning_summary": reasoning_summary,
            "litellm_api_mode": litellm_api_mode,
            "context_window_tokens": context_window_tokens,
            "supports_image_input": supports_image_input,
            "supports_audio_input": supports_audio_input,
            "supports_file_input": supports_file_input,
        }
        overrides.update(
            {
                field: value
                for field, value in optional_values.items()
                if value is not _UNSET
            }
        )
        UniversalAgent.apply_runtime_llm_profile(
            self,
            runtime_llm_profile_from_agent(
                self,
                overrides=overrides,
                reset_model_specific_fields=True,
            ),
            source=source,
        )

    def probe_runtime_llm_profile(
        self,
        profile: RuntimeLLMProfile | dict[str, Any],
        *,
        request_settings: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build and invoke a tool-free candidate before changing durable state."""
        candidate = RuntimeLLMProfile.model_validate(profile)
        model = self.configure_model_for_profile(candidate, request_settings=request_settings)
        timeout = self.request_timeout_seconds if request_settings is None else request_settings["request_timeout_seconds"]
        probe_result = probe_strands_model(
            model,
            timeout_seconds=float(
                timeout or LLM_DEFAULTS.request_timeout_seconds.value
            ),
        )
        return {
            **probe_result,
            "ready": True,
            "provider": candidate.provider,
            "model_id": candidate.model_id,
            "litellm_api_mode": candidate.litellm_api_mode,
        }

    def _load_visible_memory_ids_for_compaction(
        self,
        team_id: Optional[str],
        owner_canonical_user_id: Optional[str],
    ) -> set[str]:
        """Return memory IDs (coremem:<id>, usermem:<id>) visible to this team and person."""
        repo = getattr(self.stores, "pinned_memory_repository", None)
        if repo is None:
            return set()
        now_utc = datetime.now(timezone.utc).isoformat()
        visible: set[str] = set()
        resolved_team = str(team_id or self.team_id or "").strip()
        if resolved_team:
            for row in repo.list_coremem(team_id=resolved_team, now_utc=now_utc) or ():
                mid = getattr(row, "memory_id", None)
                if mid is not None:
                    visible.add(f"coremem:{mid}")
        resolved_person = str(owner_canonical_user_id or "").strip()
        if resolved_person:
            for row in repo.list_usermem(canonical_user_id=resolved_person, now_utc=now_utc) or ():
                mid = getattr(row, "memory_id", None)
                if mid is not None:
                    visible.add(f"usermem:{mid}")
        return visible

    def _enqueue_pre_compaction_memory_review(
        self,
        store: Any,
        thread: Mapping[str, Any],
        turns_to_compact: Sequence[Mapping[str, Any]],
    ) -> None:
        """Enqueue a bounded MemReview job before compaction advances past unreviewed turns."""
        review_store = getattr(self.stores, "memory_review_store", None)
        if review_store is None or not self.team_id:
            return
        job_ref = enqueue_pre_compaction_review_job(
            memory_review_store=review_store,
            conversation_store=store,
            team_id=self.team_id,
            named_agent_type=self.named_agent_type,
            agent_id=self.id,
            is_team_lead=self.is_team_lead,
            agent_definition_workload_profile=self.agent_definition_workload_profile,
            thread=thread,
            turns_to_compact=turns_to_compact,
            memory_config=self.memory_config,
            logger=self.logger,
        )
        if job_ref is not None:
            self._dispatch_memory_review_job(job_ref)

    def rebuild_runtime_llm_components(self) -> None:
        """Rebuild every component whose behavior depends on the active model profile."""

        self.strands_runtime.strands_model = self.configure_model()
        self.stores.conversation_compactor = build_conversation_compactor(
            self.conversation_compactor_type,
            config=ConversationCompactionConfig(
                context_window_tokens=self.resolved_context_window_tokens(),
                trigger_ratio=self.context_compaction_trigger_ratio,
                target_ratio=self.context_compaction_target_ratio,
                min_recent_turns=self.context_compaction_min_recent_turns,
                max_recent_turns=self.context_compaction_max_recent_turns,
                trigger_turn_count=self.context_compaction_trigger_turn_count,
                trigger_message_count=self.context_compaction_trigger_message_count,
                workload_profile=self.context_compaction_workload_profile,
                max_active_history_tokens=self.context_compaction_max_active_history_tokens,
                target_active_history_tokens=self.context_compaction_target_active_history_tokens,
                target_recent_turns=self.context_compaction_target_recent_turns,
                min_batch_turns=self.context_compaction_min_batch_turns,
                warm_compaction_enabled=self.context_compaction_warm_compaction_enabled,
                compaction_timeout_seconds=self.context_compaction_timeout_seconds,
                compaction_model_provider=self.compaction_model_provider,
                compaction_model_id=self.compaction_model_id,
                default_model_provider=self.model_provider,
                default_model_id=self.model_id,
                temperature=self.temperature,
                reasoning_effort=self.reasoning_effort,
                prompt_caching=self.prompt_caching,
                litellm_api_base=self.litellm_api_base,
                litellm_api_mode=self.litellm_api_mode,
                openai_codex=self.openai_codex,
                xai_oauth=self.xai_oauth,
                instance_root=infer_instance_root(self),
                saved_outputs=SavedOutputRetention.for_agent(self),
                load_valid_memory_ids=self._load_visible_memory_ids_for_compaction,
                pre_compaction_review_hook=self._enqueue_pre_compaction_memory_review,
                post_compaction_dream_hook=(
                    make_post_compaction_dream_hook(
                        self.stores.dream_topic_repository,
                        self.stores.dream_recall_ranker,
                        stores=self.stores,
                        task_manager=self.task_manager,
                        logger_=self.logger,
                    )
                    if dream_consolidation_enabled(self.memory_config)
                    else None
                ),
            ),
            logger=self.logger,
        )
        self.stores.conversation_summary_generator = build_conversation_summary_generator(
            self.conversation_summary_generator_type,
            config=self._conversation_summary_config(),
            logger=self.logger,
        )
        self._create_context_engine()
        # Running turns keep the Strands agent they started with until their
        # next model call, when they take a new one (custom_agents.turn_registry.pin_turn_strands).
        self.strands_runtime.strands_generation += 1
        self.create_strands_agent(keep_loaded_tools=True)

    def apply_runtime_llm_profile(
        self,
        profile: RuntimeLLMProfile | dict[str, Any],
        *,
        source: str = "persistent_override",
    ) -> None:
        """Apply one complete model profile and restore the old runtime on failure."""
        candidate = RuntimeLLMProfile.model_validate(profile)
        previous = runtime_llm_profile_from_agent(self)
        changed_fields = [
            field
            for field in (*MODEL_TUNING_FIELDS, *MODEL_CAPABILITY_FIELDS)
            if getattr(previous, field) != getattr(candidate, field)
        ]
        if previous.provider != candidate.provider:
            changed_fields.insert(0, "provider")
        if previous.model_id != candidate.model_id:
            changed_fields.insert(
                1 if changed_fields and changed_fields[0] == "provider" else 0,
                "model_id",
            )
        if not changed_fields:
            return

        rebuild_required = any(
            field in {"provider", "model_id", *MODEL_TUNING_FIELDS}
            for field in changed_fields
        )
        previous_store_llm = self.stores.snapshot_llm_components()
        previous_strands_llm = self.strands_runtime.snapshot_llm_components()

        self.model_provider = candidate.provider
        self.model_id = candidate.model_id
        for field in (*MODEL_TUNING_FIELDS, *MODEL_CAPABILITY_FIELDS):
            setattr(self, field, getattr(candidate, field))

        try:
            if rebuild_required:
                self.rebuild_runtime_llm_components()
        except Exception:
            self.model_provider = previous.provider
            self.model_id = previous.model_id
            for field in (*MODEL_TUNING_FIELDS, *MODEL_CAPABILITY_FIELDS):
                setattr(self, field, getattr(previous, field))
            self.stores.restore_llm_components(previous_store_llm)
            self.strands_runtime.restore_llm_components(previous_strands_llm)
            self.logger.exception(
                "[%s] Failed to apply runtime LLM profile from %s; restored %s/%s.",
                self.id,
                source,
                previous.provider,
                previous.model_id,
            )
            raise

        log = (
            self.logger.info
            if source.startswith("persistent")
            else self.logger.warning
        )
        log(
            "[%s] Runtime LLM profile changed from %s: %s/%s -> %s/%s; fields=%s",
            self.id,
            source,
            previous.provider,
            previous.model_id,
            candidate.provider,
            candidate.model_id,
            ",".join(changed_fields),
        )

    def apply_runtime_context_dump_settings(
        self,
        *,
        enabled: bool,
        mode: str,
        source: str = "runtime_control",
    ) -> dict[str, Any]:
        normalized_mode = str(mode or "on_error").strip().lower()
        if normalized_mode not in {"always", "on_error", "on_budget_warning"}:
            raise ValueError(
                "Context dump mode must be one of: always, on_error, on_budget_warning."
            )

        debug_config = copy.deepcopy(self.debug or {})
        context_dump = merge_context_debug_dump_config(debug_config.get("context_dump"))
        context_dump["enabled"] = bool(enabled)
        context_dump["mode"] = normalized_mode
        debug_config["context_dump"] = context_dump
        self.debug = debug_config

        if self.strands_runtime.context_debug_dump_plugin is not None:
            self.strands_runtime.context_debug_dump_plugin.writer.config = (
                merge_context_debug_dump_config(context_dump)
            )

        self.logger.warning(
            "[%s] Runtime context debug dump settings changed from %s: enabled=%s mode=%s",
            self.id,
            source,
            bool(enabled),
            normalized_mode,
        )
        return {"enabled": bool(enabled), "mode": normalized_mode}

    def refresh_persistent_llm_override(self) -> None:
        resolved = load_persistent_llm_override(
            instance_root=self.instance_root,
            explicit_override_path=self.llm_override_path,
            agent_type=self.named_agent_type,
        )
        desired_provider = (
            resolved.get("model_provider")
            if resolved and resolved.get("model_provider")
            else (self.strands_runtime.configured_model_provider or self.model_provider)
        )
        desired_model_id = (
            resolved.get("model_id")
            if resolved and resolved.get("model_id")
            else (self.strands_runtime.configured_model_id or self.model_id)
        )
        configured_model_capabilities = lookup_configured_model_capabilities(
            getattr(self, "model_capabilities", {}) or {},
            provider=desired_provider,
            model_id=desired_model_id,
        )
        override_model_capabilities = lookup_configured_model_capabilities(
            resolved.get("model_capabilities") if resolved else None,
            provider=desired_provider,
            model_id=desired_model_id,
        )
        model_capabilities = {
            **configured_model_capabilities,
            **override_model_capabilities,
        }
        # The tool cap per model reads the override file's map from here, so a
        # model call never reads the file (custom_agents.tool_loading.tool_limit).
        self.strands_runtime.persistent_model_capabilities = resolved.get("model_capabilities") if resolved else None
        configured_model_request_constraints = (
            lookup_configured_model_request_constraints(
                getattr(self, "model_capabilities", {}) or {},
                provider=desired_provider,
                model_id=desired_model_id,
            )
        )
        override_model_request_constraints = (
            lookup_configured_model_request_constraints(
                resolved.get("model_capabilities") if resolved else None,
                provider=desired_provider,
                model_id=desired_model_id,
            )
        )
        overrides: dict[str, Any] = {
            "provider": desired_provider,
            "model_id": desired_model_id,
        }
        for field in MODEL_TUNING_FIELDS:
            if resolved and field in resolved:
                overrides[field] = resolved[field]
        for field in MODEL_CAPABILITY_FIELDS:
            if resolved and field in resolved:
                overrides[field] = resolved[field]
            elif field in model_capabilities:
                overrides[field] = model_capabilities[field]
        overrides.update(configured_model_request_constraints)
        overrides.update(override_model_request_constraints)
        profile = runtime_llm_profile_from_agent(
            self,
            overrides=overrides,
            reset_model_specific_fields=(
                desired_provider != self.model_provider
                or desired_model_id != self.model_id
            ),
        )
        self.apply_runtime_llm_profile(
            profile,
            source="persistent_override_file",
        )

    def refresh_skills_plugins(self, force: bool = False) -> None:
        """Refresh filesystem-backed Strands skills when the underlying directory changes."""
        if not self.plugins:
            return

        for plugin in self.plugins:
            if not is_agent_skills_plugin(plugin):
                continue
            self.strands_runtime.skills_fingerprint = refresh_skills_plugin(
                plugin,
                skills_dir=self.skills_dir,
                additional_skill_directories=self.additional_skill_directories,
                excluded_skill_names=self.skill_exclusions,
                prompt_skill_description_limit=self.prompt_skill_description_limit,
                force=force,
                previous_fingerprint=self.strands_runtime.skills_fingerprint,
            )

    async def _construct_header(
        self,
        *,
        comms_message: CommsMessage,
        explicit_to_path: Optional[Union[str, RoutingType]] = None,
        route_response_to_self: bool = False,
    ) -> MessageHeader:
        """Compatibility wrapper for outgoing header construction."""
        return await construct_header(
            comms_message=comms_message,
            explicit_to_path=explicit_to_path,
            route_response_to_self=route_response_to_self,
            agent_id=self.id,
            team_id=self.team_id,
            named_agent_type_queue_map=self.named_agent_type_queue_map,
            agent_id_by_name=self.runtime_housekeeping.agent_id_by_name,
            logger=self.logger,
        )

    def _build_conversation_prompt_context(
        self, task_request: Task, msg_meta: MessageMeta
    ) -> str:
        """Compatibility wrapper for conversation prompt context assembly."""
        return build_conversation_prompt_context(
            conversation_store=self.stores.conversation_store,
            conversation_compactor=self.stores.conversation_compactor,
            task_request=task_request,
            msg_meta=msg_meta,
        )

    async def finalize_conversation_turn(
        self, task_info: TaskInfo, task_status: str
    ) -> None:
        """Commit final conversation data in the task owner's storage lane."""
        await finalize_conversation_turn(
            conversation_store=self.stores.conversation_store,
            conversation_compactor=self.stores.conversation_compactor,
            conversation_artifact_offloader=self.stores.conversation_artifact_offloader,
            task_manager=self.task_manager,
            logger=self.logger,
            agent_id=self.id,
            team_id=self.team_id,
            named_agent_type=self.named_agent_type,
            summary_generator=self.stores.conversation_summary_generator,
            strands_messages=task_strands_messages(task_info.task.task_id),
            task_info=task_info,
            task_status=task_status,
            publish=getattr(self, "_publish_turn_outbound", None),
            agent_name=getattr(self, "name", None),
            schedule_background=background_compaction_scheduler_for_agent(self),
            agent=self,
        )
        await self.notify_context_after_turn(
            task_info=task_info, task_status=task_status
        )

    async def notify_context_after_turn(
        self, *, task_info: TaskInfo, task_status: str
    ) -> None:
        if self.strands_runtime.context_engine is None:
            return
        try:
            await self.task_manager.operations_runtime.run(
                self.strands_runtime.context_engine.after_turn,
                TurnFinalizationRequest(
                    task_info=task_info,
                    task_status=task_status,
                    strands_messages=task_strands_messages(task_info.task.task_id),
                ),
            )
        except Exception as exc:
            self.logger.warning(
                "[%s] ContextEngine after_turn lifecycle hook failed for task %s: %s",
                self.id,
                getattr(task_info.task, "task_id", "unknown"),
                exc,
            )

    def _dispatch_memory_review_job(self, review_job: Any) -> None:
        # Memory maintenance commits on the storage worker. Dispatch and all
        # reads of the agent's routing state stay on the owning event loop.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            owner_loop = self.task_manager.operations_runtime.loop
            if owner_loop is not None and owner_loop.is_running():
                owner_loop.call_soon_threadsafe(
                    self._dispatch_memory_review_job, review_job
                )
                return
        if getattr(review_job, "plugin_id", None) not in DISPATCHED_MEMORY_REVIEW_PLUGIN_IDS:
            return
        if self.named_agent_type == MEM_REVIEW_AGENT_TYPE:
            return
        payload = dict(getattr(review_job, "payload", None) or {})
        if not payload.get("persisted"):
            return
        routing_key = self.named_agent_type_queue_map.get(MEM_REVIEW_AGENT_TYPE)
        if not routing_key:
            routing_key = f"{self.team_id}_{MEM_REVIEW_AGENT_TYPE}"
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self.logger.warning(
                "[%s] Skipping memory review task dispatch for %s because no running event loop is available.",
                self.id,
                getattr(review_job, "job_id", None),
            )
            return
        # The job is saved as queued before this send. If shutdown stops the
        # send, the person's next stale-conversation review still lists the
        # job (scheduled_runtime.prepare_memory_review_schedule).
        start_owned_task(
            self,
            partial(self._publish_memory_review_task, review_job, payload, routing_key),
            name=f"memory-review-dispatch:{getattr(review_job, 'job_id', None)}",
        )

    def _memory_review_task_ttl_seconds(self) -> Optional[float]:
        default_ttl = (
            (AGENT_DEFAULTS.memory.value.get("review") or {}).get(
                "review_task_ttl_seconds"
            )
        ) or 14400
        review_config = {}
        if isinstance(self.memory_config, dict):
            review_config = dict(self.memory_config.get("review") or {})
        raw_ttl = review_config.get("review_task_ttl_seconds", default_ttl)
        if raw_ttl in (None, ""):
            return None
        try:
            ttl_seconds = float(raw_ttl)
        except (TypeError, ValueError):
            self.logger.warning(
                "[%s] Invalid agent.memory.review.review_task_ttl_seconds=%r; using default %s.",
                self.id,
                raw_ttl,
                default_ttl,
            )
            ttl_seconds = float(default_ttl)
        if ttl_seconds <= 0:
            return None
        return ttl_seconds

    async def _publish_memory_review_task(
        self, review_job: Any, payload: dict[str, Any], routing_key: str
    ) -> None:
        dispatch_conversation_id, dispatch_followup_to_task_id, can_dispatch = (
            memory_review_dispatch_conversation(review_job, payload)
        )
        if not can_dispatch:
            self.logger.info(
                "[%s] Deferring post-turn memory review dispatch for %s to scheduled pickup "
                "because the turn has no stored source conversation thread. "
                "event=memory_review_dispatch_deferred reason=no_source_conversation_turn "
                "plugin_id=%s review_kind=%s",
                self.id,
                getattr(review_job, "job_id", None),
                getattr(review_job, "plugin_id", None),
                payload.get("review_kind"),
            )
            return
        if not await delegation_runtime._verify_delegation_target(self, MEM_REVIEW_AGENT_TYPE):
            self.logger.warning(
                "[%s] Skipping memory review task dispatch for %s because no %s worker "
                "could be verified or started. plugin_id=%s routing_key=%s",
                self.id,
                getattr(review_job, "job_id", None),
                MEM_REVIEW_AGENT_TYPE,
                getattr(review_job, "plugin_id", None),
                routing_key,
            )
            return

        gateway_context = None
        raw_gateway_context = payload.get("gateway_context")
        if isinstance(raw_gateway_context, dict):
            try:
                gateway_context = GatewayContext.model_validate(raw_gateway_context)
            except Exception:
                gateway_context = None
        if gateway_context is None:
            gateway_context = GatewayContext()
        # Every post-turn memory review task is fire-and-forget background work,
        # never an interactive user turn awaiting a response.
        gateway_context.delivery_mode = MEMORY_REVIEW_DELIVERY_MODE
        task = Task(
            task_type=MessageMetaType.REQUEST,
            problem_statement=memory_review_task_problem_statement(
                payload,
                memory_config=self.memory_config,
            ),
        )
        review_job_id = str(getattr(review_job, "job_id", "") or "")
        # Bind the dispatched review task to this exact review_job_id so MemReviewAgent
        # cannot pivot to a different queued job (e.g. an audit job) during execution.
        bound_correlation_id = f"memory_review:{review_job_id}" if review_job_id else new_id("memory_review")
        # The turn's own signed context names the person's request, which has
        # usually ended; the review works for their conversation review
        # schedule instead, or waits for its next run (task_context_runtime).
        base_review_meta = MessageMeta(
            from_agent_name=self.name,
            to_named_agent_type=MEM_REVIEW_AGENT_TYPE,
            msg_correlation_id=bound_correlation_id,
            conversation_id=dispatch_conversation_id,
            followup_to_task_id=dispatch_followup_to_task_id,
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=False,
            gateway_context=gateway_context,
        )
        if self.protocol1.work_bridge is not None:
            from custom_agents.scheduled_run_contexts import sign_memory_review_for_protocol1

            review_meta = await sign_memory_review_for_protocol1(
                self,
                base_review_meta,
                person_id=str(payload.get("canonical_user_id") or ""),
                review_job_id=review_job_id,
                root_task_id=task.task_id,
            )
        else:
            # Signing reads the schedule and people stores, so it runs off the loop.
            review_meta = await asyncio.to_thread(
                sign_memory_review,
                self,
                base_review_meta,
                person_id=str(payload.get("canonical_user_id") or ""),
                review_job_id=review_job_id,
            )
        if review_meta is None:
            return
        # Durably bind the dispatched Protocol 1 task_id to this exact review_job_id BEFORE
        # outbound delivery so MemReviewAgent verifies the signed task_id even though Protocol 1
        # omits msg_correlation_id on the wire.
        if review_job_id and getattr(task, "task_id", None):
            stores = getattr(self, "stores", None)
            review_store = (
                getattr(stores, "memory_review_store", None)
                if stores is not None
                else getattr(self, "memory_review_store", None)
            )
            bind_fn = getattr(review_store, "bind_review_job_dispatch_task", None)
            if callable(bind_fn):
                await asyncio.to_thread(
                    bind_fn,
                    review_job_id,
                    dispatch_task_id=str(task.task_id),
                )
        envelope = MessageEnvelope(
            msg_content=task,
            msg_meta=review_meta,
            msg_header=MessageHeader(
                from_agent_id=self.id,
                to_routing_path=routing_key,
                agent_signature="",
            ),
        )
        try:
            ttl_seconds = self._memory_review_task_ttl_seconds()
            from custom_agents.protocol1_work import send_agent_outbound

            await send_agent_outbound(
                self,
                message=envelope,
                routing_key=routing_key,
                ttl_seconds=ttl_seconds,
            )
            self.logger.info(
                "[%s] Dispatched memory review job %s to %s via %s ttl_seconds=%s.",
                self.id,
                getattr(review_job, "job_id", None),
                MEM_REVIEW_AGENT_TYPE,
                routing_key,
                ttl_seconds,
            )
        except Exception as exc:
            self.logger.warning(
                "[%s] Failed to dispatch memory review job %s to %s: %s",
                self.id,
                getattr(review_job, "job_id", None),
                MEM_REVIEW_AGENT_TYPE,
                exc,
            )

    def _conversation_summary_config(self) -> ConversationSummaryConfig:
        return ConversationSummaryConfig(
            summary_model_provider=self.compaction_model_provider,
            summary_model_id=self.compaction_model_id,
            default_model_provider=self.model_provider,
            default_model_id=self.model_id,
            temperature=self.temperature,
            reasoning_effort=self.reasoning_effort,
            prompt_caching=self.prompt_caching,
            litellm_api_base=self.litellm_api_base,
            litellm_api_mode=self.litellm_api_mode,
            openai_codex=self.openai_codex,
            xai_oauth=self.xai_oauth,
            instance_root=infer_instance_root(self),
        )

    def configure_model(self):
        """Configures and returns the appropriate Strands model based on provider."""
        return self.configure_model_for_profile(runtime_llm_profile_from_agent(self))

    def configure_model_for_profile(
        self, profile: RuntimeLLMProfile, *, request_settings: Mapping[str, Any] | None = None
    ):
        """Build a Strands model for a candidate profile without mutating live state."""
        # Instance-baseline tests use the candidate configuration's endpoint
        # and request options, rather than the lead's possibly different ones.
        request_fields = (
            "temperature", "max_output_tokens", "stream", "request_timeout_seconds",
            "stream_idle_timeout_seconds", "model_call_timeout_seconds",
            "reasoning_trace_retention_messages", "litellm_api_base", "openai_codex", "xai_oauth",
        )
        request_values = {
            field: getattr(self, field) if request_settings is None else request_settings[field]
            for field in request_fields
        }
        reasoning_effort = (
            resolve_upkeep_reasoning_effort(
                self.prompt_caching,
                profile.reasoning_effort,
                provider=profile.provider,
                model_id=profile.model_id,
            )
            if is_upkeep_agent_type(self.named_agent_type)
            else profile.reasoning_effort
        )
        return build_strands_model(
            StrandsModelFactoryConfig(
                provider=profile.provider,
                model_id=profile.model_id,
                reasoning_effort=reasoning_effort,
                reasoning_summary=profile.reasoning_summary,
                context_window_tokens=profile.context_window_tokens,
                litellm_api_mode=profile.litellm_api_mode,
                **request_values,
                instance_root=infer_instance_root(self),
            )
        )

    def _strands_model_metadata_config(self) -> Dict[str, Any]:
        return {"context_window_limit": self.resolved_context_window_tokens()}

    def _reset_llm_conversation(self):
        """
        Clear Strands conversation and provider state before each new interaction.

        The task manager carries durable execution history, so retaining the
        provider conversation across separate invocations mostly adds stale tool
        results and can poison later turns with oversized context. Clear any
        transient provider metadata at the same boundary so a future adapter
        cannot accidentally carry request state into an unrelated task.

        It acts on the bound turn's Strands agent; this is also where a turn
        takes a new one after a model rebuild (``turn_registry.pin_turn_strands``).
        """
        parts = pin_turn_strands(self)
        strands_agent = parts.agent if parts is not None else self.strands_runtime.strands_agent
        if not strands_agent:
            return
        messages = getattr(strands_agent, "messages", None)
        if hasattr(messages, "clear"):
            messages.clear()
        model_state = getattr(strands_agent, "_model_state", None)
        if isinstance(model_state, dict):
            model_state.clear()

    async def _dispatch_message(
        self,
        msg_header: MessageHeader,
        msg_content: ContentType,
        msg_meta: MessageMeta,
        *,
        message_handled_at: Optional[str] = None,
        source_queue_name: Optional[str] = None,
        message_stored_at: Optional[datetime] = None,
    ) -> None:
        from custom_agents.access_runtime import ensure_meta_issuer_known

        await ensure_meta_issuer_known(self, msg_meta)
        if isinstance(msg_content, ControlInstruction):
            await self.handle_control_message(
                control_instruction=msg_content,
                msg_header=msg_header,
                msg_meta=msg_meta,
            )
        elif isinstance(msg_content, AgentCreationRequest):
            self.handle_agent_creation_request(
                msg_content, msg_header=msg_header, msg_meta=msg_meta
            )
        elif isinstance(msg_content, AgentStatus):
            self._ignore_agent_status(msg_content, msg_header, msg_meta)
        elif isinstance(msg_content, AfterActionReport):
            await self.handle_after_action_report(
                report=msg_content, msg_header=msg_header, msg_meta=msg_meta
            )
        elif isinstance(msg_content, DelegatedTaskClaimedV1):
            from custom_agents.delegated_work_runtime import handle_delegated_task_claimed

            await handle_delegated_task_claimed(
                self,
                claim=msg_content,
                msg_header=msg_header,
                msg_meta=msg_meta,
            )
        elif isinstance(msg_content, Task):
            if msg_content.task_type is MessageMetaType.RESPONSE:
                await task_message_runtime._handle_task_response(
                    self,
                    sub_task_response=msg_content,
                    msg_header=msg_header,
                    msg_meta=msg_meta,
                )
            elif msg_content.task_type == MessageMetaType.REQUEST:
                # Synthetic protocol 1 report/escalation Task(REQUEST) envelopes admitted via
                # deferred_inbox run with protocol1_custody=True, awaiting_custody=False so
                # they never touch legacy runtime_task_custody or emit bogus task.claimed frames (C31).
                is_protocol1_synthetic = self.protocol1.work_bridge is not None and (
                    source_queue_name == "deferred"
                    or getattr(msg_meta, "manager_escalation", None) is not None
                )
                req_kwargs: dict[str, Any] = {}
                if is_protocol1_synthetic:
                    req_kwargs["protocol1_custody"] = True
                    req_kwargs["awaiting_custody"] = False
                await self.handle_task_request(
                    task_request=msg_content,
                    msg_header=msg_header,
                    msg_meta=msg_meta,
                    message_handled_at=message_handled_at,
                    source_queue_name=source_queue_name,
                    message_stored_at=message_stored_at,
                    **req_kwargs,
                )
            else:
                self.logger.warning(
                    f"[{self.id}] Received Task message with unknown task_type: {msg_content.task_type}"
                )
        elif isinstance(msg_content, TaskQuery):
            await task_message_runtime._handle_task_query_message(
                self,
                task_query_msg=msg_content,
                incoming_msg_header=msg_header,
                incoming_msg_meta=msg_meta,
                message_stored_at=message_stored_at,
            )
        elif isinstance(msg_content, SecureCredentialCollectionResult):
            await self.handle_secure_credential_collection_result(
                credential_result=msg_content,
                incoming_msg_header=msg_header,
                incoming_msg_meta=msg_meta,
            )
        elif isinstance(msg_content, ToolSetupResultV1):
            await tool_setup_runtime.handle_tool_setup_result(
                self,
                setup_result=msg_content,
                incoming_msg_header=msg_header,
                incoming_msg_meta=msg_meta,
            )
        else:
            self.logger.warning(
                f"[{self.id}] Unhandled message content type: {type(msg_content).__name__}"
            )

    def _turn_action_from_outbox_record(self, record: Any) -> TurnAction:
        action_payload = dict(record.payload_json.get("action") or {})
        # The full batch was validated before persistence. Recovery reads one
        # action, which may require a later response in its original batch.
        return _TURN_ACTION_ADAPTER.validate_python(action_payload)

    async def _ensure_turn_action_source_task(
        self,
        *,
        source_task_id: Optional[str],
        incoming_content: ContentType,
        incoming_header: MessageHeader,
        incoming_meta: MessageMeta,
    ) -> bool:
        """Ensure direct process_llm_interaction callers still get a durable outbox source."""
        if not source_task_id:
            return False
        if (
            await self.task_manager.operations_runtime.run(
                self.task_manager.get_task_info, source_task_id
            )
            is not None
        ):
            return True

        if isinstance(incoming_content, Task):
            source_task = incoming_content
        else:
            source_task = Task(
                task_id=source_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement=(
                    f"Runtime source placeholder for {incoming_content.__class__.__name__} "
                    f"{incoming_content.get_id()}."
                ),
            )

        # Admitted like any task: its owner comes from verified identity only.
        owner_person_id = await asyncio.to_thread(verified_meta_person_id, self, incoming_meta)
        accepted = await self.task_manager.operations_runtime.run(
            self.task_manager.add_task, source_task, incoming_header, incoming_meta,
            owner_person_id=owner_person_id,
        )
        if not accepted:
            return False

        queued_task_id = await self.task_manager.operations_runtime.run(
            self.task_manager.get_next_task_to_process,
        )
        if queued_task_id and queued_task_id != source_task_id:
            self.logger.warning(
                "[%s] Direct runtime action source registration dequeued unexpected task %s while preparing %s.",
                self.id,
                queued_task_id,
                source_task_id,
            )
        await self.task_manager.operations_runtime.run(
            self.task_manager.update_main_task_state,
            source_task_id,
            ProgressState.IN_PROGRESS,
            datetime.now(timezone.utc).isoformat(),
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.append_history_entry,
            source_task_id,
            "Registered direct process_llm_interaction source task for runtime action outbox execution.",
            entry_type=TaskHistoryType.PLAN_EVENT,
            importance=TaskHistoryImportance.NORMAL,
            agent_name=self.name,
            agent_id=self.id,
            details={"event": "direct_invocation_outbox_source_registered"},
        )
        return True

    async def drain_due_turn_action_outbox(self, lane: str = MAIN_LANE) -> bool:
        """Retry the lane's saved turn actions that are due; whether a batch was retried.

        A batch is retried in its request's lane, as that request's work
        (``runtime_context.task_work``): a delegation it retries names the
        request as its parent (``delegation_runtime``), never whichever task
        the drain's context held (PR #57 review).
        """
        await self.task_manager.operations_runtime.run(
            self.task_manager.runtime_operations_coordinator.mark_stale_dispatching_turn_actions,
            stale_after_seconds=self._turn_action_outbox_float(
                "dispatching_stale_after_seconds", 30.0
            ),
        )
        due_records = await self.task_manager.operations_runtime.run(
            self.task_manager.runtime_operations_coordinator.due_turn_action_retry_records,
        )
        for due_record in due_records:
            if await lane_of(self, due_record.source_task_id) != lane:
                continue
            with TURN_CONTEXT_PORT.require().task_work(due_record.source_task_id):
                if await self._retry_due_turn_action_batch(due_record):
                    return True
        return False

    async def _retry_due_turn_action_batch(self, due_record: Any) -> bool:
        """Retry one due batch from ``due_record`` on; False when there was nothing to retry."""
        batch = await self.task_manager.operations_runtime.run(
            self.task_manager.runtime_operations_coordinator.get_turn_action_batch, due_record.batch_id
        )
        if batch is None:
            return False
        source_info = await self.task_manager.operations_runtime.run(
            self.task_manager.get_task_info, due_record.source_task_id
        )
        if source_info is None:
            await self.task_manager.operations_runtime.run(
                self.task_manager.runtime_operations_coordinator.mark_turn_action_record,
                due_record.action_id,
                status="failed_terminal",
                recoverability="terminal",
                last_error="Source task is no longer active.",
            )
            return False
        await self.task_manager.operations_runtime.run(
            self.task_manager.runtime_operations_coordinator.mark_turn_action_batch_status,
            batch.batch_id,
            "retrying",
            current_action_index=due_record.action_index,
        )
        records = await self.task_manager.operations_runtime.run(
            self.task_manager.runtime_operations_coordinator.list_turn_action_records, batch.batch_id
        )
        root_task_id = (
            await self.task_manager.operations_runtime.run(
                self.task_manager.runtime_operations_coordinator.resolve_root_task_id, due_record.source_task_id
            )
            or due_record.source_task_id
        )
        coordinator = self.get_runtime_coordinator()
        is_peer_batch = any(
            isinstance((getattr(rec, "payload_json", None) or {}).get("peer_question_context"), dict)
            for rec in records
        )
        lease = None
        try:
            lease = await self.task_manager.operations_runtime.run(
                coordinator.begin_batch,
                root_task_id=root_task_id,
                source_task_id=due_record.source_task_id,
                batch_id=batch.batch_id,
            )
            for record in records:
                if record.action_index < due_record.action_index:
                    continue
                if record.status in TURN_ACTION_DONE_STATUSES:
                    continue
                if record.status == "blocked":
                    await self.task_manager.operations_runtime.run(
                        self.task_manager.runtime_operations_coordinator.mark_turn_action_record,
                        record.action_id,
                        status="pending",
                    )
                action = self._turn_action_from_outbox_record(record)
                retry_content, retry_header, retry_meta = (
                    await turn_action_outbox_runtime.reconstruct_retry_incoming_context(
                        self, record, source_info
                    )
                )
                await turn_action_outbox_runtime._execute_turn_action_with_recovery(
                    self,
                    batch_id=batch.batch_id,
                    record_id=record.action_id,
                    action=action,
                    incoming_content=retry_content,
                    incoming_header=retry_header,
                    incoming_meta=retry_meta,
                )
                await self.task_manager.operations_runtime.run(
                    coordinator.interrupt_if_requested,
                    lease.lease_id if lease is not None else None,
                    batch.batch_id,
                    record.action_index,
                )
            await self.task_manager.operations_runtime.run(
                self.task_manager.runtime_operations_coordinator.mark_turn_action_batch_status,
                batch.batch_id,
                "completed",
            )
            await self.task_manager.operations_runtime.run(
                coordinator.complete_batch,
                lease_id=lease.lease_id if lease is not None else None,
                root_task_id=root_task_id,
                batch_id=batch.batch_id,
                status="completed",
                project_state=not is_peer_batch,
            )
            return True
        except TurnActionRecoveryScheduled:
            if lease is not None:
                await self.task_manager.operations_runtime.run(
                    coordinator.complete_batch,
                    lease_id=lease.lease_id,
                    root_task_id=root_task_id,
                    batch_id=batch.batch_id,
                    # This attempt failed; the outbox owns the pending retry.
                    status="failed",
                    project_state=not is_peer_batch,
                )
            return True
        except RuntimeBatchInterrupted:
            if lease is not None:
                await self.task_manager.operations_runtime.run(
                    coordinator.complete_batch,
                    lease_id=lease.lease_id,
                    root_task_id=root_task_id,
                    batch_id=batch.batch_id,
                    status="interrupted",
                    project_state=not is_peer_batch,
                )
            return True
        except TurnActionRefused as refused:
            # A refused action (a repeated final answer, ua_kernel.turn_errors)
            # ends its task here as in a turn: re-raised, it left the task RETRYING
            # with the main slot held, and nobody was told. Peer-reply failures stay
            # isolated to the peer question and never fail the worker's own task.
            if lease is not None:
                await self.task_manager.operations_runtime.run(
                    coordinator.complete_batch,
                    lease_id=lease.lease_id,
                    root_task_id=root_task_id,
                    batch_id=batch.batch_id,
                    status="failed",
                    project_state=not is_peer_batch,
                )
            if not is_peer_batch:
                await fail_task_after_turn_error(self, due_record.source_task_id, source_info, refused)
            return True
        except Exception:
            if lease is not None:
                await self.task_manager.operations_runtime.run(
                    coordinator.complete_batch,
                    lease_id=lease.lease_id,
                    root_task_id=root_task_id,
                    batch_id=batch.batch_id,
                    status="failed",
                    project_state=not is_peer_batch,
                )
            raise
        return False

    @property
    def deferred_inbox(self) -> DeferredMessageInbox:
        if self._deferred_inbox is None:
            self._deferred_inbox = DeferredMessageInbox(
                owner=DeferredInboxOwner(
                    self.id, self.name, self.team_id, self.named_agent_type
                ),
                repository=self.task_manager.runtime_state_store,
                is_execution_cancelled=lambda task_id: (
                    self.task_manager.operations_runtime.run(
                        self.task_manager.is_execution_cancelled, task_id
                    )
                ),
                logger=self.logger,
                warning_threshold=self.deferred_message_warning_threshold,
                capacity=self.max_deferred_messages,
            )
        return self._deferred_inbox

    async def dispatch_deferred_envelope(self, envelope: MessageEnvelope) -> None:
        """Handle a waiting message in the execution lane of the task it concerns."""
        lane = await self.task_manager.operations_runtime.run(
            partial(lane_for_message, self.task_manager), envelope.msg_content
        )
        async with self.execution_scope(lane):
            await self._dispatch_message(
                msg_header=envelope.msg_header,
                msg_content=envelope.msg_content,
                msg_meta=envelope.msg_meta,
                message_handled_at=datetime.now(timezone.utc).isoformat(),
                source_queue_name="deferred",
                message_stored_at=envelope.msg_header.stored_at,
            )

    def can_continue_pending_work(self) -> bool:
        """Whether the main drain may take its next step (parallel lanes run on their own)."""
        return not (self.paused or self.main_lane_busy or self.should_exit.is_set())

    async def continue_pending_work(self) -> bool:
        """Run one drain pass of the main lane. Only the retained drain calls this.

        ``pending_work_runtime`` keeps that drain in one task, so passes never
        overlap; parallel requests run in lanes of their own
        (``custom_agents.execution_lanes_runtime``).
        """
        return await continue_main_lane(self)

    async def start_parallel_lanes(self) -> None:
        await start_parallel_lanes(self)

    def new_strands_parts(self, loaded: Optional[LoadedTools] = None) -> StrandsParts:
        """A Strands agent of its own for a parallel lane (custom_agents.execution_lanes_runtime).

        ``loaded`` carries the groups the lane's request loaded over to a
        rebuilt agent, as ``create_strands_agent`` does for the main one.
        """
        return build_strands_parts(self, agent_class=Agent, loaded=loaded)

    async def _apply_runtime_content_defaults(
        self,
        generated_content: ContentType,
        incoming_content: ContentType,
    ) -> ContentType:
        """
        Fill reply linkage fields from the inbound message when the model omits them.

        Task and TaskQuery replies often need to preserve task ids or parent-task
        linkage that the runtime already knows. Keeping these defaults in code is
        more reliable than requiring the model to restate them perfectly.
        """
        if isinstance(generated_content, Task):
            if generated_content.task_type == MessageMetaType.RESPONSE and isinstance(
                incoming_content, Task
            ):
                if (
                    "task_id" in generated_content.model_fields_set
                    and generated_content.task_id != incoming_content.task_id
                ):
                    await self._record_runtime_repair_anomaly(
                        "task_response_task_id_corrected",
                        "Task response task_id did not match inbound task; runtime corrected the reply linkage.",
                        related_task_id=incoming_content.task_id,
                        details={
                            "generated_task_id": generated_content.task_id,
                            "expected_task_id": incoming_content.task_id,
                            "content_type": "Task",
                        },
                    )
                generated_content.task_id = incoming_content.task_id
                if incoming_content.parent_task_id:
                    if (
                        "parent_task_id" in generated_content.model_fields_set
                        and generated_content.parent_task_id
                        != incoming_content.parent_task_id
                    ):
                        await self._record_runtime_repair_anomaly(
                            "task_response_parent_task_id_corrected",
                            "Task response parent_task_id did not match inbound task; runtime corrected the reply linkage.",
                            related_task_id=incoming_content.task_id,
                            details={
                                "generated_parent_task_id": generated_content.parent_task_id,
                                "expected_parent_task_id": incoming_content.parent_task_id,
                                "content_type": "Task",
                            },
                        )
                    generated_content.parent_task_id = incoming_content.parent_task_id

        elif isinstance(generated_content, TaskQuery):
            if isinstance(incoming_content, Task):
                if not generated_content.parent_task_id:
                    if "parent_task_id" in generated_content.model_fields_set:
                        await self._record_runtime_repair_anomaly(
                            "task_query_parent_task_id_filled",
                            "TaskQuery request omitted parent_task_id; runtime filled it from the inbound task.",
                            related_task_id=incoming_content.task_id,
                            details={
                                "task_query_id": generated_content.task_query_id,
                                "expected_parent_task_id": incoming_content.task_id,
                                "query_type": generated_content.query_type.value,
                            },
                        )
                    generated_content.parent_task_id = incoming_content.task_id
            elif isinstance(incoming_content, TaskQuery):
                if generated_content.parent_task_id != incoming_content.parent_task_id:
                    if "parent_task_id" in generated_content.model_fields_set:
                        await self._record_runtime_repair_anomaly(
                            "task_query_parent_task_id_corrected",
                            "TaskQuery parent_task_id did not match the inbound query; runtime corrected the reply linkage.",
                            related_task_id=incoming_content.parent_task_id,
                            details={
                                "generated_parent_task_id": generated_content.parent_task_id,
                                "expected_parent_task_id": incoming_content.parent_task_id,
                                "task_query_id": generated_content.task_query_id,
                                "inbound_task_query_id": incoming_content.task_query_id,
                                "query_type": generated_content.query_type.value,
                            },
                        )
                    generated_content.parent_task_id = incoming_content.parent_task_id
                if (
                    generated_content.query_type == MessageMetaType.RESPONSE
                    and "task_query_id" in generated_content.model_fields_set
                    and generated_content.task_query_id
                    != incoming_content.task_query_id
                ):
                    await self._record_runtime_repair_anomaly(
                        "task_query_response_id_corrected",
                        "TaskQuery response task_query_id did not match the inbound query; runtime corrected it.",
                        related_task_id=incoming_content.parent_task_id,
                        details={
                            "generated_task_query_id": generated_content.task_query_id,
                            "expected_task_query_id": incoming_content.task_query_id,
                            "parent_task_id": incoming_content.parent_task_id,
                        },
                    )
                if generated_content.query_type == MessageMetaType.RESPONSE:
                    generated_content.task_query_id = incoming_content.task_query_id

        return generated_content

    def set_exit_flag(self):
        """Signals the agent's main listening loop to exit."""
        self.should_exit.set()

    def set_transport_closed_handler(self, handler: Optional[UnexpectedCloseHandler]) -> None:
        """Install what this agent's process or thread does if its NATS connection closes for good.

        Set by the entry point that runs the agent: ``strands_main`` exits the
        process, ``custom_agents.strands_team`` ends a spawned worker's thread.
        """
        self.team_comms.set_unexpected_close_handler(handler)

    def _extract_team_id_from_routing_value(
        self, routing_value: Optional[Union[str, RoutingType]]
    ) -> Optional[str]:
        if routing_value is None or isinstance(routing_value, RoutingType):
            return None
        if routing_value == self.team_id or routing_value.startswith(
            f"{self.team_id}_"
        ):
            return self.team_id
        route = str(routing_value)
        for marker in ("_user_interact_queue", "_gateway"):
            marker_index = route.find(marker)
            if marker_index > 0:
                return route[:marker_index]
        candidate_named_types = set(self.named_agent_type_queue_map.keys())
        if self.named_agent_type:
            candidate_named_types.add(self.named_agent_type)
        for named_type in sorted(candidate_named_types, key=len, reverse=True):
            suffix = f"_{named_type}"
            if named_type and route.endswith(suffix):
                return route[: -len(suffix)]
        if route.startswith("team_"):
            parts = route.split("_")
            if len(parts) >= 2:
                return "_".join(parts[:2])
        return None

    def handle_agent_creation_request(
        self,
        request: AgentCreationRequest,
        msg_header: Optional[MessageHeader] = None,
        msg_meta: Optional[MessageMeta] = None,
        *, source: Literal["manual", "delegation"] = "manual",
    ):
        from custom_agents.agent_instantiation_service import AgentInstantiationService
        from custom_messages.contracts.schedule_worker_v1 import AgentCreationResultV1, AgentLaunchResultV1

        if not (request.team_id or self.team_id):
            self.logger.error("Agent creation requires a team_id. event=agent_creation_team_id_missing")
            return AgentCreationResultV1(request_id=request.request_id, results=(AgentLaunchResultV1(
                status="denied", reason="agent_creation_team_id_missing"),))
        if msg_header is not None and msg_header.from_agent_id != self.id:
            return AgentCreationResultV1(request_id=request.request_id, results=(AgentLaunchResultV1(
                status="denied", reason="agent_creation_requires_local_lead_action"),))
        return AgentInstantiationService(self).create(request, source=source)

    def get_exit_event(self) -> asyncio.Event:
        """
        Returns the asyncio.Event used to signal the agent's exit.

        Returns:
            asyncio.Event: The event object.
        """
        return self.should_exit

    def ensure_nats_transport_adapter(self) -> NatsTransportAdapter:
        adapter = self.team_comms.ensure_nats_adapter(self.team_id)
        adapter.team_id = self.team_id or DEFAULT_TEAM_ID
        return adapter

    async def _acquire_host_adapter(self) -> tuple[Optional[NatsTransportAdapter], bool]:
        """Connect or reuse this process's NATS adapter under operator mode (C02/C03/SEC-01/ARCH-05).

        Returns ``(adapter, shared_host_adapter)``; returns ``(None, False)`` if the agent exited
        before the host completed its initial join.
        """

        from custom_agents.agent_host import AgentProcessHost

        host = process_host()
        if isinstance(host, AgentProcessHost):
            if host.adapter is not None and host.loop is not None:
                # C02: dynamically spawned workers inside the lead process reuse the host's
                # single authenticated, rotated NatsTransportAdapter rather than opening
                # separate per-worker connections.
                adapter = host.adapter
                self.team_comms.nats_adapter = adapter
                return adapter, True
            if host.has_operator_credentials():
                # C03: connect the primary host adapter only after two-phase bootstrap join
                # obtains the scoped host JWT (or reuses a valid persisted nats-credential.json).
                adapter = self.ensure_nats_transport_adapter()
                host.ensure_started(None, adapter=adapter)
                join_task = asyncio.create_task(host.wait_until_joined())
                exit_task = asyncio.create_task(self.should_exit.wait())
                try:
                    done, pending = await asyncio.wait(
                        {join_task, exit_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    joined = join_task in done and not join_task.cancelled() and bool(join_task.result())
                except BaseException:
                    join_task.cancel()
                    exit_task.cancel()
                    await asyncio.gather(join_task, exit_task, return_exceptions=True)
                    raise
                if not joined or self.should_exit.is_set():
                    return None, False
                return adapter, False
            if host.layout is not None and host.layout.trust_bootstrap_path.exists():
                raise RuntimeError(
                    "Operator-mode NATS credentials (bootstrap-nats.json or nats-credential.json) "
                    f"are missing for agent host {host.runtime!r}; refusing unauthenticated NATS connection."
                )
        adapter = self.ensure_nats_transport_adapter()
        await adapter.connect()
        return adapter, False

    async def _connect_nats(self) -> None:
        """Connect using NATS/JetStream and attach to this process's protocol 1 host."""

        self.turn_execution.runtime_loop = asyncio.get_running_loop()
        if self._activity_client:
            await self._activity_client.start()
        adapter: Optional[NatsTransportAdapter] = None
        shared_host_adapter = False
        try:
            adapter, shared_host_adapter = await self._acquire_host_adapter()
            if adapter is None:
                return
            # Draw auto-generated lead/startup agent IDs inside an owned partition before joining.
            await assign_partition_agent_id(self, adapter)
            if self.should_exit.is_set():
                return
            # This process's protocol 1 host gives the agent a session; it never waits for it,
            # except a brief bounded wait when an unowned stable ID claim may reassign before recovery (C09).
            attach_agent(self, adapter)
            await wait_for_initial_identity_settlement(self, freeze=True)
            if self.should_exit.is_set():
                return
            self._bind_task_manager_authority_verifier()
            # Prepare shared schedule state first; start the scheduler only after
            # bootstrap below, and retain any store opened by earlier setup.
            self.ensure_schedule_store()
            # Every agent refreshes its own status row here (custom_agents.agent_liveness);
            # who else is on the team comes from the team's agent records (custom_agents.team_directory).
            self.stores.agent_state_store = AgentStateStore(
                db_path=self.task_manager.db_path,
                logger=self.logger,
                storage_settings=self.task_manager.storage_settings,
            )
            self.pending_work.scheduler_wake = asyncio.Event()

            user_name_postfix = getattr(self, "user_name_postfix", "user")
            user_queue_postfix = getattr(self, "user_queue_postfix", "user_queue")
            self.named_agent_type_queue_map[
                f"{self.team_id}_{user_name_postfix}"
            ] = f"{self.team_id}_{user_queue_postfix}"

            if self.team_id:
                self._self_refresh_task = asyncio.create_task(
                    self._self_refresh_loop(),
                    name=f"{self.id}:self_refresh",
                )

            if self.is_team_lead:
                try:
                    run_manager_bootstrap(self)
                except Exception:
                    self.logger.exception(
                        "[%s] Manager-owned bootstrap failed. event=manager_bootstrap_failed",
                        self.id,
                    )
            await self.refresh_self_agent_state()

            # Before recovery, which can end tasks: their delegated work stops too,
            # and the records of tasks this agent delegated close with them.
            from custom_agents.delegated_work_runtime import (
                register_delegated_task_endings,
                report_held_delegated_tasks,
            )
            from custom_agents.orphaned_subtasks import register_parent_end_stops

            register_parent_end_stops(self)
            register_delegated_task_endings(self)
            install_custody_listeners(self, interrupt_turn=_interrupt_active_execution)
            await self._recover_runtime_after_restart()
            work_bridge = self.protocol1.work_bridge
            if work_bridge is not None and callable(getattr(work_bridge, "rearm_awaiting_tasks_if_ready", None)):
                # F10 (FA-1/CON-6): Only re-arm here if the protocol 1 host has already joined and
                # opened this agent's session; otherwise AgentProtocol1WorkBridge.run() re-arms
                # awaiting_custody tasks right after join/session open and receiver bind.
                await work_bridge.rearm_awaiting_tasks_if_ready()
            # Delegated tasks this agent holds after a restart, or took over
            # from a worker that is gone: tell each requester who holds them.
            await report_held_delegated_tasks(self)
            if self.is_team_lead:
                await resume_manager_data_cleanups(self)
            from custom_agents.agent_instantiation_service import update_runtime_launch
            from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState

            update_runtime_launch(self, state=AgentLaunchState.READY)
            self.protocol1.worker_ready = True
            from custom_agents.agent_team_runtime import register_local_worker
            from custom_agents.schedule_worker_controller import local_schedule_runtime_loop

            register_local_worker(self)
            if self.is_team_lead and self.protocol1.local_team_runtime is not None:
                self._local_schedule_task = asyncio.create_task(local_schedule_runtime_loop(self))
            self._scheduler_task = asyncio.create_task(scheduler_loop(self))
            # Work recovered above runs in the retained drain, so a stop
            # request during a resumed turn still reaches cleanup.
            schedule_pending_work(self)

            report_agent_state(self)
            # Its saved subtasks are restored now: fail those sent by name to agents that
            # left for good while it was down, once the team's view is read.
            report_restored_work(self)
            self.logger.info(
                "[%s] NATS transport ready; waiting for messages until exit.", self.id
            )
            await self.should_exit.wait()
        finally:
            cleanup_adapter = adapter or self.team_comms.nats_adapter
            if cleanup_adapter is not None:
                await self._cleanup_nats_runtime_on_exit(
                    cleanup_adapter,
                    close_adapter=not shared_host_adapter,
                )
            if self._activity_client:
                await self._activity_client.close()
            self.turn_execution.runtime_loop = None

    def _cancel_scheduler_pass(self) -> None:
        """Stop the scheduler's current pass; cleanup joins it.

        A signal exit stops it together with the drain, as exit_agent does, so
        it cannot claim or queue work while the drain is joined.
        """
        if self._scheduler_task is not None:
            self._scheduler_task.cancel()

    async def _cleanup_nats_runtime_on_exit(
        self,
        adapter: NatsTransportAdapter,
        *,
        close_adapter: bool = True,
    ) -> None:
        self._cancel_scheduler_pass()
        await close_pending_work(self)
        await cancel_agent_background_compactions(self)
        await cancel_agent_post_turn_tagger(self)
        unregister_local_worker(self.id)
        if self._local_schedule_task is not None:
            self._local_schedule_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._local_schedule_task
            self._local_schedule_task = None
        if self._self_refresh_task and not self._self_refresh_task.done():
            self._self_refresh_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._self_refresh_task
            self._self_refresh_task = None

        if self._scheduler_task and not self._scheduler_task.done():
            self._scheduler_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._scheduler_task

        if self.team_id:
            try:
                await _stop_local_team_members(self)
            except Exception as exc:
                self.logger.warning(
                    "[%s] Failed to stop the team's local workers: %s", self.id, exc
                )

        # Its protocol 1 session closes while the connection is still up;
        # Protocol1DurableReceiver.stop() joins any in-flight delivery callback before
        # clearing replay state and returning, so adapter.close() closes a quiescent client.
        await detach_agent(self)
        if close_adapter:
            await adapter.close()

        # Every agent, the lead included, writes only its own status row as it
        # stops. Once the exit flag is set every refresh already marks the row
        # exiting, and its record said "exiting" as it detached; this last write comes
        # after deliveries settled, so the row ends exiting whatever ran before.
        # The lead used to delete the whole team's rows here, so startup agents
        # that keep running through a manager-only restart looked gone; old rows
        # are now removed by agent_liveness.prune_departed_agent_rows.
        await self.refresh_self_agent_state(is_exiting=True)

    async def _self_refresh_loop(self) -> None:
        """Every ``SELF_REFRESH_SECONDS``: check the skill catalog and refresh this agent's own status row.

        The row's time is the heartbeat the liveness rules read (``custom_agents.agent_liveness``);
        the catalog check picks up a skill change whose event this agent missed. Who is live is
        told by the signed records; nothing is broadcast.
        """

        while not self.should_exit.is_set():
            await asyncio.sleep(SELF_REFRESH_SECONDS)
            if self.should_exit.is_set():
                return
            try:
                await repair_agent_skill_catalog(
                    self,
                    reason="self_refresh",
                )
                await self.refresh_self_agent_state()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.logger.warning(
                    "[%s] The agent's own refresh failed: %s event=agent_self_refresh_failed", self.id, exc
                )

    async def connect(self):
        """Connect to NATS/JetStream and consume messages until exit."""
        await self._connect_nats()

    def _assemble_self_status(
        self,
        *,
        info_type: ControlType,
        is_exiting: bool,
        current_task_id: Optional[str],
        pressure_snapshot: Dict[str, Any],
        pressure_error: Optional[str],
        current_task_status: Any,
    ) -> AgentStatus:
        status_metrics = self._build_status_metrics()
        diagnostic_dict: Dict[str, Any] = {
            "user_routing_key": self.user_input_queue_name,
            "self_routing_key": self.id,
            "llm_model": self.model_id,
            "model_provider": self.model_provider,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_summary": self.reasoning_summary,
            "litellm_api_mode": self.litellm_api_mode,
            "context_window_tokens": self.context_window_tokens,
            "supports_image_input": self.supports_image_input,
            "supports_audio_input": self.supports_audio_input,
            "supports_file_input": self.supports_file_input,
            "authorization_enabled": authorization_enabled(self.authorization_config),
            **status_metrics,
        }
        if self._runtime_repair_anomaly_counts:
            diagnostic_dict["runtime_repair_anomaly_counts"] = dict(
                sorted(self._runtime_repair_anomaly_counts.items())
            )
        skill_catalog_state = self.strands_runtime.skill_catalog_runtime_state
        if skill_catalog_state is not None and skill_catalog_state.last_error:
            diagnostic_dict["skill_catalog_refresh_error"] = skill_catalog_state.last_error
        if pressure_snapshot:
            diagnostic_dict["runtime_pressure"] = pressure_snapshot
        if pressure_error:
            diagnostic_dict["runtime_pressure_error"] = pressure_error

        # Get tool names - handle both function-based tools and class-based tools
        tool_names = []
        for t in self.tools:
            if hasattr(t, "name"):
                tool_names.append(t.name)
            elif hasattr(t, "__name__"):
                tool_names.append(t.__name__)
            else:
                tool_names.append(str(t))

        available_skill_names: set[str] = set()
        if not is_exiting and self.strands_runtime.strands_agent is not None:
            for plugin in self.plugins or []:
                available_skill_names.update(
                    list_agent_skill_names(plugin, self.strands_runtime.strands_agent)
                )

        agent_status = AgentStatus(
            self_id=self.id,
            team_id=self.team_id,
            name=self.name,
            agent_role=self.role,
            named_agent_type=self.named_agent_type,
            is_paused=self.paused,
            is_executing=self.is_executing,
            has_execution_capacity=status_metrics["has_execution_capacity"],
            is_busy=self.is_executing,
            is_exiting=is_exiting,
            # A worker winding down, or an agent whose process runs another message contract, takes no new work.
            accepting_work=not is_winding_down(self) and not is_contract_draining(self),
            is_team_lead=self.is_team_lead,
            top_level_queue_depth=status_metrics["top_level_queue_depth"],
            waiting_top_level_task_count=status_metrics["waiting_top_level_task_count"],
            deferred_message_count=status_metrics["deferred_message_count"],
            current_task_id=pressure_snapshot.get("current_task_id") or current_task_id,
            current_task_age_seconds=pressure_snapshot.get("task_age_seconds"),
            context_window_tokens=pressure_snapshot.get("context_window_tokens"),
            estimated_context_tokens=pressure_snapshot.get("estimated_context_tokens"),
            context_fill_ratio=pressure_snapshot.get("context_fill_ratio"),
            context_pressure_level=pressure_snapshot.get("context_pressure_level"),
            tool_call_budget_fill_ratio=pressure_snapshot.get(
                "tool_call_budget_fill_ratio"
            ),
            tool_result_budget_fill_ratio=pressure_snapshot.get(
                "tool_result_budget_fill_ratio"
            ),
            last_seen_at=datetime.now(timezone.utc).isoformat(),
            process_identity=own_process_identity(self),
            status_type=MessageMetaType.RESPONSE,
            info_type=info_type,
            tools=[] if is_exiting else tool_names,
            available_skills=sorted(available_skill_names, key=str.casefold),
            status_findings=[] if is_exiting else agent_status_findings(self),
        )

        if info_type == ControlType.STATUS_REQUEST_FULL:
            diagnostic_dict["current_task_id"] = current_task_id
            # Several turns may run at once (runtime_hosting.execution_lanes).
            diagnostic_dict["running_task_ids"] = running_turn_task_ids(self)
            diagnostic_dict["execution_lanes"] = self.turn_execution.execution_lanes.held_lanes()
            if current_task_status is not None:
                diagnostic_dict["current_task_status"] = current_task_status

            diagnostic_dict["model_temperature"] = self.temperature
            diagnostic_dict["uptime"] = self._format_uptime()
            if self.stores.schedule_store is not None:
                try:
                    diagnostic_dict["schedule_telemetry"] = (
                        self.stores.schedule_store.build_telemetry_snapshot(
                            include_schedules=True,
                        )
                    )
                except Exception as exc:
                    diagnostic_dict["schedule_telemetry_error"] = str(exc)
            if self._runtime_repair_anomaly_counts:
                diagnostic_dict["runtime_repair_anomalies"] = (
                    self._runtime_repair_anomaly_snapshot()
                )

        agent_status.diagnostic = diagnostic_dict
        return agent_status

    def get_self_status(
        self,
        info_type: ControlType = ControlType.STATUS_REQUEST_BASIC,
        is_exiting=False,
    ) -> AgentStatus:
        """Generates an AgentStatus message containing the agent's current status (sync tool path)."""

        current_task_id = self.task_manager.current_task_id
        pressure_snapshot: Dict[str, Any] = {}
        pressure_error: Optional[str] = None
        try:
            if current_task_id:
                pressure_snapshot = TOOL_CATALOG_PORT.require().build_runtime_pressure_snapshot(
                    self, current_task_id
                )
        except Exception as exc:
            pressure_error = str(exc)

        current_task_status = None
        if info_type == ControlType.STATUS_REQUEST_FULL and current_task_id:
            current_task = self.task_manager.get_task(task_id=current_task_id)
            if current_task is not None:
                current_task_status = current_task.task_state

        return self._assemble_self_status(
            info_type=info_type,
            is_exiting=bool(is_exiting),
            current_task_id=current_task_id,
            pressure_snapshot=pressure_snapshot,
            pressure_error=pressure_error,
            current_task_status=current_task_status,
        )

    async def get_self_status_async(
        self,
        info_type: ControlType = ControlType.STATUS_REQUEST_BASIC,
        is_exiting: bool = False,
    ) -> AgentStatus:
        """Async variant of ``get_self_status`` safe to call on the agent's owning event loop."""

        current_task_id = self.task_manager.current_task_id
        pressure_snapshot: Dict[str, Any] = {}
        pressure_error: Optional[str] = None
        try:
            if current_task_id:
                pressure_snapshot = await TOOL_CATALOG_PORT.require().build_runtime_pressure_snapshot_async(
                    self, current_task_id
                )
        except Exception as exc:
            pressure_error = str(exc)

        current_task_status = None
        if info_type == ControlType.STATUS_REQUEST_FULL and current_task_id:
            current_task = await self.task_manager.operations_runtime.run(
                self.task_manager.get_task,
                task_id=current_task_id,
            )
            if current_task is not None:
                current_task_status = current_task.task_state

        return self._assemble_self_status(
            info_type=info_type,
            is_exiting=bool(is_exiting),
            current_task_id=current_task_id,
            pressure_snapshot=pressure_snapshot,
            pressure_error=pressure_error,
            current_task_status=current_task_status,
        )

    async def handle_secure_credential_collection_result(self, *args, **kwargs):
        return await task_message_runtime.handle_secure_credential_collection_result(
            self, *args, **kwargs
        )

    async def handle_task_request(self, *args, **kwargs):
        return await task_message_runtime.handle_task_request(self, *args, **kwargs)

    async def check_and_process_next_task(self, lane: str = MAIN_LANE):
        """Start the lane's next queued task; hold ``lane`` unless this task already owns it (B5)."""
        if self.turn_execution.execution_lanes.owned_by_current_task(lane):
            return await task_message_runtime.check_and_process_next_task(self, lane)
        if lane == MAIN_LANE and not self.can_continue_pending_work():
            return False
        refresh_state = True
        try:
            # Admission must be exclusive before its first storage await. An
            # empty probe must not publish busy/idle transitions that did not
            # happen: they change the agent's record and its status row.
            async with self.turn_execution.execution_lanes.hold(lane):
                started = await task_message_runtime.check_and_process_next_task(
                    self, lane
                )
                refresh_state = started
                return started
        finally:
            if refresh_state:
                await self.refresh_self_agent_state()

    async def apply_task_processing_result(self, *args, **kwargs):
        return await task_message_runtime.apply_task_processing_result(
            self, *args, **kwargs
        )

    async def resume_interrupted_task_turn(self, task_id: str):
        lane = await lane_of(self, task_id)
        if self.turn_execution.execution_lanes.lane_busy(lane) and not self.turn_execution.execution_lanes.owned_by_current_task(lane):
            return None
        async with self.execution_scope(lane):
            return await resume_interrupted_task_turn(self, task_id)

    def _ignore_agent_status(
        self,
        status: AgentStatus,
        msg_header: MessageHeader,
        msg_meta: MessageMeta,
    ) -> None:
        """A status message in a mailbox: logged, never answered (message contract step 7d).

        Agents ask each other with ``agent.status`` on their own addresses
        (``custom_agents.live_controls``) and learn who is live from the team's signed records
        (``custom_agents.team_directory``); nothing sends a status request any more, but a 0.9
        sender may have left one queued. Answering it would publish a status on the
        operational subject, which no longer carries them.
        """

        if status.status_type == MessageMetaType.REQUEST:
            self.logger.warning(
                "[%s] Ignored an agent status request; agents ask each other with agent.status now. "
                "event=agent_status_request_ignored agent_id=%s from_agent_id=%s correlation_id=%s",
                self.id, self.id, getattr(msg_header, "from_agent_id", None),
                getattr(msg_meta, "msg_correlation_id", None),
            )
            return
        self.logger.debug("[%s] Ignored an agent status reply. event=agent_status_reply_ignored from_agent_id=%s",
                           self.id, getattr(msg_header, "from_agent_id", None))

    async def handle_control_message(
        self,
        control_instruction: ControlInstruction,
        *,
        msg_header: MessageHeader,
        msg_meta: MessageMeta,
    ):
        """
        Handles messages with a ControlInstruction payload: only ``stop`` for a task.

        Pausing, resuming or stopping an agent comes only as the team lead's signed
        ``agent.pause``, ``agent.resume`` and ``agent.exit`` (``custom_agents.live_controls``),
        which check the sender's session. This message's sender is whatever it says
        (``from_agent_id``), and any process with the team's NATS login can publish it, so
        every other instruction is dropped and logged with the sender it claims.

        Args:
            control_instruction (ControlInstruction): The extracted ControlInstruction object.
        """
        try:
            control_type = control_instruction.type
            instruct_string = control_instruction.instruction.instruction

            if control_type == ControlType.CONTROL_MSG:
                if instruct_string == "stop":
                    self.logger.info(
                        f"[{self.id}] Agent received 'stop' control instruction: "
                        f"target_task_id={control_instruction.target_task_id or 'unknown'} "
                        f"target_correlation_id={control_instruction.target_correlation_id or 'unknown'} "
                        f"conversation_id={getattr(msg_meta, 'conversation_id', None) or 'unknown'} "
                        f"from_agent_id={getattr(msg_header, 'from_agent_id', None) or 'unknown'} "
                        f"from_agent_name={getattr(msg_meta, 'from_agent_name', None) or 'unknown'} "
                        f"cascade_to_subtasks={bool(control_instruction.cascade_to_subtasks)}"
                    )
                    task_info = await resolve_control_target_task_info(
                        self,
                        control_instruction=control_instruction,
                        msg_meta=msg_meta,
                    )
                    if task_info is None:
                        self.logger.info(
                            f"[{self.id}] Stop control did not match an active task: "
                            f"target_task_id={control_instruction.target_task_id or 'unknown'} "
                            f"target_correlation_id={control_instruction.target_correlation_id or 'unknown'} "
                            f"current_task_id={self.task_manager.current_task_id or 'none'}"
                        )
                        await send_control_status_response(
                            self,
                            msg_header=msg_header,
                            msg_meta=msg_meta,
                            status_text="No active task matched the stop request.",
                        )
                        return
                    self.logger.info(
                        f"[{self.id}] Stop control resolved to task {task_info.task.task_id} "
                        f"in state {task_info.state.value}."
                    )

                    stop_reason = (
                        control_instruction.reason or "Task cancelled by stop command."
                    )
                    root_task_id = (
                        await self.task_manager.operations_runtime.run(
                            self.task_manager.runtime_operations_coordinator.resolve_root_task_id,
                            task_info.task.task_id,
                        )
                        or task_info.task.task_id
                    )
                    active_lease = await self.task_manager.operations_runtime.run(
                        self.task_manager.runtime_operations_coordinator.get_active_runtime_lease, root_task_id
                    )
                    if active_lease is not None:
                        event = await self.task_manager.operations_runtime.run(
                            self.get_runtime_coordinator().record_envelope_event,
                            root_task_id=root_task_id,
                            event_type="control_stop",
                            event_class="preemptive",
                            content=control_instruction,
                            header=msg_header,
                            meta=msg_meta,
                            status="received",
                            related_task_id=task_info.task.task_id,
                            blocked_by_lease_id=active_lease.lease_id,
                        )
                        await self.task_manager.operations_runtime.run(
                            self.get_runtime_coordinator().request_interrupt,
                            root_task_id=root_task_id,
                            event_id=event.event_id,
                            reason=stop_reason,
                        )
                    cascade_to_subtasks = (
                        bool(control_instruction.cascade_to_subtasks)
                        or task_info.state == ProgressState.WAITING
                    )
                    result = await stop_task_execution(
                        self,
                        task_info=task_info,
                        reason=stop_reason,
                        cascade_to_subtasks=cascade_to_subtasks,
                    )
                    await send_control_status_response(
                        self,
                        msg_header=msg_header,
                        msg_meta=msg_meta,
                        status_text=(
                            f"Stopped task {result['task_id']} "
                            f"(cancelled={result['cancelled_task_count']}, "
                            f"pending_subtasks={result['pending_subtask_count']}, "
                            f"subtask_stop_signals={result['stop_signals_sent']})."
                        ),
                    )
                else:
                    self.logger.warning(
                        "[%s] A control message other than a task stop was dropped: an agent is paused, "
                        "resumed or stopped only by the team lead's signed request. "
                        "event=agent_control_instruction_dropped agent_id=%s instruction=%s "
                        "claimed_from_agent_id=%s claimed_from_agent_name=%s",
                        self.id,
                        self.id,
                        instruct_string,
                        getattr(msg_header, "from_agent_id", None),
                        getattr(msg_meta, "from_agent_name", None),
                    )
        except Exception as e:
            self.logger.error(
                f"[{self.id}] Agent failed to process control instruction payload: {e}"
            )

    async def _suppress_post_activation_plan_bypass(
        self,
        *,
        incoming_content: ContentType,
        outgoing_content: ContentType,
    ) -> Optional[Task]:
        """
        Prevent a root task from doing extra work in the same turn after it has
        activated runtime-owned plan execution.

        Once plan steps are active, the root turn should end with a suppressed
        placeholder response. Delegated task requests or TaskQuery requests from
        that same turn would bypass the plan outer loop and reintroduce the
        oversized inner-loop behavior the plan primitive is meant to avoid.
        """
        if not isinstance(incoming_content, Task):
            return None
        if incoming_content.parent_task_id is not None:
            return None
        if await self.task_manager.operations_runtime.run(
            self.task_manager.plan_coordinator.is_plan_step_task, incoming_content.task_id
        ):
            return None
        if await self.task_manager.operations_runtime.run(
            self.task_manager.plan_coordinator.is_isolated_recovery_task, incoming_content.task_id
        ):
            return None
        if not await self.task_manager.operations_runtime.run(
            self.task_manager.plan_coordinator.is_plan_execution_root_active, incoming_content.task_id
        ):
            return None

        bypass_kind: Optional[str] = None
        if (
            isinstance(outgoing_content, Task)
            and outgoing_content.task_type == MessageMetaType.REQUEST
        ):
            bypass_kind = "delegated_task_request"
        elif (
            isinstance(outgoing_content, TaskQuery)
            and outgoing_content.query_type == MessageMetaType.REQUEST
        ):
            bypass_kind = "task_query_request"
        if bypass_kind is None:
            return None

        now_ts = datetime.now(timezone.utc).isoformat()
        target = None
        if isinstance(outgoing_content, Task):
            target = getattr(
                outgoing_content, "target_named_agent_type", None
            ) or getattr(outgoing_content, "target_agent_name", None)
        await self.task_manager.operations_runtime.run(
            self.task_manager.append_history_entry,
            incoming_content.task_id,
            (
                "Runtime plan execution is active; suppressed an immediate "
                f"{bypass_kind} emitted after plan activation so work continues through plan steps."
            ),
            entry_type=TaskHistoryType.PLAN_EVENT,
            importance=TaskHistoryImportance.HIGH,
            timestamp=now_ts,
            agent_name=self.name,
            agent_id=self.id,
            tracks_to_plan=True,
            details={
                "action": "suppress_post_activation_plan_bypass",
                "bypass_kind": bypass_kind,
                "target": target,
            },
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.plan_coordinator.record_plan_action,
            incoming_content.task_id,
            PlanActionType.RECORD_FAILURE,
            f"Suppressed post-activation output that would bypass runtime plan steps: {bypass_kind}.",
            status=PlanActionStatus.RECORDED,
            reason="post_activation_plan_bypass",
            user_visible=False,
            details={
                "bypass_kind": bypass_kind,
                "target": target,
            },
            agent_name=self.name,
            agent_id=self.id,
            timestamp=now_ts,
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.update_main_task_state,
            incoming_content.task_id,
            ProgressState.WAITING,
            now_ts,
        )
        return Task(
            task_id=incoming_content.task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=(
                "Runtime plan execution is active; suppressed an immediate output that would bypass "
                "internal plan-step execution."
            ),
        )

    @property
    def turn_executor(self) -> llm_turn_runtime.LLMTurnExecutor:
        if self._llm_turn_executor is None:
            from custom_agents.tool_loading import group_target_resolver

            self._llm_turn_executor = llm_turn_runtime.LLMTurnExecutor(
                settings=self._turn_runtime_settings,
                model=partial(turn_strands_agent, self),
                context=lambda: self.strands_runtime.context_engine,
                debug_dump=lambda: self.strands_runtime.context_debug_dump_plugin,
                logger=self.logger,
                resolve_tool_name=group_target_resolver(self),
                tasks=TurnTaskOperations(
                    runtime=self.task_manager.operations_runtime,
                    append_history_entry=self.task_manager.append_history_entry,
                    read_partial_tool_call_limit=self.task_manager.read_partial_tool_call_limit,
                    read_runtime_resume_directive=self.task_manager.read_runtime_resume_directive,
                    release_turn_start_notes=self.task_manager.release_turn_start_notes,
                    record_turn_work=self.task_manager.record_turn_work,
                    count_started_waits=self.task_manager.count_started_waits,
                    count_recoverable_pauses=self.task_manager.count_recoverable_pauses,
                    get_task_info=self.task_manager.get_task_info,
                    is_isolated_recovery_task=self.task_manager.plan_coordinator.is_isolated_recovery_task,
                    is_plan_step_task=self.task_manager.plan_coordinator.is_plan_step_task,
                    summarize_task_history_markdown=self.task_manager.summarize_task_history_markdown,
                    objective_work_coordinator=self.task_manager.objective_work_coordinator,
                ),
                effects=TurnRuntimeEffects(
                    clear_active_execution_context=partial(end_turn, self),
                    create_context_engine=self._create_context_engine,
                    execute_turn_decision_outbox=partial(turn_action_outbox_runtime._execute_turn_decision_outbox, self),
                    prepare_objective_work_completion=lambda task, meta, session: prepare_objective_work_completion(self, task, meta, session),
                    friendly_budget_reason=self._friendly_budget_reason,
                    history_task_id_for_content=self._history_task_id_for_content,
                    max_user_guided_pauses_per_task=self._max_user_guided_pauses_per_task,
                    raise_if_stop_requested=self._raise_if_stop_requested,
                    record_model_invocation_success=partial(model_failover_runtime.record_model_success, self),
                    record_tool_call_limit_exceeded=self._record_tool_call_limit_exceeded,
                    record_tool_result_budget_events=self._record_tool_result_budget_events,
                    refresh_skills_plugins=self.refresh_skills_plugins,
                    reset_llm_conversation=self._reset_llm_conversation,
                    resolved_max_tool_calls_per_task=self.resolved_max_tool_calls_per_task,
                    runtime_budget_policy_mode=self._runtime_budget_policy_mode,
                    runtime_budget_trigger_enabled=self._runtime_budget_trigger_enabled,
                    send_paused_subtask_response=self._send_paused_subtask_response,
                    handle_delegated_provider_limit=lambda **kwargs: handle_delegated_provider_limit(
                        self, **kwargs
                    ),
                    send_runtime_pause_query=self._send_runtime_pause_query,
                    set_active_execution_context=partial(start_turn, self),
                    select_turn_model=lambda task_id: select_turn_model(self, task_id),
                    turn_decision_from_comms_message=partial(turn_action_outbox_runtime._turn_decision_from_comms_message, self),
                    turn_decision_from_structured_output=partial(turn_action_outbox_runtime._turn_decision_from_structured_output, self),
                    emit_activity_event=self.emit_activity_event,
                    emit_telemetry_turn=self.emit_telemetry_turn,
                    resolve_telemetry_context=self._resolve_telemetry_context,
                    telemetry_capture_settings=self._telemetry_capture_settings,
                    refresh_persistent_llm_override=self.refresh_persistent_llm_override,
                    refresh_runtime_llm_selection=partial(model_failover_runtime.refresh_runtime_llm_selection, self),
                    should_notify_user=lambda: (
                        model_failover_runtime.should_notify_user(self)
                    ),
                    handle_provider_failure=lambda **kwargs: (
                        model_failover_runtime.handle_provider_failure(self, **kwargs)
                    ),
                    requeue_task_after_failover=lambda **kwargs: (
                        model_failover_runtime.requeue_task_after_failover(
                            self, **kwargs
                        )
                    ),
                    ensure_fresh_strands_agent_for_new_turn=lambda **kwargs: (
                        task_steering_runtime.ensure_fresh_strands_agent_for_new_turn(
                            self, **kwargs
                        )
                    ),
                    consume_pending_proactive_guidance_message=lambda task_id: (
                        task_steering_runtime.consume_pending_proactive_guidance_message(
                            self, task_id
                        )
                    ),
                    send_interrupt_request_for_result=lambda **kwargs: (
                        task_steering_runtime.send_interrupt_request_for_result(
                            self, **kwargs
                        )
                    ),
                    transform_result=self._transform_turn_result,
                    publish=self._publish_turn_outbound,
                    mark_steering_turn_active=self._mark_steering_turn_active,
                    mark_steering_turn_ended=self._mark_steering_turn_ended,
                    is_steering_hold_timed_out_locally=self._is_steering_hold_timed_out_locally,
                    wait_for_steering_hold_before_commit=self._wait_for_steering_hold_before_commit,
                    build_lead_steering_context=self._build_lead_steering_context,
                    build_worker_intent_context=self._build_worker_intent_context,
                    refresh_shared_work_count=partial(refresh_shared_work_count_cache, self),
                    resolve_ambiguity_route=partial(resolve_ambiguity_route_for_agent, self),
                ),
            )
        return self._llm_turn_executor

    def _mark_steering_turn_active(self, task_id: Optional[str]) -> None:
        if not task_id:
            return
        from custom_agents.worker_steering_hold import attach_hold_registry_to_task_manager

        attach_hold_registry_to_task_manager(self).mark_turn_active(task_id)

    def _mark_steering_turn_ended(self, task_id: Optional[str]) -> None:
        if not task_id:
            return
        from custom_agents.worker_steering_hold import mark_turn_ended_and_flush_safe_point

        mark_turn_ended_and_flush_safe_point(self, task_id)

    async def _build_lead_steering_context(self, task_id: Optional[str]) -> Optional[str]:
        if not task_id or not self.is_team_lead:
            return None
        from custom_agents.lead_steering_runtime import build_turn_steering_instruction

        return await build_turn_steering_instruction(self, task_id)

    async def _build_worker_intent_context(self, task_id: Optional[str]) -> Optional[str]:
        if not task_id or self.is_team_lead:
            return None
        from custom_agents.lead_steering_runtime import build_turn_worker_intent_instruction

        return await build_turn_worker_intent_instruction(self, task_id)

    def _is_steering_hold_timed_out_locally(self, task_id: Optional[str]) -> bool:
        if not task_id:
            return False
        from custom_agents.worker_steering_hold import get_worker_hold_registry

        return get_worker_hold_registry(self).is_timed_out_locally(task_id)

    async def _wait_for_steering_hold_before_commit(
        self, task_id: Optional[str], *, poll_stop: Optional[Callable[[], bool]] = None
    ) -> str:
        from custom_agents.worker_steering_hold import wait_for_steering_hold_before_commit

        return await wait_for_steering_hold_before_commit(self, task_id, poll_stop=poll_stop)

    async def _publish_turn_outbound(self, **kwargs: Any) -> Optional[int]:
        from custom_agents.protocol1_work import send_agent_outbound

        return await send_agent_outbound(self, **kwargs)

    def _turn_runtime_settings(self) -> TurnRuntimeSettings:
        # A person's own model shows in the turn's settings while it is in use.
        return turn_settings_with_person_model(self, TurnRuntimeSettings(
            context_engine=self.context_engine,
            debug=self.debug,
            id=self.id,
            inner_loop_context=self.inner_loop_context,
            instance_config_path=self.instance_config_path,
            litellm_api_base=self.litellm_api_base,
            litellm_api_mode=self.litellm_api_mode,
            llm_override_path=self.llm_override_path,
            model_id=self.model_id,
            model_provider=self.model_provider,
            name=self.name,
            named_agent_type=self.named_agent_type,
            otel_enable_traces=self.otel_enable_traces,
            otel_enabled=self.otel_enabled,
            reasoning_effort=self.reasoning_effort,
            reasoning_summary=self.reasoning_summary,
            stream=self.stream,
            supports_image_input=self.supports_image_input,
            system_prompt=self.system_prompt,
            team_id=self.team_id,
            workspace_dir=self.workspace_dir,
            instance_root=self.instance_root,
            is_team_lead=bool(self.is_team_lead),
            max_waits_per_task=MAX_WAITS_PER_TASK,
            blob_store=getattr(self.protocol1.work_bridge, "blob_store", None),
        ))

    def _transform_turn_result(
        self, content: ContentType, result: AgentResult
    ) -> AgentResult:
        if self._agent_result_transformer is None:
            return result
        transformed = self._agent_result_transformer(self, content, result)
        return transformed if transformed is not None else result

    async def process_llm_interaction(
        self, msg_content: ContentType, msg_header: MessageHeader, msg_meta: MessageMeta
    ) -> ContentType:
        """Run one model turn for ``msg_content`` inside its task's handling.

        The caller binds the task's work record (``runtime_context.task_work``)
        around the turn and the saving of its result; the turn, its tool calls
        and the caller's later steps all read their task from it.
        """
        task_id = self._history_task_id_for_content(msg_content)
        work = TURN_CONTEXT_PORT.require().current_task_work()
        if work is None or work.task_id != task_id:
            raise RuntimeError(
                f"A model turn for task {task_id} was started outside its task's work record "
                f"(bound: {getattr(work, 'task_id', None)}); wrap its handling in runtime_context.task_work."
            )
        # The turn runs in its task's execution lane; its runner usually holds
        # it already (runtime_hosting.execution_lanes). execution_scope announces
        # busy once per held lane if the outer holder has not already done so (C25).
        async with self.execution_scope(await lane_of(self, task_id)):
            # A fresh turn must reread guidance whose previous turn ended
            # without a durable decision, including failover in this process.
            self.turn_execution.consumed_task_steering_ids.pop(task_id, None)
            # Stop cancels this child turn, never the transport/runtime owner.
            # Keep the execution lane held until the SDK finishes unwinding.
            return await asyncio.create_task(
                self.turn_executor.process_llm_interaction(msg_content, msg_header, msg_meta)
            )

    async def exit_agent(self):
        """Performs cleanup and signals the agent to stop."""
        self.logger.info(f"[{self.id}] Stopping agent as per control message.")

        # Cancel the scheduler background task
        if self._scheduler_task and not self._scheduler_task.done():
            self._scheduler_task.cancel()
            self.logger.info(f"[{self.id}] Scheduler task cancelled.")

        self.set_exit_flag()

    async def pause(self):
        """Pauses the agent, preventing it from processing new messages."""
        self.logger.info(f"[{self.id}] Pausing agent as per control message.")
        self.paused = True
        await self.refresh_self_agent_state()

    async def resume(self):
        """Resumes the agent, allowing it to process messages again."""
        self.logger.info(f"[{self.id}] Resuming agent as per control message.")
        self.paused = False
        await self.refresh_self_agent_state()
        schedule_pending_work(self)

    # ──────────────────────────────────────────────────────────────────────
    # SCHEDULED MESSAGE LOGIC — see ../ua-architecture/docs/scheduling_and_automation_architecture.md.
    # If you change any of the methods below,
    # you MUST update the documentation to stay in sync.
    # ──────────────────────────────────────────────────────────────────────

