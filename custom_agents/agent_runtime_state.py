"""Dedicated typed state holders for component-owned UniversalAgent state.

Each dataclass holds one domain's mutable runtime state that previously lived as
flat ``PrivateAttr`` fields on ``UniversalAgent``. All holders use
``slots=True, repr=False`` so Pydantic ``repr(agent)`` and error formatting never
dump model clients, stores, or running-turn maps (C05), and inherit
``_PydanticInstanceHolder`` so Pydantic validates instances without importing or
resolving ``TYPE_CHECKING``-only field annotations at runtime.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from strands import Agent

    from custom_agents.agent_team_runtime import LocalAgentTeamRuntime
    from custom_agents.context_engine.base import ContextEngine
    from custom_agents.dream_recall_ranker import DreamRecallRanker
    from custom_agents.person_model_runtime import PersonModelState
    from custom_agents.strands_parts import StrandsParts
    from custom_messages.contracts.task_v1 import TaskSteering
    from runtime_hosting.agent_execution import AgentExecutionLanes
    from storage.artifact_repository import ArtifactRepository
    from storage.dream_topic_repository import DreamTopicRepository
    from storage.knowledge_repository import KnowledgeRepository
    from storage.pinned_memory_repository import PinnedMemoryRepository
    from storage.team_custody_repository import TeamCustodyRepository
    from ua_kernel.ports.agent_state import (
        AgentProcessHostHandle,
        AgentProtocol1WorkBridgeHandle,
        AgentStateStoreHandle,
        ConversationCompactorHandle,
        ConversationStoreHandle,
        ConversationSummaryGeneratorHandle,
        CustodyReleaseHandle,
        InterruptedTurnSessionHandle,
        LeadSteeringCoordinatorHandle,
        LeaseLossWindDownHandle,
        LivenessObservationHandle,
        MemoryReviewStoreHandle,
        ParallelLanesHandle,
        Protocol1ControlCoordinatorHandle,
        Protocol1CustodyCoordinatorHandle,
        QueuePressureNotificationsHandle,
        ReconnectControlBarrierHandle,
        ScheduleStoreHandle,
        ServerFailuresHandle,
        SkillCatalogRuntimeStateHandle,
        WorkerHoldRegistryHandle,
    )
    from ua_kernel.ports.observation import ContextDebugDumpPluginProtocol
    from ua_kernel.ports.turn_context import TaskWork


class _PydanticInstanceHolder:
    """Validate state holders by ``isinstance`` so Pydantic skips dataclass field schema building."""

    __slots__ = ()

    @classmethod
    def __get_pydantic_core_schema__(cls, _source: Any, _handler: Any) -> Any:
        from pydantic_core import core_schema

        return core_schema.is_instance_schema(cls)


@dataclass(slots=True, repr=False)
class AgentStoreRegistry(_PydanticInstanceHolder):
    """Persistence stores and repositories owned by a UniversalAgent instance."""

    agent_state_store: AgentStateStoreHandle | None = None  # custom_agents.agent_state_store.AgentStateStore
    schedule_store: ScheduleStoreHandle | None = None  # custom_agents.schedule_store.ScheduleStore
    conversation_store: ConversationStoreHandle | None = None  # custom_agents.conversation_store.ConversationStore
    conversation_compactor: ConversationCompactorHandle | None = None  # custom_agents.conversation_compaction.ConversationCompactor
    conversation_artifact_offloader: Any = None  # custom_agents.conversation_compaction.ConversationArtifactOffloader
    conversation_summary_generator: ConversationSummaryGeneratorHandle | None = None  # custom_agents.conversation_summary.ConversationSummaryGenerator
    memory_review_store: MemoryReviewStoreHandle | None = None  # custom_agents.memory_review_store.MemoryReviewStore
    pinned_memory_repository: PinnedMemoryRepository | None = None
    dream_topic_repository: DreamTopicRepository | None = None
    dream_recall_ranker: DreamRecallRanker | None = None
    knowledge_repository: KnowledgeRepository | None = None
    artifact_repository: ArtifactRepository | None = None
    team_custody_repository: TeamCustodyRepository | None = None

    def snapshot_llm_components(
        self,
    ) -> tuple[ConversationCompactorHandle | None, ConversationSummaryGeneratorHandle | None]:
        """Capture store-owned LLM components rebuilt on model/endpoint changes (C07)."""
        return (self.conversation_compactor, self.conversation_summary_generator)

    def restore_llm_components(
        self,
        snapshot: tuple[ConversationCompactorHandle | None, ConversationSummaryGeneratorHandle | None],
    ) -> None:
        """Restore store-owned LLM components after a failed model/endpoint rebuild (C07)."""
        self.conversation_compactor, self.conversation_summary_generator = snapshot


@dataclass(slots=True, repr=False)
class AgentPendingWorkState(_PydanticInstanceHolder):
    """Pending-work drain, owned background task, scheduler wake, and cooldown state."""

    task: asyncio.Task[Any] | None = None
    # A wake-up arrived that the drain has not yet answered with a pass.
    requested: bool = False
    # Failed passes since the last finished one, and the backoff retry timer.
    failures: int = 0
    retry: asyncio.TimerHandle | None = None
    # Single tracked (timer_handle, due_monotonic) for peer-question backoff retries.
    peer_retry: tuple[asyncio.TimerHandle, float] | None = None
    # Timers that wake the drain later, and short background work such as
    # sends; shutdown cancels and joins both (pending_work_runtime).
    timers: set[asyncio.TimerHandle] = field(default_factory=set)
    owned_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    scheduler_wake: asyncio.Event | None = None
    # While a model provider refuses calls, the worker holds its task, takes no
    # new work and retries after this monotonic time (custom_agents.provider_limits).
    provider_cooldown_until: float | None = None
    provider_cooldown: dict[str, Any] | None = None


@dataclass(slots=True, repr=False)
class AgentTurnExecutionState(_PydanticInstanceHolder):
    """Turn-execution lanes, runtime loop, interrupt, and task-steering state."""

    # The model turns running now, by the asyncio task that runs each one; each
    # value is that task's work record (custom_tools.runtime_context.TaskWork).
    running_turns: dict[asyncio.Task[Any], TaskWork] = field(default_factory=dict)
    # Tracked post-turn compaction tasks decoupled from reply delivery so exit cancels and joins them.
    background_compaction_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    # Bounded off-path System 1 post-turn semantic tagger and stripped inline turn_tags buffer.
    system1_post_turn_tagger: Any = None
    pending_inline_turn_tags: dict[str, list[str]] = field(default_factory=dict)
    runtime_loop: asyncio.AbstractEventLoop | None = None
    # One model turn at a time per lane: the main lane, and one lane per
    # parallel request (runtime_hosting.agent_execution, runtime_hosting.execution_lanes).
    execution_lanes: AgentExecutionLanes | None = None
    # The parallel lanes' Strands agents, workers and retries (custom_agents.execution_lanes_runtime).
    parallel_lanes: ParallelLanesHandle | None = None  # custom_agents.execution_lanes_runtime.ParallelLanes
    interrupted_turn_sessions: dict[str, InterruptedTurnSessionHandle] = field(default_factory=dict)  # custom_agents.task_steering_runtime.StrandsInterruptedTurnSession
    pending_interrupt_responses: dict[str, TaskSteering] = field(default_factory=dict)
    pending_proactive_task_steering: dict[str, list[TaskSteering]] = field(default_factory=dict)
    processed_task_steering_ids: set[str] = field(default_factory=set)
    consumed_task_steering_ids: dict[str, set[str]] = field(default_factory=dict)
    # Person steering sessions whose page view this turn's guidance block already
    # showed, so the lead steering context does not repeat it (Protocol 1.4).
    consumed_turn_guidance_view_sessions: dict[str, frozenset[str]] = field(default_factory=dict)
    lead_steering_coordinator: LeadSteeringCoordinatorHandle | None = None  # custom_agents.lead_steering_runtime.LeadSteeringTurnCoordinator
    worker_hold_registry: WorkerHoldRegistryHandle | None = None  # custom_agents.worker_steering_hold.WorkerHoldRegistry


@dataclass(slots=True, repr=False)
class AgentStrandsRuntimeState(_PydanticInstanceHolder):
    """Strands SDK agent, model, plugin, skill, and context runtime state."""

    # The main Strands agent with its tool state (custom_agents.strands_parts);
    # strands_agent is its agent. Turns that run beside the main one build
    # their own. The generation counts model rebuilds: a turn whose parts are
    # older rebuilds them before its next model call.
    strands_agent: Agent | None = None
    strands_model: Any = None
    strands_parts: StrandsParts | None = None
    strands_generation: int = 0
    # Cached team upkeep model for bounded read-only sub-agent inspection; keyed on
    # generation and model/endpoint configuration so rebuilds invalidate it cleanly.
    readonly_subagent_upkeep_model_cache: tuple[tuple[Any, ...], Any] | None = None
    # Cached non-reasoning team System 1 models (bounded per-purpose cache) and fallback telemetry counters.
    system1_model_cache: dict[tuple[Any, ...], Any] = field(default_factory=dict)
    system1_diagnostics: dict[str, Any] = field(default_factory=dict)
    # A person's own model for the current turn (custom_agents.person_model_runtime).
    person_models: PersonModelState | None = None
    context_engine: ContextEngine | None = None
    context_debug_dump_plugin: ContextDebugDumpPluginProtocol | None = None  # custom_agents.context_debug_dump.ContextDebugDumpPlugin
    # MCP servers that failed to load, shared by all its Strands agents (mcp_server_tools.ServerFailures).
    mcp_server_failures: ServerFailuresHandle | None = None  # custom_agents.mcp_server_tools.ServerFailures
    skills_fingerprint: tuple[tuple[str, int, int], ...] | None = None
    skill_catalog_runtime_state: SkillCatalogRuntimeStateHandle | None = None  # custom_agents.skill_catalog_runtime.SkillCatalogRuntimeState
    configured_model_provider: str | None = None
    configured_model_id: str | None = None
    persistent_model_capabilities: dict[str, Any] | None = None

    def snapshot_llm_components(
        self,
    ) -> tuple[
        Any,
        ContextEngine | None,
        Agent | None,
        StrandsParts | None,
        int,
        ContextDebugDumpPluginProtocol | None,
        tuple[tuple[str, int, int], ...] | None,
    ]:
        """Capture Strands runtime parts rebuilt on model/endpoint changes (C07)."""
        return (
            self.strands_model,
            self.context_engine,
            self.strands_agent,
            self.strands_parts,
            self.strands_generation,
            self.context_debug_dump_plugin,
            self.skills_fingerprint,
        )

    def restore_llm_components(
        self,
        snapshot: tuple[
            Any,
            ContextEngine | None,
            Agent | None,
            StrandsParts | None,
            int,
            ContextDebugDumpPluginProtocol | None,
            tuple[tuple[str, int, int], ...] | None,
        ],
    ) -> None:
        """Restore Strands runtime parts after a failed model/endpoint rebuild (C07)."""
        (
            self.strands_model,
            self.context_engine,
            self.strands_agent,
            self.strands_parts,
            self.strands_generation,
            self.context_debug_dump_plugin,
            self.skills_fingerprint,
        ) = snapshot
        self.readonly_subagent_upkeep_model_cache = None


@dataclass(slots=True, repr=False)
class AgentProtocol1Collaborators(_PydanticInstanceHolder):
    """Protocol 1 host, work bridge, custody, and local-team runtime collaborators."""

    agent_host: AgentProcessHostHandle | None = None  # custom_agents.agent_host.AgentProcessHost
    work_bridge: AgentProtocol1WorkBridgeHandle | None = None  # custom_agents.protocol1_work.AgentProtocol1WorkBridge
    custody_coordinator: Protocol1CustodyCoordinatorHandle | None = None  # custom_agents.protocol1_custody_runtime.Protocol1CustodyCoordinator
    control_coordinator: Protocol1ControlCoordinatorHandle | None = None  # custom_agents.protocol1_control_work.Protocol1ControlCoordinator
    pending_setup_requests: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    default_edge: str | None = None
    gateway_route_cache: tuple[str, str | None] | None = None
    reconnect_barrier: ReconnectControlBarrierHandle | None = None  # custom_agents.protocol1_reconnect_barrier.ReconnectControlBarrier
    # Saved work this agent released after another agent took it over
    # (custom_agents.custody_loss); set when the agent connects.
    custody_release: CustodyReleaseHandle | None = None  # custom_agents.custody_loss.CustodyRelease
    local_team_runtime: LocalAgentTeamRuntime | None = None
    worker_launch: Any = None
    worker_ready: bool = False
    queue_pressure_notifications: QueuePressureNotificationsHandle | None = None  # custom_agents.task_queue_notifications.QueuePressureNotifications
    # Set once this worker loses its launch lease; see lease_loss_wind_down.
    lease_loss_wind_down: LeaseLossWindDownHandle | None = None  # custom_agents.lease_loss_wind_down.LeaseLossWindDown


@dataclass(slots=True, repr=False)
class AgentWorkerPoolState(_PydanticInstanceHolder):
    """Worker-pool controller tracking and draining state."""

    # Set by the worker pool controller when the pool is above its limit: the
    # worker stops asking for work and exits once it holds none.
    draining: bool = False
    # When the pool controller first saw waiting/unacknowledged work per type, and
    # consecutive passes a type's protocol 1 pool consumer was missing
    # (custom_agents.worker_pool_controller; read by inspect_worker_pools).
    wait_started_at: dict[str, datetime] = field(default_factory=dict)
    missing_consumers_in_row: dict[str, int] = field(default_factory=dict)
    # Worker types whose starts the hourly start limit refuses right now; the
    # controller logs when a type enters and leaves this set.
    rate_limited_types: set[str] = field(default_factory=set)
    # Refusals before a start record, in a row per worker type; the controller
    # reports the type's start problem from the second on.
    refusals_in_row: dict[str, int] = field(default_factory=dict)
    snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, repr=False)
class AgentRuntimeHousekeepingState(_PydanticInstanceHolder):
    """Liveness, team directory, periodic sweep, and stop-reason tracking state."""

    liveness_observation: LivenessObservationHandle | None = None  # custom_agents.liveness_observation.LivenessObservation
    agent_id_by_name: dict[str, str] = field(default_factory=dict)
    # Names two live agents share now, with their holders (custom_agents.team_directory).
    ambiguous_team_names: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Next time the lead removes status rows of agents that are gone
    # (agent_liveness.prune_departed_agent_rows).
    agent_row_prune_after: float = 0.0
    # Next time to look for decided access requests whose notice never arrived
    # (access_request_runtime.resume_decided_access_waits).
    decided_access_check_after: float = 0.0
    # Next time the lead looks for dead agents holding unfinished work, and what
    # it remembers per dead owner: refusals and lines already logged
    # (orphaned_work_takeover.take_over_orphaned_work).
    orphaned_work_check_after: float = 0.0
    orphaned_work_takeovers: dict[str, Any] = field(default_factory=dict)
    stop_reasons_by_task_id: dict[str, str] = field(default_factory=dict)
    stop_reply_owner_counts: dict[str, int] = field(default_factory=dict)
    untracked_subtask_warnings: set[str] = field(default_factory=set)

    def consume_stop_reason(self, task_id: str) -> str | None:
        """Pop and return the recorded stop reason for ``task_id``, if any."""
        return self.stop_reasons_by_task_id.pop(task_id, None)


def parse_iso_timestamp(timestamp: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into an aware UTC datetime, or return None."""
    if not timestamp:
        return None
    try:
        parsed = datetime.fromisoformat(timestamp)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


__all__ = [
    "AgentPendingWorkState",
    "AgentProtocol1Collaborators",
    "AgentRuntimeHousekeepingState",
    "AgentStoreRegistry",
    "AgentStrandsRuntimeState",
    "AgentTurnExecutionState",
    "AgentWorkerPoolState",
    "parse_iso_timestamp",
]
