"""Dedicated typed state holders for component-owned UniversalAgent state.

Each dataclass holds one domain's mutable runtime state that previously lived as
flat ``PrivateAttr`` fields on ``UniversalAgent``. All holders use
``slots=True, repr=False`` so Pydantic ``repr(agent)`` and error formatting never
dump model clients, stores, or running-turn maps (C05).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(slots=True, repr=False)
class AgentStoreRegistry:
    """Persistence stores and repositories owned by a UniversalAgent instance."""

    agent_state_store: Any = None
    schedule_store: Any = None
    conversation_store: Any = None
    conversation_compactor: Any = None
    conversation_artifact_offloader: Any = None
    conversation_summary_generator: Any = None
    memory_review_store: Any = None
    pinned_memory_repository: Any = None
    knowledge_repository: Any = None
    memory_graph_repository: Any = None
    memory_graph_degraded_reason: str | None = None

    def snapshot_llm_components(self) -> tuple[Any, Any]:
        """Capture store-owned LLM components rebuilt on model/endpoint changes (C07)."""
        return (self.conversation_compactor, self.conversation_summary_generator)

    def restore_llm_components(self, snapshot: tuple[Any, Any]) -> None:
        """Restore store-owned LLM components after a failed model/endpoint rebuild (C07)."""
        self.conversation_compactor, self.conversation_summary_generator = snapshot


@dataclass(slots=True, repr=False)
class AgentPendingWorkState:
    """Pending-work drain, owned background task, scheduler wake, and cooldown state."""

    task: asyncio.Task[Any] | None = None
    requested: bool = False
    failures: int = 0
    retry: asyncio.TimerHandle | None = None
    timers: set[asyncio.TimerHandle] = field(default_factory=set)
    owned_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    scheduler_wake: asyncio.Event | None = None
    provider_cooldown_until: float | None = None
    provider_cooldown: Any = None


@dataclass(slots=True, repr=False)
class AgentTurnExecutionState:
    """Turn-execution lanes, runtime loop, interrupt, and task-steering state."""

    running_turns: dict[asyncio.Task[Any], Any] = field(default_factory=dict)
    runtime_loop: asyncio.AbstractEventLoop | None = None
    execution_lanes: Any = None
    parallel_lanes: Any = None
    interrupted_turn_sessions: dict[str, Any] = field(default_factory=dict)
    pending_interrupt_responses: dict[str, Any] = field(default_factory=dict)
    pending_proactive_task_steering: dict[str, list[Any]] = field(default_factory=dict)
    processed_task_steering_ids: set[str] = field(default_factory=set)
    consumed_task_steering_ids: dict[str, set[str]] = field(default_factory=dict)
    lead_steering_coordinator: Any = None
    worker_hold_registry: Any = None


@dataclass(slots=True, repr=False)
class AgentStrandsRuntimeState:
    """Strands SDK agent, model, plugin, skill, and context runtime state."""

    strands_agent: Any = None
    strands_model: Any = None
    strands_parts: Any = None
    strands_generation: int = 0
    person_models: Any = None
    context_engine: Any = None
    context_debug_dump_plugin: Any = None
    mcp_server_failures: Any = None
    skills_fingerprint: tuple[tuple[str, int, int], ...] | None = None
    skill_catalog_runtime_state: Any = None
    configured_model_provider: str | None = None
    configured_model_id: str | None = None
    persistent_model_capabilities: Any = None

    def snapshot_llm_components(self) -> tuple[Any, ...]:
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

    def restore_llm_components(self, snapshot: tuple[Any, ...]) -> None:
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


@dataclass(slots=True, repr=False)
class AgentProtocol1Collaborators:
    """Protocol 1 host, work bridge, custody, and local-team runtime collaborators."""

    agent_host: Any = None
    work_bridge: Any = None
    custody_coordinator: Any = None
    custody_release: Any = None
    local_team_runtime: Any = None
    worker_launch: Any = None
    worker_ready: bool = False
    queue_pressure_notifications: Any = None
    lease_loss_wind_down: Any = None


@dataclass(slots=True, repr=False)
class AgentWorkerPoolState:
    """Worker-pool controller tracking and draining state."""

    draining: bool = False
    wait_started_at: dict[str, datetime] = field(default_factory=dict)
    missing_consumers_in_row: dict[str, int] = field(default_factory=dict)
    rate_limited_types: set[str] = field(default_factory=set)
    refusals_in_row: dict[str, int] = field(default_factory=dict)
    snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, repr=False)
class AgentRuntimeHousekeepingState:
    """Liveness, team directory, periodic sweep, and stop-reason tracking state."""

    liveness_observation: Any = None
    agent_id_by_name: dict[str, str] = field(default_factory=dict)
    ambiguous_team_names: dict[str, tuple[str, ...]] = field(default_factory=dict)
    agent_row_prune_after: float = 0.0
    decided_access_check_after: float = 0.0
    orphaned_work_check_after: float = 0.0
    orphaned_work_takeovers: dict[str, Any] = field(default_factory=dict)
    stop_reasons_by_task_id: dict[str, str] = field(default_factory=dict)
    stop_reply_owner_counts: dict[str, int] = field(default_factory=dict)
    untracked_subtask_warnings: set[str] = field(default_factory=set)

    def consume_stop_reason(self, task_id: str) -> str | None:
        """Pop and return the recorded stop reason for ``task_id``, if any."""
        return self.stop_reasons_by_task_id.pop(task_id, None)


__all__ = [
    "AgentPendingWorkState",
    "AgentProtocol1Collaborators",
    "AgentRuntimeHousekeepingState",
    "AgentStoreRegistry",
    "AgentStrandsRuntimeState",
    "AgentTurnExecutionState",
    "AgentWorkerPoolState",
]
