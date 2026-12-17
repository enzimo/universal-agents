"""Role Protocols for UniversalAgent and its component-owned state holders."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Protocol


class AgentIdentity(Protocol):
    """Stable identity, workspace locations, and logger of a running agent."""

    id: str
    name: str
    named_agent_type: str | None
    team_id: str | None
    is_team_lead: bool
    instance_root: str | None
    instance_config_path: str | None
    workspace_dir: str | None
    logger: logging.Logger
    started_at: datetime


class AgentSettingsView(Protocol):
    """Read-only view of operator-configured agent settings."""

    bootstrap_config: dict[str, Any]
    authorization_config: dict[str, Any]
    default_request_timezone: str | None
    output_retention_days: int
    scratch_retention_days: int
    row_retention: dict[str, int]
    memory_config: Mapping[str, Any]
    knowledge_config: dict[str, Any]
    worker_pools: dict[str, Any]


class ScheduleSettingsView(Protocol):
    """Operator-configured schedule maintenance and worker settings."""

    schedule_maintenance: dict[str, Any]
    schedule_workers: dict[str, Any]


class AgentStores(Protocol):
    """Persistence stores and repositories owned by an agent runtime."""

    agent_state_store: Any
    schedule_store: Any
    conversation_store: Any
    conversation_compactor: Any
    conversation_artifact_offloader: Any
    conversation_summary_generator: Any
    memory_review_store: Any
    pinned_memory_repository: Any
    knowledge_repository: Any
    memory_graph_repository: Any


class PendingWorkState(Protocol):
    """Mutable pending-work drain, owned background task, and cooldown state."""

    task: asyncio.Task[Any] | None
    requested: bool
    failures: int
    retry: asyncio.TimerHandle | None
    timers: set[asyncio.TimerHandle]
    owned_tasks: set[asyncio.Task[None]]
    scheduler_wake: asyncio.Event | None
    provider_cooldown_until: float | None
    provider_cooldown: Any


class TurnExecutionState(Protocol):
    """Mutable turn-execution lane, loop, interrupt, and task-steering state."""

    running_turns: dict[asyncio.Task[Any], Any]
    runtime_loop: asyncio.AbstractEventLoop | None
    execution_lanes: Any
    parallel_lanes: Any
    interrupted_turn_sessions: dict[str, Any]
    pending_interrupt_responses: dict[str, Any]
    pending_proactive_task_steering: dict[str, list[Any]]
    processed_task_steering_ids: set[str]
    consumed_task_steering_ids: dict[str, set[str]]
    lead_steering_coordinator: Any


class StrandsRuntimeParts(Protocol):
    """Strands SDK agent, model, plugin, skill, and context runtime state."""

    strands_agent: Any
    strands_model: Any
    strands_parts: Any
    strands_generation: int
    person_models: Any
    context_engine: Any
    context_debug_dump_plugin: Any
    mcp_server_failures: Any
    skills_fingerprint: tuple[tuple[str, int, int], ...] | None
    skill_catalog_runtime_state: Any


class Protocol1Collaborators(Protocol):
    """Protocol 1 host, bridge, custody, and local-team collaborators."""

    agent_host: Any
    work_bridge: Any
    custody_coordinator: Any
    custody_release: Any
    local_team_runtime: Any
    worker_launch: Any
    worker_ready: bool
    queue_pressure_notifications: Any
    lease_loss_wind_down: Any


class AgentContext(Protocol):
    """Multi-role agent view composing identity, lifecycle, task manager, and holders."""

    id: str
    team_id: str | None
    logger: logging.Logger
    should_exit: asyncio.Event
    task_manager: Any
    stores: AgentStores
    pending_work: PendingWorkState
    turn_execution: TurnExecutionState
    strands_runtime: StrandsRuntimeParts
    protocol1: Protocol1Collaborators


class AgentStoresHost(Protocol):
    """Narrow agent view for tool providers and store-backed runtime helpers."""

    id: str
    name: str
    team_id: str | None
    is_team_lead: bool
    logger: logging.Logger
    task_manager: Any
    stores: AgentStores

    def ensure_schedule_store(self) -> Any: ...


class AgentPendingWorkHost(Protocol):
    """Narrow agent view for pending-work drain and owned-task scheduling helpers."""

    id: str
    logger: logging.Logger
    should_exit: asyncio.Event
    pending_work: PendingWorkState
    turn_execution: TurnExecutionState

    def can_continue_pending_work(self) -> bool: ...
    async def continue_pending_work(self) -> None: ...
    async def start_parallel_lanes(self) -> None: ...
