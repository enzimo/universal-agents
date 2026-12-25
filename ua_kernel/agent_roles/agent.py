"""Role Protocols for UniversalAgent and its component-owned state holders."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Protocol


class AgentIdentity(Protocol):
    """Read-only view of identity, workspace locations, and logger of a running agent."""

    @property
    def id(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def named_agent_type(self) -> str | None: ...
    @property
    def team_id(self) -> str | None: ...
    @property
    def is_team_lead(self) -> bool: ...
    @property
    def instance_root(self) -> str | None: ...
    @property
    def instance_config_path(self) -> str | None: ...
    @property
    def workspace_dir(self) -> str | None: ...
    @property
    def logger(self) -> logging.Logger: ...
    @property
    def started_at(self) -> datetime: ...


class AgentSettingsView(Protocol):
    """Read-only view of operator-configured agent settings."""

    @property
    def bootstrap_config(self) -> Mapping[str, Any]: ...
    @property
    def authorization_config(self) -> Mapping[str, Any]: ...
    @property
    def default_request_timezone(self) -> str | None: ...
    @property
    def output_retention_days(self) -> int: ...
    @property
    def scratch_retention_days(self) -> int: ...
    @property
    def row_retention(self) -> Mapping[str, int]: ...
    @property
    def memory_config(self) -> Mapping[str, Any]: ...
    @property
    def knowledge_config(self) -> Mapping[str, Any]: ...
    @property
    def worker_pools(self) -> Mapping[str, Any]: ...


class ScheduleSettingsView(Protocol):
    """Read-only view of operator-configured schedule maintenance and worker settings."""

    @property
    def schedule_maintenance(self) -> Mapping[str, Any]: ...
    @property
    def schedule_workers(self) -> Mapping[str, Any]: ...


class AgentStores(Protocol):
    """Mutable persistence stores and repositories owned by an agent runtime."""

    agent_state_store: Any
    schedule_store: Any
    conversation_store: Any
    conversation_compactor: Any
    conversation_artifact_offloader: Any
    conversation_summary_generator: Any
    memory_review_store: Any
    pinned_memory_repository: Any
    knowledge_repository: Any


class PendingWorkState(Protocol):
    """Mutable pending-work drain, owned background task, and cooldown state."""

    task: asyncio.Task[Any] | None
    requested: bool
    failures: int
    retry: asyncio.TimerHandle | None
    peer_retry: tuple[asyncio.TimerHandle, float] | None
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
    """Mutable Strands SDK agent, model, plugin, skill, and context runtime state."""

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
    """Mutable Protocol 1 host, bridge, custody, and local-team collaborators."""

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

    @property
    def id(self) -> str: ...
    @property
    def team_id(self) -> str | None: ...
    @property
    def logger(self) -> logging.Logger: ...
    @property
    def should_exit(self) -> asyncio.Event: ...
    @property
    def task_manager(self) -> Any: ...
    @property
    def stores(self) -> AgentStores: ...
    @property
    def pending_work(self) -> PendingWorkState: ...
    @property
    def turn_execution(self) -> TurnExecutionState: ...
    @property
    def strands_runtime(self) -> StrandsRuntimeParts: ...
    @property
    def protocol1(self) -> Protocol1Collaborators: ...


class AgentStoresHost(Protocol):
    """Narrow agent view for tool providers and store-backed runtime helpers."""

    @property
    def id(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def team_id(self) -> str | None: ...
    @property
    def is_team_lead(self) -> bool: ...
    @property
    def logger(self) -> logging.Logger: ...
    @property
    def task_manager(self) -> Any: ...
    @property
    def stores(self) -> AgentStores: ...
    def ensure_schedule_store(self) -> Any: ...


class DeferredInboxView(Protocol):
    """Read-only view of queued messages waiting in an agent's deferred inbox."""

    @property
    def messages(self) -> Sequence[Any]: ...


class AgentPendingWorkHost(Protocol):
    """Narrow agent view for pending-work drain and owned-task scheduling helpers."""

    @property
    def id(self) -> str: ...
    @property
    def paused(self) -> bool: ...
    @property
    def main_lane_busy(self) -> bool: ...
    @property
    def logger(self) -> logging.Logger: ...
    @property
    def should_exit(self) -> asyncio.Event: ...
    @property
    def pending_work(self) -> PendingWorkState: ...
    @property
    def turn_execution(self) -> TurnExecutionState: ...
    @property
    def deferred_inbox(self) -> DeferredInboxView: ...
    async def continue_pending_work(self) -> bool: ...
    async def start_parallel_lanes(self) -> None: ...
