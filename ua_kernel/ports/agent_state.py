"""Narrow collaborator handle Protocols stored on ``custom_agents.agent_runtime_state`` (C48, C53).

Every Protocol matches the exact real concrete class signatures and attributes,
verified by ``tests/port_conformance_check.py`` under strict mypy.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from typing import Any, Optional, Protocol

from ua_kernel.ports.conversation import CompactionResult


class AgentStateStoreHandle(Protocol):
    """Concrete owner: ``custom_agents.agent_state_store.AgentStateStore``."""

    def get_all(self) -> list[Any]: ...
    def get_by_id(self, agent_id: str) -> Any: ...
    def upsert(self, status: Any) -> None: ...
    def remove(self, agent_id: str) -> bool: ...


class ScheduleStoreHandle(Protocol):
    """Concrete owner: ``custom_agents.schedule_store.ScheduleStore``."""

    def add(
        self,
        msg: Any,
        *,
        claim_team_id: str | None = None,
        claim_named_agent_type: str | None = None,
        claim_agent_id: str | None = None,
        remaining_count_override: Any = ...,
        system_mutation_permit: Any = None,
        system_mutation_operation: Any = ...,
        system_mutation_request_binding: dict[str, Any] | None = None,
        deferred_message: Any = None,
        create_only: bool = False,
        owner_vouched: bool | None = None,
        delivery_ref: str | None = None,
        change_writer: Any = None,
    ) -> str: ...
    def list_scheduled_messages(self, *, team_id: str) -> list[Any]: ...
    def all_rows(self) -> list[dict[str, Any]]: ...
    def get_scheduled_message(self, schedule_id: str) -> Any: ...
    def build_telemetry_snapshot(
        self,
        *,
        include_schedules: bool = True,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]: ...


class ConversationStoreHandle(Protocol):
    """Concrete owner: ``custom_agents.conversation_store.ConversationStore``."""

    def conversation_owners(self) -> dict[str, str]: ...


class ConversationCompactorHandle(Protocol):
    """Concrete owner: ``custom_agents.conversation_compaction.base.ConversationCompactor``."""

    compactor_type: str

    def build_prompt_context(
        self,
        *,
        store: Any,
        conversation_id: str,
        latest_request_text: str,
        exclude_task_id: Optional[str] = None,
    ) -> str: ...

    def compact_if_needed(
        self,
        *,
        store: Any,
        conversation_id: str,
        latest_request_text: str = "",
        exclude_task_id: Optional[str] = None,
    ) -> CompactionResult: ...


class ConversationSummaryGeneratorHandle(Protocol):
    """Concrete owner: ``custom_agents.conversation_summary.ConversationSummaryGenerator``."""

    def summarize_turn(self, request: Any) -> Any: ...


class MemoryReviewStoreHandle(Protocol):
    """Concrete owner: ``custom_agents.memory_review_store.MemoryReviewStore``."""

    def list_review_jobs(
        self,
        *,
        limit: int = 100,
        owner_team_id: Optional[str] = None,
        owner_named_agent_type: Optional[str] = None,
        conversation_id: Optional[str] = None,
        pending_only: bool = False,
        offset: int = 0,
    ) -> list[Any]: ...

    def get_review_job(self, review_job_id: str) -> Any: ...


class ParallelLanesHandle(Protocol):
    """Concrete owner: ``custom_agents.execution_lanes_runtime.ParallelLanes``."""

    parts: dict[str, Any]
    workers: dict[str, asyncio.Task[Any]]
    task: Optional[asyncio.Task[Any]]


class InterruptedTurnSessionHandle(Protocol):
    """Concrete owner: ``custom_agents.task_steering_runtime.StrandsInterruptedTurnSession``."""

    task_id: str
    resuming: bool

    @property
    def strands_agent(self) -> Any: ...


class LeadSteeringCoordinatorHandle(Protocol):
    """Concrete owner: ``custom_agents.lead_steering_runtime.LeadSteeringTurnCoordinator``."""

    def is_priority_requested(self, root_task_id: str) -> bool: ...
    def mark_priority_requested(self, root_task_id: str) -> None: ...
    def consume_priority_requested(self, root_task_id: str) -> bool: ...


class WorkerHoldRegistryHandle(Protocol):
    """Concrete owner: ``custom_agents.worker_steering_hold.WorkerHoldRegistry``."""

    def has_matching_hold(
        self,
        task_id: str,
        *,
        person_steering_id: Optional[str] = None,
        steer_id: Optional[str] = None,
        match_all_if_unspecified: bool = False,
    ) -> bool: ...

    def clear_hold(
        self,
        task_id: str,
        *,
        person_steering_id: Optional[str] = None,
        steer_id: Optional[str] = None,
        clear_all_if_unspecified: bool = False,
        mark_closed: bool = True,
    ) -> list[Any]: ...

    def clear_all_for_task(self, task_id: str) -> None: ...


class ServerFailuresHandle(Protocol):
    """Concrete owner: ``custom_agents.mcp_server_tools.ServerFailures``."""

    by_tool: dict[str, Any]
    access_version: Optional[int]


class SkillCatalogRuntimeStateHandle(Protocol):
    """Concrete owner: ``custom_agents.skill_catalog_runtime.SkillCatalogRuntimeState``."""

    last_error: Optional[str]
    seen_mutations: deque[str]


class AgentProcessHostHandle(Protocol):
    """Concrete owner: ``custom_agents.agent_host.AgentProcessHost``."""

    team: str
    team_view_reader: Optional[Any]

    async def ask_team(
        self,
        kind: str,
        body: Mapping[str, Any],
        *,
        sender_agent: str,
        authority: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]: ...


class AgentProtocol1WorkBridgeHandle(Protocol):
    """Concrete owner: ``custom_agents.protocol1_work.AgentProtocol1WorkBridge``."""

    @property
    def blob_store(self) -> Optional[Any]: ...

    @property
    def outbox(self) -> Any: ...

    @property
    def reconnect_barrier(self) -> Optional[Any]: ...

    @property
    def custody_coordinator(self) -> Optional[Any]: ...

    def current_team_view_reader(self) -> Any: ...

    def attach_reconnect_barrier(self, barrier: Any) -> None: ...

    async def rearm_awaiting_tasks_if_ready(self) -> int: ...


class Protocol1CustodyCoordinatorHandle(Protocol):
    """Concrete owner: ``custom_agents.protocol1_custody_runtime.Protocol1CustodyCoordinator``."""

    async def close(self) -> None: ...

    @property
    def active_timer_count(self) -> int: ...


class Protocol1ControlCoordinatorHandle(Protocol):
    """Concrete owner: ``custom_agents.protocol1_control_work.Protocol1ControlCoordinator``."""

    def record_task_stopped(self, task_id: str, *, response_sent: bool = False) -> None: ...

    def is_task_stopped(self, task_id: str) -> bool: ...

    def has_sent_stop_response(self, task_id: str) -> bool: ...

    def task_lock_for(self, task_id: str, *, agent: Any = None) -> AbstractAsyncContextManager[Any]: ...


class ReconnectControlBarrierHandle(Protocol):
    """Concrete owner: ``custom_agents.protocol1_reconnect_barrier.ReconnectControlBarrier``."""

    @property
    def is_armed(self) -> bool: ...

    @property
    def is_blocking_admissions(self) -> bool: ...

    def arm_on_reconnect(self, *, reason: str = "reconnected", start_watcher: bool = True) -> None: ...

    def release(self, *, reason: str = "caught_up") -> None: ...


class CustodyReleaseHandle(Protocol):
    """Concrete owner: ``custom_agents.custody_loss.CustodyRelease``."""

    released_task_ids: set[str]
    interrupting_task_ids: set[str]


class QueuePressureNotificationsHandle(Protocol):
    """Concrete owner: ``custom_agents.task_queue_notifications.QueuePressureNotifications``."""

    lock: asyncio.Lock
    notified_owners: set[str]


class LeaseLossWindDownHandle(Protocol):
    """Concrete owner: ``custom_agents.lease_loss_wind_down.LeaseLossWindDown``."""

    deadline: datetime
    exit_on_complete: bool
    resumable_task_ids: set[str]


class LivenessObservationHandle(Protocol):
    """Concrete owner: ``custom_agents.liveness_observation.LivenessObservation``."""

    checked_at: Optional[datetime]
    defer_until: float

    def observe(self, now: datetime, clock: float) -> Optional[float]: ...


__all__ = [
    "AgentProcessHostHandle",
    "AgentProtocol1WorkBridgeHandle",
    "AgentStateStoreHandle",
    "ConversationCompactorHandle",
    "ConversationStoreHandle",
    "ConversationSummaryGeneratorHandle",
    "CustodyReleaseHandle",
    "InterruptedTurnSessionHandle",
    "LeadSteeringCoordinatorHandle",
    "LeaseLossWindDownHandle",
    "LivenessObservationHandle",
    "MemoryReviewStoreHandle",
    "ParallelLanesHandle",
    "Protocol1ControlCoordinatorHandle",
    "Protocol1CustodyCoordinatorHandle",
    "QueuePressureNotificationsHandle",
    "ReconnectControlBarrierHandle",
    "ScheduleStoreHandle",
    "ServerFailuresHandle",
    "SkillCatalogRuntimeStateHandle",
    "WorkerHoldRegistryHandle",
]
