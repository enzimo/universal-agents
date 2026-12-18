"""Narrow collaborator handle Protocols stored on ``custom_agents.agent_runtime_state`` (C48).

Each Protocol describes the stable collaborator role held on a ``UniversalAgent``
state holder without creating upward ``TYPE_CHECKING`` imports into DP3/DP4/DP7a/DP8/DP12.
"""

from __future__ import annotations

from typing import Any, Protocol


class AgentStateStoreHandle(Protocol):
    """Concrete owner: ``custom_agents.agent_state_store.AgentStateStore``."""

    def load(self, *args: Any, **kwargs: Any) -> Any: ...
    def save(self, *args: Any, **kwargs: Any) -> Any: ...


class ScheduleStoreHandle(Protocol):
    """Concrete owner: ``custom_agents.schedule_store.ScheduleStore``."""

    def close(self) -> None: ...


class ConversationStoreHandle(Protocol):
    """Concrete owner: ``custom_agents.conversation_store.ConversationStore``."""

    def close(self) -> None: ...


class ConversationCompactorHandle(Protocol):
    """Concrete owner: ``custom_agents.conversation_compaction.ConversationCompactor``."""

    def build_prompt_context(self, **kwargs: Any) -> str: ...
    def compact_if_needed(self, **kwargs: Any) -> Any: ...


class ConversationSummaryGeneratorHandle(Protocol):
    """Concrete owner: ``custom_agents.conversation_summary.ConversationSummaryGenerator``."""

    def generate_summary(self, *args: Any, **kwargs: Any) -> Any: ...


class MemoryReviewStoreHandle(Protocol):
    """Concrete owner: ``custom_agents.memory_review_store.MemoryReviewStore``."""

    def close(self) -> None: ...


class ParallelLanesHandle(Protocol):
    """Concrete owner: ``custom_agents.execution_lanes_runtime.ParallelLanes``."""

    def close(self) -> None: ...


class InterruptedTurnSessionHandle(Protocol):
    """Concrete owner: ``custom_agents.task_steering_runtime.StrandsInterruptedTurnSession``."""

    task_id: str


class LeadSteeringCoordinatorHandle(Protocol):
    """Concrete owner: ``custom_agents.lead_steering_runtime.LeadSteeringTurnCoordinator``."""

    def close(self) -> None: ...


class WorkerHoldRegistryHandle(Protocol):
    """Concrete owner: ``custom_agents.worker_steering_hold.WorkerHoldRegistry``."""

    def has_matching_hold(self, task_id: str, **kwargs: Any) -> bool: ...
    def clear_hold(self, task_id: str, **kwargs: Any) -> list[Any]: ...


class ServerFailuresHandle(Protocol):
    """Concrete owner: ``custom_agents.mcp_server_tools.ServerFailures``."""

    def snapshot(self) -> Any: ...


class SkillCatalogRuntimeStateHandle(Protocol):
    """Concrete owner: ``custom_agents.skill_catalog_runtime.SkillCatalogRuntimeState``."""

    fingerprint: Any


class AgentProcessHostHandle(Protocol):
    """Concrete owner: ``custom_agents.agent_host.AgentProcessHost``."""

    team: str
    team_view_reader: Any


class AgentProtocol1WorkBridgeHandle(Protocol):
    """Concrete owner: ``custom_agents.protocol1_work.AgentProtocol1WorkBridge``."""

    def start(self, *args: Any, **kwargs: Any) -> Any: ...


class Protocol1CustodyCoordinatorHandle(Protocol):
    """Concrete owner: ``custom_agents.protocol1_custody_runtime.Protocol1CustodyCoordinator``."""

    def active_tokens(self) -> Any: ...


class CustodyReleaseHandle(Protocol):
    """Concrete owner: ``custom_agents.custody_loss.CustodyRelease``."""

    def release(self, *args: Any, **kwargs: Any) -> Any: ...


class QueuePressureNotificationsHandle(Protocol):
    """Concrete owner: ``custom_agents.task_queue_notifications.QueuePressureNotifications``."""

    def clear_task(self, task_id: str) -> None: ...


class LeaseLossWindDownHandle(Protocol):
    """Concrete owner: ``custom_agents.lease_loss_wind_down.LeaseLossWindDown``."""

    active: bool


class LivenessObservationHandle(Protocol):
    """Concrete owner: ``custom_agents.liveness_observation.LivenessObservation``."""

    def record(self, *args: Any, **kwargs: Any) -> Any: ...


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
    "Protocol1CustodyCoordinatorHandle",
    "QueuePressureNotificationsHandle",
    "ScheduleStoreHandle",
    "ServerFailuresHandle",
    "SkillCatalogRuntimeStateHandle",
    "WorkerHoldRegistryHandle",
]
