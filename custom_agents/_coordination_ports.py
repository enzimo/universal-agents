"""Cohesive DP9c port Protocols for DP3 agent coordination services (CP6d).

Lives at DP9c (below every consumer DP in ``custom_agents``, above ``ua_kernel``,
``custom_messages``, ``storage``, and ``runtime_settings``) so every handle and
method carries its real contract/storage/config return type with zero ``Any``
return erasure.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any, Optional, Protocol, Union

from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.routing_v1 import ManagerEscalationContext
from custom_messages.contracts.task_v1 import Task
from runtime_settings.worker_pools import WorkerPoolsConfig
from storage.config import StorageSettings
from storage.delegated_task_repository import DelegatedTaskRepository
from storage.heartbeat_repository import HeartbeatItemRecord, HeartbeatSourceRecord
from storage.team_custody_repository import TeamCustodyRepository
from storage.work_ledger_sql import WorkLedgerLabelRow, WorkLedgerTaskRow
from storage.work_ledger_types import LedgerVisibilityScope, ResolvedLabelRef
from storage.worker_pool_repository import WorkerPoolRepository
from ua_kernel.agent_request_errors import AskBlocked, SessionlessAgent


class AgentRequestsPort(Protocol):
    """Port implemented by ``custom_agents.agent_requests`` (DP3) for host/team-view queries and RPC."""

    def process_host(self) -> Optional[Any]: ...

    def agent_blob_store(
        self,
        agent: Any,
        *,
        host: Any = None,
        timeout: Optional[float] = None,
    ) -> Optional[Any]: ...

    def draw_launch_agent_id(self, team_id: str, *, prefix: Optional[str] = None) -> str: ...

    def team_view(self) -> Optional[Any]: ...

    async def agents_without_session(self) -> list[SessionlessAgent]: ...

    async def ask_agent(
        self,
        agent: Any,
        kind: str,
        body: Mapping[str, Any],
        target_agent: str,
        *,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]: ...

    async def ask_each(
        self,
        agent: Any,
        kind: str,
        body: Mapping[str, Any],
        targets: Iterable[str],
        *,
        timeout: float,
    ) -> dict[str, Union[dict[str, Any], Exception]]: ...

    def cannot_ask(self, agent: Any, *, need_view: bool) -> Optional[AskBlocked]: ...


class Protocol1ControlWorkPort(Protocol):
    """Port implemented by ``custom_agents.protocol1_control_work`` (DP3) for custody takeover checks."""

    def pending_takeover_from_holder(
        self,
        agent: Any,
        task_id: str,
        *,
        include_adopted: Optional[bool] = None,
        task_info: Any = None,
    ) -> Optional[str]: ...

    def get_team_custody_repository(self, agent: Any) -> Optional[TeamCustodyRepository]: ...


class TaskCustodyPort(Protocol):
    """Port implemented by ``custom_agents.task_custody`` (DP3) for task-custody checks and archive cleanup."""

    def archived_task_request_cleanup_mode(
        self,
        row: Any,
        *,
        archiving_agent_id: Optional[str],
        requester_agent_id: Optional[str],
        custody_lookup_failed: Optional[bool] = None,
    ) -> str: ...

    def authoritatively_holds_custody(self, agent: Any, task_id: str) -> bool: ...

    def holds_task_custody(self, agent: Any, task_id: str) -> bool: ...

    def load_archived_task_custody_row(self, agent: Any, task_id: str) -> tuple[Any, bool]: ...


class WorkerSteeringHoldPort(Protocol):
    """Port implemented by ``custom_agents.worker_steering_hold`` (DP3) for post-access tool hold tracking."""

    def record_post_access_tool_begin(
        self,
        agent: Any,
        *,
        task_id: Optional[str],
        call_key: str,
        tool_name: str,
        arguments: Optional[Mapping[str, Any]] = None,
        selected_tool: Any = None,
    ) -> bool: ...

    def record_post_access_tool_end(
        self,
        agent: Any,
        *,
        task_id: Optional[str],
        call_key: str,
        succeeded: Optional[bool] = None,
        cancelled: Optional[bool] = None,
    ) -> None: ...

    def tool_call_action_key(self, event: Any) -> str: ...


class PoolLimitHandle(Protocol):
    """Read-only view of ``custom_agents.worker_pool_limits.PoolLimit``."""

    @property
    def scope(self) -> str: ...

    @property
    def effective(self) -> int: ...

    @property
    def default(self) -> int: ...

    @property
    def ceiling(self) -> int: ...

    @property
    def lasting(self) -> Optional[int]: ...

    @property
    def temporary(self) -> Optional[int]: ...

    @property
    def temporary_until_utc(self) -> Optional[datetime]: ...

    @property
    def source(self) -> str: ...


class WorkerPoolLimitsPort(Protocol):
    """Port implemented by ``custom_agents.worker_pool_limits`` (DP3) for pool limits and repository access."""

    def team_limit(
        self,
        agent: Any,
        settings: WorkerPoolsConfig,
        *,
        now: Optional[datetime] = None,
    ) -> PoolLimitHandle: ...

    def type_limit(
        self,
        agent: Any,
        agent_type: str,
        settings: WorkerPoolsConfig,
        *,
        now: Optional[datetime] = None,
    ) -> PoolLimitHandle: ...

    def worker_pool_repository(self, agent: Any) -> WorkerPoolRepository: ...


class PoolIntakeCooldownPort(Protocol):
    """Port implemented by ``custom_agents.pool_intake`` (DP3) for provider cooldown checks."""

    def provider_cooldown_active(self, agent: Any) -> bool: ...


class WorkLedgerHandle(Protocol):
    """Narrow handle over ``custom_agents.work_ledger.WorkLedger``."""

    def allocate_label(
        self,
        *,
        task_id: str,
        label_kind: str,
        record_id: str,
        idempotency_key: Optional[str] = None,
        state: str = "open",
        summary: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
        durable: bool = True,
    ) -> WorkLedgerLabelRow: ...

    def get_label_by_record_id(
        self,
        *,
        label_kind: str,
        record_id: str,
        task_id: Optional[str] = None,
    ) -> Optional[WorkLedgerLabelRow]: ...

    def get_task(self, task_id: str) -> Optional[WorkLedgerTaskRow]: ...

    def register_task(
        self,
        *,
        task_id: str,
        root_task_id: str,
        parent_task_id: Optional[str] = None,
        requester_target: Optional[str] = None,
        requester_id: Optional[str] = None,
        requester_role: Optional[str] = None,
        person_ref: Optional[str] = None,
        state: str = "open",
        intent_version: int = 0,
        intent_text: Optional[str] = None,
        deadline_at: Optional[str] = None,
        deadline_rule: Optional[str] = None,
        durable: bool = False,
    ) -> WorkLedgerTaskRow: ...

    def resolve_label(
        self,
        raw_label: str,
        *,
        scope: LedgerVisibilityScope,
        expected_kind: Optional[str] = None,
        require_open: bool = True,
        require_own_request: bool = False,
    ) -> ResolvedLabelRef: ...

    def resolve_owner_task_id(self, task_id: Optional[str]) -> Optional[str]: ...

    def valid_open_labels(
        self,
        *,
        scope: LedgerVisibilityScope,
        expected_kind: Optional[str] = None,
        own_request_only: bool = False,
    ) -> list[str]: ...


class WorkLedgerFactoryPort(Protocol):
    """Port implemented by ``custom_agents.work_ledger`` (DP3) for constructing a ``WorkLedger``."""

    def create_work_ledger(
        self,
        *,
        repository: Any,
        team_id: str,
        owner_agent_id: str,
        logger: Optional[logging.Logger] = None,
    ) -> WorkLedgerHandle: ...


class DelegatedWorkRuntimePort(Protocol):
    """Port implemented by ``custom_agents.delegated_work_runtime`` (DP3) for stopping and querying delegated tasks."""

    async def stop_delegated_task(
        self,
        agent: Any,
        *,
        parent_task_id: str,
        subtask_info: Any,
        reason: str,
    ) -> bool: ...

    def delegated_tasks(self, agent: Any) -> DelegatedTaskRepository: ...

    async def send_worker_stop(
        self,
        agent: Any,
        *,
        worker_agent_id: Optional[str],
        task_id: str,
        reason: str,
        stop_id: Optional[str] = None,
        cascade_to_subtasks: Optional[bool] = None,
    ) -> None: ...


class Protocol1WorkPort(Protocol):
    """Port implemented by ``custom_agents.protocol1_work`` (DP3) for outbound Protocol 1 message dispatch."""

    async def send_agent_outbound(
        self,
        agent: Any,
        *,
        message: Any,
        routing_key: Optional[str] = None,
        ttl_seconds: Optional[float] = None,
        for_administrators: Optional[bool] = None,
        custody_token: Optional[int] = None,
        deadline_at: Optional[datetime | str] = None,
        deadline_rule: Optional[str] = None,
        expected_offline_until: Optional[datetime | str] = None,
    ) -> Optional[int]: ...


class TaskSteeringStatePort(Protocol):
    """Port implemented by ``custom_agents.task_steering_runtime`` (DP3) for discarding task steering state."""

    async def discard_task_steering_state(
        self,
        agent: Any,
        *,
        task_id: str,
        reason: str,
    ) -> bool: ...


class DelegationProbePort(Protocol):
    """Port implemented by ``custom_agents.delegation_runtime`` (DP3) for live named-agent-type probes."""

    async def probe_live_named_agent_type(
        self,
        agent: Any,
        named_agent_type: Optional[str],
        target_agent_name: Optional[str] = None,
    ) -> Optional[AgentStatus]: ...


class HeartbeatStoreHandle(Protocol):
    """Narrow handle over ``custom_agents.heartbeat_store.HeartbeatStore``."""

    def ensure_source(
        self,
        *,
        source_id: str,
        title: str = "Heartbeat",
        enabled: bool = True,
    ) -> HeartbeatSourceRecord: ...

    def list_items(
        self,
        source_id: str,
        *,
        enabled_only: bool = False,
    ) -> list[HeartbeatItemRecord]: ...

    def seed_items_from_markdown(
        self,
        *,
        source_id: str,
        markdown_content: str,
        conversation_id_factory: Callable[[], str],
    ) -> list[HeartbeatItemRecord]: ...


class HeartbeatStorePort(Protocol):
    """Port implemented by ``custom_agents.heartbeat_store`` (DP3) for heartbeat store access and parsing."""

    def create_heartbeat_store(
        self,
        *,
        db_path: Optional[str] = None,
        logger_: Optional[logging.Logger] = None,
        storage_settings: Optional[StorageSettings] = None,
    ) -> HeartbeatStoreHandle: ...

    def extract_active_heartbeat_tasks(self, content: str) -> list[str]: ...


class WorkerMediationPort(Protocol):
    """Port implemented by ``custom_agents.worker_mediation`` (DP3) for worker-need context and answer routing."""

    def render_worker_need_context(
        self,
        escalation: Any,
        *,
        ledger: Any = None,
        root_task_id: Optional[str] = None,
    ) -> list[str]: ...

    def resolve_forwarded_subtask_answer(
        self,
        agent: Any,
        *,
        subtask_label: str,
        current_task_id: Optional[str] = None,
        note: Optional[str] = None,
    ) -> tuple[Any, str]: ...


class AgentLivenessPort(Protocol):
    """Port implemented by ``custom_agents.agent_liveness`` (DP3) for owner status and gone-after thresholds."""

    def lookup_owner_status(self, agent: Any, owner_agent_id: str) -> Optional[AgentStatus]: ...

    def owner_gone_after(self, agent: Any) -> timedelta: ...


class Protocol1DelegationPort(Protocol):
    """Port implemented by ``custom_agents.protocol1_delegation`` (DP3) for escalation question encoding."""

    def build_escalation_task_question_body(
        self,
        *,
        question_id: str,
        task_id: str,
        text: str,
        escalation: ManagerEscalationContext,
        sequence: Optional[int] = None,
    ) -> dict[str, Any]: ...


class CustodyLossPort(Protocol):
    """Port implemented by ``custom_agents.custody_loss`` (DP3) for custody-loss error classification."""

    def custody_moved(self, agent: Any, task_id: str, error: BaseException) -> bool: ...


class WorkingRequestsPort(Protocol):
    """Port implemented by ``custom_agents.working_requests`` (DP3) for resolving a turn's request id."""

    def turn_request_id(self, agent: Any, task_id: str | None) -> str | None: ...


class Protocol1RoutingPort(Protocol):
    """Port implemented by ``custom_agents.protocol1_routing`` (DP3) for topology contact rendering."""

    def render_topology_contact_paragraph(
        self,
        agent_role: str,
        *,
        topology: Optional[str] = None,
        allowed_topologies: Optional[Sequence[str]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> str: ...


class SubtaskWatchdogRuntimePort(Protocol):
    """Port implemented by ``custom_agents.subtask_watchdog_runtime`` (DP4) for cutoff settings and reconciliation."""

    def resolve_cutoff_waiting_settings(self, agent: Any) -> tuple[int, int, str]: ...

    async def fail_subtask_and_reconcile_parent(
        self,
        agent: Any,
        *,
        parent_task_id: str,
        subtask_info: Any,
        error_message: str,
        resume_parent: Optional[bool] = None,
        synthetic_context: Optional[str] = None,
        from_runtime_mailbox: Optional[bool] = None,
        runtime_event_id: Optional[str] = None,
    ) -> None: ...

    async def prepare_local_task_finalization_before_dispatch(
        self,
        agent: Any,
        *,
        incoming_task: Task,
        outgoing_task: Task,
    ) -> bool: ...

    async def complete_local_task_finalization_after_dispatch(
        self,
        agent: Any,
        *,
        task_id: str,
        after_action_report_sent: Optional[bool] = None,
    ) -> bool: ...


class TaskResumeRuntimePort(Protocol):
    """Port implemented by ``custom_agents.task_resume_runtime`` (DP4) for directive-driven parent resumes."""

    async def resume_task_with_directive(
        self,
        agent: Any,
        parent_task_info: Any,
        directive: str,
    ) -> None: ...


class RuntimeRecoveryPort(Protocol):
    """Port implemented by ``custom_agents.runtime_recovery`` (DP4) for recovered-task failure handling."""

    async def fail_recovered_executing_task(
        self,
        agent: Any,
        task_info: Any,
        *,
        now_ts: str,
        reason: str,
        snapshot_age_seconds: Optional[float],
    ) -> None: ...


__all__ = [
    "AgentLivenessPort",
    "AgentRequestsPort",
    "CustodyLossPort",
    "DelegatedWorkRuntimePort",
    "DelegationProbePort",
    "HeartbeatStoreHandle",
    "HeartbeatStorePort",
    "PoolIntakeCooldownPort",
    "PoolLimitHandle",
    "Protocol1ControlWorkPort",
    "Protocol1DelegationPort",
    "Protocol1RoutingPort",
    "Protocol1WorkPort",
    "RuntimeRecoveryPort",
    "SubtaskWatchdogRuntimePort",
    "TaskCustodyPort",
    "TaskResumeRuntimePort",
    "TaskSteeringStatePort",
    "WorkLedgerFactoryPort",
    "WorkLedgerHandle",
    "WorkerMediationPort",
    "WorkerPoolLimitsPort",
    "WorkerSteeringHoldPort",
    "WorkingRequestsPort",
]
