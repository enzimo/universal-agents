"""Cohesive DP9c port Protocols for DP4 task/schedule/pending-work runtime services (CP6e/CP7).

Lives at DP9c (below every consumer DP in ``custom_agents``, above ``ua_kernel``,
``custom_messages``, ``storage``, and ``runtime_settings``) so methods carry concrete
contract/storage/config/handle return types wherever the concrete DP4 function has one.
Four methods intentionally keep ``Any`` return annotations because their concrete DP4
implementations are themselves typed that way (``run_as_owned_task -> Any`` forwards an
arbitrary coroutine result, ``sign_owner_escalation_for_protocol1 -> Any | None`` returns
a dynamic authority-token record, ``finish_unarchived_terminal_tasks -> list[Any]``
returns internal terminalization records, and ``admit_task_with_replay -> tuple[bool, Any]``
mirrors ``task_manager.admit_task_with_replay``).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import datetime, timedelta
from typing import Any, Literal, Optional, ParamSpec, Protocol, TypeVar

from custom_agents._coordination_ports import WorkLedgerHandle
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
from custom_messages.contracts.task_control_v1 import (
    FinishedTaskSummary,
    TaskControlCommand,
)
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import TaskHistoryImportance, TaskHistoryType
from custom_messages.records.objectives import (
    ObjectiveWorkCheckpoint,
    ObjectiveWorkSession,
)
from runtime_settings.schedule_workers import ScheduleWorkersConfig
from storage.objective_work_repository import ObjectiveWorkRepository
from storage.schedule_change_types import (
    PreparedScheduleChange,
    ScheduleChangeRequestV1,
    WorkerConfigurationRequestV1,
)
from storage.schedule_changes import ScheduleWriter
from storage.stuck_work_repository import StuckWorkRepository
from storage.stuck_work_types import StaleFinding
from storage.task_records import (
    HopelessTimedWaitFailure,
    ReworkMarker,
    TerminalizationOutcome,
    TimedWaitDecision,
    WaitLogSpec,
)
from ua_kernel.agent_roles import AgentPendingWorkHost

_P = ParamSpec("_P")
_T = TypeVar("_T")


class PendingWorkRuntimePort(Protocol):
    """Port implemented by ``custom_agents.pending_work_runtime`` (DP4)."""

    def on_event_loop_thread(self) -> bool: ...

    async def run_as_owned_task(
        self,
        agent: AgentPendingWorkHost,
        coroutine: Coroutine[Any, Any, Any],
        *,
        name: str,
    ) -> Any: ...

    def schedule_pending_work(self, agent: AgentPendingWorkHost) -> None: ...

    def start_owned_task(
        self,
        agent: AgentPendingWorkHost,
        make_coroutine: Callable[[], Coroutine[Any, Any, Any]],
        *,
        name: str,
    ) -> asyncio.Task[None] | None: ...

    def wake_pending_work_after(
        self,
        agent: AgentPendingWorkHost,
        delay_seconds: float,
    ) -> asyncio.TimerHandle | None: ...

    def schedule_peer_retry_wake(
        self,
        agent: AgentPendingWorkHost,
        delay_seconds: float,
    ) -> asyncio.TimerHandle | None: ...


class TaskHumanBlockersPort(Protocol):
    """Port implemented by ``custom_agents.task_human_interaction_blockers`` (DP4)."""

    def clear_answered_blocker(
        self,
        host: Any,
        task_id: str,
        answers: Iterable[tuple[str, Mapping[str, Any]]],
        resumed_interrupt_ids: Iterable[str] | None = None,
        answered_interrupt_ids: Iterable[str] | None = None,
    ) -> bool: ...

    def clear_human_interaction_blocker(self, host: Any, task_id: str) -> bool: ...

    def clear_stale_access_blocker(self, host: Any, task_id: str) -> bool: ...

    def clear_stale_change_review_blocker(self, host: Any, task_id: str) -> bool: ...

    def get_human_interaction_blocker(self, host: Any, task_id: str) -> dict[str, Any] | None: ...

    def record_human_interaction_blocker(
        self,
        host: Any,
        task_id: str,
        blocker: dict[str, Any],
    ) -> None: ...

    def remove_answer_mark(
        self,
        host: Any,
        task_id: str,
        kind: str,
        wait_id: str,
    ) -> dict[str, Any] | None: ...


class TaskTerminalizationPort(Protocol):
    """Port implemented by ``custom_agents.task_terminalization_runtime`` (DP4) for terminalization actions."""

    async def finish_terminal_task_after_custody_confirmed(self, agent: Any, task_id: str) -> bool: ...

    async def finish_terminal_task_without_reply(
        self,
        agent: Any,
        task_id: str,
        *,
        outcome: str,
    ) -> bool: ...

    async def finish_unarchived_terminal_tasks(
        self,
        agent: Any,
        now_ts: str,
        *,
        spaced_pass: bool | None = None,
        notify_failed_requesters: bool | None = None,
        wake: bool | None = None,
    ) -> list[Any]: ...

    async def handle_terminal_reply_task_closed(
        self,
        agent: Any,
        task_id: str,
        *,
        refused_message_id: str | None = None,
    ) -> bool: ...

    async def run_cancel_task(
        self,
        agent: Any,
        task_id: str,
        reason: str,
        timestamp: str,
        *,
        review_objective: bool | None = None,
        requester_notified: bool | None = None,
        post_write_event: str | None = None,
        custody_moved_event: str | None = None,
    ) -> TerminalizationOutcome: ...

    async def run_complete_task(
        self,
        agent: Any,
        task_id: str,
        timestamp: str,
        *,
        post_write_event: str | None = None,
        custody_moved_event: str | None = None,
        partial: bool | None = None,
    ) -> TerminalizationOutcome: ...

    async def run_fail_task(
        self,
        agent: Any,
        task_id: str,
        reason: str,
        timestamp: str,
        *,
        post_write_event: str,
        custody_moved_event: str,
        defer_archive_until_notified: bool | None = None,
        requester_notified: bool | None = None,
        turn_finalized: bool | None = None,
    ) -> TerminalizationOutcome: ...

    async def silent_complete_root_for_decision_ahead(
        self,
        agent: Any,
        *,
        root_task_id: str,
        now_iso: str,
        logger: Any = None,
    ) -> bool: ...


class TaskFailureReplyPort(Protocol):
    """Port implemented by ``custom_agents.task_terminalization_runtime`` (DP4) for reply/finalization guards."""

    def in_flight_failure_replies(self, agent: Any) -> frozenset[str]: ...

    def failure_reply_in_flight(self, agent: Any, task_id: str) -> AbstractContextManager[None]: ...

    async def mark_requester_notified_best_effort(
        self,
        agent: Any,
        manager: Any,
        task_id: str,
        *,
        finish_archive: bool | None = None,
        clear_awaiting_custody: bool | None = None,
        post_write_event: str | None = None,
        custody_moved_event: str | None = None,
    ) -> None: ...

    async def mark_turn_finalized_best_effort(
        self,
        agent: Any,
        manager: Any,
        task_id: str,
        *,
        custody_moved_event: str | None = None,
    ) -> None: ...


class TaskStateTransitionsPort(Protocol):
    """Port implemented by ``custom_agents.task_state_transitions`` (DP4)."""

    def clear_answered_blocker_with_resume_note(
        self,
        manager: Any,
        task_id: str,
        answers: Iterable[tuple[str, Mapping[str, Any]]],
        *,
        resumed_interrupt_ids: Iterable[str] | None = None,
        answered_interrupt_ids: Iterable[str] | None = None,
        replace_directives: tuple[str, ...] | None = None,
        now: datetime | None = None,
    ) -> tuple[bool, Optional[str]]: ...

    def record_blocker_with_history(
        self,
        host: Any,
        task_id: str,
        blocker: dict[str, Any],
        *,
        history_summary: str,
        history_details: dict[str, Any],
        entry_type: TaskHistoryType | None = None,
        importance: TaskHistoryImportance | None = None,
    ) -> bool: ...

    def resume_access_wait_from_directive(
        self,
        manager: Any,
        task_id: str,
        *,
        request_id: str,
        directive: str | None,
        history: str,
        history_details: dict[str, Any],
        timestamp: str,
        front: bool | None = None,
    ) -> str: ...

    def resume_change_review_wait_from_directive(
        self,
        manager: Any,
        task_id: str,
        *,
        request_id: str,
        directive: str | None,
        history: str,
        history_details: dict[str, Any],
        timestamp: str,
        front: bool | None = None,
    ) -> str: ...


class CommitFlushPort(Protocol):
    """Port implemented by ``custom_agents.commit_flushes`` (DP4) for local-pause WAL flushes."""

    async def flush_local_pause_commits(
        self,
        logger: logging.Logger,
        *,
        agent_id: str,
        task_id: str,
        pause_kind: str,
    ) -> bool: ...


class PendingReportRuntimeHandle(Protocol):
    """Narrow structural handle over ``custom_agents.pending_report_runtime.PendingReportRuntime``."""

    @property
    def ledger(self) -> WorkLedgerHandle: ...

    def record_checkpoint_ref(
        self,
        task_id: str,
        *,
        checkpoint_ref: Mapping[str, Any],
        summary: Optional[str] = None,
        durable: bool = True,
    ) -> dict[str, Any]: ...

    def begin_in_flight_outward_action(
        self,
        task_id: str,
        *,
        action_id: str,
        action_type: str,
        summary: str,
        durable: bool = True,
    ) -> dict[str, Any]: ...

    def finish_in_flight_outward_action(
        self,
        task_id: str,
        *,
        action_id: str,
        outcome: Literal["completed", "sent", "outcome_unknown", "cancelled"] = "completed",
        durable: bool = True,
    ) -> bool: ...

    def record_held_action(
        self,
        task_id: str,
        *,
        action_id: Optional[str],
        action_type: str,
        summary: str,
        state: str = "held",
        durable: bool = True,
    ) -> dict[str, Any]: ...


class PendingReportRuntimePort(Protocol):
    """Port implemented by ``custom_agents.pending_report_runtime`` (DP4)."""

    def drop_held_actions_for_custody_loss(
        self,
        agent: Any,
        task_id: str,
        *,
        reason: str | None = None,
    ) -> list[dict[str, Any]]: ...

    def get_pending_report_runtime(
        self,
        agent: Any,
        *,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> Optional[PendingReportRuntimeHandle]: ...

    def is_task_custody_window_expired(
        self,
        agent: Any,
        task_id: str,
        *,
        now: Optional[datetime] = None,
    ) -> bool: ...

    def mark_steering_corrected_assumptions(
        self,
        agent: Any,
        *,
        task_id: str,
        guidance_text: str,
        steer_id: Optional[str] = None,
    ) -> list[ReworkMarker]: ...


class TaskOperationRuntimeHandle(Protocol):
    """Narrow structural handle over ``custom_agents.task_operation_runtime.TaskOperationRuntime``."""

    def inside_operation(self) -> bool: ...

    async def run(
        self,
        operation: Callable[_P, _T],
        /,
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> _T: ...

    def run_sync(
        self,
        operation: Callable[_P, _T],
        /,
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> _T: ...


class ObjectiveWorkSessionCoordinatorHandle(Protocol):
    """Narrow structural handle over ``custom_agents.objective_work_sessions.ObjectiveWorkSessionCoordinator``."""

    @property
    def objective_work_repository(self) -> ObjectiveWorkRepository | None: ...

    def prompt_context(self, session: ObjectiveWorkSession) -> str: ...

    def invocation_limits(self, session: ObjectiveWorkSession) -> dict[str, int]: ...

    def checkpoint_invocation_limits(self, session: ObjectiveWorkSession) -> dict[str, int]: ...

    def remaining_work_tool_calls(self, session: ObjectiveWorkSession) -> int: ...

    def missing_required_skills(self, session: ObjectiveWorkSession) -> list[str]: ...

    def degraded_checkpoint(
        self,
        session: ObjectiveWorkSession,
        *,
        reason: str,
    ) -> ObjectiveWorkCheckpoint: ...

    def account_invocation(
        self,
        session: ObjectiveWorkSession,
        *,
        elapsed_seconds: float,
        turns: int,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        stop_reason: Optional[str],
        cache_read_input_tokens: int = 0,
        cache_write_input_tokens: int = 0,
        tool_calls: int = 0,
    ) -> ObjectiveWorkSession: ...

    def session_for_meta(self, session_id: Optional[str]) -> Optional[ObjectiveWorkSession]: ...

    def session_for_task(self, task_id: Optional[str]) -> Optional[ObjectiveWorkSession]: ...


class AgentStateStoreLivenessHandle(Protocol):
    """Typed structural view of ``custom_agents.agent_state_store.AgentStateStore``."""

    def upsert(self, status: AgentStatus) -> None: ...

    def remove(self, agent_id: str) -> bool: ...

    def remove_unseen(self, agent_id: str, last_seen_at: Optional[str]) -> bool: ...

    def get_by_id(self, agent_id: str) -> Optional[AgentStatus]: ...

    def get_all(self) -> list[AgentStatus]: ...

    def query(self, filters: dict[str, Any]) -> list[AgentStatus]: ...


class TaskOperationRuntimePort(Protocol):
    """Port implemented by ``custom_agents.task_operation_runtime`` (DP4)."""

    def submitting_task(self) -> Optional[asyncio.Task[Any]]: ...


class AgentStateStoreFactoryPort(Protocol):
    """Port implemented by ``custom_agents.agent_state_store`` (DP4)."""

    def create_agent_state_store(
        self,
        *,
        db_path: str | None = None,
        logger: Any = None,
        storage_settings: Any = None,
    ) -> AgentStateStoreLivenessHandle: ...


class ScheduledRunContextsPort(Protocol):
    """Port implemented by ``custom_agents.scheduled_run_contexts`` (DP4)."""

    async def sign_handback_redispatch_for_protocol1(
        self,
        agent: Any,
        meta: Any,
        *,
        schedule_id: str,
        root_task_id: str,
        owner: Any,
        scheduled_job_id: str | None = None,
    ) -> tuple[bool, str | None]: ...

    async def sign_owner_escalation_for_protocol1(
        self,
        agent: Any,
        meta: Any,
        *,
        schedule_id: str,
        root_task_id: str,
        task_id: str,
    ) -> Any | None: ...

    async def sign_system_run_async(
        self,
        agent: Any,
        meta: Any,
        *,
        schedule_id: str,
        claim_token: str | None = None,
        root_task_id: str | None = None,
        require_wire_token: bool | None = None,
        prefer_wire_token: bool | None = None,
    ) -> bool: ...


class StaleSchedulesPort(Protocol):
    """Port implemented by ``custom_agents.stale_schedules`` (DP4)."""

    def administrator_findings(self, team_id: str) -> tuple[StaleFinding, ...]: ...

    async def check_schedules(self, agent: Any) -> str: ...


class TimedWaitRuntimePort(Protocol):
    """Port implemented by ``custom_agents.timed_wait_runtime`` (DP4)."""

    async def fail_timed_wait_outlasting_deadline(
        self,
        agent: Any,
        task_id: str,
        *,
        deadline: datetime,
        message_for_blocker: Callable[[Mapping[str, Any]], str],
        discard_steering: Callable[..., Awaitable[Any]],
    ) -> HopelessTimedWaitFailure | None: ...

    async def finish_timed_wait(self, agent: Any, decision: TimedWaitDecision) -> bool: ...

    async def resume_due_timed_waits(
        self,
        agent: Any,
        *,
        now: datetime | None = None,
        at_start: bool | None = None,
    ) -> int: ...

    async def resume_without_paused_turn(
        self,
        agent: Any,
        task_id: str,
        steering: TaskSteering,
        *,
        why: str,
    ) -> bool: ...

    async def stage_timed_wait(
        self,
        agent: Any,
        *,
        task_id: str,
        interrupt_id: str,
        reason: dict[str, Any],
        msg_meta: Any,
        defer_for_other_wait: bool | None = None,
        deferred_by: str | None = None,
    ) -> TimedWaitDecision: ...


class TaskManagerCustodyPort(Protocol):
    """Port implemented by ``custom_agents.task_manager`` (DP4) for admission and custody mutations."""

    def admit_task_with_replay(
        self,
        task_manager: Any,
        task: Task,
        header: MessageHeader,
        meta: MessageMeta,
        *,
        owner_person_id: str | None,
        handled_at: str | None = None,
        handled_queue_name: str | None = None,
        schedule_admission: ScheduleOccurrenceV1 | None = None,
        replay_admission: Any = None,
        protocol1_custody: bool | None = None,
        protocol1_root_task_id: str | None = None,
        protocol1_origin: str | None = None,
        awaiting_custody: bool | None = None,
        awaiting_custody_since: str | None = None,
        custody_token: int | None = None,
        custody_sequence: int | None = None,
        custody_window: Mapping[str, Any] | None = None,
        thread_record: Any = None,
        received_request_attachments: Any = None,
        request_intent_text: str | None = None,
        request_deadline_at: str | None = None,
        request_deadline_rule: str | None = None,
    ) -> tuple[bool, Any]: ...

    def advance_protocol1_custody_sequence(
        self,
        task_manager: Any,
        task_id: str,
        *,
        sequence: int,
    ) -> bool: ...

    def can_drop_protocol1_task(
        self,
        task_manager: Any,
        task_id: str,
        *,
        sequence: int | None = None,
        require_unconfirmed: bool | None = None,
        custody_token: int | None = None,
    ) -> bool: ...

    def confirm_protocol1_custody(
        self,
        task_manager: Any,
        task_id: str,
        *,
        custody_token: int,
        sequence: int,
        custody_window: Mapping[str, Any],
        owner_person_id: str | None = None,
        task_context: Any = None,
        clear_awaiting: bool | None = None,
        advance_sequence: bool | None = None,
        ensure_protocol1_custody: bool | None = None,
    ) -> bool: ...

    def drop_unconfirmed_protocol1_task(
        self,
        task_manager: Any,
        task_id: str,
        *,
        sequence: int | None = None,
        require_unconfirmed: bool | None = None,
        notify_released: bool | None = None,
        custody_token: int | None = None,
        release_reason: str | None = None,
    ) -> bool: ...


class SchedulePermitsRuntimePort(Protocol):
    """Port implemented by ``custom_agents.schedule_permits`` (DP4)."""

    def attach_owner_permit(
        self,
        agent: Any,
        meta: Any,
        *,
        schedule_id: str,
        person_id: str,
    ) -> bool: ...

    def attach_run_permit(
        self,
        agent: Any,
        meta: Any,
        *,
        schedule_id: str,
        person_id: str | None,
    ) -> bool: ...


class TaskQueueRuntimePort(Protocol):
    """Port implemented by ``custom_agents.task_queue_safety`` / ``task_queue_notifications`` (DP4)."""

    def enqueue_priority_task(self, manager: Any, task_id: str) -> bool: ...

    async def check_queue_pressure(self, agent: Any) -> None: ...


class PausedWaitResumePort(Protocol):
    """Port implemented by ``custom_agents.paused_wait_resume`` (DP4)."""

    def drop_paused_turn(
        self,
        agent: Any,
        task_id: str,
        interrupt_id: str | None,
        *,
        why: str,
        log: WaitLogSpec,
    ) -> bool: ...

    async def hand_answer_to_paused_turn(
        self,
        agent: Any,
        *,
        task_id: str,
        kind: str,
        wait_id: str,
        steering: TaskSteering,
        interrupt_id: str | None = None,
        replace_pending: bool | None = None,
        at: str | None = None,
    ) -> bool: ...

    def paused_turn_waits(
        self,
        agent: Any,
        task_id: str,
        interrupt_id: str | None,
    ) -> bool: ...

    async def resume_from_note(
        self,
        agent: Any,
        *,
        task_id: str,
        kind: str,
        wait_id: str,
        note: str,
        history: str,
        history_details: dict[str, Any],
        wake: bool | None = None,
        at: str | None = None,
    ) -> bool: ...


class TaskControlRuntimePort(Protocol):
    """Port implemented by ``custom_agents.runtime_task_controls`` (DP4)."""

    async def apply_task_control(
        self,
        agent: Any,
        command: TaskControlCommand,
        response: TaskControlCommand,
        *,
        person: Any,
        list_roots: Callable[..., Awaitable[list[Any]]],
        summarize_root: Callable[..., Awaitable[Any]],
        cancel_roots: Callable[..., Awaitable[list[Any]]],
    ) -> None: ...

    def finished_task_inventory(
        self,
        agent: Any,
        command: TaskControlCommand,
        *,
        person: Any,
    ) -> tuple[list[FinishedTaskSummary], int]: ...


class ScheduleChangesRuntimePort(Protocol):
    """Port implemented by DP4 schedule change/worker/installation services."""

    def prepare_schedule_change(
        self,
        store: Any,
        request: ScheduleChangeRequestV1,
        *,
        person_id: Optional[str],
        change_writer: Optional[ScheduleWriter] = None,
    ) -> PreparedScheduleChange: ...

    def prepare_worker_configuration(
        self,
        agent: Any,
        request: WorkerConfigurationRequestV1,
    ) -> PreparedScheduleChange: ...

    def validate_worker_eligibility_change(
        self,
        agent: Any,
        limits: ScheduleWorkersConfig,
        proposed: list[str],
    ) -> None: ...

    async def create_schedule_from_turn_action(
        self,
        agent: Any,
        msg: ScheduledMessage,
        *,
        msg_header: Optional[MessageHeader] = None,
        msg_meta: Optional[MessageMeta] = None,
        request_id: Optional[str] = None,
    ) -> None: ...


class StuckWorkRuntimePort(Protocol):
    """Port implemented by ``custom_agents.stuck_work`` (DP4)."""

    async def report_stuck_work(
        self,
        agent: Any,
        source: Any,
        *,
        notice_after: timedelta,
        now: datetime,
        repository_factory: Callable[[Any], StuckWorkRepository] | None = None,
    ) -> None: ...


class StuckTasksRuntimePort(Protocol):
    """Port implemented by ``custom_agents.stuck_tasks`` (DP4)."""

    def resolve_person_for_unfinished_tasks(
        self,
        agent: Any,
        unfinished: Sequence[Any],
    ) -> str | None: ...


__all__ = [
    "AgentStateStoreFactoryPort",
    "AgentStateStoreLivenessHandle",
    "CommitFlushPort",
    "ObjectiveWorkSessionCoordinatorHandle",
    "PausedWaitResumePort",
    "PendingReportRuntimeHandle",
    "PendingReportRuntimePort",
    "PendingWorkRuntimePort",
    "ScheduleChangesRuntimePort",
    "SchedulePermitsRuntimePort",
    "ScheduledRunContextsPort",
    "StaleSchedulesPort",
    "StuckTasksRuntimePort",
    "StuckWorkRuntimePort",
    "TaskControlRuntimePort",
    "TaskFailureReplyPort",
    "TaskHumanBlockersPort",
    "TaskManagerCustodyPort",
    "TaskOperationRuntimeHandle",
    "TaskOperationRuntimePort",
    "TaskQueueRuntimePort",
    "TaskStateTransitionsPort",
    "TaskTerminalizationPort",
    "TimedWaitRuntimePort",
]
