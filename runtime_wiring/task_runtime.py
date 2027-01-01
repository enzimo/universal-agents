"""DPc lazy-delegating singleton adapters for CP6e DP4 task/schedule/pending-work ports."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import datetime, timedelta
from typing import Any, Optional

from custom_agents._ports import (
    AGENT_STATE_STORE_FACTORY_PORT,
    COMMIT_FLUSH_PORT,
    PAUSED_WAIT_RESUME_PORT,
    PENDING_REPORT_RUNTIME_PORT,
    PENDING_WORK_RUNTIME_PORT,
    SCHEDULE_CHANGES_RUNTIME_PORT,
    SCHEDULE_PERMITS_RUNTIME_PORT,
    SCHEDULED_RUN_CONTEXTS_PORT,
    STALE_SCHEDULES_PORT,
    STUCK_TASKS_RUNTIME_PORT,
    STUCK_WORK_RUNTIME_PORT,
    TASK_CONTROL_RUNTIME_PORT,
    TASK_FAILURE_REPLY_PORT,
    TASK_HUMAN_BLOCKERS_PORT,
    TASK_MANAGER_CUSTODY_PORT,
    TASK_OPERATION_RUNTIME_PORT,
    TASK_QUEUE_RUNTIME_PORT,
    TASK_STATE_TRANSITIONS_PORT,
    TASK_TERMINALIZATION_PORT,
    TIMED_WAIT_RUNTIME_PORT,
)
from custom_agents._task_runtime_ports import (
    AgentStateStoreLivenessHandle,
    PendingReportRuntimeHandle,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
from custom_messages.contracts.task_control_v1 import (
    FinishedTaskSummary,
    TaskControlCommand,
)
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import TaskHistoryImportance, TaskHistoryType
from runtime_settings.schedule_workers import ScheduleWorkersConfig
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
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind


class _PendingWorkRuntimeAdapter:
    def on_event_loop_thread(self) -> bool:
        from custom_agents import pending_work_runtime

        return pending_work_runtime.on_event_loop_thread()

    async def run_as_owned_task(
        self,
        agent: AgentPendingWorkHost,
        coroutine: Coroutine[Any, Any, Any],
        *,
        name: str,
    ) -> Any:
        from custom_agents import pending_work_runtime

        return await pending_work_runtime.run_as_owned_task(agent, coroutine, name=name)

    def schedule_pending_work(self, agent: AgentPendingWorkHost) -> None:
        from custom_agents import pending_work_runtime

        pending_work_runtime.schedule_pending_work(agent)

    def start_owned_task(
        self,
        agent: AgentPendingWorkHost,
        make_coroutine: Callable[[], Coroutine[Any, Any, Any]],
        *,
        name: str,
    ) -> asyncio.Task[None] | None:
        from custom_agents import pending_work_runtime

        return pending_work_runtime.start_owned_task(agent, make_coroutine, name=name)

    def wake_pending_work_after(
        self,
        agent: AgentPendingWorkHost,
        delay_seconds: float,
    ) -> asyncio.TimerHandle | None:
        from custom_agents import pending_work_runtime

        return pending_work_runtime.wake_pending_work_after(agent, delay_seconds)

    def schedule_peer_retry_wake(
        self,
        agent: AgentPendingWorkHost,
        delay_seconds: float,
    ) -> asyncio.TimerHandle | None:
        from custom_agents import pending_work_runtime

        return pending_work_runtime.schedule_peer_retry_wake(agent, delay_seconds)


class _TaskHumanBlockersAdapter:
    def clear_answered_blocker(
        self,
        host: Any,
        task_id: str,
        answers: Iterable[tuple[str, Mapping[str, Any]]],
        resumed_interrupt_ids: Iterable[str] | None = None,
        answered_interrupt_ids: Iterable[str] | None = None,
    ) -> bool:
        from custom_agents import task_human_interaction_blockers

        kwargs: dict[str, Any] = {}
        if resumed_interrupt_ids is not None:
            kwargs["resumed_interrupt_ids"] = resumed_interrupt_ids
        if answered_interrupt_ids is not None:
            kwargs["answered_interrupt_ids"] = answered_interrupt_ids
        return task_human_interaction_blockers.clear_answered_blocker(
            host, task_id, answers, **kwargs
        )

    def clear_human_interaction_blocker(self, host: Any, task_id: str) -> bool:
        from custom_agents import task_human_interaction_blockers

        return task_human_interaction_blockers.clear_human_interaction_blocker(host, task_id)

    def clear_stale_access_blocker(self, host: Any, task_id: str) -> bool:
        from custom_agents import task_human_interaction_blockers

        return task_human_interaction_blockers.clear_stale_access_blocker(host, task_id)

    def clear_stale_change_review_blocker(self, host: Any, task_id: str) -> bool:
        from custom_agents import task_human_interaction_blockers

        return task_human_interaction_blockers.clear_stale_change_review_blocker(host, task_id)

    def get_human_interaction_blocker(self, host: Any, task_id: str) -> dict[str, Any] | None:
        from custom_agents import task_human_interaction_blockers

        return task_human_interaction_blockers.get_human_interaction_blocker(host, task_id)

    def record_human_interaction_blocker(
        self,
        host: Any,
        task_id: str,
        blocker: dict[str, Any],
    ) -> None:
        from custom_agents import task_human_interaction_blockers

        task_human_interaction_blockers.record_human_interaction_blocker(host, task_id, blocker)

    def remove_answer_mark(
        self,
        host: Any,
        task_id: str,
        kind: str,
        wait_id: str,
    ) -> dict[str, Any] | None:
        from custom_agents import task_human_interaction_blockers

        return task_human_interaction_blockers.remove_answer_mark(host, task_id, kind, wait_id)


class _TaskTerminalizationAdapter:
    async def finish_terminal_task_after_custody_confirmed(
        self, agent: Any, task_id: str
    ) -> bool:
        from custom_agents import task_terminalization_runtime

        return await task_terminalization_runtime.finish_terminal_task_after_custody_confirmed(
            agent, task_id
        )

    async def finish_terminal_task_without_reply(
        self,
        agent: Any,
        task_id: str,
        *,
        outcome: str,
    ) -> bool:
        from custom_agents import task_terminalization_runtime

        return await task_terminalization_runtime.finish_terminal_task_without_reply(
            agent, task_id, outcome=outcome
        )

    async def finish_unarchived_terminal_tasks(
        self,
        agent: Any,
        now_ts: str,
        *,
        spaced_pass: bool | None = None,
        notify_failed_requesters: bool | None = None,
        wake: bool | None = None,
    ) -> list[Any]:
        from custom_agents import task_terminalization_runtime

        kwargs: dict[str, Any] = {}
        if spaced_pass is not None:
            kwargs["spaced_pass"] = spaced_pass
        if notify_failed_requesters is not None:
            kwargs["notify_failed_requesters"] = notify_failed_requesters
        if wake is not None:
            kwargs["wake"] = wake
        return await task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent, now_ts, **kwargs
        )

    async def handle_terminal_reply_task_closed(
        self,
        agent: Any,
        task_id: str,
        *,
        refused_message_id: str | None = None,
    ) -> bool:
        from custom_agents import task_terminalization_runtime

        kwargs: dict[str, Any] = {}
        if refused_message_id is not None:
            kwargs["refused_message_id"] = refused_message_id
        return await task_terminalization_runtime.handle_terminal_reply_task_closed(
            agent, task_id, **kwargs
        )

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
    ) -> TerminalizationOutcome:
        from custom_agents import task_terminalization_runtime

        kwargs: dict[str, Any] = {}
        if review_objective is not None:
            kwargs["review_objective"] = review_objective
        if requester_notified is not None:
            kwargs["requester_notified"] = requester_notified
        if post_write_event is not None:
            kwargs["post_write_event"] = post_write_event
        if custody_moved_event is not None:
            kwargs["custody_moved_event"] = custody_moved_event
        return await task_terminalization_runtime.run_cancel_task(
            agent, task_id, reason, timestamp, **kwargs
        )

    async def run_complete_task(
        self,
        agent: Any,
        task_id: str,
        timestamp: str,
        *,
        post_write_event: str | None = None,
        custody_moved_event: str | None = None,
        partial: bool | None = None,
    ) -> TerminalizationOutcome:
        from custom_agents import task_terminalization_runtime

        kwargs: dict[str, Any] = {}
        if post_write_event is not None:
            kwargs["post_write_event"] = post_write_event
        if custody_moved_event is not None:
            kwargs["custody_moved_event"] = custody_moved_event
        if partial is not None:
            kwargs["partial"] = partial
        return await task_terminalization_runtime.run_complete_task(
            agent, task_id, timestamp, **kwargs
        )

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
    ) -> TerminalizationOutcome:
        from custom_agents import task_terminalization_runtime

        kwargs: dict[str, Any] = {}
        if defer_archive_until_notified is not None:
            kwargs["defer_archive_until_notified"] = defer_archive_until_notified
        if requester_notified is not None:
            kwargs["requester_notified"] = requester_notified
        if turn_finalized is not None:
            kwargs["turn_finalized"] = turn_finalized
        return await task_terminalization_runtime.run_fail_task(
            agent,
            task_id,
            reason,
            timestamp,
            post_write_event=post_write_event,
            custody_moved_event=custody_moved_event,
            **kwargs,
        )

    async def silent_complete_root_for_decision_ahead(
        self,
        agent: Any,
        *,
        root_task_id: str,
        now_iso: str,
        logger: Any = None,
    ) -> bool:
        from custom_agents import task_terminalization_runtime

        kwargs: dict[str, Any] = {}
        if logger is not None:
            kwargs["logger"] = logger
        return await task_terminalization_runtime.silent_complete_root_for_decision_ahead(
            agent, root_task_id=root_task_id, now_iso=now_iso, **kwargs
        )


class _TaskFailureReplyAdapter:
    def in_flight_failure_replies(self, agent: Any) -> frozenset[str]:
        from custom_agents import task_terminalization_runtime

        return task_terminalization_runtime.in_flight_failure_replies(agent)

    def failure_reply_in_flight(self, agent: Any, task_id: str) -> AbstractContextManager[None]:
        from custom_agents import task_terminalization_runtime

        return task_terminalization_runtime.failure_reply_in_flight(agent, task_id)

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
    ) -> None:
        from custom_agents import task_terminalization_runtime

        kwargs: dict[str, Any] = {}
        if finish_archive is not None:
            kwargs["finish_archive"] = finish_archive
        if clear_awaiting_custody is not None:
            kwargs["clear_awaiting_custody"] = clear_awaiting_custody
        if post_write_event is not None:
            kwargs["post_write_event"] = post_write_event
        if custody_moved_event is not None:
            kwargs["custody_moved_event"] = custody_moved_event
        await task_terminalization_runtime.mark_requester_notified_best_effort(
            agent, manager, task_id, **kwargs
        )

    async def mark_turn_finalized_best_effort(
        self,
        agent: Any,
        manager: Any,
        task_id: str,
        *,
        custody_moved_event: str | None = None,
    ) -> None:
        from custom_agents import task_terminalization_runtime

        kwargs: dict[str, Any] = {}
        if custody_moved_event is not None:
            kwargs["custody_moved_event"] = custody_moved_event
        await task_terminalization_runtime.mark_turn_finalized_best_effort(
            agent, manager, task_id, **kwargs
        )


class _TaskStateTransitionsAdapter:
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
    ) -> tuple[bool, Optional[str]]:
        from custom_agents import task_state_transitions

        kwargs: dict[str, Any] = {}
        if resumed_interrupt_ids is not None:
            kwargs["resumed_interrupt_ids"] = resumed_interrupt_ids
        if answered_interrupt_ids is not None:
            kwargs["answered_interrupt_ids"] = answered_interrupt_ids
        if replace_directives is not None:
            kwargs["replace_directives"] = replace_directives
        if now is not None:
            kwargs["now"] = now
        return task_state_transitions.clear_answered_blocker_with_resume_note(
            manager, task_id, answers, **kwargs
        )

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
    ) -> bool:
        from custom_agents import task_state_transitions

        kwargs: dict[str, Any] = {}
        if entry_type is not None:
            kwargs["entry_type"] = entry_type
        if importance is not None:
            kwargs["importance"] = importance
        return task_state_transitions.record_blocker_with_history(
            host,
            task_id,
            blocker,
            history_summary=history_summary,
            history_details=history_details,
            **kwargs,
        )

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
    ) -> str:
        from custom_agents import task_state_transitions

        kwargs: dict[str, Any] = {}
        if front is not None:
            kwargs["front"] = front
        return task_state_transitions.resume_access_wait_from_directive(
            manager,
            task_id,
            request_id=request_id,
            directive=directive,
            history=history,
            history_details=history_details,
            timestamp=timestamp,
            **kwargs,
        )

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
    ) -> str:
        from custom_agents import task_state_transitions

        kwargs: dict[str, Any] = {}
        if front is not None:
            kwargs["front"] = front
        return task_state_transitions.resume_change_review_wait_from_directive(
            manager,
            task_id,
            request_id=request_id,
            directive=directive,
            history=history,
            history_details=history_details,
            timestamp=timestamp,
            **kwargs,
        )


class _CommitFlushAdapter:
    async def flush_local_pause_commits(
        self,
        logger: logging.Logger,
        *,
        agent_id: str,
        task_id: str,
        pause_kind: str,
    ) -> bool:
        from custom_agents import commit_flushes

        return await commit_flushes.flush_local_pause_commits(
            logger,
            agent_id=agent_id,
            task_id=task_id,
            pause_kind=pause_kind,
        )


class _PendingReportRuntimeAdapter:
    def drop_held_actions_for_custody_loss(
        self,
        agent: Any,
        task_id: str,
        *,
        reason: str | None = None,
    ) -> list[dict[str, Any]]:
        from custom_agents import pending_report_runtime

        kwargs: dict[str, Any] = {}
        if reason is not None:
            kwargs["reason"] = reason
        return pending_report_runtime.drop_held_actions_for_custody_loss(
            agent, task_id, **kwargs
        )

    def get_pending_report_runtime(
        self,
        agent: Any,
        *,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> Optional[PendingReportRuntimeHandle]:
        from custom_agents import pending_report_runtime

        kwargs: dict[str, Any] = {}
        if clock is not None:
            kwargs["clock"] = clock
        return pending_report_runtime.get_pending_report_runtime(agent, **kwargs)

    def is_task_custody_window_expired(
        self,
        agent: Any,
        task_id: str,
        *,
        now: Optional[datetime] = None,
    ) -> bool:
        from custom_agents import pending_report_runtime

        kwargs: dict[str, Any] = {}
        if now is not None:
            kwargs["now"] = now
        return pending_report_runtime.is_task_custody_window_expired(agent, task_id, **kwargs)

    def mark_steering_corrected_assumptions(
        self,
        agent: Any,
        *,
        task_id: str,
        guidance_text: str,
        steer_id: Optional[str] = None,
    ) -> list[ReworkMarker]:
        from custom_agents import pending_report_runtime

        kwargs: dict[str, Any] = {}
        if steer_id is not None:
            kwargs["steer_id"] = steer_id
        return pending_report_runtime.mark_steering_corrected_assumptions(
            agent, task_id=task_id, guidance_text=guidance_text, **kwargs
        )


class _TaskOperationRuntimeAdapter:
    def submitting_task(self) -> Optional[asyncio.Task[Any]]:
        from custom_agents import task_operation_runtime

        return task_operation_runtime.submitting_task()


class _AgentStateStoreFactoryAdapter:
    def create_agent_state_store(
        self,
        *,
        db_path: str | None = None,
        logger: Any = None,
        storage_settings: Any = None,
    ) -> AgentStateStoreLivenessHandle:
        from custom_agents.agent_state_store import AgentStateStore

        kwargs: dict[str, Any] = {}
        if db_path is not None:
            kwargs["db_path"] = db_path
        if logger is not None:
            kwargs["logger"] = logger
        if storage_settings is not None:
            kwargs["storage_settings"] = storage_settings
        return AgentStateStore(**kwargs)


class _ScheduledRunContextsAdapter:
    async def sign_handback_redispatch_for_protocol1(
        self,
        agent: Any,
        meta: Any,
        *,
        schedule_id: str,
        root_task_id: str,
        owner: Any,
        scheduled_job_id: str | None = None,
    ) -> tuple[bool, str | None]:
        from custom_agents import scheduled_run_contexts

        kwargs: dict[str, Any] = {}
        if scheduled_job_id is not None:
            kwargs["scheduled_job_id"] = scheduled_job_id
        return await scheduled_run_contexts.sign_handback_redispatch_for_protocol1(
            agent,
            meta,
            schedule_id=schedule_id,
            root_task_id=root_task_id,
            owner=owner,
            **kwargs,
        )

    async def sign_owner_escalation_for_protocol1(
        self,
        agent: Any,
        meta: Any,
        *,
        schedule_id: str,
        root_task_id: str,
        task_id: str,
    ) -> Any | None:
        from custom_agents import scheduled_run_contexts

        return await scheduled_run_contexts.sign_owner_escalation_for_protocol1(
            agent,
            meta,
            schedule_id=schedule_id,
            root_task_id=root_task_id,
            task_id=task_id,
        )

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
    ) -> bool:
        from custom_agents import scheduled_run_contexts

        kwargs: dict[str, Any] = {}
        if claim_token is not None:
            kwargs["claim_token"] = claim_token
        if root_task_id is not None:
            kwargs["root_task_id"] = root_task_id
        if require_wire_token is not None:
            kwargs["require_wire_token"] = require_wire_token
        if prefer_wire_token is not None:
            kwargs["prefer_wire_token"] = prefer_wire_token
        return await scheduled_run_contexts.sign_system_run_async(
            agent, meta, schedule_id=schedule_id, **kwargs
        )


class _StaleSchedulesAdapter:
    def administrator_findings(self, team_id: str) -> tuple[StaleFinding, ...]:
        from custom_agents import stale_schedules

        return stale_schedules.administrator_findings(team_id)

    async def check_schedules(self, agent: Any) -> str:
        from custom_agents import stale_schedules

        return await stale_schedules.check_schedules(agent)


class _TimedWaitRuntimeAdapter:
    async def fail_timed_wait_outlasting_deadline(
        self,
        agent: Any,
        task_id: str,
        *,
        deadline: datetime,
        message_for_blocker: Callable[[Mapping[str, Any]], str],
        discard_steering: Callable[..., Awaitable[Any]],
    ) -> HopelessTimedWaitFailure | None:
        from custom_agents import timed_wait_runtime

        return await timed_wait_runtime.fail_timed_wait_outlasting_deadline(
            agent,
            task_id,
            deadline=deadline,
            message_for_blocker=message_for_blocker,
            discard_steering=discard_steering,
        )

    async def finish_timed_wait(self, agent: Any, decision: TimedWaitDecision) -> bool:
        from custom_agents import timed_wait_runtime

        return await timed_wait_runtime.finish_timed_wait(agent, decision)

    async def resume_due_timed_waits(
        self,
        agent: Any,
        *,
        now: datetime | None = None,
        at_start: bool | None = None,
    ) -> int:
        from custom_agents import timed_wait_runtime

        kwargs: dict[str, Any] = {}
        if now is not None:
            kwargs["now"] = now
        if at_start is not None:
            kwargs["at_start"] = at_start
        return await timed_wait_runtime.resume_due_timed_waits(agent, **kwargs)

    async def resume_without_paused_turn(
        self,
        agent: Any,
        task_id: str,
        steering: TaskSteering,
        *,
        why: str,
    ) -> bool:
        from custom_agents import timed_wait_runtime

        return await timed_wait_runtime.resume_without_paused_turn(
            agent, task_id, steering, why=why
        )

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
    ) -> TimedWaitDecision:
        from custom_agents import timed_wait_runtime

        kwargs: dict[str, Any] = {}
        if defer_for_other_wait is not None:
            kwargs["defer_for_other_wait"] = defer_for_other_wait
        if deferred_by is not None:
            kwargs["deferred_by"] = deferred_by
        return await timed_wait_runtime.stage_timed_wait(
            agent,
            task_id=task_id,
            interrupt_id=interrupt_id,
            reason=reason,
            msg_meta=msg_meta,
            **kwargs,
        )


class _TaskManagerCustodyAdapter:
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
    ) -> tuple[bool, Any]:
        from custom_agents import task_manager as tm

        optional: dict[str, Any] = {
            "handled_at": handled_at,
            "handled_queue_name": handled_queue_name,
            "schedule_admission": schedule_admission,
            "replay_admission": replay_admission,
            "protocol1_custody": protocol1_custody,
            "protocol1_root_task_id": protocol1_root_task_id,
            "protocol1_origin": protocol1_origin,
            "awaiting_custody": awaiting_custody,
            "awaiting_custody_since": awaiting_custody_since,
            "custody_token": custody_token,
            "custody_sequence": custody_sequence,
            "custody_window": custody_window,
            "thread_record": thread_record,
            "received_request_attachments": received_request_attachments,
            "request_intent_text": request_intent_text,
            "request_deadline_at": request_deadline_at,
            "request_deadline_rule": request_deadline_rule,
        }
        kwargs = {k: v for k, v in optional.items() if v is not None}
        return tm.admit_task_with_replay(
            task_manager,
            task,
            header,
            meta,
            owner_person_id=owner_person_id,
            **kwargs,
        )

    def advance_protocol1_custody_sequence(
        self,
        task_manager: Any,
        task_id: str,
        *,
        sequence: int,
    ) -> bool:
        from custom_agents import task_manager as tm

        return tm.advance_protocol1_custody_sequence(task_manager, task_id, sequence=sequence)

    def can_drop_protocol1_task(
        self,
        task_manager: Any,
        task_id: str,
        *,
        sequence: int | None = None,
        require_unconfirmed: bool | None = None,
        custody_token: int | None = None,
    ) -> bool:
        from custom_agents import task_manager as tm

        kwargs: dict[str, Any] = {}
        if sequence is not None:
            kwargs["sequence"] = sequence
        if require_unconfirmed is not None:
            kwargs["require_unconfirmed"] = require_unconfirmed
        if custody_token is not None:
            kwargs["custody_token"] = custody_token
        return tm.can_drop_protocol1_task(task_manager, task_id, **kwargs)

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
    ) -> bool:
        from custom_agents import task_manager as tm

        optional: dict[str, Any] = {
            "owner_person_id": owner_person_id,
            "task_context": task_context,
            "clear_awaiting": clear_awaiting,
            "advance_sequence": advance_sequence,
            "ensure_protocol1_custody": ensure_protocol1_custody,
        }
        kwargs = {k: v for k, v in optional.items() if v is not None}
        return tm.confirm_protocol1_custody(
            task_manager,
            task_id,
            custody_token=custody_token,
            sequence=sequence,
            custody_window=custody_window,
            **kwargs,
        )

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
    ) -> bool:
        from custom_agents import task_manager as tm

        optional: dict[str, Any] = {
            "sequence": sequence,
            "require_unconfirmed": require_unconfirmed,
            "notify_released": notify_released,
            "custody_token": custody_token,
            "release_reason": release_reason,
        }
        kwargs = {k: v for k, v in optional.items() if v is not None}
        return tm.drop_unconfirmed_protocol1_task(task_manager, task_id, **kwargs)


class _SchedulePermitsRuntimeAdapter:
    def attach_owner_permit(
        self,
        agent: Any,
        meta: Any,
        *,
        schedule_id: str,
        person_id: str,
    ) -> bool:
        from custom_agents import schedule_permits

        return schedule_permits.attach_owner_permit(
            agent, meta, schedule_id=schedule_id, person_id=person_id
        )

    def attach_run_permit(
        self,
        agent: Any,
        meta: Any,
        *,
        schedule_id: str,
        person_id: str | None,
    ) -> bool:
        from custom_agents import schedule_permits

        return schedule_permits.attach_run_permit(
            agent, meta, schedule_id=schedule_id, person_id=person_id
        )


class _TaskQueueRuntimeAdapter:
    def enqueue_priority_task(self, manager: Any, task_id: str) -> bool:
        from custom_agents import task_queue_safety

        return task_queue_safety.enqueue_priority_task(manager, task_id)

    async def check_queue_pressure(self, agent: Any) -> None:
        from custom_agents import task_queue_notifications

        await task_queue_notifications.check_queue_pressure(agent)


class _PausedWaitResumeAdapter:
    def drop_paused_turn(
        self,
        agent: Any,
        task_id: str,
        interrupt_id: str | None,
        *,
        why: str,
        log: WaitLogSpec,
    ) -> bool:
        from custom_agents import paused_wait_resume

        return paused_wait_resume.drop_paused_turn(
            agent, task_id, interrupt_id, why=why, log=log
        )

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
    ) -> bool:
        from custom_agents import paused_wait_resume

        kwargs: dict[str, Any] = {}
        if interrupt_id is not None:
            kwargs["interrupt_id"] = interrupt_id
        if replace_pending is not None:
            kwargs["replace_pending"] = replace_pending
        if at is not None:
            kwargs["at"] = at
        return await paused_wait_resume.hand_answer_to_paused_turn(
            agent,
            task_id=task_id,
            kind=kind,
            wait_id=wait_id,
            steering=steering,
            **kwargs,
        )

    def paused_turn_waits(
        self,
        agent: Any,
        task_id: str,
        interrupt_id: str | None,
    ) -> bool:
        from custom_agents import paused_wait_resume

        return paused_wait_resume.paused_turn_waits(agent, task_id, interrupt_id)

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
    ) -> bool:
        from custom_agents import paused_wait_resume

        kwargs: dict[str, Any] = {}
        if wake is not None:
            kwargs["wake"] = wake
        if at is not None:
            kwargs["at"] = at
        return await paused_wait_resume.resume_from_note(
            agent,
            task_id=task_id,
            kind=kind,
            wait_id=wait_id,
            note=note,
            history=history,
            history_details=history_details,
            **kwargs,
        )


class _TaskControlRuntimeAdapter:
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
    ) -> None:
        from custom_agents import runtime_task_controls

        await runtime_task_controls.apply_task_control(
            agent,
            command,
            response,
            person=person,
            list_roots=list_roots,
            summarize_root=summarize_root,
            cancel_roots=cancel_roots,
        )

    def finished_task_inventory(
        self,
        agent: Any,
        command: TaskControlCommand,
        *,
        person: Any,
    ) -> tuple[list[FinishedTaskSummary], int]:
        from custom_agents import runtime_task_controls

        return runtime_task_controls.finished_task_inventory(agent, command, person=person)


class _ScheduleChangesRuntimeAdapter:
    def prepare_schedule_change(
        self,
        store: Any,
        request: ScheduleChangeRequestV1,
        *,
        person_id: Optional[str],
        change_writer: Optional[ScheduleWriter] = None,
    ) -> PreparedScheduleChange:
        from custom_agents import schedule_changes

        kwargs: dict[str, Any] = {}
        if change_writer is not None:
            kwargs["change_writer"] = change_writer
        return schedule_changes.prepare_schedule_change(
            store, request, person_id=person_id, **kwargs
        )

    def prepare_worker_configuration(
        self,
        agent: Any,
        request: WorkerConfigurationRequestV1,
    ) -> PreparedScheduleChange:
        from custom_agents.schedule_worker_service import ScheduleWorkerService

        return ScheduleWorkerService(agent).prepare_configuration(request)

    def validate_worker_eligibility_change(
        self,
        agent: Any,
        limits: ScheduleWorkersConfig,
        proposed: list[str],
    ) -> None:
        from custom_agents import schedule_worker_settings

        schedule_worker_settings.validate_worker_eligibility_change(agent, limits, proposed)

    async def create_schedule_from_turn_action(
        self,
        agent: Any,
        msg: ScheduledMessage,
        *,
        msg_header: Optional[MessageHeader] = None,
        msg_meta: Optional[MessageMeta] = None,
        request_id: Optional[str] = None,
    ) -> None:
        from custom_agents import schedule_installation

        kwargs: dict[str, Any] = {}
        if msg_header is not None:
            kwargs["msg_header"] = msg_header
        if msg_meta is not None:
            kwargs["msg_meta"] = msg_meta
        if request_id is not None:
            kwargs["request_id"] = request_id
        await schedule_installation.create_schedule_from_turn_action(agent, msg, **kwargs)


class _StuckWorkRuntimeAdapter:
    async def report_stuck_work(
        self,
        agent: Any,
        source: Any,
        *,
        notice_after: timedelta,
        now: datetime,
        repository_factory: Callable[[Any], StuckWorkRepository] | None = None,
    ) -> None:
        from custom_agents import stuck_work

        kwargs: dict[str, Any] = {}
        if repository_factory is not None:
            kwargs["repository_factory"] = repository_factory
        await stuck_work.report_stuck_work(
            agent, source, notice_after=notice_after, now=now, **kwargs
        )


class _StuckTasksRuntimeAdapter:
    def resolve_person_for_unfinished_tasks(
        self,
        agent: Any,
        unfinished: Sequence[Any],
    ) -> str | None:
        from custom_agents import stuck_tasks

        people = stuck_tasks.StuckTasks(agent, stuck_tasks.stuck_task_settings(agent))
        return next(
            (person for person in (people.person_of(r.meta) for r in unfinished) if person),
            None,
        )


_PENDING_WORK_RUNTIME_ADAPTER = _PendingWorkRuntimeAdapter()
_TASK_HUMAN_BLOCKERS_ADAPTER = _TaskHumanBlockersAdapter()
_TASK_TERMINALIZATION_ADAPTER = _TaskTerminalizationAdapter()
_TASK_FAILURE_REPLY_ADAPTER = _TaskFailureReplyAdapter()
_TASK_STATE_TRANSITIONS_ADAPTER = _TaskStateTransitionsAdapter()
_COMMIT_FLUSH_ADAPTER = _CommitFlushAdapter()
_PENDING_REPORT_RUNTIME_ADAPTER = _PendingReportRuntimeAdapter()
_TASK_OPERATION_RUNTIME_ADAPTER = _TaskOperationRuntimeAdapter()
_AGENT_STATE_STORE_FACTORY_ADAPTER = _AgentStateStoreFactoryAdapter()
_SCHEDULED_RUN_CONTEXTS_ADAPTER = _ScheduledRunContextsAdapter()
_STALE_SCHEDULES_ADAPTER = _StaleSchedulesAdapter()
_TIMED_WAIT_RUNTIME_ADAPTER = _TimedWaitRuntimeAdapter()
_TASK_MANAGER_CUSTODY_ADAPTER = _TaskManagerCustodyAdapter()
_SCHEDULE_PERMITS_RUNTIME_ADAPTER = _SchedulePermitsRuntimeAdapter()
_TASK_QUEUE_RUNTIME_ADAPTER = _TaskQueueRuntimeAdapter()
_PAUSED_WAIT_RESUME_ADAPTER = _PausedWaitResumeAdapter()
_TASK_CONTROL_RUNTIME_ADAPTER = _TaskControlRuntimeAdapter()
_SCHEDULE_CHANGES_RUNTIME_ADAPTER = _ScheduleChangesRuntimeAdapter()
_STUCK_WORK_RUNTIME_ADAPTER = _StuckWorkRuntimeAdapter()
_STUCK_TASKS_RUNTIME_ADAPTER = _StuckTasksRuntimeAdapter()

_TASK_RUNTIME_BINDINGS: tuple[tuple[PortSlot[Any], Any], ...] = (
    (PENDING_WORK_RUNTIME_PORT, _PENDING_WORK_RUNTIME_ADAPTER),
    (TASK_HUMAN_BLOCKERS_PORT, _TASK_HUMAN_BLOCKERS_ADAPTER),
    (TASK_TERMINALIZATION_PORT, _TASK_TERMINALIZATION_ADAPTER),
    (TASK_FAILURE_REPLY_PORT, _TASK_FAILURE_REPLY_ADAPTER),
    (TASK_STATE_TRANSITIONS_PORT, _TASK_STATE_TRANSITIONS_ADAPTER),
    (COMMIT_FLUSH_PORT, _COMMIT_FLUSH_ADAPTER),
    (PENDING_REPORT_RUNTIME_PORT, _PENDING_REPORT_RUNTIME_ADAPTER),
    (TASK_OPERATION_RUNTIME_PORT, _TASK_OPERATION_RUNTIME_ADAPTER),
    (AGENT_STATE_STORE_FACTORY_PORT, _AGENT_STATE_STORE_FACTORY_ADAPTER),
    (SCHEDULED_RUN_CONTEXTS_PORT, _SCHEDULED_RUN_CONTEXTS_ADAPTER),
    (STALE_SCHEDULES_PORT, _STALE_SCHEDULES_ADAPTER),
    (TIMED_WAIT_RUNTIME_PORT, _TIMED_WAIT_RUNTIME_ADAPTER),
    (TASK_MANAGER_CUSTODY_PORT, _TASK_MANAGER_CUSTODY_ADAPTER),
    (SCHEDULE_PERMITS_RUNTIME_PORT, _SCHEDULE_PERMITS_RUNTIME_ADAPTER),
    (TASK_QUEUE_RUNTIME_PORT, _TASK_QUEUE_RUNTIME_ADAPTER),
    (PAUSED_WAIT_RESUME_PORT, _PAUSED_WAIT_RESUME_ADAPTER),
    (TASK_CONTROL_RUNTIME_PORT, _TASK_CONTROL_RUNTIME_ADAPTER),
    (SCHEDULE_CHANGES_RUNTIME_PORT, _SCHEDULE_CHANGES_RUNTIME_ADAPTER),
    (STUCK_WORK_RUNTIME_PORT, _STUCK_WORK_RUNTIME_ADAPTER),
    (STUCK_TASKS_RUNTIME_PORT, _STUCK_TASKS_RUNTIME_ADAPTER),
)

TASK_RUNTIME_PORT_SLOTS: tuple[PortSlot[Any], ...] = tuple(
    slot for slot, _ in _TASK_RUNTIME_BINDINGS
)


def wire_task_runtime_ports(kind: ProcessKind | None = None) -> None:
    """Bind CP6e/CP7 DP4 task/schedule/pending-work runtime PortSlots required for ``kind``."""
    for slot, adapter in _TASK_RUNTIME_BINDINGS:
        if kind is None or kind in slot.required_for:
            slot.bind(adapter)


__all__ = [
    "TASK_RUNTIME_PORT_SLOTS",
    "wire_task_runtime_ports",
]
