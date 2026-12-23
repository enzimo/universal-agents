"""Wind down a spawned worker after it loses its launch lease.

A worker proves it still owns its launch by renewing a fenced lease. Once that
fails with ``LaunchConflict`` another owner may hold the launch, so this worker
must stop taking work. Stopping the scheduler loop alone left the process
consuming its shared queue and running tasks without custody, while the lead
refused to start a replacement for the live worker. The wind-down instead:

1. leaves the shared named-type queue, so no new delegated work arrives;
2. hands every task it has not started, plus the task it is executing, back to
   the TeamLead in one structured message per task (the running turn is
   interrupted without a cancellation record so the task can run elsewhere,
   and its running commands are stopped before the handback is sent).
   A running task whose final answer the outbox already sent is finished here
   instead: handing it back made another worker run it again and send a second
   answer (2026-10-17);
3. keeps tasks that already started and now wait on a person, a subtask or a
   timed wait that can finish before ``lease_loss_wait_timeout_seconds``,
   because their replies or paused turns live on this worker; they may finish
   here until ``lease_loss_wait_timeout_seconds`` after the wind-down started
   (only the wind-down loop resumes due timed waits: after a lost lease the
   scheduler loop has stopped, and during a contract drain the scheduler pass
   skips them while the agent winds down,
   ``scheduled_runtime._resume_due_timed_waits_step``), after which remaining waits fail with an explanation to the
   requester. Any ``WAITING`` timed wait whose saved ``resume_at`` is already
   after the wind-down deadline, or within one poll interval of it (with no held
   answer and not yet resumed), fails at once, when the wind-down starts and on
   each poll, instead of holding the old worker until the deadline;
4. exits once it holds no unfinished task.

The worker keeps refreshing its own status row (its heartbeat, every 20 seconds)
while it winds down, so a starting worker of the same type does not judge it
gone and adopt tasks this worker is still finishing.

A pool worker whose process runs another message contract than its installation
winds down the same way once its running turns ended (``custom_agents.contract_drain``,
cause ``other_message_contract``). It lost no lease and nothing failed, so its log
lines, the reason a subtask is stopped and the failure a requester is told name
that cause, and the lead counts none of its handbacks toward the interruption
limit (``custom_agents.worker_interruption_escalation``).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Optional, Sequence

from custom_agents.control_runtime import (
    _interrupt_active_execution,
    request_subtask_stop,
)
from custom_agents._ports import PENDING_WORK_RUNTIME_PORT
from custom_agents.sdk.strands.turn_tool_stop import ANSWERED_TASK_FINISHED_REASON, HANDBACK_REASON
from custom_agents._ports import TASK_HUMAN_BLOCKERS_PORT
from runtime_settings.task_blocker_rules import is_timed_wait_blocker
from storage.task_records import TaskInfo
from custom_agents.task_steering_runtime import discard_task_steering_state
from custom_agents._ports import TASK_FAILURE_REPLY_PORT, TASK_TERMINALIZATION_PORT
from custom_agents._ports import TIMED_WAIT_RUNTIME_PORT
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.contracts.runtime_snapshot_v3 import TurnActionOutboxRecord
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.redispatch_v1 import DispatchedActionNoteV1
from custom_messages.contracts.worker_handback_v1 import (
    HANDBACK_INTERRUPTED,
    HANDBACK_NOT_STARTED,
    MAX_HANDBACK_ACTION_NOTES,
    MAX_HANDBACK_ERROR_ENTRIES,
    MAX_HANDBACK_TEXT,
    WIND_DOWN_LEASE_LOST,
    WIND_DOWN_OTHER_CONTRACT,
    WIND_DOWN_PARTITION_HANDOVER,
    WindDownCause,
    WorkerLeaseLossEvidenceV1,
    encode_handback_wire_reason,
    handback_identity,
)
from custom_messages.enums import MessageMetaType, ProgressState
from custom_agents.structured_llm_messages import TaskResponseAction

WIND_DOWN_POLL_SECONDS = 5.0
HANDBACK_PUBLISH_RETRY_SECONDS = 5.0
# Outbox actions that may already have reached another agent or a user. A
# held-back action (``TURN_ACTION_HELD_BACK``) sent nothing, so the next worker
# is not told it was sent.
_SENT_ACTION_STATUSES = frozenset({"dispatching", "dispatched", "completed"})
# Outbox states of a final answer that went out (or was recorded as delivered
# without a message) once the task is in FINALIZING_PLAN; "dispatching" alone
# does not prove it.
_FINAL_ANSWER_SENT_STATUSES = frozenset({"dispatched", "completed"})
_FINAL_ANSWER_SENT_PHASE = "post_publish_finalize"
_FINAL_ANSWER_ACTION = TaskResponseAction.model_fields["action_type"].default
# What happened to the worker, by why it winds down (module docstring), for log lines and the texts people see.
_WHAT_HAPPENED: dict[str, str] = {
    WIND_DOWN_LEASE_LOST: "lost its launch lease",
    WIND_DOWN_OTHER_CONTRACT: (
        "stopped taking work because its process runs another message contract than its installation"
    ),
    WIND_DOWN_PARTITION_HANDOVER: (
        "stopped taking work because its partition is being handed over to another host"
    ),
}


@dataclass
class LeaseLossWindDown:
    """Wind-down state for one worker after its launch lease was lost."""

    evidence: WorkerLeaseLossEvidenceV1
    deadline: datetime
    # Started tasks allowed to continue here: they wait on a reply or resume.
    resumable_task_ids: set[str] = field(default_factory=set)
    # Tasks whose running turn this wind-down cancels; handle_interrupted_turn
    # treats their cancellation as a handback, not a stop.
    interrupting_task_ids: set[str] = field(default_factory=set)
    exit_on_complete: bool = True
    last_remaining_ids: frozenset[str] = field(default_factory=frozenset)
    last_remaining_deferred_ids: frozenset[str] = field(default_factory=frozenset)
    finished_at_monotonic: Optional[float] = None
    retry_attempt: int = 0
    task: Optional[asyncio.Task[Any]] = None


def deferred_item_id(item: Any) -> str:
    """Stable identifier for one entry in ``deferred_inbox.messages``."""

    header = getattr(item, "msg_header", None)
    msg_id = getattr(header, "message_id", None)
    if isinstance(msg_id, str) and msg_id:
        return msg_id
    return f"obj:{id(item)}"


def is_deferred_task_request(item: Any) -> bool:
    """Whether a ``deferred_inbox`` entry is a new ``Task`` request that wind-down can hand back."""

    if not hasattr(item, "msg_content"):
        return True
    content = item.msg_content
    return isinstance(content, Task) and content.task_type == MessageMetaType.REQUEST


@dataclass
class _Custody:
    not_started: list[TaskInfo] = field(default_factory=list)
    running: list[TaskInfo] = field(default_factory=list)
    resumable: list[TaskInfo] = field(default_factory=list)


def is_winding_down(agent: Any) -> bool:
    return agent.protocol1.lease_loss_wind_down is not None


def start_lease_loss_wind_down(
    agent: Any,
    *,
    reason: str,
    cause: WindDownCause = WIND_DOWN_LEASE_LOST,
    recent_scheduler_errors: Sequence[str] = (),
    exit_on_complete: bool = True,
    retry_attempt: int = 0,
) -> Optional[LeaseLossWindDown]:
    """Begin winding down once; the returned state owns the background task.

    ``cause`` says why (module docstring): a lost launch lease, or a process that runs
    another message contract than its installation.
    """

    existing: Optional[LeaseLossWindDown] = agent.protocol1.lease_loss_wind_down
    if existing is not None:
        # Allow a startup worker (exit_on_complete=False) whose earlier wind-down pass finished
        # to start a fresh pass if any late-admitted task is still held (CON-3 / FA-5).
        if existing.exit_on_complete or existing.task is None or not existing.task.done():
            return existing
    launch = agent.protocol1.worker_launch
    now = datetime.now(timezone.utc)
    limits = _worker_limits(agent)
    evidence = WorkerLeaseLossEvidenceV1(
        launch_id=getattr(launch, "launch_id", None),
        lease_lost_at_utc=now,
        lease_expires_at_utc=getattr(launch, "lease_expires_at_utc", None),
        reason=_bounded(reason) or "stale_launch_lease",
        recent_scheduler_errors=tuple(
            _bounded(item) for item in list(recent_scheduler_errors)[-MAX_HANDBACK_ERROR_ENTRIES:]
        ),
        cause=cause,
    )
    state = LeaseLossWindDown(
        evidence=evidence,
        deadline=now + timedelta(seconds=limits.lease_loss_wait_timeout_seconds),
        exit_on_complete=exit_on_complete,
        retry_attempt=max(0, int(retry_attempt)),
    )
    agent.protocol1.lease_loss_wind_down = state
    # Its record says at once that it takes no more work (UniversalAgent.report_record_state,
    # custom_agents.agent_host; a hook, so this module does not import the host).
    report = getattr(agent, "report_record_state", None)
    if callable(report):
        report()
    agent.logger.warning(
        "Worker %s and is winding down. "
        "event=worker_wind_down_started agent_id=%s launch_id=%s cause=%s reason=%s "
        "wait_deadline=%s",
        _WHAT_HAPPENED[cause],
        agent.id,
        evidence.launch_id,
        cause,
        evidence.reason,
        state.deadline.isoformat(),
    )
    # Shutdown cancels and joins it; tasks not yet handed back stay saved
    # for same-role recovery.
    state.task = PENDING_WORK_RUNTIME_PORT.require().start_owned_task(
        agent, partial(_run_wind_down, agent, state), name=f"{agent.id}:lease_loss_wind_down"
    )
    return state


async def may_start_next_task(agent: Any) -> bool:
    """While winding down, only a started task that is resuming may run here.

    So too for a pool worker whose process runs another message contract, until its
    running turns end and it winds down (``custom_agents.contract_drain``).
    """

    state: Optional[LeaseLossWindDown] = agent.protocol1.lease_loss_wind_down
    draining = getattr(agent, "_contract_drain", None)
    if state is None and not getattr(draining, "holds_back_unstarted", False):
        return True
    next_task_id = await agent.task_manager.operations_runtime.run(
        partial(_peek_next_task_id, agent.task_manager)
    )
    if next_task_id is None:
        return True
    if state is not None:
        return next_task_id in state.resumable_task_ids
    info = await agent.task_manager.operations_runtime.run(agent.task_manager.get_task_info, next_task_id)
    return info is not None and _has_started(agent.task_manager, info)


async def hand_back_new_request(
    agent: Any, envelope: MessageEnvelope
) -> Optional[bool]:
    """Return a new task request that reached a winding-down worker to the lead.

    Returns None when the message is not a new request for this worker to
    refuse (normal handling continues), True when it was handed back and the
    delivery may be acknowledged, and False when the handback failed and the
    delivery must be redelivered rather than accepted here.
    """

    state: Optional[LeaseLossWindDown] = agent.protocol1.lease_loss_wind_down
    content = envelope.msg_content
    if (
        state is None
        or not isinstance(content, Task)
        or content.task_type != MessageMetaType.REQUEST
    ):
        return None
    held = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_task_info, content.task_id
    )
    if held is not None:
        return None
    return await _publish_handback(
        agent,
        state,
        _handed_back(
            content,
            envelope.msg_header,
            envelope.msg_meta or MessageMeta(),
            disposition=HANDBACK_NOT_STARTED,
            prior_state=ProgressState.ACCEPTED.value,
        ),
    )


async def _run_wind_down(agent: Any, state: LeaseLossWindDown) -> None:
    try:
        await _leave_shared_queue(agent)
        # CON-3 / FA-5: For startup workers (exit_on_complete=False), loop to re-check for any
        # late-admitted tasks that finished committing after the first custody snapshot.
        max_passes = 1 if state.exit_on_complete else 5
        for _pass_idx in range(max_passes):
            # Operation arguments are deep-copied by the task lane; bind the owned
            # manager with partial so the classification reads live state.
            custody = await agent.task_manager.operations_runtime.run(
                partial(_classify_custody, agent.task_manager)
            )
            inbox = getattr(agent, "deferred_inbox", None)
            prev_deferred_req_ids = frozenset(
                deferred_item_id(item)
                for item in (list(inbox.messages) if inbox is not None else ())
                if is_deferred_task_request(item)
            )
            state.resumable_task_ids.update(info.task.task_id for info in custody.resumable)
            for task_info in custody.running:
                await _finish_or_hand_back_running_task(agent, state, task_info)
            for task_info in custody.not_started:
                await _hand_back_unstarted_task(agent, state, task_info)
            await _hand_back_deferred_requests(agent, state)
            await _wait_for_resumable_tasks(agent, state)
            await _drop_stale_deferred_non_requests(agent, state)
            if state.exit_on_complete or agent.should_exit.is_set():
                break
            recheck = await agent.task_manager.operations_runtime.run(
                partial(_classify_custody, agent.task_manager)
            )
            recheck_ids = [
                info.task.task_id
                for group in (recheck.running, recheck.not_started, recheck.resumable)
                for info in group
            ]
            inbox = getattr(agent, "deferred_inbox", None)
            recheck_deferred_req_ids = [
                deferred_item_id(item)
                for item in (list(inbox.messages) if inbox is not None else ())
                if is_deferred_task_request(item)
            ]
            if not recheck_ids and not recheck_deferred_req_ids:
                break
            prev_ids = [
                info.task.task_id
                for group in (custody.running, custody.not_started, custody.resumable)
                for info in group
            ]
            if recheck_ids == prev_ids and frozenset(recheck_deferred_req_ids) <= prev_deferred_req_ids:
                # No progress on these tasks/deferred requests in this pass; stop spinning.
                break
            state.last_remaining_deferred_ids = frozenset(recheck_deferred_req_ids)
        await _finish_pending_terminalizations_before_exit(agent, state)
    except asyncio.CancelledError:
        raise
    except Exception:
        agent.logger.exception(
            "Worker wind-down failed; tasks still held here stay in its saved "
            "state for same-role recovery. event=worker_wind_down_failed "
            "agent_id=%s launch_id=%s",
            agent.id,
            state.evidence.launch_id,
        )
    finally:
        if state.exit_on_complete:
            agent.logger.info(
                "Worker finished winding down and is exiting. "
                "event=worker_wind_down_exit agent_id=%s launch_id=%s",
                agent.id,
                state.evidence.launch_id,
            )
            await agent.exit_agent()
        else:
            remaining_custody = await agent.task_manager.operations_runtime.run(
                partial(_classify_custody, agent.task_manager)
            )
            remaining_ids = [
                info.task.task_id
                for group in (remaining_custody.running, remaining_custody.not_started, remaining_custody.resumable)
                for info in group
            ]
            pending_terminal_ids = await agent.task_manager.operations_runtime.run(
                lambda: [
                    tid
                    for tid in getattr(
                        getattr(agent.task_manager, "execution_state", None),
                        "terminalization_records",
                        {},
                    )
                    if tid not in agent.task_manager.task_state.subtask_to_parent_map
                    and tid not in remaining_ids
                ]
            )
            remaining_ids.extend(pending_terminal_ids)
            state.last_remaining_ids = frozenset(remaining_ids)
            inbox = getattr(agent, "deferred_inbox", None)
            remaining_deferred_req_ids = [
                deferred_item_id(item)
                for item in (list(inbox.messages) if inbox is not None else ())
                if is_deferred_task_request(item)
            ]
            state.last_remaining_deferred_ids = frozenset(remaining_deferred_req_ids)
            state.finished_at_monotonic = time.monotonic()
            if remaining_ids or remaining_deferred_req_ids:
                agent.logger.warning(
                    "Startup worker wind-down ended while tasks or deferred requests are still held locally (C50/C60). "
                    "event=worker_wind_down_incomplete agent_id=%s cause=%s remaining_task_ids=%s "
                    "remaining_deferred_request_ids=%s",
                    agent.id,
                    state.evidence.cause,
                    remaining_ids,
                    remaining_deferred_req_ids,
                )
            else:
                agent.logger.info(
                    "Startup worker finished contract-drain handbacks; awaiting host session close and finish_drain. "
                    "event=worker_wind_down_drained agent_id=%s cause=%s",
                    agent.id,
                    state.evidence.cause,
                )


async def _finish_pending_terminalizations_before_exit(
    agent: Any, state: LeaseLossWindDown
) -> None:
    """Finish any pending terminalizations before a winding-down worker exits."""
    try:
        await TASK_TERMINALIZATION_PORT.require().finish_unarchived_terminal_tasks(
            agent,
            datetime.now(timezone.utc).isoformat(),
            spaced_pass=False,
            notify_failed_requesters=True,
            wake=False,
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        agent.logger.warning(
            "Could not finish pending terminalizations before wind-down exit; "
            "remaining records stay in saved state for takeover. "
            "event=worker_wind_down_terminalization_finish_failed agent_id=%s launch_id=%s",
            agent.id,
            state.evidence.launch_id,
            exc_info=True,
        )


async def _leave_shared_queue(agent: Any) -> None:
    stopped = 0
    work_bridge = agent.protocol1.work_bridge
    stop_pool = getattr(work_bridge, "stop_pool_receiver", None)
    if callable(stop_pool):
        if await stop_pool():
            stopped += 1
    agent.logger.info(
        "Winding-down worker left its shared work queue. "
        "event=worker_left_shared_queue agent_id=%s subscriptions_stopped=%s",
        agent.id,
        stopped,
    )


def _classify_custody(task_manager: Any) -> _Custody:
    """Sort unfinished local tasks by what the wind-down does with them."""

    custody = _Custody()
    delegated_out = set(task_manager.task_state.subtask_to_parent_map)
    for info in task_manager.list_task_infos():
        if info.task.task_id in delegated_out or task_manager.is_terminal_state(info.state):
            continue
        if task_manager.is_executing_state(info.state):
            custody.running.append(info)
        elif info.state in {ProgressState.WAITING, ProgressState.PAUSED} or _has_started(
            task_manager, info
        ):
            custody.resumable.append(info)
        else:
            custody.not_started.append(info)
    return custody


def _has_started(task_manager: Any, info: TaskInfo) -> bool:
    return any(
        task_manager.is_executing_state(ProgressState(state))
        for state, _timestamp in info.task.task_state or []
    )


def _peek_next_task_id(task_manager: Any) -> Optional[str]:
    queue = task_manager.task_state.task_queue
    return queue[0] if queue else None


def _final_answer_sent(task_manager: Any, task_id: str) -> bool:
    """Whether the outbox shows this task's final answer already went out.

    Only the task's latest task_response action counts: an earlier one may
    have been held back while the latest is still being published. A
    held-back answer (a final review, pending delegated work or a manager
    escalation) has its own status, ``held_back``. Only a real final answer
    moves the task to FINALIZING_PLAN before it is sent
    (``_prepare_local_task_finalization_before_dispatch``), and only that path
    reaches the post-publish phase, which may outlast FINALIZING_PLAN when
    finishing up fails and is retried. While its after-action report goes out,
    a sent answer is still at the publish phase, dispatched.
    """

    latest = _latest_task_response(task_manager, task_id)
    if latest is None:
        return False
    if latest.phase == _FINAL_ANSWER_SENT_PHASE:
        return True
    info = task_manager.get_task_info(task_id)
    finalizing = info is not None and info.state == ProgressState.FINALIZING_PLAN
    return finalizing and latest.status in _FINAL_ANSWER_SENT_STATUSES


def _latest_task_response(task_manager: Any, task_id: str) -> Optional[TurnActionOutboxRecord]:
    """The task's most recent task_response action: newest batch, then highest index."""
    responses = [
        (record.created_at, record.action_index, order, record)
        for order, record in enumerate(task_manager.execution_state.turn_action_outbox.values())
        if record.source_task_id == task_id and record.action_type == _FINAL_ANSWER_ACTION
    ]
    return max(responses, key=lambda item: item[:3])[3] if responses else None


async def _finish_or_hand_back_running_task(
    agent: Any, state: LeaseLossWindDown, task_info: TaskInfo
) -> None:
    """Finish a running task whose final answer was sent; hand back any other."""

    task_id = task_info.task.task_id
    if await agent.task_manager.operations_runtime.run(
        partial(_final_answer_sent, agent.task_manager), task_id
    ):
        await _finish_answered_task(agent, state, task_id)
    else:
        await _hand_back_running_task(agent, state, task_info)


async def _finish_answered_task(agent: Any, state: LeaseLossWindDown, task_id: str) -> None:
    """Complete a task locally after its final answer went out.

    Its turn was finishing up (summaries, after-action report, completion).
    The turn is stopped as for a handback, without a cancellation record, and
    the task is completed here so nobody runs it again.
    """

    state.interrupting_task_ids.add(task_id)
    await _interrupt_active_execution(
        agent, root_task_id=task_id, graph_task_ids={task_id}, reason=ANSWERED_TASK_FINISHED_REASON
    )
    from custom_agents._ports import SUBTASK_WATCHDOG_RUNTIME_PORT

    state.interrupting_task_ids.discard(task_id)
    finished = await SUBTASK_WATCHDOG_RUNTIME_PORT.require().complete_local_task_finalization_after_dispatch(
        agent, task_id=task_id
    )
    agent.logger.warning(
        "A running task's final answer was already sent; it was completed here "
        "instead of being handed back. event=worker_wind_down_answered_task_finished "
        "agent_id=%s task_id=%s completed_here=%s",
        agent.id,
        task_id,
        finished,
    )


async def _hand_back_running_task(
    agent: Any, state: LeaseLossWindDown, task_info: TaskInfo
) -> None:
    task_id = task_info.task.task_id
    state.interrupting_task_ids.add(task_id)
    # Returns once the turn's running commands have ended (or the wait for
    # them was logged), so the rerun on another worker never overlaps them.
    await _interrupt_active_execution(
        agent, root_task_id=task_id, graph_task_ids={task_id}, reason=HANDBACK_REASON
    )
    current = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_task_info, task_id
    )
    if current is None or agent.task_manager.is_terminal_state(current.state):
        # The turn finished before the interrupt landed; nothing to return.
        state.interrupting_task_ids.discard(task_id)
        agent.logger.info(
            "Running task finished before the wind-down interrupted it. "
            "event=worker_wind_down_task_already_finished agent_id=%s task_id=%s",
            agent.id,
            task_id,
        )
        return
    notes = await agent.task_manager.operations_runtime.run(
        partial(_dispatched_action_notes, agent.task_manager), task_id
    )
    await _stop_pending_subtasks(
        agent,
        task_id,
        reason=f"The delegating worker {_WHAT_HAPPENED[state.evidence.cause]}; the parent task is being rerun.",
    )
    handed_back = _handed_back(
        task_info.task,
        task_info.header,
        task_info.meta,
        disposition=HANDBACK_INTERRUPTED,
        prior_state=task_info.state.value,
        dispatched_actions=notes,
    )
    if await _publish_handback(agent, state, handed_back):
        await _release_task(agent, task_id)


async def _hand_back_unstarted_task(
    agent: Any, state: LeaseLossWindDown, task_info: TaskInfo
) -> None:
    handed_back = _handed_back(
        task_info.task,
        task_info.header,
        task_info.meta,
        disposition=HANDBACK_NOT_STARTED,
        prior_state=task_info.state.value,
    )
    if await _publish_handback(agent, state, handed_back):
        await _release_task(agent, task_info.task.task_id)


async def _hand_back_deferred_requests(agent: Any, state: LeaseLossWindDown) -> None:
    """Return new requests still waiting in the incoming-message queue."""

    inbox = getattr(agent, "deferred_inbox", None)
    if inbox is None:
        return
    handed_back_ids: set[str] = set()
    for envelope in list(inbox.messages):
        content = envelope.msg_content
        if not isinstance(content, Task) or content.task_type != MessageMetaType.REQUEST:
            continue
        handed_back = _handed_back(
            content,
            envelope.msg_header,
            envelope.msg_meta or MessageMeta(),
            disposition=HANDBACK_NOT_STARTED,
            prior_state=ProgressState.ACCEPTED.value,
        )
        if await _publish_handback(agent, state, handed_back):
            handed_back_ids.add(envelope.msg_header.message_id)
    if handed_back_ids:
        await inbox.remove_messages(handed_back_ids)


def _active_local_task_and_subtask_ids(task_manager: Any) -> set[str]:
    """Return active local task IDs plus delegated subtask IDs whose local parent is still active (C60)."""

    custody = _classify_custody(task_manager)
    active = {
        info.task.task_id
        for group in (custody.running, custody.not_started, custody.resumable)
        for info in group
    }
    subtask_map = getattr(getattr(task_manager, "task_state", None), "subtask_to_parent_map", None) or {}
    for subtask_id, parent_id in subtask_map.items():
        if parent_id in active:
            active.add(subtask_id)
    return active


async def _drop_stale_deferred_non_requests(agent: Any, state: LeaseLossWindDown) -> None:
    """Discard non-REQUEST deferred messages (results, steering) once no local task needs them (C55/C60)."""

    inbox = getattr(agent, "deferred_inbox", None)
    if inbox is None:
        return
    remove_messages = getattr(inbox, "remove_messages", None)
    if not callable(remove_messages):
        return
    messages = list(inbox.messages)
    if not messages:
        return
    active_task_ids = await agent.task_manager.operations_runtime.run(
        partial(_active_local_task_and_subtask_ids, agent.task_manager)
    )
    to_drop: set[str] = set()
    for envelope in messages:
        if is_deferred_task_request(envelope):
            continue
        content = getattr(envelope, "msg_content", None)
        referenced_ids = (
            getattr(content, "parent_task_id", None),
            getattr(content, "task_id", None),
        )
        if any(tid and str(tid) in active_task_ids for tid in referenced_ids):
            continue
        msg_id = getattr(getattr(envelope, "msg_header", None), "message_id", None)
        if isinstance(msg_id, str) and msg_id:
            to_drop.add(msg_id)
    if to_drop:
        await remove_messages(to_drop)
        agent.logger.warning(
            "Dropped deferred non-request message(s) during wind-down because no local task remains to receive them. "
            "event=worker_wind_down_dropped_deferred_non_request agent_id=%s cause=%s count=%d message_ids=%s",
            agent.id,
            state.evidence.cause,
            len(to_drop),
            sorted(to_drop),
        )


def _early_timed_wait_wind_down_message(blocker: Mapping[str, Any]) -> str:
    """Accurate requester message when a timed wait outlasts the worker's shutdown deadline."""

    raw_minutes = blocker.get("minutes")
    if isinstance(raw_minutes, int) and not isinstance(raw_minutes, bool) and raw_minutes >= 1:
        duration = "1 minute" if raw_minutes == 1 else f"{raw_minutes} minutes"
        return (
            f"This task paused for {duration}, but its worker is shutting down before the wait ends, "
            "so the task was stopped. Ask again to rerun it."
        )
    return (
        "This task was paused on a timed wait, but its worker is shutting down before the wait ends, "
        "so the task was stopped. Ask again to rerun it."
    )


def _deadline_timed_wait_wind_down_message(cause: WindDownCause, waited_minutes: int) -> str:
    """Requester message when a timed wait still has not finished at the wind-down deadline."""

    return (
        f"This task was paused on a timed wait when its worker {_WHAT_HAPPENED[cause]}. "
        f"The wait did not finish within {waited_minutes} minutes, so the task ended without a result."
    )


async def _send_wind_down_error_response(
    agent: Any,
    state: LeaseLossWindDown,
    task_info: TaskInfo,
    message: str,
    *,
    custody_token: int | None = None,
) -> None:
    raw_token = (
        custody_token
        if isinstance(custody_token, int) and not isinstance(custody_token, bool) and custody_token >= 1
        else getattr(task_info, "custody_token", None)
    )
    resolved_token = (
        raw_token
        if isinstance(raw_token, int) and not isinstance(raw_token, bool) and raw_token >= 1
        else None
    )
    try:
        await agent.send_task_error_response(
            task_info.task, task_info.header, task_info.meta, message, custody_token=resolved_token
        )
    except Exception:
        agent.logger.warning(
            "Could not send wind-down failure response to requester. "
            "event=worker_wind_down_error_response_failed agent_id=%s task_id=%s launch_id=%s",
            agent.id,
            task_info.task.task_id,
            state.evidence.launch_id,
            exc_info=True,
        )
    else:
        await TASK_FAILURE_REPLY_PORT.require().mark_requester_notified_best_effort(
            agent,
            agent.task_manager,
            task_info.task.task_id,
            post_write_event="worker_wind_down_wait_fail_post_write_error",
            custody_moved_event="worker_wind_down_wait_custody_moved",
        )


async def _fail_hopeless_timed_waits(
    agent: Any,
    state: LeaseLossWindDown,
    candidates: Sequence[TaskInfo],
    *,
    cutoff: datetime | None = None,
) -> set[str]:
    """Fail any WAITING timed wait whose resume time is past ``cutoff`` (defaults to ``state.deadline``).

    Errors are isolated per task so one storage or transport fault never blocks
    handbacks, other waiting tasks, or the wind-down poll loop; a task whose
    failure was not saved stays in ``state.resumable_task_ids`` for retry.
    """

    effective_cutoff = state.deadline if cutoff is None else cutoff
    handled: set[str] = set()
    for task_info in candidates:
        task_id = task_info.task.task_id
        with TASK_FAILURE_REPLY_PORT.require().failure_reply_in_flight(agent, task_id):
            try:
                outcome = await TIMED_WAIT_RUNTIME_PORT.require().fail_timed_wait_outlasting_deadline(
                    agent,
                    task_id,
                    deadline=effective_cutoff,
                    message_for_blocker=_early_timed_wait_wind_down_message,
                    discard_steering=discard_task_steering_state,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                agent.logger.warning(
                    "Could not fail a timed wait outlasting the wind-down deadline; retrying on the next poll. "
                    "event=worker_wind_down_timed_wait_fail_error agent_id=%s task_id=%s launch_id=%s",
                    agent.id,
                    task_id,
                    state.evidence.launch_id,
                    exc_info=True,
                )
                continue
            if outcome is None:
                continue
            state.resumable_task_ids.discard(task_id)
            handled.add(task_id)
            agent.logger.warning(
                "Waiting task failed immediately because its timed wait outlasts the wind-down deadline. "
                "event=worker_wind_down_timed_wait_outlasts_deadline agent_id=%s task_id=%s cause=%s "
                "resume_at=%s deadline=%s",
                agent.id,
                task_id,
                state.evidence.cause,
                outcome.resume_at,
                state.deadline.isoformat(),
            )
            await _stop_subtasks(agent, task_id, outcome.pending_subtasks, reason=outcome.message)
            await _send_wind_down_error_response(
                agent,
                state,
                outcome.task_info,
                outcome.message,
                custody_token=getattr(outcome.task_info, "custody_token", None),
            )
    return handled


async def _resume_due_timed_waits_safely(agent: Any, state: LeaseLossWindDown) -> int:
    """Resume due timed waits during wind-down.

    Only this loop resumes them while the agent winds down: after a lost lease
    the scheduler loop has stopped, and during a contract drain the scheduler
    pass skips them (``scheduled_runtime._resume_due_timed_waits_step``), so no
    resume lands between a poll's snapshot and the step that fails what remains.
    """

    try:
        from custom_agents.shared_work_runtime import resume_due_shared_work_waits

        timed_count = int(await TIMED_WAIT_RUNTIME_PORT.require().resume_due_timed_waits(agent))
        shared_count = int(await resume_due_shared_work_waits(agent))
        return timed_count + shared_count
    except Exception:
        agent.logger.warning(
            "Could not check due timed waits during worker wind-down; retrying on the next poll. "
            "event=worker_wind_down_timed_wait_check_failed agent_id=%s launch_id=%s",
            agent.id,
            state.evidence.launch_id,
            exc_info=True,
        )
        return 0


async def _wait_for_resumable_tasks(agent: Any, state: LeaseLossWindDown) -> None:
    """Let started tasks finish here until the deadline, then fail the rest."""

    while not agent.should_exit.is_set():
        remaining = await agent.task_manager.operations_runtime.run(
            partial(_unfinished_resumable, agent.task_manager),
            frozenset(state.resumable_task_ids),
        )
        if not remaining:
            return
        now = datetime.now(timezone.utc)
        if now >= state.deadline:
            # No resume here: a task resumed in this pass could not finish
            # before _end_at_deadline fails it, and its wait record would be
            # gone, so the requester would get the wrong explanation.
            await _end_at_deadline(agent, state, remaining)
            return
        # The next poll is WIND_DOWN_POLL_SECONDS away, so a wait due after
        # deadline - WIND_DOWN_POLL_SECONDS cannot be resumed before the
        # deadline: fail it now. Any earlier wait comes due at a poll before
        # the deadline (polls on time), so the two sets are disjoint.
        hopeless_cutoff = max(now, state.deadline - timedelta(seconds=WIND_DOWN_POLL_SECONDS))
        failed_early = await _fail_hopeless_timed_waits(
            agent, state, remaining, cutoff=hopeless_cutoff
        )
        if failed_early and all(info.task.task_id in failed_early for info in remaining):
            return
        # Only this loop resumes timed waits while winding down (the scheduler
        # pass skips them), so it resumes any that come due before the deadline.
        await _resume_due_timed_waits_safely(agent, state)
        await asyncio.sleep(WIND_DOWN_POLL_SECONDS)


def _unfinished_resumable(task_manager: Any, task_ids: frozenset[str]) -> list[TaskInfo]:
    infos = [task_manager.get_task_info(task_id) for task_id in task_ids]
    return [
        info
        for info in infos
        if info is not None and not task_manager.is_terminal_state(info.state)
    ]


async def _end_at_deadline(
    agent: Any, state: LeaseLossWindDown, remaining: list[TaskInfo]
) -> None:
    for task_info in remaining:
        if agent.task_manager.is_executing_state(task_info.state):
            # A task that resumed and is running at the deadline goes back to
            # the lead like any interrupted run.
            await _finish_or_hand_back_running_task(agent, state, task_info)
        else:
            await _fail_waiting_task(agent, state, task_info)


async def _fail_waiting_task(
    agent: Any, state: LeaseLossWindDown, task_info: TaskInfo
) -> None:
    task_id = task_info.task.task_id
    waited_minutes = round(
        (state.deadline - state.evidence.lease_lost_at_utc).total_seconds() / 60
    )
    blocker = await agent.task_manager.operations_runtime.run(
        partial(TASK_HUMAN_BLOCKERS_PORT.require().get_human_interaction_blocker, agent.task_manager), task_id
    )
    if is_timed_wait_blocker(blocker):
        message = _deadline_timed_wait_wind_down_message(state.evidence.cause, waited_minutes)
    else:
        message = (
            f"This task was waiting for a reply from a person or a delegated subtask "
            f"when its worker {_WHAT_HAPPENED[state.evidence.cause]}. No reply arrived within "
            f"{waited_minutes} minutes, so the task ended without a result."
        )
    captured_token = getattr(task_info, "custody_token", None)
    await _stop_pending_subtasks(agent, task_id, reason=message)
    # Failing the task runs the task-ended callbacks, which withdraw any
    # access request it waited on and end its task-bound grants
    # (access_runtime.register_task_access_cleanup), so the person's Inbox
    # review closes too.
    now_iso = datetime.now(timezone.utc).isoformat()
    with TASK_FAILURE_REPLY_PORT.require().failure_reply_in_flight(agent, task_id):
        outcome = await TASK_TERMINALIZATION_PORT.require().run_fail_task(
            agent,
            task_id,
            message,
            now_iso,
            post_write_event="worker_wind_down_wait_fail_post_write_error",
            custody_moved_event="worker_wind_down_wait_custody_moved",
        )
        failed = outcome.terminalized
        try:
            await discard_task_steering_state(agent, task_id=task_id, reason="wind_down_wait_expired")
        except Exception as exc:  # noqa: BLE001 - task is already FAILED; still log, notify requester, and finish remaining tasks
            agent.logger.warning(
                "Waiting task moved to FAILED at the wind-down deadline, but discarding steering state failed; "
                "continuing requester notification. "
                "event=worker_wind_down_wait_expired_discard_steering_failed agent_id=%s task_id=%s error_type=%s",
                agent.id,
                task_id,
                type(exc).__name__,
                exc_info=True,
            )
        agent.logger.warning(
            "Waiting task failed after the wind-down deadline. "
            "event=worker_wind_down_wait_expired agent_id=%s task_id=%s prior_state=%s "
            "failed=%s",
            agent.id,
            task_id,
            task_info.state.value,
            failed,
        )
        if failed:
            await _send_wind_down_error_response(
                agent, state, task_info, message, custody_token=captured_token
            )


async def _stop_pending_subtasks(agent: Any, task_id: str, *, reason: str) -> None:
    subtasks = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_pending_subtasks, task_id
    )
    await _stop_subtasks(agent, task_id, subtasks, reason=reason)


async def _stop_subtasks(
    agent: Any, task_id: str, subtasks: Sequence[TaskInfo], *, reason: str
) -> None:
    for subtask_info in subtasks:
        try:
            await request_subtask_stop(
                agent,
                parent_task_id=task_id,
                subtask_info=subtask_info,
                reason=reason,
            )
        except Exception:
            agent.logger.warning(
                "Could not ask a subtask's worker to stop. "
                "event=worker_wind_down_subtask_stop_failed agent_id=%s "
                "parent_task_id=%s subtask_id=%s",
                agent.id,
                task_id,
                subtask_info.task.task_id,
                exc_info=True,
            )


def _dispatched_action_notes(
    task_manager: Any, task_id: str
) -> tuple[DispatchedActionNoteV1, ...]:
    batches = task_manager.execution_state.turn_action_batches
    records = [
        record
        for record in task_manager.execution_state.turn_action_outbox.values()
        if record.source_task_id == task_id
        and record.status in _SENT_ACTION_STATUSES
        and not getattr(batches.get(record.batch_id), "peer_reply", False)
        and not (
            isinstance(record.payload_json, Mapping)
            and "peer_question_context" in record.payload_json
        )
    ]
    records.sort(key=lambda record: (record.batch_id, record.action_index))
    return tuple(
        DispatchedActionNoteV1(
            action_id=record.action_id,
            action_type=record.action_type,
            status=record.status,
            summary=_action_summary(record.payload_json),
        )
        for record in records[-MAX_HANDBACK_ACTION_NOTES:]
    )


def _action_summary(payload: dict[str, Any]) -> str:
    for key in ("summary", "problem_statement", "message", "text", "answer"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return _bounded(value)
    return ""


@dataclass(frozen=True)
class _PendingHandback:
    """Minimal wire fields needed to publish a signed protocol 1 ``task.handback`` (C24)."""

    task_id: str
    parent_task_id: Optional[str]
    disposition: str
    prior_state: str
    schedule_id: Optional[str]
    dispatched_actions: tuple[DispatchedActionNoteV1, ...]
    response_routing_key: Optional[str]
    from_agent_id: Optional[str]


def _handed_back(
    task: Task,
    header: MessageHeader,
    meta: MessageMeta,
    *,
    disposition: str,
    prior_state: str,
    dispatched_actions: tuple[DispatchedActionNoteV1, ...] = (),
) -> _PendingHandback:
    gateway_context = getattr(meta, "gateway_context", None)
    raw_schedule_id = getattr(gateway_context, "scheduled_job_id", None)
    schedule_id = (
        raw_schedule_id.strip()
        if isinstance(raw_schedule_id, str) and raw_schedule_id.strip()
        else None
    )
    if schedule_id is None:
        task_context = getattr(gateway_context, "task_context", None)
        raw_token_sched = getattr(task_context, "schedule_id", None)
        if isinstance(raw_token_sched, str) and raw_token_sched.strip():
            schedule_id = raw_token_sched.strip()
    return _PendingHandback(
        task_id=task.task_id,
        parent_task_id=getattr(task, "parent_task_id", None),
        disposition=disposition,
        prior_state=prior_state,
        schedule_id=schedule_id,
        dispatched_actions=dispatched_actions,
        response_routing_key=getattr(header, "response_routing_key", None),
        from_agent_id=getattr(header, "from_agent_id", None),
    )


def _resolve_handback_target(agent: Any, handed_back: _PendingHandback) -> Optional[tuple[str, str]]:
    """Resolve ``(reply_target, reply_id)`` for a signed protocol 1 ``task.handback`` (A3, C22).

    Returns ``None`` when neither a requester nor the TeamLead can be identified so the caller
    treats delivery as failed rather than stranding the task on ``work.team`` alone.
    """

    from custom_agents.protocol1_work import _is_pool_queue_route, _resolve_team_lead_agent_id

    self_id = str(getattr(agent, "id", "") or "").strip()
    if handed_back.parent_task_id and not handed_back.schedule_id:
        for candidate in (
            handed_back.response_routing_key,
            handed_back.from_agent_id,
        ):
            cleaned = str(candidate or "").strip()
            if (
                cleaned
                and cleaned != self_id
                and not cleaned.startswith("edge:")
                and _is_pool_queue_route(agent, cleaned) is None
            ):
                return "agent", cleaned
    try:
        from types import SimpleNamespace

        fallback_info = SimpleNamespace(
            header=SimpleNamespace(
                response_routing_key=handed_back.response_routing_key,
                from_agent_id=handed_back.from_agent_id,
            )
        )
        lead_id = _resolve_team_lead_agent_id(
            agent,
            routing_key=_lead_routing_key(agent),
            fallback_task_info=fallback_info,
        )
        if lead_id and lead_id != self_id:
            return "agent", lead_id
    except RuntimeError:
        pass
    return None


def _lookup_handback_custody_token_from_repo(agent: Any, task_id: str) -> Optional[int]:
    """Return the worker's positive custody token from cached team custody."""

    from custom_agents.protocol1_control_work import get_team_custody_repository

    repo = get_team_custody_repository(agent)
    if repo is not None:
        row = repo.get(str(agent.team_id), task_id)
        if (
            row is not None
            and row.holder_agent_id == str(getattr(agent, "id", ""))
            and isinstance(row.custody_token, int)
            and row.custody_token >= 1
        ):
            return int(row.custody_token)
    return None


async def _publish_handback(
    agent: Any, state: LeaseLossWindDown, handed_back: _PendingHandback
) -> bool:
    """Publish signed protocol 1 ``task.handback`` until NATS stores it or the wait deadline passes (A3)."""

    bridge = agent.protocol1.work_bridge
    send_p1_handback = getattr(bridge, "send_task_handback", None)
    ops_runtime = getattr(agent.task_manager, "operations_runtime", None)
    if ops_runtime is not None:
        task_info = await ops_runtime.run(agent.task_manager.get_task_info, handed_back.task_id)
    else:
        task_info = agent.task_manager.get_task_info(handed_back.task_id)

    custody_token: Optional[int] = None
    if task_info is not None:
        raw_token = getattr(task_info, "custody_token", None)
        if isinstance(raw_token, int) and not isinstance(raw_token, bool) and raw_token >= 1:
            custody_token = raw_token
    if custody_token is None:
        if ops_runtime is not None:
            custody_token = await ops_runtime.run(
                partial(_lookup_handback_custody_token_from_repo, agent), handed_back.task_id
            )
        else:
            custody_token = _lookup_handback_custody_token_from_repo(agent, handed_back.task_id)

    # C50.2: A startup worker has launch_id=None, so include a per-session/per-attempt token
    # (session_id + custody_token + wind-down start timestamp) so a second handback of the same
    # task (e.g. across two partition handovers) gets a fresh handback_id while retries within
    # the same handback attempt remain deterministic and deduplicated.
    attempt_token: Optional[str] = None
    if not state.evidence.launch_id:
        session_id = str(getattr(bridge, "session_id", "") or getattr(agent, "_session_id", "") or "")
        tok_part = str(custody_token) if custody_token is not None else ""
        attempt_token = f"{session_id}:{tok_part}:{state.evidence.lease_lost_at_utc}"
    hb_id = handback_identity(
        worker_agent_id=agent.id,
        launch_id=state.evidence.launch_id,
        task_id=handed_back.task_id,
        attempt_token=attempt_token,
    )

    if handed_back.disposition == HANDBACK_INTERRUPTED and custody_token is None:
        # C21 (Choice A): Locally-started scheduled worker runs have no team_services custody row
        # and no custody_token on TaskInfo; send custody_token=1 matching the C02 seed's first holding.
        if handed_back.schedule_id and not handed_back.parent_task_id:
            custody_token = 1
        else:
            agent.logger.error(
                "Protocol 1 task.handback aborted because interrupted task has no custody token; "
                "the task stays in saved state for same-role recovery. "
                "event=worker_p1_handback_missing_custody_token agent_id=%s task_id=%s handback_id=%s",
                agent.id,
                handed_back.task_id,
                hb_id,
            )
            return False

    wire_reason = encode_handback_wire_reason(state.evidence.cause, state.evidence.reason)
    past_deadline_warned = False
    while True:
        try:
            if not callable(send_p1_handback):
                raise RuntimeError(
                    f"Cannot send protocol 1 task.handback for agent {agent.id} "
                    "without an attached protocol 1 work bridge."
                )
            resolved_target = _resolve_handback_target(agent, handed_back)
            if resolved_target is None:
                raise RuntimeError(
                    f"Cannot deliver protocol 1 task.handback for task {handed_back.task_id}: "
                    "no requester or team lead agent id is known."
                )
            reply_target, reply_id = resolved_target
            p1_result = await send_p1_handback(
                task_id=handed_back.task_id,
                disposition=handed_back.disposition,
                reason=wire_reason,
                reply_target=reply_target,
                reply_id=reply_id,
                launch_id=state.evidence.launch_id,
                custody_token=custody_token,
                handback_id=hb_id,
                interrupted_at=state.evidence.lease_lost_at_utc,
                actions=handed_back.dispatched_actions,
                scheduler_errors=state.evidence.recent_scheduler_errors,
                deduplicate_unsent=True,
            )
            if hasattr(p1_result, "published") and not bool(p1_result.published):
                raise RuntimeError(
                    "Protocol 1 task.handback was not published "
                    f"(status={getattr(p1_result, 'status', None)!r}, "
                    f"reason={getattr(p1_result, 'reason', None)!r})"
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            if datetime.now(timezone.utc) >= state.deadline:
                if state.exit_on_complete:
                    agent.logger.error(
                        "Task handback could not be delivered via protocol 1; the "
                        "task stays in this worker's saved state for same-role "
                        "recovery. event=worker_task_handback_undelivered agent_id=%s "
                        "task_id=%s handback_id=%s",
                        agent.id,
                        handed_back.task_id,
                        hb_id,
                        exc_info=True,
                    )
                    return False
                # C50.1 (Probe X2): A non-exiting startup worker stays alive while it holds the
                # task, so giving up at deadline would strand the task silently while holds_work=True.
                # Keep retrying until publish succeeds, the task leaves local custody, or shutdown begins.
                should_exit = agent.should_exit
                if should_exit is not None and should_exit.is_set():
                    return False
                if ops_runtime is not None:
                    still_held = await ops_runtime.run(agent.task_manager.get_task_info, handed_back.task_id)
                else:
                    still_held = agent.task_manager.get_task_info(handed_back.task_id)
                if still_held is None or agent.task_manager.is_terminal_state(still_held.state):
                    return False
                if not past_deadline_warned:
                    past_deadline_warned = True
                    agent.logger.warning(
                        "Startup worker handback publish still failing past wind-down deadline; "
                        "continuing to retry while task remains held locally (C50). "
                        "event=worker_task_handback_retry_past_deadline agent_id=%s task_id=%s handback_id=%s",
                        agent.id,
                        handed_back.task_id,
                        hb_id,
                        exc_info=True,
                    )
                await asyncio.sleep(HANDBACK_PUBLISH_RETRY_SECONDS)
                continue
            agent.logger.warning(
                "Task handback publish failed; retrying. "
                "event=worker_task_handback_retry agent_id=%s task_id=%s",
                agent.id,
                handed_back.task_id,
                exc_info=True,
            )
            await asyncio.sleep(HANDBACK_PUBLISH_RETRY_SECONDS)
            continue
        agent.logger.info(
            "Task handed back via protocol 1 task.handback. event=worker_task_handed_back "
            "agent_id=%s task_id=%s disposition=%s handback_id=%s reply_target=%s reply_id=%s",
            agent.id,
            handed_back.task_id,
            handed_back.disposition,
            hb_id,
            reply_target,
            reply_id,
        )
        return True


async def _release_task(agent: Any, task_id: str) -> None:
    """Drop a handed-back task from local custody without cancelling it."""

    # The marker is consumed by the interrupted turn; clear it if no turn ran.
    state = agent.protocol1.lease_loss_wind_down
    if state is not None:
        state.interrupting_task_ids.discard(task_id)
    await agent.task_manager.operations_runtime.run(
        partial(agent.task_manager.remove_task, task_id)
    )
    bridge = agent.protocol1.work_bridge
    coordinator = getattr(bridge, "custody_coordinator", None) or getattr(bridge, "_custody_coordinator", None)
    if coordinator is not None:
        coordinator.record_task_closed(task_id)


def _lead_routing_key(agent: Any) -> str:
    queue_map = getattr(agent, "named_agent_type_queue_map", {}) or {}
    return queue_map.get(TEAM_ARCHITECT_AGENT_TYPE) or (
        f"{agent.team_id}_{TEAM_ARCHITECT_AGENT_TYPE}"
    )


def _worker_limits(agent: Any) -> Any:
    from custom_agents.agent_instantiation_service import current_worker_limits

    return current_worker_limits(agent)


def _bounded(value: Any) -> str:
    text = str(value or "").strip()
    return text if len(text) <= MAX_HANDBACK_TEXT else text[: MAX_HANDBACK_TEXT - 3] + "..."
