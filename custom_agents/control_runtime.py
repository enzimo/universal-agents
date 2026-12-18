"""Control-message stop/cancel helpers for UniversalAgent."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from weakref import WeakValueDictionary

from custom_agents.turn_registry import running_turn_works
from custom_agents.message_routing import (
    build_outgoing_meta,
    construct_header,
    resolve_outgoing_routing,
    resolve_requester_routing_key,
)
from custom_agents.sdk.strands.turn_tool_stop import TASK_STOPPED_REASON
from custom_agents.task_manager import TaskInfo
from custom_agents.task_steering_runtime import discard_task_steering_state
from custom_agents.task_terminalization_runtime import (
    failure_reply_in_flight,
    mark_requester_notified_best_effort,
    run_cancel_task,
)
from custom_messages.contracts.control_v1 import (
    ControlInstruction,
    SystemStatusMessage,
)
from custom_messages.contracts.envelope_v1 import CommsMessage, MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    TaskHistoryImportance,
    TaskHistoryType,
)
from ua_kernel.ports.turn_context import TaskWork
from ua_kernel.ports.tool_stop import (
    BACKGROUND_KILL_GRACE_SECONDS,
    BACKGROUND_TERM_GRACE_SECONDS,
    TOOL_STOP_GRACE_SECONDS,
)

# How long a stop waits for the stopped turn to finish unwinding. The turn
# itself first waits up to TOOL_STOP_GRACE_SECONDS for its running commands to
# end, then gives leftover groups BACKGROUND_TERM_GRACE_SECONDS to stop and
# BACKGROUND_KILL_GRACE_SECONDS to exit after a forced kill
# (custom_agents.sdk.strands.turn_tool_stop); the rest covers its cleanup.
ACTIVE_STOP_GRACE_SECONDS = (
    TOOL_STOP_GRACE_SECONDS + BACKGROUND_TERM_GRACE_SECONDS + BACKGROUND_KILL_GRACE_SECONDS + 2.0
)

# TaskInfo crosses the operations lane as detached data. Keep asyncio locks
# here instead, keyed by the agent instance and root task. Callers hold each
# lock while using it; weak values remove it once the last caller finishes.
_CANCELLATION_LOCKS: WeakValueDictionary[tuple[int, str], asyncio.Lock] = WeakValueDictionary()


async def _record_execution_graph_cancellation(
    agent: Any,
    *,
    root_task_id: str,
    task_ids: list[str],
    canonical_user_id: Optional[str],
    command_id: Optional[str],
    reason: str,
    cancelled_at: str,
) -> bool:
    """Attempt the restart barrier without making local operator control brittle."""

    if not getattr(agent, "team_id", None):
        return False
    try:
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.record_execution_graph_cancelled,
            root_task_id=root_task_id,
            task_ids=task_ids,
            canonical_user_id=canonical_user_id,
            command_id=(command_id or f"runtime_stop:{root_task_id}:{cancelled_at}"),
            reason=reason,
            cancelled_at=cancelled_at,
        )
        return True
    except Exception:
        agent.logger.exception(
            "Local cancellation will continue, but its restart barrier could not "
            "be persisted. event=runtime_stop_tombstone_failed "
            "root_task_id=%s task_ids=%s",
            root_task_id,
            task_ids,
        )
        return False


async def resolve_control_target_task_info(
    agent: Any,
    *,
    control_instruction: ControlInstruction,
    msg_meta: MessageMeta,
) -> Optional[TaskInfo]:
    """Resolve the task a control instruction targets on this agent.

    A named target never falls back to another task. Stops for delegated work
    travel on the shared named-type queue, so any worker of that type may
    receive one; falling back to the receiver's current task would stop
    unrelated work. Only an instruction that names no task or correlation (a
    direct "stop" to this agent) applies to its current task.
    """
    explicit_task_id = control_instruction.target_task_id or getattr(
        msg_meta, "followup_to_task_id", None
    )
    if explicit_task_id:
        return await agent.task_manager.operations_runtime.run(
            agent.task_manager.get_task_info, explicit_task_id
        )

    explicit_correlation_id = control_instruction.target_correlation_id
    if explicit_correlation_id:
        return await agent.task_manager.operations_runtime.run(
            agent.task_manager.find_task_info_by_correlation_id, explicit_correlation_id
        )

    current_task_id = agent.task_manager.current_task_id
    if current_task_id:
        return await agent.task_manager.operations_runtime.run(
            agent.task_manager.get_task_info, current_task_id
        )
    return None


async def send_control_status_response(
    agent: Any,
    *,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    status_text: str,
) -> None:
    if not getattr(msg_meta, "is_response_requested", False):
        return

    response_key = await resolve_requester_routing_key(
        incoming_header=msg_header,
    )
    if not response_key:
        agent.logger.warning(
            f"[{agent.id}] Stop control requested a response but no routing key was available."
        )
        return

    response_envelope = MessageEnvelope(
        msg_content=SystemStatusMessage(system_status=status_text),
        msg_header=MessageHeader(
            from_agent_id=agent.id,
            to_routing_path=response_key,
            agent_signature="",
        ),
        msg_meta=MessageMeta(
            msg_correlation_id=msg_meta.msg_correlation_id,
            conversation_id=getattr(msg_meta, "conversation_id", None),
        ),
    )
    await agent.team_comms.send_message(
        message=response_envelope, routing_key=response_key
    )


async def send_task_cancel_response(
    agent: Any,
    task_request: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    cancel_reason: str,
    *,
    custody_token: Optional[int] = None,
) -> None:
    cancelled_at = datetime.now(timezone.utc).isoformat()
    error_list = list(task_request.errors or [])
    if cancel_reason not in error_list:
        error_list.append(cancel_reason)
    task_state = list(task_request.task_state or [])
    if not task_state or task_state[-1][0] != ProgressState.CANCELLED:
        task_state.append((ProgressState.CANCELLED, cancelled_at))
    cancelled_task = Task(
        task_id=task_request.task_id,
        parent_task_id=task_request.parent_task_id,
        task_state=task_state,
        task_type=MessageMetaType.RESPONSE,
        problem_statement=task_request.problem_statement,
        errors=error_list,
        task_plan=task_request.task_plan,
        execution_history=list(task_request.execution_history or []),
        answer=f"Conversation cancelled: {cancel_reason}",
    )
    cancel_meta = await build_outgoing_meta(
        llm_meta=MessageMeta(conversation_id=msg_meta.conversation_id),
        incoming_meta=msg_meta,
        content=cancelled_task,
        from_agent_name=agent.name,
    )
    header = await construct_header(
        comms_message=CommsMessage(msg_content=cancelled_task, msg_meta=cancel_meta),
        explicit_to_path=None,
        route_response_to_self=False,
        agent_id=agent.id,
        team_id=agent.team_id,
        named_agent_type_queue_map=agent.named_agent_type_queue_map,
        agent_id_by_name=agent.runtime_housekeeping.agent_id_by_name,
        logger=agent.logger,
    )
    routing_key = await resolve_outgoing_routing(
        content=cancelled_task,
        header=header,
        incoming_header=msg_header,
        incoming_meta=msg_meta,
        logger=agent.logger,
        agent_id=agent.id,
    )
    from custom_agents.protocol1_work import send_agent_outbound

    await send_agent_outbound(
        agent,
        message=MessageEnvelope(
            msg_content=cancelled_task,
            msg_meta=cancel_meta,
            msg_header=header,
        ),
        routing_key=routing_key,
        custody_token=custody_token,
    )


async def request_subtask_stop(
    agent: Any,
    *,
    parent_task_id: str,
    subtask_info: TaskInfo,
    reason: str,
) -> bool:
    """Stop one delegated subtask where it is (``delegated_work_runtime.stop_delegated_task``).

    The stop goes to the worker holding the task, or the task is withdrawn from
    its worker type's queue. Until 2026-10-04 a stop for a task delegated to a
    worker type was published into that type's shared queue, where whichever
    worker took the message was usually not the one holding the task; a parent
    that had already ended (no parent link left) still took that path.
    """

    from custom_agents.delegated_work_runtime import stop_delegated_task

    return await stop_delegated_task(
        agent,
        parent_task_id=parent_task_id,
        subtask_info=subtask_info,
        reason=reason,
    )


async def _execution_graph_for_task(
    agent: Any,
    task_info: TaskInfo,
) -> tuple[str, list[TaskInfo]]:
    requested_task_id = task_info.task.task_id
    root_task_id = (
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.runtime_operations_coordinator.resolve_root_task_id, requested_task_id
        )
        or requested_task_id
    )
    graph = list(
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.get_execution_graph_task_infos, root_task_id
        )
    )
    return root_task_id, graph or [task_info]


async def _pending_graph_subtasks(
    agent: Any,
    graph: list[TaskInfo],
    *,
    root_task_id: Optional[str] = None,
) -> list[TaskInfo]:
    return [
        item
        for item in graph
        if item.task.task_id != root_task_id
        and await agent.task_manager.operations_runtime.run(
            agent.task_manager.get_parent_task_id, item.task.task_id
        )
        and not await agent.task_manager.operations_runtime.run(
            agent.task_manager.is_terminal_state, item.state
        )
    ]


async def _signal_graph_subtask_stops(
    agent: Any,
    *,
    root_task_id: str,
    pending_subtasks: list[TaskInfo],
    reason: str,
) -> int:
    sent = 0
    for subtask_info in pending_subtasks:
        parent_task_id = (
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.get_parent_task_id, subtask_info.task.task_id
            )
            or root_task_id
        )
        if await request_subtask_stop(
            agent,
            parent_task_id=parent_task_id,
            subtask_info=subtask_info,
            reason=reason,
        ):
            sent += 1
    return sent


async def _record_graph_stop_history(
    agent: Any,
    *,
    graph: list[TaskInfo],
    reason: str,
    timestamp: str,
    cascade_to_subtasks: bool,
) -> None:
    for item in graph:
        await discard_task_steering_state(
            agent,
            task_id=item.task.task_id,
            reason="stop_control",
        )
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.append_history_entry,
            item.task.task_id,
            reason,
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            timestamp=timestamp,
            details={
                "reason": "stop_control",
                "requested_by": agent.id,
                "cascade_to_subtasks": cascade_to_subtasks,
            },
        )


async def _terminalize_cancelled_graph(
    agent: Any,
    *,
    root_task_id: str,
    graph: list[TaskInfo],
    reason: str,
    timestamp: str,
    defer_root_notification: bool = False,
) -> int:
    cancelled = 0
    for item in sorted(
        graph,
        key=lambda candidate: candidate.task.task_id == root_task_id,
    ):
        is_root = item.task.task_id == root_task_id
        outcome = await run_cancel_task(
            agent,
            item.task.task_id,
            reason,
            timestamp,
            review_objective=False,
            requester_notified=False if (is_root and defer_root_notification) else None,
            post_write_event="cancel_graph_post_write_error",
            custody_moved_event="cancel_graph_custody_moved",
        )
        if outcome.terminalized:
            cancelled += 1
    return cancelled


def _captured_custody_token(task_info: Any) -> Optional[int]:
    raw = getattr(task_info, "custody_token", None)
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return raw
    return None


async def cancel_task_tree_locally(
    agent: Any,
    *,
    task_info: TaskInfo,
    reason: str,
    signal_pending_subtasks: bool,
    canonical_user_id: Optional[str] = None,
    command_id: Optional[str] = None,
    send_response: bool = True,
    durable_cancellation_recorded: Optional[bool] = None,
    defer_requester_notification: Optional[bool] = None,
) -> Dict[str, Any]:
    task_id, cancel_tree = await _execution_graph_for_task(agent, task_info)
    root = next((item for item in cancel_tree if item.task.task_id == task_id), task_info)
    captured_token = _captured_custody_token(root)
    pending_subtasks = await _pending_graph_subtasks(agent, cancel_tree, root_task_id=task_id)
    if durable_cancellation_recorded is None:
        durable_cancellation_recorded = await _record_execution_graph_cancellation(
            agent, root_task_id=task_id, task_ids=[item.task.task_id for item in cancel_tree],
            canonical_user_id=canonical_user_id, command_id=command_id, reason=reason,
            cancelled_at=datetime.now(timezone.utc).isoformat(),
        )
    # Signalling is the caller's choice, independent of who wins local cleanup.
    stop_signals_sent = (
        await _signal_graph_subtask_stops(
            agent, root_task_id=task_id, pending_subtasks=pending_subtasks, reason=reason,
        ) if signal_pending_subtasks else 0
    )
    defer_root = send_response if defer_requester_notification is None else bool(defer_requester_notification)
    # Hold failure_reply_in_flight across the entire cancel -> reply -> mark_notified
    # window so non-spaced or spaced recovery sweeps cannot emit a second reply (C03).
    in_flight_guard = failure_reply_in_flight(agent, task_id) if send_response else nullcontext()
    with in_flight_guard:
        key = (id(agent), task_id)
        lock = _CANCELLATION_LOCKS.setdefault(key, asyncio.Lock())
        async with lock:
            current = await agent.task_manager.operations_runtime.run(agent.task_manager.get_task_info, task_id)
            already_terminal = bool(
                current is not None
                and await agent.task_manager.operations_runtime.run(
                    agent.task_manager.is_terminal_state, current.state
                )
            )
            raced_non_cancelled = bool(
                current is not None
                and already_terminal
                and current.state != ProgressState.CANCELLED
            )
            if current is not None and not already_terminal:
                result = await _cancel_task_tree_once(
                    agent, task_id=task_id, cancel_tree=cancel_tree, root_task_info=current,
                    reason=reason, signal_pending_subtasks=signal_pending_subtasks,
                    durable_cancellation_recorded=durable_cancellation_recorded,
                    defer_root_notification=defer_root,
                )
            else:
                result = {
                    "task_id": task_id, "cancelled_task_count": 0,
                    "durable_cancellation_recorded": bool(durable_cancellation_recorded),
                }
        result.update(
            pending_subtask_count=len(pending_subtasks), stop_signals_sent=stop_signals_sent,
            unconfirmed_worker_count=len(pending_subtasks),
        )
        if send_response and not raced_non_cancelled:
            await send_task_cancel_response(
                agent,
                root.task,
                root.header,
                root.meta,
                reason,
                custody_token=captured_token,
            )
            # Mark requester_notified=True only after send_task_cancel_response succeeds (C31).
            # Confirmed cancelled tasks archive immediately once notified; awaiting_custody tasks
            # stay unarchived until custody.confirmed or timeout (C30).
            remaining_info = await agent.task_manager.operations_runtime.run(
                agent.task_manager.get_task_info, task_id
            )
            if remaining_info is not None and remaining_info.state == ProgressState.CANCELLED:
                await mark_requester_notified_best_effort(
                    agent,
                    agent.task_manager,
                    task_id,
                    finish_archive=not bool(getattr(remaining_info, "awaiting_custody", False)),
                )
    return result


async def _cancel_task_tree_once(
    agent: Any, *, task_id: str, cancel_tree: list[TaskInfo], root_task_info: TaskInfo,
    reason: str, signal_pending_subtasks: bool, durable_cancellation_recorded: bool,
    defer_root_notification: bool = False,
) -> Dict[str, Any]:
    now_ts = datetime.now(timezone.utc).isoformat()
    await _record_graph_stop_history(
        agent,
        graph=cancel_tree,
        reason=reason,
        timestamp=now_ts,
        cascade_to_subtasks=signal_pending_subtasks,
    )

    await agent.finalize_conversation_turn(
        root_task_info,
        task_status=ProgressState.CANCELLED.value,
    )
    cancelled_task_count = await _terminalize_cancelled_graph(
        agent,
        root_task_id=task_id,
        graph=cancel_tree,
        reason=reason,
        timestamp=now_ts,
        defer_root_notification=defer_root_notification,
    )

    return {
        "task_id": task_id,
        "cancelled_task_count": cancelled_task_count,
        "durable_cancellation_recorded": durable_cancellation_recorded,
    }


def consume_handback_interrupt(agent: Any, task_id: str) -> bool:
    """Return True once if this task's turn was interrupted to move the task elsewhere.

    The lease-loss wind-down (custom_agents.lease_loss_wind_down) and the
    release of work another agent took over (custom_agents.custody_loss) record
    the task ids they interrupt on their own state; no other path sets them.
    """
    for owner in (agent.protocol1.lease_loss_wind_down, agent.protocol1.custody_release):
        if owner is not None and task_id in owner.interrupting_task_ids:
            owner.interrupting_task_ids.discard(task_id)
            return True
    return False


async def handle_interrupted_turn(
    agent: Any,
    *,
    task_id: str,
    task_info: TaskInfo,
) -> None:
    """Finish a turn whose child execution was cancelled.

    A user or system stop cancels the whole task tree. A lease-loss handback,
    or the release of work another agent took over, also cancels the turn, but
    the task is moving to another worker, so it must not be cancelled or given
    a cancellation record.
    Callers re-raise first when the owning task itself is being cancelled
    (runtime shutdown).
    """
    if consume_handback_interrupt(agent, task_id):
        agent.logger.info(
            "Turn interrupted because its task is moving to another worker. "
            "event=turn_interrupted_for_handback agent_id=%s task_id=%s",
            agent.id,
            task_id,
        )
        return
    # Keep cleanup here so releasing the execution lane cannot expose an
    # orphaned IN_PROGRESS task. An explicit stop owns only the final reply,
    # including when this handler resumes after its grace period.
    stop_reason = agent.runtime_housekeeping.consume_stop_reason(task_id)
    cancel_reason = stop_reason or "Task cancelled by stop command."
    explicit_stop_owns_reply = agent.runtime_housekeeping.stop_reply_owner_counts.get(task_id, 0) > 0
    if (
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.get_task_info, task_id
        )
        is not None
    ):
        # Hold back requester_notified only when a closing reply will still be sent:
        # either by this handler itself (stop_reason is None) or by an explicit
        # stop_task_execution(send_response=True). A no-reply stop (e.g. cut-off
        # deadline stop_task_execution(send_response=False)) archives immediately so
        # recovery sweeps never emit a duplicate cancelled result (C07).
        await cancel_task_tree_locally(
            agent,
            task_info=task_info,
            reason=cancel_reason,
            signal_pending_subtasks=False,
            send_response=stop_reason is None,
            defer_requester_notification=(stop_reason is None) or explicit_stop_owns_reply,
        )


async def _interrupt_active_execution(
    agent: Any,
    *,
    root_task_id: str,
    graph_task_ids: set[str],
    reason: str,
) -> Optional[TaskWork]:
    """Stop the running turns that belong to the graph; wait, bounded, until they ended.

    Several turns may run at once (``custom_agents.execution_lanes``); only
    those working on the graph's tasks are stopped, found by their own work
    records (``custom_agents.turn_registry.running_turn_works``), never through an
    agent-wide current task. Each turn's commands are asked to stop before
    the turn is cancelled, with no await in between, so the turn cannot act
    on a result first and a tool call that starts afterwards sees the stop.
    The cancelled turn waits for its running commands before it ends
    (turn_tool_stop), so when this returns they have ended or the wait was
    logged. ``reason`` is a short code (turn_tool_stop) for the logs. Returns
    the work of the first stopped turn, or None when none was running.
    """

    works = [
        work
        for work in running_turn_works(agent)
        if work.task_id in graph_task_ids and work.turn_owner is not None and not work.turn_owner.done()
    ]
    if not works:
        return None
    _request_tool_stops(agent, works, reason)
    for work in works:
        assert work.turn_owner is not None
        work.turn_owner.cancel()
    await _wait_for_stopped_turns(agent, works, root_task_id=root_task_id, reason=reason)
    return works[0]


def _request_tool_stops(agent: Any, works: list[TaskWork], reason: str) -> None:
    """Ask each stopped turn's commands to stop, before its turn is cancelled."""

    for work in works:
        if work.tool_stop is not None:
            work.tool_stop.request(reason)
            continue
        agent.logger.warning(
            "The running turn has no ToolStop, so its commands cannot be stopped with it. "
            "event=active_turn_without_tool_stop agent_id=%s task_id=%s reason=%s",
            agent.id,
            work.task_id,
            reason,
        )


async def _wait_for_stopped_turns(agent: Any, works: list[TaskWork], *, root_task_id: str, reason: str) -> None:
    """Wait, bounded, for cancelled turns to end; a stop cancelled at shutdown still ends them."""

    owners = [work.turn_owner for work in works if work.turn_owner is not None]
    try:
        await asyncio.wait_for(
            asyncio.shield(asyncio.gather(*owners, return_exceptions=True)),
            timeout=ACTIVE_STOP_GRACE_SECONDS,
        )
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            # This stop was itself cancelled (shutdown); the turns still end.
            raise
    except asyncio.TimeoutError:
        agent.logger.warning(
            "A stopped turn did not finish within the grace period; continuing without it. "
            "event=active_turn_stop_timeout agent_id=%s task_id=%s reason=%s grace_seconds=%s "
            "running_tool_calls=%s",
            agent.id,
            root_task_id,
            reason,
            ACTIVE_STOP_GRACE_SECONDS,
            sum(len(work.tool_stop.running()) for work in works if work.tool_stop is not None),
        )


async def stop_task_execution(
    agent: Any,
    *,
    task_info: TaskInfo,
    reason: str,
    cascade_to_subtasks: bool,
    canonical_user_id: Optional[str] = None,
    command_id: Optional[str] = None,
    send_response: bool = True,
) -> Dict[str, Any]:
    requested_task_id = task_info.task.task_id
    task_id = (
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.runtime_operations_coordinator.resolve_root_task_id, requested_task_id
        )
        or requested_task_id
    )
    # Retain the root's routing even if the interrupted handler archives it
    # before this stop resumes. A command may have named one of its subtasks.
    root_task_info = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_task_info, task_id
    ) or task_info
    graph_task_ids = {
        item.task.task_id
        for item in await agent.task_manager.operations_runtime.run(
            agent.task_manager.get_execution_graph_task_infos, task_id
        )
    }
    graph_task_ids.add(task_id)
    cancelled_at = datetime.now(timezone.utc).isoformat()
    durable_cancellation_recorded = await _record_execution_graph_cancellation(
        agent,
        root_task_id=task_id,
        task_ids=sorted(graph_task_ids),
        canonical_user_id=canonical_user_id,
        command_id=command_id,
        reason=reason,
        cancelled_at=cancelled_at,
    )
    for graph_task_id in graph_task_ids:
        agent.runtime_housekeeping.stop_reasons_by_task_id[graph_task_id] = reason
    if send_response:
        for graph_task_id in graph_task_ids:
            agent.runtime_housekeeping.stop_reply_owner_counts[graph_task_id] = (
                agent.runtime_housekeeping.stop_reply_owner_counts.get(graph_task_id, 0) + 1
            )
    # Hold failure_reply_in_flight across interrupt + local cancellation + reply so a
    # non-spaced sweep cannot race between handle_interrupted_turn and stop_task_execution (C03).
    in_flight_guard = failure_reply_in_flight(agent, task_id) if send_response else nullcontext()
    try:
        with in_flight_guard:
            stopped = await _interrupt_active_execution(
                agent,
                root_task_id=task_id,
                graph_task_ids=graph_task_ids,
                reason=TASK_STOPPED_REASON,
            )
            # Every stopped request gets one final reply, which ends it for its
            # requester (the gateway frees the thread only then). This stop owns
            # the reply; handle_interrupted_turn may clean up but suppresses its own
            # reply for this explicit stop, even when cleanup exceeds the grace.
            if stopped is not None:
                active_task = stopped.turn_owner
                assert active_task is not None
                current_task_info = await agent.task_manager.operations_runtime.run(
                    agent.task_manager.get_task_info, task_id
                ) or await agent.task_manager.operations_runtime.run(
                    agent.task_manager.get_task_info, stopped.task_id
                )
                if current_task_info is None:
                    if send_response:
                        await send_task_cancel_response(
                            agent,
                            root_task_info.task,
                            root_task_info.header,
                            root_task_info.meta,
                            reason,
                            custody_token=_captured_custody_token(root_task_info),
                        )
                    return {
                        "task_id": task_id,
                        "cancelled_task_count": 1,
                        "pending_subtask_count": 0,
                        "stop_signals_sent": 0,
                        "active_execution_cancelled": True,
                        "durable_cancellation_recorded": (durable_cancellation_recorded),
                    }

                result = await cancel_task_tree_locally(
                    agent,
                    task_info=current_task_info,
                    reason=reason,
                    signal_pending_subtasks=cascade_to_subtasks,
                    canonical_user_id=canonical_user_id,
                    command_id=command_id,
                    send_response=send_response,
                    durable_cancellation_recorded=durable_cancellation_recorded,
                )
                result["active_execution_cancelled"] = (
                    active_task.cancelled() or not active_task.done()
                )
                return result
            result = await cancel_task_tree_locally(
                agent,
                task_info=root_task_info,
                reason=reason,
                signal_pending_subtasks=cascade_to_subtasks,
                canonical_user_id=canonical_user_id,
                command_id=command_id,
                send_response=send_response,
                durable_cancellation_recorded=durable_cancellation_recorded,
            )
            result["active_execution_cancelled"] = False
            return result
    finally:
        if send_response:
            for graph_task_id in graph_task_ids:
                remaining = agent.runtime_housekeeping.stop_reply_owner_counts.get(graph_task_id, 0) - 1
                if remaining > 0:
                    agent.runtime_housekeeping.stop_reply_owner_counts[graph_task_id] = remaining
                else:
                    agent.runtime_housekeeping.stop_reply_owner_counts.pop(graph_task_id, None)


def register_protocol1_stop_executor_hook() -> None:
    """Register ``stop_task_execution`` for protocol 1 ``task.stop`` handling without a module cycle (C36, C45)."""

    from custom_agents.protocol1_control_work import register_task_stop_executor

    register_task_stop_executor(stop_task_execution)
