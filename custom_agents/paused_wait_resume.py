"""Shared pause/resume helpers for waits that trusted code ends in this process.

Both ``set_up_tools`` runs (``custom_agents.tool_setup_run_runtime``) and timed
waits (``custom_agents.timed_wait_runtime``) pause a turn with a local Strands
interrupt and save one record in ``TaskRuntimeState.human_interaction_blockers``.
When the wait ends, the task resumes in one of two ways:

- **Live paused turn** (``hand_answer_to_paused_turn``): mark the wait record
  as holding an answer first, place the ``TaskSteering`` answer in
  ``_pending_interrupt_responses``, and wake the pending-work drain. The
  resumed turn removes the record just before it runs
  (``task_steering_runtime``).
- **No live turn** (``resume_from_note``): after a restart, a dropped turn, or
  takeover, strip any held-answer mark if present, then atomically save the
  durable resume directive, remove the wait record, append wait and state-change
  history, move the task to ``ACCEPTED``, and enqueue it at the front in one
  persisted write (``task_state_transitions.resume_wait_from_note``), waking the
  drain on success. A failed write rolls back completely so recovery tries again
  without duplicating notes or stranding the task.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any

from custom_agents.custody_loss import custody_moved
from custom_agents.pending_work_runtime import schedule_pending_work
from custom_agents.task_human_interaction_blockers import (
    clear_human_interaction_blocker,
    get_human_interaction_blocker,
    mark_answer_held,
    remove_answer_mark,
)
from custom_agents.task_state_transitions import resume_wait_from_note
from custom_agents.task_terminalization_runtime import (
    _send_recovered_error_response,
    failure_reply_in_flight,
    is_terminal_requester_notified,
    is_terminal_turn_finalized,
    mark_requester_notified_best_effort,
    mark_turn_finalized_best_effort,
    run_fail_task,
)
from custom_messages.contracts.task_v1 import TaskSteering
from custom_messages.enums import ProgressState, TaskHistoryImportance, TaskHistoryType
from storage.runtime_custody import RuntimeCustodyLost

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WaitLogSpec:
    """Logging names for one kind of locally-ended wait (setup run or timed wait)."""

    label: str
    dropped_event: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def append_wait_history(agent: Any, task_id: str, text: str, details: dict[str, Any]) -> None:
    """Append a high-importance wait lifecycle entry to the task's history on the operations lane."""

    await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_history_entry,
        task_id,
        text,
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details=details,
    )


def paused_turn_waits(agent: Any, task_id: str, interrupt_id: str | None) -> bool:
    """The task's paused turn is still in memory and waits on ``interrupt_id``."""

    if not interrupt_id:
        return False
    session = agent.turn_execution.interrupted_turn_sessions.get(task_id)
    return session is not None and any(item.interrupt_id == interrupt_id for item in session.interrupts)


def drop_paused_turn(
    agent: Any,
    task_id: str,
    interrupt_id: str | None,
    *,
    why: str,
    log: WaitLogSpec,
) -> bool:
    """Forget the task's paused turn when it waits on ``interrupt_id`` but can never take its answer (logged).

    Its Strands agent is not reused (``replace_before_next_turn``); the task's
    next turn starts afresh from its note. Left in place, a later answer
    would be handed to it again.
    """

    if not interrupt_id:
        return False
    sessions = agent.turn_execution.interrupted_turn_sessions
    session = sessions.get(task_id)
    if session is None or not any(item.interrupt_id == interrupt_id for item in session.interrupts):
        return False
    sessions.pop(task_id, None)
    session.strands.replace_before_next_turn = True
    logger.warning(
        "Dropped a paused turn that cannot take its %s answer. event=%s task_id=%s interrupt_id=%s why=%s",
        log.label,
        log.dropped_event,
        task_id,
        interrupt_id,
        why,
    )
    return True


def _steering_interrupt_id(steering: TaskSteering) -> str | None:
    """Extract the first non-empty interrupt id carried by ``steering``."""

    for item in steering.interrupt_responses or ():
        interrupt_id = str(item.get("interrupt_id") or "").strip()
        if interrupt_id:
            return interrupt_id
    return None


async def hand_answer_to_paused_turn(
    agent: Any,
    *,
    task_id: str,
    kind: str,
    wait_id: str,
    steering: TaskSteering,
    interrupt_id: str | None = None,
    replace_pending: bool = True,
    at: str | None = None,
) -> bool:
    """Mark the record, then hand ``steering`` to the paused turn; it runs when the task's lane is free.

    The mark is saved before the answer exists in memory, so the answer is
    never held without its record; the resumed turn removes the record
    (``task_steering_runtime``). After saving the mark, re-checks that the
    paused turn is still waiting (so a concurrent stop or turn drop never
    leaves an orphan answer) and, when ``replace_pending`` is False, that no
    other answer arrived meanwhile; otherwise removes the mark and returns
    False.
    """

    if not replace_pending and task_id in agent.turn_execution.pending_interrupt_responses:
        return False
    manager = agent.task_manager
    marked = await manager.operations_runtime.run(
        partial(mark_answer_held, manager),
        task_id,
        kind,
        wait_id,
        holder_id=str(agent.id),
        at=at or utc_now_iso(),
    )
    if not marked:
        return False
    target_interrupt_id = interrupt_id or _steering_interrupt_id(steering)
    turn_still_waits = (
        paused_turn_waits(agent, task_id, target_interrupt_id)
        if target_interrupt_id
        else task_id in agent.turn_execution.interrupted_turn_sessions
    )
    if not turn_still_waits or (not replace_pending and task_id in agent.turn_execution.pending_interrupt_responses):
        await manager.operations_runtime.run(partial(remove_answer_mark, manager), task_id, kind, wait_id)
        return False
    agent.turn_execution.pending_interrupt_responses[task_id] = steering
    schedule_pending_work(agent)
    return True


async def resume_from_note(
    agent: Any,
    *,
    task_id: str,
    kind: str,
    wait_id: str,
    note: str,
    history: str,
    history_details: dict[str, Any],
    wake: bool = True,
    at: str | None = None,
) -> bool:
    """Queue the task at the front with a note its next turn reads; True when this call removed the record.

    The caller holds the wait's lock. No paused turn waits on this wait here, so
    if the record still carries a held-answer mark it is stripped first (a zero-write
    no-op when already unmarked) so a failed resume never leaves the task looking
    as if its answer were held. Then ``resume_wait_from_note`` commits the note,
    blocker removal, history entries, ``ACCEPTED`` transition, and front-of-queue
    enqueue in a single persisted write, rolling back cleanly on failure.
    """

    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    record = await run_ops(partial(remove_answer_mark, manager), task_id, kind, wait_id)
    if record is None:
        return False  # read under the lock; only the task ending removes it meanwhile
    resumed = bool(
        await run_ops(
            partial(resume_wait_from_note, manager),
            task_id,
            kind=kind,
            wait_id=wait_id,
            note=note,
            history=history,
            history_details=history_details,
            timestamp=at or utc_now_iso(),
            front=True,
        )
    )
    if resumed and wake:
        schedule_pending_work(agent)
    return resumed


def _drop_any_paused_turn(agent: Any, task_id: str) -> None:
    sessions = agent.turn_execution.interrupted_turn_sessions
    if isinstance(sessions, dict):
        session = sessions.pop(task_id, None)
        if session is not None and getattr(session, "strands", None) is not None:
            session.strands.replace_before_next_turn = True
    pending = agent.turn_execution.pending_interrupt_responses
    if isinstance(pending, dict):
        pending.pop(task_id, None)


async def _withdraw_requests_and_end_grants(agent: Any, task_info: Any, *, task_id: str, message: str) -> None:
    """Withdraw waiting requests of ``task_id`` (including earlier pre-upgrade agent ids) and end task grants."""

    agent_type = str(getattr(agent, "named_agent_type", "") or "").strip()
    if not agent_type:
        return
    from custom_agents.access_runtime import request_id_of, withdraw_waiting_requests_for_agent_type

    requests = await asyncio.to_thread(
        withdraw_waiting_requests_for_agent_type,
        agent,
        task_id,
        why=message,
        agent_type=agent_type,
    )
    if requests is None or getattr(getattr(task_info, "task", None), "parent_task_id", None):
        return
    req_id = request_id_of(getattr(task_info, "meta", None))
    if not req_id:
        return
    try:
        await asyncio.to_thread(requests.service.end_task_grants, [req_id])
    except Exception as exc:  # noqa: BLE001 - task is already FAILED
        logger.warning(
            "Task failed for unreadable wait record, but ending task grants raised. "
            "event=unreadable_wait_end_task_grants_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            getattr(agent, "id", "-"),
            type(exc).__name__,
        )


async def _clear_unreadable_wait_blocker(
    agent: Any,
    manager: Any,
    task_id: str,
    *,
    context: str,
    swallow_other_errors: bool = False,
) -> bool:
    """Clear an unreadable wait blocker on the operations lane with explicit custody-loss handling.

    Returns ``False`` when custody moved to another agent (logging
    ``event=unreadable_wait_custody_moved``) so callers abort any remaining
    withdrawal, turn finalization, or requester notification. Re-raises
    non-custody-move ``RuntimeCustodyLost``. When ``swallow_other_errors`` is
    True, logs ordinary errors and returns ``True`` so already-FAILED
    notification still proceeds.
    """

    try:
        await manager.operations_runtime.run(partial(clear_human_interaction_blocker, manager), task_id)
    except RuntimeCustodyLost as exc:
        if custody_moved(agent, task_id, exc):
            logger.warning(
                "Another agent took over a task while clearing an unreadable wait blocker (%s). "
                "event=unreadable_wait_custody_moved task_id=%s agent_id=%s",
                context,
                task_id,
                getattr(agent, "id", "-"),
            )
            return False
        raise
    except Exception as exc:  # noqa: BLE001 - best-effort on already-FAILED cleanup
        if not swallow_other_errors:
            raise
        logger.warning(
            "Task failed for unreadable wait record, but clearing its wait blocker raised. "
            "event=unreadable_wait_clear_blocker_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            getattr(agent, "id", "-"),
            type(exc).__name__,
        )
    return True


async def _cleanup_failed_unreadable_wait(
    agent: Any,
    manager: Any,
    task_info: Any,
    *,
    task_id: str,
    message: str,
    defer_archive: bool,
    already_finalized: bool = False,
    already_notified: bool = False,
) -> bool:
    """Clear any remaining unreadable wait blocker, drop paused turn, and notify context/requester once.

    Returns ``False`` if custody moved while clearing the wait blocker (aborting
    withdrawal, finalization, and requester notification); ``True`` otherwise.
    Callers on the already-``FAILED`` path must read ``already_finalized`` and
    ``already_notified`` BEFORE any ``finish_task_terminalization``/archive pass
    can delete the ``TaskTerminalizationRecord`` (C20).
    """

    if not await _clear_unreadable_wait_blocker(
        agent,
        manager,
        task_id,
        context="failed_cleanup",
        swallow_other_errors=True,
    ):
        return False
    _drop_any_paused_turn(agent, task_id)

    await _withdraw_requests_and_end_grants(agent, task_info, task_id=task_id, message=message)

    finalize_turn = getattr(agent, "finalize_conversation_turn", None)
    notify = getattr(agent, "notify_context_after_turn", None)
    finalized_ok = False
    if not already_finalized and callable(finalize_turn):
        try:
            await finalize_turn(task_info, task_status=ProgressState.FAILED.value)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - task is already FAILED
            logger.warning(
                "Task failed for unreadable wait record, but finalizing the conversation turn raised. "
                "event=unreadable_wait_finalize_turn_failed task_id=%s agent_id=%s error_type=%s",
                task_id,
                getattr(agent, "id", "-"),
                type(exc).__name__,
            )
        else:
            finalized_ok = True
    elif not already_finalized and callable(notify):
        try:
            await notify(task_info=task_info, task_status=ProgressState.FAILED.value)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - task is already FAILED
            logger.warning(
                "Task failed for unreadable wait record, but notifying context raised. "
                "event=unreadable_wait_notify_context_failed task_id=%s agent_id=%s error_type=%s",
                task_id,
                getattr(agent, "id", "-"),
                type(exc).__name__,
            )
        else:
            finalized_ok = True
    if finalized_ok:
        await mark_turn_finalized_best_effort(
            agent,
            manager,
            task_id,
            custody_moved_event="unreadable_wait_custody_moved",
        )

    send_error = getattr(agent, "_send_task_error_response", None)
    if callable(send_error) and not already_notified:
        try:
            await _send_recovered_error_response(send_error, task_info, message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - task is already FAILED; terminalization sweep will retry
            logger.warning(
                "Task failed for unreadable wait record, but sending the error response raised. "
                "event=unreadable_wait_error_response_failed task_id=%s agent_id=%s error_type=%s",
                task_id,
                getattr(agent, "id", "-"),
                type(exc).__name__,
            )
        else:
            if defer_archive:
                await mark_requester_notified_best_effort(
                    agent,
                    manager,
                    task_id,
                    finish_archive=True,
                    post_write_event="unreadable_wait_archive_after_notify_failed",
                    custody_moved_event="unreadable_wait_custody_moved",
                )
    return True


async def fail_unreadable_wait_task(
    agent: Any,
    *,
    task_id: str,
    message: str,
    log_event: str,
    log_fields: Mapping[str, Any] | None = None,
    expected_blocker: Callable[[Mapping[str, Any] | None], bool] | None = None,
) -> bool:
    """Fail a task waiting on a permanently unreadable wait record through Protocol 1 ``run_fail_task``.

    Calls ``run_fail_task`` before clearing the wait blocker so an ordinary
    database error leaves the blocker intact and retries on the next pass, and
    custody loss (``RuntimeCustodyLost``) returns ``False`` without clearing
    the blocker or notifying the requester. When a task was already persisted
    as ``FAILED`` before its unreadable blocker was cleared or its requester
    was notified, completes cleanup and notification idempotently.
    """

    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    task_info = await run_ops(manager.get_task_info, task_id)
    blocker = await run_ops(partial(get_human_interaction_blocker, manager), task_id)
    blocker_matches = blocker is not None and (expected_blocker is None or expected_blocker(blocker))
    if task_info is None:
        if blocker_matches:
            await _clear_unreadable_wait_blocker(agent, manager, task_id, context="orphaned")
        return False

    defer_archive = callable(getattr(agent, "_send_task_error_response", None))
    if await run_ops(manager.is_terminal_state, task_info.state):
        if not blocker_matches:
            return False
        if task_info.state != ProgressState.FAILED:
            await _clear_unreadable_wait_blocker(agent, manager, task_id, context="terminal_non_failed")
            return False
        # Read turn_finalized and requester_notified BEFORE any finish/archive pass
        # can delete the TaskTerminalizationRecord (C20), and hold failure_reply_in_flight
        # across the finish/finalize/notify sequence so the periodic sweep does not race.
        with failure_reply_in_flight(agent, task_id):
            already_finalized = bool(await run_ops(partial(is_terminal_turn_finalized, manager), task_id))
            already_notified = bool(await run_ops(partial(is_terminal_requester_notified, manager), task_id))
            finish_fn = getattr(manager, "finish_task_terminalization", None)
            if callable(finish_fn):
                try:
                    await run_ops(
                        partial(
                            finish_fn,
                            task_id,
                            reason=message,
                            timestamp=utc_now_iso(),
                            spaced_pass=False,
                            defer_archive_until_notified=defer_archive,
                        )
                    )
                except RuntimeCustodyLost as exc:
                    if custody_moved(agent, task_id, exc):
                        logger.warning(
                            "Another agent took over a FAILED unreadable-wait task before cleanup. "
                            "event=unreadable_wait_custody_moved task_id=%s agent_id=%s",
                            task_id,
                            getattr(agent, "id", "-"),
                        )
                        return False
                    raise
                except Exception as exc:  # noqa: BLE001 - task is already FAILED; continue cleanup and notification
                    logger.warning(
                        "Could not finish terminalization for an unarchived FAILED unreadable-wait task. "
                        "event=unreadable_wait_finish_terminalization_failed task_id=%s agent_id=%s error_type=%s",
                        task_id,
                        getattr(agent, "id", "-"),
                        type(exc).__name__,
                    )
            if not await _cleanup_failed_unreadable_wait(
                agent,
                manager,
                task_info,
                task_id=task_id,
                message=message,
                defer_archive=defer_archive,
                already_finalized=already_finalized,
                already_notified=already_notified,
            ):
                return False
        extra = " ".join(f"{key}={value}" for key, value in (log_fields or {}).items())
        logger.warning(
            "Completed failure cleanup for unreadable wait task already saved as FAILED. "
            "event=%s task_id=%s agent_id=%s%s",
            log_event,
            task_id,
            getattr(agent, "id", "-"),
            f" {extra}" if extra else "",
        )
        return True

    if not blocker_matches or await run_ops(manager.is_executing_state, task_info.state):
        return False

    now_iso = utc_now_iso()
    with failure_reply_in_flight(agent, task_id):
        outcome = await run_fail_task(
            agent,
            task_id,
            message,
            now_iso,
            post_write_event="unreadable_wait_fail_post_write_error",
            custody_moved_event="unreadable_wait_custody_moved",
            defer_archive_until_notified=defer_archive,
        )
        if not outcome.terminalized:
            return False

        if not await _cleanup_failed_unreadable_wait(
            agent,
            manager,
            task_info,
            task_id=task_id,
            message=message,
            defer_archive=defer_archive,
        ):
            return False
    extra = " ".join(f"{key}={value}" for key, value in (log_fields or {}).items())
    logger.warning(
        "Failed task waiting on an unreadable wait record. event=%s task_id=%s agent_id=%s%s",
        log_event,
        task_id,
        getattr(agent, "id", "-"),
        f" {extra}" if extra else "",
    )
    return True


__all__ = [
    "WaitLogSpec",
    "append_wait_history",
    "drop_paused_turn",
    "fail_unreadable_wait_task",
    "hand_answer_to_paused_turn",
    "paused_turn_waits",
    "resume_from_note",
    "utc_now_iso",
]
