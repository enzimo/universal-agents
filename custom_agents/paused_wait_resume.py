"""Shared single-path durable-wait resume helpers.

Every waiting tool (access requests, staged changes, access workflows,
access proposals, ``set_up_tools`` runs, and ``wait`` / ``long_wait`` timers)
persists one record in ``TaskRuntimeState.human_interaction_blockers`` and
ends its turn cleanly. When the wait finishes, ``resume_from_note`` atomically
saves the durable resume directive, removes the wait record, appends wait and
state-change history, moves the task to ``ACCEPTED``, and enqueues it at the
front in one persisted write (``task_state_transitions.resume_wait_from_note``),
waking the pending-work drain on success. A failed write rolls back completely
so recovery tries again without duplicating notes or stranding the task.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from functools import partial
from typing import Any

from custom_agents.custody_loss import custody_moved
from custom_agents.pending_work_runtime import schedule_pending_work
from custom_agents.provider_error_runtime import iter_exception_chain
from custom_agents.task_human_interaction_blockers import (
    clear_human_interaction_blocker,
    get_human_interaction_blocker,
)
from custom_agents.task_state_transitions import resume_wait_from_note
from custom_messages.enums import ProgressState, TaskHistoryImportance, TaskHistoryType
from storage.runtime_custody import CustodyStore, RuntimeCustodyLost

logger = logging.getLogger(__name__)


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


async def resume_from_note(
    agent: Any,
    *,
    task_id: str,
    kind: str,
    wait_id: str,
    note: str,
    history: str,
    history_details: dict[str, Any],
    entry_type: TaskHistoryType = TaskHistoryType.QUERY_EVENT,
    wake: bool = True,
    at: str | None = None,
) -> bool:
    """Atomically clear the wait record, append note/history, set ACCEPTED, and enqueue at front.

    True only when this call cleared the record and persisted the transition.
    All mutations commit in a single ``_persist_runtime_state()`` write via
    ``task_state_transitions.resume_wait_from_note`` so a failure or custody
    loss leaves the wait record intact for retry without duplicating notes or
    history.
    """

    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    resumed = await run_ops(
        partial(
            resume_wait_from_note,
            manager,
            task_id,
            kind=kind,
            wait_id=wait_id,
            note=note,
            history=history,
            history_details=history_details,
            timestamp=at or utc_now_iso(),
            front=True,
            entry_type=entry_type,
        )
    )
    if not resumed:
        return False
    if wake:
        schedule_pending_work(agent)
    return True


def saved_as_failed(manager: Any, task_id: str) -> bool:
    """Whether this agent's own records show ``task_id`` FAILED (in memory, or archived once it left memory)."""

    task_info = manager.get_task_info(task_id)
    if task_info is not None:
        return bool(task_info.state == ProgressState.FAILED)
    archived = manager.get_task_from_db(task_id)
    return archived is not None and archived.get("status") == ProgressState.FAILED


def _is_task_runtime_custody_lost(error: BaseException) -> bool:
    return any(
        isinstance(cause, RuntimeCustodyLost) and cause.store is CustodyStore.TASK_RUNTIME
        for cause in iter_exception_chain(error)
    )


async def failed_despite_error(
    agent: Any,
    manager: Any,
    task_id: str,
    error: Exception,
    *,
    post_write_event: str,
    custody_moved_event: str,
) -> bool:
    """Decide whether a ``fail_task`` that raised still failed the task; re-raise when it did not."""

    run_ops = manager.operations_runtime.run
    if await run_ops(partial(saved_as_failed, manager), task_id):
        logger.warning(
            "Waiting task moved to FAILED, but a post-transition write failed; "
            "continuing cleanup and requester notification. "
            "event=%s task_id=%s agent_id=%s error_type=%s",
            post_write_event,
            task_id,
            getattr(agent, "id", "-"),
            type(error).__name__,
            exc_info=True,
        )
        return True
    if custody_moved(agent, task_id, error) or _is_task_runtime_custody_lost(error):
        logger.warning(
            "Another agent took over a waiting task this agent tried to fail; "
            "leaving it to that agent without answering. "
            "event=%s task_id=%s agent_id=%s error_type=%s",
            custody_moved_event,
            task_id,
            getattr(agent, "id", "-"),
            type(error).__name__,
        )
        return False
    raise error


def _withdraw_waiting_requests_for_agent_type(agent: Any, task_id: str, *, why: str) -> None:
    """Withdraw still-waiting access requests of ``task_id`` for this agent type, including prior agent ids.

    The task-ended callback inside ``fail_task`` withdraws only requests whose
    ``requester_agent_id`` matches the current ``agent.id``. After an upgrade
    restart the agent has a new id, so waiting requests created by the previous
    process would linger in the Inbox unless withdrawn by ``agent_type`` here.
    """

    team_id = str(getattr(agent, "team_id", "") or "").strip()
    agent_type = str(getattr(agent, "named_agent_type", "") or "").strip()
    storage = getattr(getattr(agent, "task_manager", None), "storage_settings", None)
    if not team_id or not agent_type or storage is None:
        return

    from access_control.decisions import HandDownRefused
    from custom_agents.access_runtime import AuthorizationOff, runtime_requests

    try:
        requests = runtime_requests(agent)
        waiting = requests.service.store.waiting_for_task(team_id, task_id, agent_type=agent_type)
    except AuthorizationOff:
        return
    except Exception as exc:  # noqa: BLE001 - task is already FAILED; log without undoing task end
        logger.warning(
            "Task failed for unreadable wait record, but looking up waiting access requests raised. "
            "event=unreadable_wait_withdraw_requests_lookup_failed task_id=%s agent_id=%s "
            "agent_type=%s error_type=%s",
            task_id,
            getattr(agent, "id", "-"),
            agent_type,
            type(exc).__name__,
        )
        return

    for request in waiting:
        try:
            requests.withdraw(request.request_id, why=why)
        except HandDownRefused:
            continue  # decided meanwhile
        except Exception as exc:  # noqa: BLE001 - task is already FAILED; log without undoing task end
            logger.warning(
                "Task failed for unreadable wait record, but withdrawing a waiting access request raised. "
                "event=unreadable_wait_withdraw_request_failed task_id=%s agent_id=%s "
                "request_id=%s error_type=%s",
                task_id,
                getattr(agent, "id", "-"),
                request.request_id,
                type(exc).__name__,
            )


async def _cleanup_failed_unreadable_wait(agent: Any, task_info: Any, *, task_id: str, message: str, log_event: str) -> None:
    """Best-effort post-failure cleanup and requester notification after ``fail_task`` succeeded."""

    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    try:
        await run_ops(partial(clear_human_interaction_blocker, manager), task_id)
    except Exception as exc:  # noqa: BLE001 - task is already FAILED
        logger.warning(
            "Task failed for unreadable wait record, but clearing its blocker raised. "
            "event=unreadable_wait_clear_blocker_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            getattr(agent, "id", "-"),
            type(exc).__name__,
        )

    try:
        from custom_agents.task_steering_runtime import discard_task_steering_state

        await discard_task_steering_state(agent, task_id=task_id, reason=log_event)
    except Exception as exc:  # noqa: BLE001 - task is already FAILED
        logger.warning(
            "Task failed for unreadable wait record, but discarding steering state raised. "
            "event=unreadable_wait_discard_steering_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            getattr(agent, "id", "-"),
            type(exc).__name__,
        )

    await asyncio.to_thread(_withdraw_waiting_requests_for_agent_type, agent, task_id, why=message)

    if getattr(agent, "_conversation_store", None) is not None:
        try:
            from custom_agents.conversation_runtime import finalize_conversation_turn
            from custom_agents.strands_parts import task_strands_messages

            await finalize_conversation_turn(
                conversation_store=agent._conversation_store,
                conversation_compactor=getattr(agent, "_conversation_compactor", None),
                conversation_artifact_offloader=getattr(agent, "_conversation_artifact_offloader", None),
                strands_messages=task_strands_messages(task_id),
                task_manager=manager,
                task_info=task_info,
                task_status=ProgressState.FAILED.value,
                logger=getattr(agent, "_logger", logger),
                agent_id=getattr(agent, "id", ""),
                team_id=getattr(agent, "team_id", ""),
                named_agent_type=getattr(agent, "named_agent_type", ""),
                summary_generator=getattr(agent, "_conversation_summary_generator", None),
            )
        except Exception as exc:  # noqa: BLE001 - task is already FAILED
            logger.warning(
                "Task failed for unreadable wait record, but finalizing its conversation turn raised. "
                "event=unreadable_wait_finalize_conversation_failed task_id=%s agent_id=%s error_type=%s",
                task_id,
                getattr(agent, "id", "-"),
                type(exc).__name__,
            )

    notify = getattr(agent, "_notify_context_after_turn", None)
    if callable(notify):
        try:
            await notify(task_info=task_info, task_status=ProgressState.FAILED.value)
        except Exception as exc:  # noqa: BLE001 - task is already FAILED
            logger.warning(
                "Task failed for unreadable wait record, but notifying context raised. "
                "event=unreadable_wait_notify_context_failed task_id=%s agent_id=%s error_type=%s",
                task_id,
                getattr(agent, "id", "-"),
                type(exc).__name__,
            )

    send_error = getattr(agent, "_send_task_error_response", None)
    if callable(send_error):
        try:
            await send_error(task_info.task, task_info.header, task_info.meta, message)
        except Exception as exc:  # noqa: BLE001 - task is already FAILED
            logger.warning(
                "Task failed for unreadable wait record, but sending the error response raised. "
                "event=unreadable_wait_error_response_failed task_id=%s agent_id=%s error_type=%s",
                task_id,
                getattr(agent, "id", "-"),
                type(exc).__name__,
            )


async def fail_unreadable_wait_task(
    agent: Any,
    *,
    task_id: str,
    message: str,
    log_event: str,
    log_fields: Mapping[str, Any] | None = None,
    expected_blocker: Callable[[Mapping[str, Any] | None], bool] | None = None,
) -> bool:
    """Fail a task waiting on a permanently unreadable wait record through the normal failure path.

    Calls ``manager.fail_task`` before clearing any remaining blocker so an
    ordinary database error leaves the blocker intact and retries on the next
    pass. When ``fail_task`` raises after the ``FAILED`` state was already
    saved, ``failed_despite_error`` continues cleanup and requester notification
    so the task never ends silently. When another agent already took custody
    (``RuntimeCustodyLost`` on ``TASK_RUNTIME``), returns ``False`` without
    notifying the requester.
    """

    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    task_info = await run_ops(manager.get_task_info, task_id)
    blocker = await run_ops(partial(get_human_interaction_blocker, manager), task_id)
    if task_info is None or await run_ops(manager.is_terminal_state, task_info.state):
        if blocker is not None and (expected_blocker is None or expected_blocker(blocker)):
            await run_ops(partial(clear_human_interaction_blocker, manager), task_id)
        return False
    if expected_blocker is not None and not expected_blocker(blocker):
        return False
    if await run_ops(manager.is_executing_state, task_info.state):
        return False

    now_iso = utc_now_iso()
    try:
        failed = bool(await run_ops(manager.fail_task, task_id, message, now_iso))
    except Exception as exc:
        failed = await failed_despite_error(
            agent,
            manager,
            task_id,
            exc,
            post_write_event="unreadable_wait_fail_post_write_error",
            custody_moved_event="unreadable_wait_custody_moved",
        )
    if not failed:
        return False

    await _cleanup_failed_unreadable_wait(agent, task_info, task_id=task_id, message=message, log_event=log_event)
    extra = " ".join(f"{key}={value}" for key, value in (log_fields or {}).items())
    suffix = f" {extra}" if extra else ""
    logger.warning(
        "Failed task waiting on an unreadable wait record. event=%s task_id=%s agent_id=%s%s",
        log_event,
        task_id,
        getattr(agent, "id", "-"),
        suffix,
    )
    return True


__all__ = [
    "append_wait_history",
    "fail_unreadable_wait_task",
    "failed_despite_error",
    "resume_from_note",
    "saved_as_failed",
    "schedule_pending_work",
    "utc_now_iso",
]
