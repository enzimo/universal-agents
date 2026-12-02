"""Single durable pause boundary for waiting tools (no in-process Strands interrupts).

When a waiting tool (``wait``, ``long_wait``, ``request_access``, ``apply_change``,
``request_access_workflow_approvals``, ``propose_access_change``, or
``mcp_connections(action="propose")``) needs the task to wait, it records a
``DurableWaitRequest`` on ``TaskWork`` and returns normally.
``ChangesFirstToolExecutor`` skips later calls in the same step and
``DurableWaitStopHook`` ends the Strands loop cleanly via
``AfterToolsEvent.end_turn``.

``LLMTurnExecutor._complete_turn`` then calls ``pause_for_durable_wait`` here:

1. Stage the durable blocker (and for timed waits, the atomic budget charge)
   BEFORE ``ProgressState.WAITING`` is persisted, so a crash right after
   ``WAITING`` never leaves a waiting task without its blocker.
2. Save ``ProgressState.WAITING`` and flush SQLite durability
   (``make_pause_durable``).
3. Run post-``WAITING`` checks:
   - ``timed_wait``: wake the scheduler loop and resume immediately if the
     timer is already due. If an earlier wait record already exists on the
     task (``defer``), keep the earlier record intact, return the task to
     ``ProgressState.WAITING`` on it, flush, and run its post-``WAITING`` check.
   - ``access_request``: check whether every waited request was already decided
     in the window before ``WAITING`` became durable and resume immediately.

Invariant: ``pause_for_durable_wait`` returns ``DurableWaitPaused`` ONLY when
the task has been placed in ``ProgressState.WAITING`` with a durable blocker
(or atomically re-queued to ``ACCEPTED`` on a start-time refusal, or is already
terminal/forgotten). It never leaves a tracked non-terminal task in
``IN_PROGRESS`` while reporting a pause.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from functools import partial
from typing import Any

from custom_agents.task_human_interaction_blockers import (
    ACCESS_REQUEST_BLOCKER,
    TIMED_WAIT_BLOCKER,
    get_human_interaction_blocker,
    record_human_interaction_blocker,
)
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.contracts.task_v1 import (
    ACCESS_REQUEST_ID_KEY,
    ACCESS_REQUEST_IDS_KEY,
    Task,
    access_interrupt_request_ids,
)
from custom_messages.enums import ProgressState, TaskHistoryImportance, TaskHistoryType
from custom_tools.runtime_context import DurableWaitPaused, DurableWaitRequest

logger = logging.getLogger(__name__)

DURABLE_WAIT_STARTED_EVENT = "durable_wait_started"


async def make_pause_durable(agent: Any, task_id: str) -> None:
    """Flush a saved durable pause to disk once, after ``WAITING`` is saved.

    Pauses can last hours and the work after them resumes from saved state
    alone. SQLite commits with ``synchronous=NORMAL``, so a power cut could
    roll back recent commits without an explicit flush. A failed flush is
    logged and the pause stays.
    """

    try:
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.runtime_state_store.make_commits_durable
        )
    except Exception as exc:  # noqa: BLE001 - the pause is saved; only its power-cut durability failed
        logger.warning(
            "Could not flush a saved pause to disk; it may not survive a power cut. "
            "event=task_pause_flush_failed agent_id=%s task_id=%s error_type=%s",
            getattr(agent, "id", "-"),
            task_id,
            type(exc).__name__,
            exc_info=True,
        )


async def pause_for_durable_wait(
    agent: Any,
    *,
    wait_request: DurableWaitRequest,
    task: Task,
    msg_meta: MessageMeta,
) -> DurableWaitPaused:
    """Stage ``wait_request``, persist ``ProgressState.WAITING``, flush, and run post-WAITING hooks."""

    task_id = task.task_id
    kind = wait_request.kind
    if kind == TIMED_WAIT_BLOCKER:
        return await _pause_timed_wait(agent, task_id=task_id, wait_request=wait_request, msg_meta=msg_meta)
    if kind == ACCESS_REQUEST_BLOCKER:
        return await _pause_access_request(agent, task_id=task_id, wait_request=wait_request, msg_meta=msg_meta)
    raise ValueError(f"Unsupported durable wait kind: {kind!r}")


async def _ensure_task_not_stuck_in_progress(agent: Any, task_id: str, why: str) -> None:
    """Guard against returning ``DurableWaitPaused`` while a tracked task is still ``IN_PROGRESS``."""

    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    task_info = await run_ops(manager.get_task_info, task_id)
    if task_info is None or await run_ops(manager.is_terminal_state, task_info.state):
        return
    if task_info.state == ProgressState.IN_PROGRESS:
        raise RuntimeError(f"Task {task_id} remained IN_PROGRESS after durable wait ({why}).")


async def _finish_existing_blocker_after_waiting(agent: Any, task_id: str, existing_blocker: dict[str, Any]) -> None:
    """Run the appropriate post-WAITING check for an existing blocker kept on deferral."""

    existing_kind = str(existing_blocker.get("kind") or "")
    if existing_kind == ACCESS_REQUEST_BLOCKER:
        waited_ids = access_interrupt_request_ids(existing_blocker)
        if waited_ids:
            from custom_agents.access_request_runtime import resume_if_all_decided

            await resume_if_all_decided(agent, task_id=task_id, request_ids=waited_ids)


async def _pause_timed_wait(
    agent: Any,
    *,
    task_id: str,
    wait_request: DurableWaitRequest,
    msg_meta: MessageMeta,
) -> DurableWaitPaused:
    from custom_agents.timed_wait_runtime import finish_timed_wait, stage_timed_wait

    decision = await stage_timed_wait(
        agent,
        task_id=task_id,
        wait_id=wait_request.wait_id,
        reason=wait_request.reason,
        msg_meta=msg_meta,
    )
    if decision.action == "refuse":
        # Refused at start time (e.g. schedule next-run moved): atomically
        # re-queue with a refusal note without charging budget or entering WAITING.
        # Raises RuntimeError if re-queue failed on a still-tracked non-terminal task.
        await finish_timed_wait(agent, decision)
        await _ensure_task_not_stuck_in_progress(agent, task_id, "timed_wait_refuse")
        return DurableWaitPaused(task_id=task_id, kind=TIMED_WAIT_BLOCKER, wait_id=wait_request.wait_id)
    if decision.action == "record":
        moved = bool(
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.update_main_task_state,
                task_id,
                ProgressState.WAITING,
                datetime.now(timezone.utc).isoformat(),
            )
        )
        if not moved:
            await _ensure_task_not_stuck_in_progress(agent, task_id, "timed_wait_waiting_transition")
            return DurableWaitPaused(task_id=task_id, kind=TIMED_WAIT_BLOCKER, wait_id=wait_request.wait_id)
        await make_pause_durable(agent, task_id)
        await finish_timed_wait(agent, decision)
        return DurableWaitPaused(task_id=task_id, kind=TIMED_WAIT_BLOCKER, wait_id=wait_request.wait_id)
    if decision.action == "defer" and decision.existing_blocker is not None:
        # Keep the earlier wait record intact and return the task to WAITING on it
        # rather than leaving it IN_PROGRESS to fail as orphaned.
        moved = bool(
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.update_main_task_state,
                task_id,
                ProgressState.WAITING,
                datetime.now(timezone.utc).isoformat(),
            )
        )
        if not moved:
            await _ensure_task_not_stuck_in_progress(agent, task_id, "timed_wait_defer")
        else:
            await make_pause_durable(agent, task_id)
            await finish_timed_wait(agent, decision)
            await _finish_existing_blocker_after_waiting(agent, task_id, decision.existing_blocker)
        existing_kind = str(decision.existing_blocker.get("kind") or TIMED_WAIT_BLOCKER)
        existing_wait_id = str(
            decision.existing_blocker.get("wait_id")
            or decision.existing_blocker.get(ACCESS_REQUEST_ID_KEY)
            or decision.existing_blocker.get("run_id")
            or wait_request.wait_id
        )
        return DurableWaitPaused(task_id=task_id, kind=existing_kind, wait_id=existing_wait_id)
    await _ensure_task_not_stuck_in_progress(agent, task_id, f"timed_wait_{decision.action}")
    return DurableWaitPaused(task_id=task_id, kind=TIMED_WAIT_BLOCKER, wait_id=wait_request.wait_id)


async def _pause_access_request(
    agent: Any,
    *,
    task_id: str,
    wait_request: DurableWaitRequest,
    msg_meta: MessageMeta,
) -> DurableWaitPaused:
    waited_ids = access_interrupt_request_ids(wait_request.reason)
    summary = str(wait_request.reason.get("summary") or "Waiting for an access decision.")
    blocker = {
        "kind": ACCESS_REQUEST_BLOCKER,
        ACCESS_REQUEST_ID_KEY: waited_ids[0] if waited_ids else wait_request.wait_id,
        ACCESS_REQUEST_IDS_KEY: waited_ids,
        "wait_id": wait_request.wait_id,
        "summary": summary,
        "correlation_id": getattr(msg_meta, "msg_correlation_id", None),
        "conversation_id": getattr(msg_meta, "conversation_id", None),
    }
    run_ops = agent.task_manager.operations_runtime.run
    existing_blocker = await run_ops(partial(get_human_interaction_blocker, agent.task_manager), task_id)
    if existing_blocker is not None:
        logger.warning(
            "Replacing an existing wait blocker with a new access-request wait. "
            "event=durable_wait_existing_blocker_replaced task_id=%s previous_kind=%s new_kind=%s wait_id=%s",
            task_id,
            existing_blocker.get("kind"),
            ACCESS_REQUEST_BLOCKER,
            wait_request.wait_id,
        )
    await run_ops(partial(record_human_interaction_blocker, agent.task_manager), task_id, blocker)
    await run_ops(
        agent.task_manager.append_history_entry,
        task_id,
        summary,
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": DURABLE_WAIT_STARTED_EVENT,
            "wait_kind": ACCESS_REQUEST_BLOCKER,
            "wait_id": wait_request.wait_id,
            ACCESS_REQUEST_IDS_KEY: waited_ids,
        },
    )
    moved = bool(
        await run_ops(
            agent.task_manager.update_main_task_state,
            task_id,
            ProgressState.WAITING,
            datetime.now(timezone.utc).isoformat(),
        )
    )
    if not moved:
        await _ensure_task_not_stuck_in_progress(agent, task_id, "access_request_waiting_transition")
        return DurableWaitPaused(task_id=task_id, kind=ACCESS_REQUEST_BLOCKER, wait_id=wait_request.wait_id)
    await make_pause_durable(agent, task_id)
    if waited_ids:
        from custom_agents.access_request_runtime import resume_if_all_decided

        await resume_if_all_decided(agent, task_id=task_id, request_ids=waited_ids)
    return DurableWaitPaused(task_id=task_id, kind=ACCESS_REQUEST_BLOCKER, wait_id=wait_request.wait_id)


__all__ = [
    "DURABLE_WAIT_STARTED_EVENT",
    "make_pause_durable",
    "pause_for_durable_wait",
]
