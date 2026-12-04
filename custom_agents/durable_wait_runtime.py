"""Single durable pause boundary for waiting tools (no in-process Strands interrupts).

When any waiting tool (``wait``, ``long_wait``, ``request_access``,
``apply_change``, ``request_access_workflow_approvals``,
``propose_access_change``, ``mcp_connections(action="propose")``, or
``set_up_tools``) needs the task to wait, it records a ``DurableWaitRequest``
on ``TaskWork`` and returns normally. ``ChangesFirstToolExecutor`` skips later
calls in the same step and ``DurableWaitStopHook`` ends the Strands loop
cleanly via ``AfterToolsEvent.end_turn``.

``LLMTurnExecutor._complete_turn`` then calls ``pause_for_durable_wait`` here:

1. Stage the durable blocker and its history entry in one atomic runtime-state
   write (``record_blocker_with_history``, plus atomic budget charge for timed
   waits) BEFORE ``ProgressState.WAITING`` is persisted, so a crash right
   after ``WAITING`` never leaves a waiting task without its blocker.
2. Save ``ProgressState.WAITING`` and flush SQLite durability
   (``make_pause_durable``).
3. Run post-``WAITING`` checks:
   - ``timed_wait``: wake the scheduler loop and resume immediately if the
     timer is already due.
   - ``access_request``: check whether every waited request was already decided
     in the window before ``WAITING`` became durable and resume immediately.
   - ``tool_setup_run``: announce the workflow link, open ready setup pages,
     and resume immediately if the run already settled.

Rule when a wake-up turn asks to wait while the task already holds a wait
record:

- **No existing record**: record the new wait.
- **Access after access** (``(access_request, access_request)``): merge
  ``request_ids`` (earlier ids first, deduplicated), so a decision that arrived
  for the earlier request during the wake-up turn is never lost and the resume
  note reports every decision once all are decided.
- **Timer pairs**: a new timer gives way to an existing wait without charging
  minutes (returning the task to ``WAITING`` on the existing record and running
  its post-``WAITING`` check); a new access wait or setup run replaces an
  existing timer (logged; the timer's charged minutes stay charged).
- **Incompatible pairs** (``(tool_setup_run, access_request)``,
  ``(tool_setup_run, tool_setup_run)`` with a different ``run_id``, and
  ``(access_request, tool_setup_run)``): refused in-tool by
  ``custom_tools.runtime_context.check_can_start_durable_wait`` /
  ``request_durable_wait`` before creating any run, workflow, or Inbox request
  (or withdrawing any newly-created request). ``pause_for_durable_wait`` raises
  ``RuntimeError`` if an incompatible pair ever reaches it.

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
    DURABLE_WAIT_STARTED_EVENT,
    SETUP_RUN_BLOCKER,
    TIMED_WAIT_BLOCKER,
    get_human_interaction_blocker,
)
from custom_agents.task_runtime_state import TurnStartNotes
from custom_agents.task_state_transitions import record_blocker_with_history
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
    start_notes: TurnStartNotes | None = None,
) -> DurableWaitPaused:
    """Stage ``wait_request``, release ``start_notes`` atomically with the wait save, persist ``WAITING``, flush, and run post-WAITING hooks."""

    task_id = task.task_id
    kind = wait_request.kind
    if kind == TIMED_WAIT_BLOCKER:
        return await _pause_timed_wait(
            agent, task_id=task_id, wait_request=wait_request, msg_meta=msg_meta, start_notes=start_notes
        )
    if kind == ACCESS_REQUEST_BLOCKER:
        return await _pause_access_request(
            agent, task_id=task_id, wait_request=wait_request, msg_meta=msg_meta, start_notes=start_notes
        )
    if kind == SETUP_RUN_BLOCKER:
        return await _pause_setup_run(
            agent, task_id=task_id, wait_request=wait_request, msg_meta=msg_meta, start_notes=start_notes
        )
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
    elif existing_kind == SETUP_RUN_BLOCKER:
        run_id = str(existing_blocker.get("run_id") or "")
        if run_id:
            from custom_agents.tool_setup_run_runtime import resume_if_settled

            await resume_if_settled(agent, task_id=task_id, run_id=run_id)


async def _pause_timed_wait(
    agent: Any,
    *,
    task_id: str,
    wait_request: DurableWaitRequest,
    msg_meta: MessageMeta,
    start_notes: TurnStartNotes | None = None,
) -> DurableWaitPaused:
    from custom_agents.timed_wait_runtime import finish_timed_wait, stage_timed_wait

    decision = await stage_timed_wait(
        agent,
        task_id=task_id,
        wait_id=wait_request.wait_id,
        reason=wait_request.reason,
        msg_meta=msg_meta,
        release_notes=start_notes,
    )
    if decision.action == "refuse":
        # Refused at start time (e.g. schedule next-run moved): atomically
        # release start notes and re-queue with a refusal note without charging
        # budget or entering WAITING.
        await finish_timed_wait(agent, decision, release_notes=start_notes)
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
        # Keep the earlier wait record intact and release start notes atomically
        # with the transition back to WAITING via update_main_task_state so queue
        # removal, plan sync, waiting activity, and the durable-wait boundary event
        # stay consistent.
        from custom_agents.timed_waits import TIMED_WAIT_DEFERRED_EVENT

        moved = bool(
            await agent.task_manager.operations_runtime.run(
                partial(
                    agent.task_manager.update_main_task_state,
                    task_id,
                    ProgressState.WAITING,
                    datetime.now(timezone.utc).isoformat(),
                    release_notes=start_notes,
                    history_event=TIMED_WAIT_DEFERRED_EVENT,
                )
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
    start_notes: TurnStartNotes | None = None,
) -> DurableWaitPaused:
    run_ops = agent.task_manager.operations_runtime.run
    existing_blocker = await run_ops(partial(get_human_interaction_blocker, agent.task_manager), task_id)
    new_ids = access_interrupt_request_ids(wait_request.reason)
    summary = str(wait_request.reason.get("summary") or "Waiting for an access decision.")

    if existing_blocker is not None:
        existing_kind = str(existing_blocker.get("kind") or "")
        if existing_kind == SETUP_RUN_BLOCKER:
            raise RuntimeError(
                f"Task {task_id} already holds a {SETUP_RUN_BLOCKER} wait and cannot start an {ACCESS_REQUEST_BLOCKER} wait."
            )
        if existing_kind == ACCESS_REQUEST_BLOCKER:
            earlier_ids = access_interrupt_request_ids(existing_blocker)
            waited_ids = list(dict.fromkeys([*earlier_ids, *new_ids]))
            if earlier_ids:
                logger.info(
                    "Merged earlier access-request wait ids with a new access request on the same task. "
                    "event=durable_wait_access_blockers_merged task_id=%s earlier_ids=%s new_ids=%s merged_ids=%s",
                    task_id,
                    ",".join(earlier_ids),
                    ",".join(new_ids),
                    ",".join(waited_ids),
                )
        else:
            waited_ids = new_ids
            logger.warning(
                "Replacing an existing wait blocker with a new access-request wait (charged timer minutes stay charged). "
                "event=durable_wait_existing_blocker_replaced task_id=%s previous_kind=%s new_kind=%s wait_id=%s",
                task_id,
                existing_kind,
                ACCESS_REQUEST_BLOCKER,
                wait_request.wait_id,
            )
    else:
        waited_ids = new_ids

    blocker = {
        "kind": ACCESS_REQUEST_BLOCKER,
        ACCESS_REQUEST_ID_KEY: waited_ids[0] if waited_ids else wait_request.wait_id,
        ACCESS_REQUEST_IDS_KEY: waited_ids,
        "wait_id": wait_request.wait_id,
        "summary": summary,
        "correlation_id": getattr(msg_meta, "msg_correlation_id", None),
        "conversation_id": getattr(msg_meta, "conversation_id", None),
    }
    recorded = await run_ops(
        partial(
            record_blocker_with_history,
            agent.task_manager,
            task_id,
            blocker,
            history_summary=summary,
            history_details={
                "event": DURABLE_WAIT_STARTED_EVENT,
                "wait_kind": ACCESS_REQUEST_BLOCKER,
                "wait_id": wait_request.wait_id,
                ACCESS_REQUEST_IDS_KEY: waited_ids,
            },
            entry_type=TaskHistoryType.QUERY_EVENT,
            importance=TaskHistoryImportance.HIGH,
            release_notes=start_notes,
        )
    )
    if not recorded:
        await _ensure_task_not_stuck_in_progress(agent, task_id, "access_request_custody_lost")
        return DurableWaitPaused(task_id=task_id, kind=ACCESS_REQUEST_BLOCKER, wait_id=wait_request.wait_id)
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


async def _pause_setup_run(
    agent: Any,
    *,
    task_id: str,
    wait_request: DurableWaitRequest,
    msg_meta: MessageMeta,
    start_notes: TurnStartNotes | None = None,
) -> DurableWaitPaused:
    from custom_agents.tool_setup_run_runtime import stage_run, start_run

    run_ops = agent.task_manager.operations_runtime.run
    run_id = str(wait_request.reason.get("run_id") or wait_request.wait_id)
    existing_blocker = await run_ops(partial(get_human_interaction_blocker, agent.task_manager), task_id)
    if existing_blocker is not None:
        existing_kind = str(existing_blocker.get("kind") or "")
        # Idempotency guard: the same run_id may be re-staged on a retry, while any
        # different setup run or an access wait must have been refused in-tool.
        if existing_kind == SETUP_RUN_BLOCKER and str(existing_blocker.get("run_id") or "") != run_id:
            raise RuntimeError(
                f"Task {task_id} already holds setup run {existing_blocker.get('run_id')!r} and cannot start {run_id!r}."
            )
        if existing_kind == ACCESS_REQUEST_BLOCKER:
            raise RuntimeError(
                f"Task {task_id} already holds an {ACCESS_REQUEST_BLOCKER} wait and cannot start a {SETUP_RUN_BLOCKER} wait."
            )
        if existing_kind != SETUP_RUN_BLOCKER:
            logger.warning(
                "Replacing an existing wait blocker with a tool setup run wait (charged timer minutes stay charged). "
                "event=durable_wait_existing_blocker_replaced task_id=%s previous_kind=%s new_kind=%s wait_id=%s",
                task_id,
                existing_kind,
                SETUP_RUN_BLOCKER,
                run_id,
            )
    staged_run_id, recorded = await stage_run(
        agent,
        task_id=task_id,
        reason=wait_request.reason,
        msg_meta=msg_meta,
        release_notes=start_notes,
    )
    if not recorded:
        await _ensure_task_not_stuck_in_progress(agent, task_id, "setup_run_custody_lost")
        return DurableWaitPaused(task_id=task_id, kind=SETUP_RUN_BLOCKER, wait_id=staged_run_id)
    moved = bool(
        await run_ops(
            agent.task_manager.update_main_task_state,
            task_id,
            ProgressState.WAITING,
            datetime.now(timezone.utc).isoformat(),
        )
    )
    if not moved:
        await _ensure_task_not_stuck_in_progress(agent, task_id, "setup_run_waiting_transition")
        return DurableWaitPaused(task_id=task_id, kind=SETUP_RUN_BLOCKER, wait_id=staged_run_id)
    await make_pause_durable(agent, task_id)
    await start_run(agent, task_id=task_id, run_id=staged_run_id)
    return DurableWaitPaused(task_id=task_id, kind=SETUP_RUN_BLOCKER, wait_id=staged_run_id)


__all__ = [
    "DURABLE_WAIT_STARTED_EVENT",
    "make_pause_durable",
    "pause_for_durable_wait",
]
