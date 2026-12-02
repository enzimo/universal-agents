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
record (all nine ``(existing, new)`` pairs):

- ``(timed_wait, timed_wait)``: defer — keep the earlier timer intact, return
  the task to ``WAITING`` on it, flush, and run its due check.
- ``(timed_wait, access_request)``: replace the earlier timer (logged; the
  timer's charged minutes stay charged).
- ``(timed_wait, tool_setup_run)``: replace the earlier timer (logged; the
  timer's charged minutes stay charged).
- ``(access_request, timed_wait)``: defer — keep the earlier access record,
  return the task to ``WAITING`` on it, flush, and check whether all its
  requests are already decided.
- ``(access_request, access_request)``: merge ``request_ids`` (earlier ids
  first, deduplicated), so a decision that arrived for the earlier request
  during the wake-up turn is never lost and the resume note reports every
  decision once all are decided.
- ``(access_request, tool_setup_run)``: preserve any already-decided earlier
  access decisions in the task's resume directive before replacing the access
  record with the setup run (logged).
- ``(tool_setup_run, timed_wait)``: defer — never replace an active setup-run
  record; return the task to ``WAITING`` on it, flush, and check whether the
  setup run already settled.
- ``(tool_setup_run, access_request)``: defer — never replace an active
  setup-run record; return the task to ``WAITING`` on it, flush, and check
  whether the setup run already settled.
- ``(tool_setup_run, tool_setup_run)``: same ``run_id`` returns to ``WAITING``
  and runs ``start_run``; a different ``run_id`` defers to the existing
  setup-run record without replacing it.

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
) -> DurableWaitPaused:
    """Stage ``wait_request``, persist ``ProgressState.WAITING``, flush, and run post-WAITING hooks."""

    task_id = task.task_id
    kind = wait_request.kind
    if kind == TIMED_WAIT_BLOCKER:
        return await _pause_timed_wait(agent, task_id=task_id, wait_request=wait_request, msg_meta=msg_meta)
    if kind == ACCESS_REQUEST_BLOCKER:
        return await _pause_access_request(agent, task_id=task_id, wait_request=wait_request, msg_meta=msg_meta)
    if kind == SETUP_RUN_BLOCKER:
        return await _pause_setup_run(agent, task_id=task_id, wait_request=wait_request, msg_meta=msg_meta)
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


async def _defer_to_existing_setup_run(
    agent: Any,
    *,
    task_id: str,
    existing_blocker: dict[str, Any],
    incoming_kind: str,
    incoming_wait_id: str,
) -> DurableWaitPaused:
    """Keep an active setup-run blocker intact, return to WAITING on it, flush, and check settlement."""

    existing_run_id = str(existing_blocker.get("run_id") or incoming_wait_id)
    logger.warning(
        "Keeping an existing setup-run wait instead of replacing it with a new wait. "
        "event=durable_wait_deferred_to_setup_run task_id=%s existing_run_id=%s incoming_kind=%s incoming_wait_id=%s",
        task_id,
        existing_run_id,
        incoming_kind,
        incoming_wait_id,
    )
    moved = bool(
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.update_main_task_state,
            task_id,
            ProgressState.WAITING,
            datetime.now(timezone.utc).isoformat(),
        )
    )
    if not moved:
        await _ensure_task_not_stuck_in_progress(agent, task_id, f"defer_to_setup_run_{incoming_kind}")
    else:
        await make_pause_durable(agent, task_id)
        await _finish_existing_blocker_after_waiting(agent, task_id, existing_blocker)
    return DurableWaitPaused(task_id=task_id, kind=SETUP_RUN_BLOCKER, wait_id=existing_run_id)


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
    run_ops = agent.task_manager.operations_runtime.run
    existing_blocker = await run_ops(partial(get_human_interaction_blocker, agent.task_manager), task_id)
    new_ids = access_interrupt_request_ids(wait_request.reason)
    summary = str(wait_request.reason.get("summary") or "Waiting for an access decision.")

    if existing_blocker is not None:
        existing_kind = str(existing_blocker.get("kind") or "")
        if existing_kind == SETUP_RUN_BLOCKER:
            return await _defer_to_existing_setup_run(
                agent,
                task_id=task_id,
                existing_blocker=existing_blocker,
                incoming_kind=ACCESS_REQUEST_BLOCKER,
                incoming_wait_id=wait_request.wait_id,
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


async def _preserve_decided_access_before_setup_run(
    agent: Any, *, task_id: str, earlier_blocker: dict[str, Any]
) -> None:
    """Append a note for any already-decided earlier access requests before a setup run replaces the record."""

    earlier_ids = access_interrupt_request_ids(earlier_blocker)
    if not earlier_ids:
        return
    try:
        from custom_agents.access_request_runtime import decision_response
        from custom_agents.access_runtime import AuthorizationOff, runtime_requests
        from custom_messages.contracts.access_v2 import AccessRequestStatus
        import json

        run_ops = agent.task_manager.operations_runtime.run

        def _read_decided() -> list[dict[str, Any]]:
            store = runtime_requests(agent).service.store
            decided = []
            for req_id in earlier_ids:
                req = store.get_request(req_id)
                if req is not None and req.status is not AccessRequestStatus.WAITING:
                    decided.append(decision_response(req))
            return decided

        summaries = await run_ops(_read_decided)
        if summaries:
            note = (
                "Earlier access request(s) on this task were decided before tool setup started: "
                + json.dumps(summaries, sort_keys=True)
            )
            await run_ops(agent.task_manager.append_runtime_resume_directive, task_id, note)
    except AuthorizationOff:
        return
    except Exception as exc:  # noqa: BLE001 - best-effort preservation; setup run still proceeds
        logger.warning(
            "Could not preserve earlier access decision note before setup run. "
            "event=durable_wait_preserve_access_note_failed task_id=%s error_type=%s",
            task_id,
            type(exc).__name__,
        )


async def _pause_setup_run(
    agent: Any,
    *,
    task_id: str,
    wait_request: DurableWaitRequest,
    msg_meta: MessageMeta,
) -> DurableWaitPaused:
    from custom_agents.tool_setup_run_runtime import stage_run, start_run

    run_ops = agent.task_manager.operations_runtime.run
    run_id = str(wait_request.reason.get("run_id") or wait_request.wait_id)
    existing_blocker = await run_ops(partial(get_human_interaction_blocker, agent.task_manager), task_id)
    if existing_blocker is not None:
        existing_kind = str(existing_blocker.get("kind") or "")
        if existing_kind == SETUP_RUN_BLOCKER and str(existing_blocker.get("run_id") or "") != run_id:
            return await _defer_to_existing_setup_run(
                agent,
                task_id=task_id,
                existing_blocker=existing_blocker,
                incoming_kind=SETUP_RUN_BLOCKER,
                incoming_wait_id=run_id,
            )
        if existing_kind == ACCESS_REQUEST_BLOCKER:
            await _preserve_decided_access_before_setup_run(agent, task_id=task_id, earlier_blocker=existing_blocker)
        if existing_kind != SETUP_RUN_BLOCKER:
            logger.warning(
                "Replacing an existing wait blocker with a tool setup run wait. "
                "event=durable_wait_existing_blocker_replaced task_id=%s previous_kind=%s new_kind=%s wait_id=%s",
                task_id,
                existing_kind,
                SETUP_RUN_BLOCKER,
                run_id,
            )
    staged_run_id = await stage_run(
        agent,
        task_id=task_id,
        reason=wait_request.reason,
        msg_meta=msg_meta,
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
