"""Single durable pause boundary for waiting tools (no in-process Strands interrupts).

When a waiting tool (``wait``, ``long_wait``, ``request_access``, ``apply_change``,
``request_access_workflow_approvals``, ``propose_access_change``,
``mcp_connections(action="propose")``, or ``set_up_tools``) needs the task to
wait, it records a ``DurableWaitRequest`` on ``TaskWork`` and returns normally.
``ChangesFirstToolExecutor`` skips later calls in the same step and
``DurableWaitStopHook`` ends the Strands loop cleanly via
``AfterToolsEvent.end_turn``.

``LLMTurnExecutor._complete_turn`` then calls ``pause_for_durable_wait`` here:

1. Stage the durable blocker (and for timed waits, the atomic budget charge)
   BEFORE ``ProgressState.WAITING`` is persisted, so a crash right after
   ``WAITING`` never leaves a waiting task without its blocker.
2. Save ``ProgressState.WAITING`` and flush SQLite durability
   (``make_pause_durable``).
3. Run post-``WAITING`` effects:
   - ``access_request``: check whether every waited request was already decided
     in the window before ``WAITING`` became durable and resume immediately.
   - ``tool_setup_run``: announce the workflow and open its setup pages (or
     resume immediately if already settled).
   - ``timed_wait``: wake the scheduler loop and resume immediately if the
     timer is already due.

Because ``task_state_transitions.resume_wait_from_note`` requires the task to
be in ``ProgressState.WAITING``, any decision or completion arriving between
staging the blocker and saving ``WAITING`` is a safe no-op and is picked up
immediately by step 3.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from functools import partial
from typing import Any

from custom_agents.task_human_interaction_blockers import (
    ACCESS_REQUEST_BLOCKER,
    SETUP_RUN_BLOCKER,
    TIMED_WAIT_BLOCKER,
    record_human_interaction_blocker,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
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
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
) -> DurableWaitPaused:
    """Stage ``wait_request``, persist ``ProgressState.WAITING``, flush, and run post-WAITING hooks."""

    del msg_header  # kept in signature for symmetry with turn effects
    task_id = task.task_id
    kind = wait_request.kind
    if kind == TIMED_WAIT_BLOCKER:
        return await _pause_timed_wait(agent, task_id=task_id, wait_request=wait_request, msg_meta=msg_meta)
    if kind == ACCESS_REQUEST_BLOCKER:
        return await _pause_access_request(agent, task_id=task_id, wait_request=wait_request, msg_meta=msg_meta)
    if kind == SETUP_RUN_BLOCKER:
        return await _pause_setup_run(agent, task_id=task_id, wait_request=wait_request, msg_meta=msg_meta)
    raise ValueError(f"Unsupported durable wait kind: {kind!r}")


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
        await finish_timed_wait(agent, decision)
        return DurableWaitPaused(task_id=task_id, kind=TIMED_WAIT_BLOCKER, wait_id=wait_request.wait_id)
    if decision.action in ("record", "restore"):
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.update_main_task_state,
            task_id,
            ProgressState.WAITING,
            datetime.now(timezone.utc).isoformat(),
        )
        await make_pause_durable(agent, task_id)
        await finish_timed_wait(agent, decision)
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
    await run_ops(
        agent.task_manager.update_main_task_state,
        task_id,
        ProgressState.WAITING,
        datetime.now(timezone.utc).isoformat(),
    )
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
) -> DurableWaitPaused:
    from custom_agents.tool_setup_run_runtime import stage_run, start_run

    run_id = await stage_run(
        agent,
        task_id=task_id,
        reason=wait_request.reason,
        msg_meta=msg_meta,
    )
    summary = str(wait_request.reason.get("summary") or "Waiting for tool setup.")
    run_ops = agent.task_manager.operations_runtime.run
    await run_ops(
        agent.task_manager.append_history_entry,
        task_id,
        summary,
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": DURABLE_WAIT_STARTED_EVENT,
            "wait_kind": SETUP_RUN_BLOCKER,
            "wait_id": run_id,
            "run_id": run_id,
        },
    )
    await run_ops(
        agent.task_manager.update_main_task_state,
        task_id,
        ProgressState.WAITING,
        datetime.now(timezone.utc).isoformat(),
    )
    await make_pause_durable(agent, task_id)
    await start_run(agent, task_id=task_id, run_id=run_id)
    return DurableWaitPaused(task_id=task_id, kind=SETUP_RUN_BLOCKER, wait_id=run_id)


__all__ = [
    "DURABLE_WAIT_STARTED_EVENT",
    "make_pause_durable",
    "pause_for_durable_wait",
]
