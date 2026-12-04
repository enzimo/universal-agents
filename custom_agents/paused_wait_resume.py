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

from datetime import datetime, timezone
from functools import partial
from typing import Any

from custom_agents.pending_work_runtime import schedule_pending_work
from custom_agents.task_state_transitions import resume_wait_from_note
from custom_messages.enums import TaskHistoryImportance, TaskHistoryType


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


__all__ = [
    "append_wait_history",
    "resume_from_note",
    "schedule_pending_work",
    "utc_now_iso",
]
