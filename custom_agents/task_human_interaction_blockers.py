"""Durable wait records on ``TaskRuntimeState``.

A task that pauses for a person's decision (``request_access``,
``apply_change``, ``request_access_workflow_approvals``,
``propose_access_change``), a ``set_up_tools`` run, or a timed wait
(``wait`` / ``long_wait``) stores one record in
``TaskRuntimeState.human_interaction_blockers``.

A record is removed only by what ends its wait: an atomic resume from a durable
note (``task_state_transitions.resume_wait_from_note``) or the task ending.
Recovery, the task queue, runtime-work summaries and the stuck-task check
(``custom_agents.task_wait_reasons``) read the record to tell a waiting task
from a stuck one; it never grants anything.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from custom_agents.task_runtime_state import TaskRuntimeState
from custom_agents.timed_waits import TIMED_WAIT_KIND
from custom_agents.tool_setup_runs import TOOL_SETUP_RUN_KIND
from custom_messages.contracts.task_v1 import (
    ACCESS_REQUEST_INTERRUPT_KIND,
    access_interrupt_request_ids,
)

# Wait blocker kinds.
ACCESS_REQUEST_BLOCKER = ACCESS_REQUEST_INTERRUPT_KIND
SETUP_RUN_BLOCKER = TOOL_SETUP_RUN_KIND
TIMED_WAIT_BLOCKER = TIMED_WAIT_KIND
DURABLE_WAIT_STARTED_EVENT = "durable_wait_started"

# Locally-ended waits mapped to the record field that identifies one wait of that kind.
_WAIT_ID_KEYS: Mapping[str, str] = {
    SETUP_RUN_BLOCKER: "run_id",
    TIMED_WAIT_BLOCKER: "wait_id",
}


def wait_id_key(kind: str) -> str:
    """The record and log field that identifies one locally-ended wait of ``kind``."""

    return _WAIT_ID_KEYS[kind]


def blocker_request_ids(blocker: dict[str, Any]) -> list[str]:
    """The access requests a blocker waits on (several for one batch pause)."""

    if str(blocker.get("kind") or "") != ACCESS_REQUEST_BLOCKER:
        return []
    return access_interrupt_request_ids(blocker)


def is_wait_blocker(blocker: Mapping[str, Any] | None, kind: str, wait_id: str | None = None) -> bool:
    """A durable wait record of ``kind`` (access_request, tool_setup_run, or timed_wait); with ``wait_id``, only that wait."""

    if not blocker or blocker.get("kind") != kind:
        return False
    if kind == ACCESS_REQUEST_BLOCKER:
        if wait_id is None:
            return True
        blocker_wait_id = blocker.get("wait_id")
        if blocker_wait_id is not None:
            return bool(wait_id == blocker_wait_id)
        return wait_id in blocker_request_ids(dict(blocker))
    id_key = _WAIT_ID_KEYS.get(kind)
    if not id_key:
        return False
    return wait_id is None or blocker.get(id_key) == wait_id


def is_setup_run_blocker(blocker: Mapping[str, Any] | None, run_id: str | None = None) -> bool:
    """A ``set_up_tools`` record; with ``run_id``, only the one for that run."""

    return is_wait_blocker(blocker, SETUP_RUN_BLOCKER, run_id)


def is_timed_wait_blocker(blocker: Mapping[str, Any] | None, wait_id: str | None = None) -> bool:
    """A ``wait`` / ``long_wait`` record; with ``wait_id``, only the one for that wait."""

    return is_wait_blocker(blocker, TIMED_WAIT_BLOCKER, wait_id)


class TaskHumanInteractionBlockerHost(Protocol):
    """Minimal TaskManager state needed to maintain blocker projections."""

    task_state: TaskRuntimeState

    def _persist_runtime_state(self) -> None: ...


def record_human_interaction_blocker(
    host: TaskHumanInteractionBlockerHost,
    task_id: str,
    blocker: dict[str, Any],
) -> None:
    """Persist the non-authoritative reason a task must remain waiting."""

    if task_id not in host.task_state.tasks:
        raise KeyError(f"Task {task_id} is not tracked")
    host.task_state.human_interaction_blockers[task_id] = dict(blocker)
    host._persist_runtime_state()


def clear_human_interaction_blocker(
    host: TaskHumanInteractionBlockerHost,
    task_id: str,
) -> bool:
    removed = host.task_state.human_interaction_blockers.pop(task_id, None) is not None
    if removed:
        host._persist_runtime_state()
    return removed


def has_pending_human_interaction(
    host: TaskHumanInteractionBlockerHost,
    task_id: str,
) -> bool:
    return task_id in host.task_state.human_interaction_blockers


def get_human_interaction_blocker(
    host: TaskHumanInteractionBlockerHost,
    task_id: str,
) -> dict[str, Any] | None:
    blocker = host.task_state.human_interaction_blockers.get(task_id)
    return dict(blocker) if blocker is not None else None
