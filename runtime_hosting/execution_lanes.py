"""Which execution lane runs a task's turns (``runtime_hosting.agent_execution``).

A request a person sent in a thread with Run concurrently on
(``GatewayContext.parallel_thread``) runs in a lane of its own, named after its
root task, so the team lead works on it at the same time as its other work.
New chat threads and sessions default to Run concurrently on (while keeping
``MAX_PARALLEL_LANES = 4``), and Web Chat lets the person turn it off per
thread whenever requests should wait their turn on the main lane.
Work set up from a concurrent thread inherits the mark (owner, 2026-10-28):
a schedule or Objective work created there copies the request's context,
mark and delivery mode included (``custom_tools.providers.schedules``
``_build_schedule_payload_meta``, the turn action outbox's
``ScheduledMessage`` branch), so each of its runs, a new root task, gets a
parallel lane of its own and counts toward the limit below. Repeated runs of
one schedule still never overlap: the scheduler skips a fire while the
previous run is active (``custom_agents.scheduled_runtime``). Work without
the mark — threads switched off in Web Chat, pre-upgrade sessions until
``/new`` or New Chat, schedules created in sequential threads, heartbeat
runs, and maintenance schedules — shares the main lane, one turn at a time.

- **Only the team lead opens parallel lanes.** People's requests reach it. A
  worker runs one task at a time (it asks for work only while it can start
  it, ADR-019), so the mark on a delegated task's copied context changes
  nothing there.
- **Only interactive requests count** (``delivery_mode`` ``interactive``).
  Heartbeat runs take the heartbeat launcher's context, which the gateway
  never marks, so they stay in the main lane.
- **One lane per request.** All turns of a request share its lane: its first
  turn and every resume after workers report, approvals and answered
  questions. Its turns therefore never overlap each other.
- **A limit.** At most ``MAX_PARALLEL_LANES`` parallel lanes run at once; a
  further parallel request waits, listed as queued, until one ends. The
  number is fixed (owner, 2026-10-27): more turns at once reach model
  provider rate limits sooner.

Overlapping changes are checked by the stores and change ledger:

- The change ledger (``storage.change_ledger``) checks concurrent writes across
  personal knowledge pages, memory facts, schedules, Objectives, heartbeat
  items, and covered file-tool writes (``agent.request_conflict_checks: false``
  turns rule (b) conflict checks off while keeping version checks on), and
  change reviews route overlapping conflicts to the person's Inbox.
- Shared-work claims and waits (``storage.coordination_repository``) protect
  in-progress files, folders, and covered records with ``record_busy``.
- Shell and Python writes are not checked by the change ledger. They only see
  a claims pre-check that ``claims_seen=true`` skips, so turn Run concurrently
  off for a chat whose shell or Python work intentionally overlaps other work.

The functions here read task state, so they run on the task manager's
operations lane (``TaskManager.operations_runtime``).
"""

from __future__ import annotations

from typing import Any

from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_messages.contracts.routing_v1 import DELIVERY_MODE_INTERACTIVE
from runtime_hosting.agent_execution import MAIN_LANE

MAX_PARALLEL_LANES = 4
PARALLEL_LANE_PREFIX = "parallel:"


def is_parallel_request(meta: Any) -> bool:
    """Whether a request's metadata marks it as sent in a parallel thread (module docstring)."""

    gateway_context = getattr(meta, "gateway_context", None)
    return bool(
        getattr(gateway_context, "parallel_thread", False)
        and getattr(gateway_context, "delivery_mode", None) == DELIVERY_MODE_INTERACTIVE
    )


def runs_in_parallel_lane(manager: Any, root: Any) -> bool:
    """Whether the root task ``root`` runs in a parallel lane of its own (module docstring).

    The one rule for both the lane its turns take (``lane_for_task``) and the
    parallel mark people and agents see on it (Settings -> Tasks and
    ``list_task_queue``, through
    ``custom_agents.manager_control_runtime._runtime_work_root_summary``):
    only the team lead opens parallel lanes, and only for a request from a
    parallel thread. Reads only ``root`` itself.
    """

    return bool(
        getattr(manager, "parallel_lanes_enabled", False)
        and root.task.parent_task_id is None
        and is_parallel_request(root.meta)
    )


def schedule_runs_in_parallel_lane(payload_meta: Any) -> bool:
    """Whether runs of a schedule saved with ``payload_meta`` run in parallel lanes.

    ``runs_in_parallel_lane`` decided when the schedule is saved: each run is
    a root task whose metadata is a copy of ``payload_meta``
    (``custom_agents.scheduled_runtime``), so it gets a parallel lane of its
    own exactly when this holds and the agent that claims it opens parallel
    lanes (only the team lead). The schedule row stores the answer
    (``scheduled_messages.parallel_thread``) so the team lead's scheduler can
    claim these schedules while its main lane is busy
    (``scheduled_runtime._schedule_claim_scope``); other agents never claim on it.
    """

    return is_parallel_request(payload_meta)


def parallel_lane(root_task_id: str) -> str:
    return f"{PARALLEL_LANE_PREFIX}{root_task_id}"


def is_parallel_lane(lane: str | None) -> bool:
    return bool(lane) and str(lane).startswith(PARALLEL_LANE_PREFIX)


def root_of_lane(lane: str) -> str | None:
    """The root task a parallel lane serves, or None for the main lane."""

    return lane[len(PARALLEL_LANE_PREFIX):] if is_parallel_lane(lane) else None


def lane_for_task(manager: Any, task_id: str | None) -> str:
    """The lane of ``task_id``: its request's own lane when it is a parallel request, else the main lane.

    Runs on the task manager's operations lane. A task this agent does not
    track runs in the main lane.
    """

    if not task_id or not getattr(manager, "parallel_lanes_enabled", False):
        return MAIN_LANE
    root_task_id = manager.runtime_operations_coordinator.resolve_root_task_id(task_id) or task_id
    root = manager.get_task_info(root_task_id)
    if root is None or not runs_in_parallel_lane(manager, root):
        return MAIN_LANE
    return parallel_lane(root_task_id)


def executing_parallel_task_ids(manager: Any) -> list[str]:
    """Locally executable tasks executing now in a parallel lane (not the main slot)."""

    return sorted(
        task_id
        for task_id, info in list(manager.task_state.tasks.items())
        if manager.is_locally_executable_task(task_id)
        and manager.is_executing_state(info.state)
        and lane_for_task(manager, task_id) != MAIN_LANE
    )


def task_of_message(content: Any) -> str | None:
    """The local task a message that needs a turn concerns (a worker's result goes to its parent)."""

    if isinstance(content, Task):
        if content.task_type == MessageMetaType.RESPONSE:
            return content.parent_task_id
        return content.task_id
    return getattr(content, "parent_task_id", None) or getattr(content, "source_task_id", None)


def lane_for_message(manager: Any, content: Any) -> str:
    """The lane that handles a message needing a turn; runs on the task manager's operations lane."""

    return lane_for_task(manager, task_of_message(content))


def lanes_for_messages(manager: Any, contents: list[tuple[str, Any]]) -> dict[str, str]:
    """The lane of each ``(message_id, content)``, read in one pass of the operations lane."""

    return {message_id: lane_for_message(manager, content) for message_id, content in contents}


__all__ = [
    "MAX_PARALLEL_LANES",
    "executing_parallel_task_ids",
    "PARALLEL_LANE_PREFIX",
    "is_parallel_lane",
    "is_parallel_request",
    "lane_for_message",
    "lane_for_task",
    "lanes_for_messages",
    "parallel_lane",
    "root_of_lane",
    "runs_in_parallel_lane",
    "task_of_message",
]
