"""Own-queue tools using the runtime's state and cancellation operations.

Every agent holds them (``fn:task_queue``). A turn works on one request, the
task's signed context; a person often has several requests open at once, one
lead model turn running while the others wait for workers or for people. So a
turn may pause, resume or stop only tasks of its own request (owner's decision
2026-10-19): for any other request the tool refuses and tells the person to do
it in that request's thread, or to stop it themselves (``/stop task`` or
Settings -> Tasks, which the manager applies at once without a model turn).
Listing still shows all of the person's unfinished tasks with this agent.
"""

from access_control.ownership import (
    PRIVATE_DELETE,
    PRIVATE_UPDATE,
    RESOURCE_TASK,
    private_access,
)
import json
import logging
from datetime import datetime, timezone
from functools import partial
from typing import Any

from strands import tool

from custom_agents.access_runtime import request_id_of, verified_context_id
from custom_agents.control_runtime import stop_task_execution
from custom_agents.runtime_task_controls import QUEUE_PAUSE_EVENT
from custom_messages.enums import ProgressState
from ua_kernel.provider_contract import ToolProvider
from custom_tools.providers._user_scope import _private_user_scope
from custom_tools.runtime_context import bound_task_id, get_agent_ref
from id_generation import new_id

logger = logging.getLogger(__name__)

# The refusal for a task of another request; the model relays it to the person.
OTHER_REQUEST_REFUSAL = (
    "Task {task_id} belongs to another of the person's requests. While working on one request you can pause, "
    "resume or stop only that request's own tasks. Tell the person to ask for it in that request's own thread, "
    "or to stop it themselves with /stop task {task_id} or in Settings -> Tasks."
)


def _owned_root(agent, task_id, owner, action):
    manager = agent.task_manager
    info = manager.get_task_info(task_id)
    if info is None or manager.runtime_operations_coordinator.resolve_root_task_id(task_id) != task_id:
        raise ValueError("Choose an existing execution root from list_task_queue.")
    decision = private_access(
        person_id=owner,
        owner_id=info.owner_person_id,  # recorded at admission (TaskInfo)
        resource_type=RESOURCE_TASK,
        resource_id=task_id,
        action=PRIVATE_DELETE if action == "stop" else PRIVATE_UPDATE,
        team_id=agent.team_id,
    )
    if not decision.allowed:
        raise PermissionError("Only tasks owned by the current user are available.")
    return info


def _require_same_request(agent: Any, info: Any, request_id: str | None, action: str) -> None:
    """Refuse a task of another request: this turn controls only its own (module docstring).

    ``request_id`` is the verified request of the running turn; a task with
    no request of its own, or none to compare with, is refused too.
    """
    task_request_id = request_id_of(info.meta)
    if request_id is not None and task_request_id == request_id:
        return
    task_id = info.task.task_id
    logger.info(
        "A queue control for another request was refused. event=task_queue_other_request_refused "
        "agent_id=%s task_id=%s action=%s request_id=%s task_request_id=%s",
        getattr(agent, "id", None),
        task_id,
        action,
        request_id,
        task_request_id,
    )
    raise PermissionError(OTHER_REQUEST_REFUSAL.format(task_id=task_id))


def _prepare_control(agent, task_id, owner, request_id, action, reason):
    """Validate and transition under the manager's serialized storage boundary."""
    manager = agent.task_manager
    info = _owned_root(agent, task_id, owner, action)
    _require_same_request(agent, info, request_id, action)
    graph = manager.get_execution_graph_task_infos(task_id)
    if manager.is_terminal_state(info.state):
        raise ValueError("This task has already finished.")
    if (
        any(item.task.task_id == bound_task_id() for item in graph)
        or task_id == bound_task_id()
    ):
        raise ValueError(
            "A queue tool cannot change its own executing task. Return a task response or ask the user to stop it."
        )
    if action == "stop":
        return info
    if not manager.is_locally_executable_task(task_id):
        raise ValueError(
            "This task is executed by another agent; its execution owner must control it."
        )
    if (
        task_id in manager.task_state.human_interaction_blockers
        or manager.get_pending_recoverable_pause(task_id)
        or manager.is_waiting_on_task_query(task_id)
        or manager.has_pending_subtasks(task_id)
        or manager.plan_coordinator.is_plan_execution_root_active(task_id)
        or manager.runtime_operations_coordinator.get_active_runtime_lease(task_id)
        or manager.plan_coordinator.is_final_review_pending(task_id)
    ):
        raise ValueError(
            "This task has unresolved input, approval, delegated work or runtime review. Resolve its blocker before changing its queue state."
        )
    if action == "pause" and not manager.is_runnable_state(info.state):
        raise ValueError("Only queued runnable work can be paused with this tool.")
    if action == "resume" and info.state != ProgressState.PAUSED:
        raise ValueError(
            "Only paused work can be resumed. Waiting work must receive its required result or input through the runtime."
        )
    state = ProgressState.PAUSED if action == "pause" else ProgressState.ACCEPTED
    changed_at = datetime.now(timezone.utc).isoformat()
    if action == "pause":
        # Write the marker first. A crash before the transition leaves runnable
        # work; a completed pause always has its durable recovery explanation.
        manager.log_agent_note(
            task_id,
            note=f"Queue pause: {reason}",
            agent_name=agent.name,
            agent_id=agent.id,
            details={"event": QUEUE_PAUSE_EVENT, "paused_at": changed_at},
        )
    if not manager.update_main_task_state(task_id, state, changed_at):
        raise ValueError(
            "The runtime rejected this state change; inspect the task again."
        )
    if action == "resume" and not manager.enqueue_task(task_id):
        raise ValueError("The runtime did not admit this task to the queue.")
    if action == "resume":
        manager.log_agent_note(
            task_id,
            note=f"Queue resume: {reason}",
            agent_name=agent.name,
            agent_id=agent.id,
        )
    return info


@tool
async def list_task_queue(offset: int = 0, limit: int = 20) -> str:
    """Inspect this agent's unfinished tasks for the current user, including blockers and delegated children.

    Use task IDs with get_task_history_window to explain what each task is
    doing or waiting for. Tasks of the person's other requests are listed too,
    but only the person can stop, pause or resume those. is_parallel marks a
    request from a parallel thread, which runs at the same time as the
    person's other work. Paging is bounded to 20 tasks per call.
    """
    from custom_agents.manager_control_runtime import (
        _runtime_work_roots,
        _runtime_work_root_summary,
    )
    from custom_agents.runtime_task_controls import _queue_snapshot

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    owner, denial = _private_user_scope(agent, resource_name="Task queue")
    if denial:
        return json.dumps(denial)
    roots = await _runtime_work_roots(agent, owner)
    rows = await agent.task_manager.operations_runtime.run(
        partial(_queue_snapshot, agent.task_manager), roots
    )
    by_id = {root.task.task_id: root for root in roots}
    tasks = []
    for row in rows[max(0, offset) : max(0, offset) + max(1, min(limit, 20))]:
        root = by_id[row["root_task_id"]]
        summary = await _runtime_work_root_summary(agent, root)
        tasks.append(
            {
                **summary.model_dump(mode="json"),
                **row,
                "problem_statement": str(root.task.problem_statement or "")[:2000],
            }
        )
    return json.dumps({"agent_id": agent.id, "total": len(rows), "tasks": tasks})


@tool
async def control_task_queue(task_id: str, action: str, reason: str) -> str:
    """Pause, resume or stop another task of the request you are working on, in this agent's own queue.

    A task of the person's other requests is refused: tell the person to ask
    for it in that request's own thread, or to stop it with /stop task
    <task_id> or in Settings -> Tasks. Inspect list_task_queue and task history
    first. Stop cancels attached work and preserves history. Resume never
    grants access, answers a pending question or bypasses a runtime budget
    pause.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    owner, denial = _private_user_scope(agent, resource_name="Task queue")
    if denial:
        return json.dumps(denial)
    if action not in {"pause", "resume", "stop"} or not reason.strip():
        return json.dumps(
            {"error": "Choose pause, resume or stop and provide a reason."}
        )
    # The request this turn works on, from its verified signed context.
    request_id = verified_context_id(agent)
    from custom_agents.label_intent import LABEL_KIND_TASK, LabelIntentError, resolve_target_reference

    try:
        resolved_task_id = resolve_target_reference(
            agent,
            task_id,
            expected_kind=LABEL_KIND_TASK,
            require_open=True,
        )
    except LabelIntentError as exc:
        return json.dumps(
            {
                "error": str(exc),
                "code": exc.code,
                "task_id": task_id,
                "valid_labels": list(exc.valid_labels),
            }
        )
    try:
        info = await agent.task_manager.operations_runtime.run(
            partial(_prepare_control, agent), resolved_task_id, owner, request_id, action, reason
        )
        if action == "stop":
            result = await stop_task_execution(
                agent,
                task_info=info,
                reason=reason,
                cascade_to_subtasks=True,
                canonical_user_id=owner,
                command_id=new_id("queue_control"),
                send_response=False,
            )
            return json.dumps(result, default=str)
        # A4 (C04, C35): Sync lead pause/resume transitions to team_services (UA1_TEAM_VIEW_<team>).
        payload: dict[str, Any] = {"task_id": resolved_task_id, "state": info.state.value}
        if bool(getattr(agent, "is_team_lead", False)):
            from custom_agents.agent_requests import process_host
            from custom_agents.lead_request_controls import pause_own_request, resume_own_request

            if process_host() is None:
                logger.info(
                    "Skipping team_services %s mirror because no Protocol 1 process host is active. "
                    "event=task_queue_team_services_host_unavailable agent_id=%s task_id=%s action=%s",
                    action,
                    getattr(agent, "id", None),
                    resolved_task_id,
                    action,
                )
            else:
                try:
                    team_reply: dict[str, Any] | None = None
                    if action == "pause":
                        team_reply = await pause_own_request(
                            agent, root_task_id=resolved_task_id, reason=reason
                        )
                    elif action == "resume":
                        team_reply = await resume_own_request(
                            agent, root_task_id=resolved_task_id, reason=reason
                        )
                    if isinstance(team_reply, dict) and team_reply.get("outcome") != "ok":
                        outcome = str(team_reply.get("outcome") or "refused")
                        logger.warning(
                            "team_services refused lead %s mirror; local queue state updated. "
                            "event=task_queue_team_services_sync_refused agent_id=%s task_id=%s "
                            "action=%s outcome=%s message=%s",
                            action,
                            getattr(agent, "id", None),
                            resolved_task_id,
                            action,
                            outcome,
                            team_reply.get("message"),
                        )
                        payload["team_view_note"] = f"team record not updated: {outcome}"
                except Exception as exc:
                    logger.warning(
                        "Failed to mirror lead %s to team_services svc.team; local queue state updated. "
                        "event=task_queue_team_services_sync_failed agent_id=%s task_id=%s action=%s error=%s",
                        action,
                        getattr(agent, "id", None),
                        resolved_task_id,
                        action,
                        exc,
                    )
                    payload["team_view_note"] = "team record not updated: sync_failed"
        return json.dumps(payload)
    except (ValueError, PermissionError) as exc:
        return json.dumps({"error": str(exc), "task_id": resolved_task_id})


PROVIDER = ToolProvider(name="task_queue", tools=(list_task_queue, control_task_queue))
