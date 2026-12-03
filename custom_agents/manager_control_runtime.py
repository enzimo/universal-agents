"""Shared runtime task-control and verified-person helpers for relayed agent controls.

Step 8 moved gateway task inventory/cancel, task progress/probe, and objective
controls onto ``svc.team`` on ``team_services`` (``team_services.tasks``,
``team_services.objectives``). This module retains only the shared agent-side
helpers still used by ``relayed_task_controls.py`` (``tasks.list``,
``tasks.list_finished``, ``tasks.remove``, ``tasks.purge``),
``runtime_task_controls.py``, and ``retired_gateway_commands.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Optional

from access_control.authority_verifier import IdentityRejected, REFUSAL_WRONG_ISSUER
from access_control.ownership import RESOURCE_TASK, private_access
from custom_agents.control_runtime import stop_task_execution
from custom_agents.execution_lanes import runs_in_parallel_lane
from custom_agents.task_context_runtime import context_verifier
from custom_agents.task_human_interaction_blockers import (
    answer_held,
    blocker_request_ids,
    get_human_interaction_blocker,
    is_timed_wait_blocker,
)
from custom_agents.timed_waits import wait_status_summary
from custom_messages.contracts.control_v1 import (
    RuntimeWorkCancellationReceipt,
    RuntimeWorkChildSummary,
    RuntimeWorkSummary,
)
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.enums import ProgressState


@dataclass(frozen=True)
class CommandPerson:
    """The person a gateway command acts for, taken only from its signed context."""

    canonical_user_id: str
    team_id: str
    roles: tuple[str, ...]


def verified_command_person(
    agent: Any, msg_meta: MessageMeta
) -> tuple[Optional[CommandPerson], Optional[str]]:
    """The command's person from its gateway-signed authority token, or why it is refused."""

    gateway_context = getattr(msg_meta, "gateway_context", None)
    signed = getattr(gateway_context, "task_context", None)
    refusal: Optional[str] = None
    verified = None
    try:
        verified = context_verifier(agent).verify_root_task(
            signed,
            team_id=str(getattr(agent, "team_id", "") or ""),
            require_issuer="gateway",
        )
    except IdentityRejected as exc:
        if exc.code == REFUSAL_WRONG_ISSUER:
            refusal = "sender_not_gateway"
        else:
            refusal = f"unsigned_sender: {exc}"
    else:
        if not verified.is_gateway_issued:
            refusal = "sender_not_gateway"
        elif not verified.person_id:
            refusal = "person_required"
        elif not verified.person_roles:
            refusal = "active_team_membership_required"
    if refusal is not None or verified is None:
        agent._logger.warning(
            "[%s] Refused a gateway command without a valid gateway-signed person. "
            "event=manager_command_sender_refused reason=%s claimed_person_id=%s",
            getattr(agent, "id", None),
            refusal,
            getattr(gateway_context, "canonical_user_id", None),
        )
        return None, refusal
    claimed = str(getattr(gateway_context, "canonical_user_id", "") or "").strip()
    if claimed and claimed != verified.person_id:
        agent._logger.warning(
            "[%s] A gateway command names a person its authority token does not; using the verified one. "
            "event=manager_command_person_mismatch claimed_person_id=%s person_id=%s",
            getattr(agent, "id", None),
            claimed,
            verified.person_id,
        )
    return (
        CommandPerson(
            canonical_user_id=str(verified.person_id),
            team_id=verified.team_id,
            roles=tuple(verified.person_roles),
        ),
        None,
    )


def _latest_task_activity(task_info: Any) -> tuple[Optional[str], Optional[str]]:
    entries = list(getattr(task_info.task, "execution_history", None) or [])
    if entries:
        latest = max(
            entries, key=lambda entry: str(getattr(entry, "timestamp", "") or "")
        )
        summary = " ".join(str(getattr(latest, "summary", "") or "").split())
        return getattr(latest, "timestamp", None), summary[:240] or None
    states = list(getattr(task_info.task, "task_state", None) or [])
    if states:
        state, timestamp = states[-1]
        return timestamp, f"Task state changed to {getattr(state, 'value', state)}."
    return None, None


def _runtime_work_owner_matches(task_info: Any, canonical_user_id: str) -> bool:
    """Whether the person may see the task: its owner is the one recorded at admission."""

    return private_access(
        person_id=canonical_user_id,
        owner_id=task_info.owner_person_id,
        resource_type=RESOURCE_TASK,
        resource_id=task_info.task.task_id,
    ).allowed


async def _runtime_work_root_summary(agent: Any, root: Any) -> RuntimeWorkSummary:
    task_manager = agent.task_manager
    root_task_id = root.task.task_id
    latest_activity_at, latest_activity = _latest_task_activity(root)
    pending_pause = await task_manager.operations_runtime.run(
        task_manager.get_pending_recoverable_pause, root_task_id
    )
    pending_query = await task_manager.operations_runtime.run(
        task_manager.get_latest_pending_task_query, root_task_id
    )
    human_blocker = await task_manager.operations_runtime.run(
        partial(get_human_interaction_blocker, task_manager), root_task_id
    )
    blocker = None
    if pending_pause is not None:
        blocker = pending_pause.friendly_reason or "Waiting for operator guidance."
    elif pending_query is not None:
        blocker = pending_query.message
    elif human_blocker is not None:
        request_ids = blocker_request_ids(human_blocker)
        if request_ids:
            blocker = (
                "Waiting for a person to decide access request(s) in the Inbox: "
                + ", ".join(request_ids)
                + "."
            )
        elif is_timed_wait_blocker(human_blocker):
            blocker = wait_status_summary(
                human_blocker,
                held=answer_held(human_blocker, getattr(agent, "id", None)),
            )
        else:
            blocker = "Waiting for required input."
    elif root.state == ProgressState.WAITING:
        blocker = "Waiting for delegated work or required input."
    graph = await task_manager.operations_runtime.run(
        task_manager.get_execution_graph_task_infos, root_task_id
    )
    children: list[RuntimeWorkChildSummary] = []
    for child in graph:
        if child.task.task_id == root_task_id:
            continue
        child_updated_at = (
            child.task.task_state[-1][1] if child.task.task_state else None
        )
        children.append(
            RuntimeWorkChildSummary(
                task_id=child.task.task_id,
                state=child.state,
                target_agent_name=getattr(child.meta, "to_agent_name", None),
                target_named_agent_type=getattr(
                    child.meta, "to_named_agent_type", None
                ),
                last_updated_at=child_updated_at,
            )
        )
    return RuntimeWorkSummary(
        root_task_id=root_task_id,
        state=root.state,
        is_parallel=runs_in_parallel_lane(task_manager, root),
        session_key=None,
        conversation_id=getattr(root.meta, "conversation_id", None),
        objective_id=await task_manager.operations_runtime.run(
            task_manager.get_task_objective_id, root_task_id
        ),
        objective_work_session_id=getattr(root.meta, "objective_work_session_id", None),
        plan_id=await task_manager.operations_runtime.run(
            task_manager.get_task_plan_id, root_task_id
        ),
        latest_activity_at=latest_activity_at,
        latest_activity=latest_activity,
        blocker=blocker,
        children=sorted(children, key=lambda child: child.task_id),
    )


async def _runtime_work_roots(agent: Any, canonical_user_id: str) -> list[Any]:
    task_manager = agent.task_manager
    roots: dict[str, Any] = {}
    for task_info in await task_manager.operations_runtime.run(
        task_manager.list_task_infos
    ):
        if await task_manager.operations_runtime.run(
            task_manager.is_terminal_state, task_info.state
        ):
            continue
        if not _runtime_work_owner_matches(task_info, canonical_user_id):
            continue
        root_task_id = (
            await task_manager.operations_runtime.run(
                task_manager.resolve_root_task_id, task_info.task.task_id
            )
            or task_info.task.task_id
        )
        root = (
            await task_manager.operations_runtime.run(
                task_manager.get_task_info, root_task_id
            )
            or task_info
        )
        if _runtime_work_owner_matches(root, canonical_user_id):
            roots[root_task_id] = root
    return sorted(
        roots.values(),
        key=lambda item: str(
            item.task.task_state[-1][1] if item.task.task_state else ""
        ),
        reverse=True,
    )


async def _cancel_runtime_work_roots(
    agent: Any,
    *,
    roots: list[Any],
    command: Any,
    person: CommandPerson,
) -> list[RuntimeWorkCancellationReceipt]:
    receipts: list[RuntimeWorkCancellationReceipt] = []
    for root in roots:
        root_task_id = root.task.task_id
        try:
            result = await stop_task_execution(
                agent,
                task_info=root,
                reason=command.reason,
                cascade_to_subtasks=True,
                canonical_user_id=person.canonical_user_id,
                command_id=command.command_id,
            )
            durable_cancellation_recorded = bool(
                result.get("durable_cancellation_recorded")
            )
            receipts.append(
                RuntimeWorkCancellationReceipt(
                    root_task_id=root_task_id,
                    confirmed=durable_cancellation_recorded,
                    cancelled_task_count=int(result.get("cancelled_task_count") or 0),
                    stop_signals_sent=int(result.get("stop_signals_sent") or 0),
                    unconfirmed_worker_count=int(
                        result.get("unconfirmed_worker_count") or 0
                    ),
                    message=(
                        "Execution graph cancelled locally and its restart barrier was persisted."
                        if durable_cancellation_recorded
                        else "Execution graph cancelled locally, but its restart barrier could not be persisted."
                    ),
                )
            )
        except Exception as exc:
            agent._logger.exception(
                "Runtime work cancellation failed. root_task_id=%s command_id=%s",
                root_task_id,
                command.command_id,
            )
            receipts.append(
                RuntimeWorkCancellationReceipt(
                    root_task_id=root_task_id,
                    confirmed=False,
                    message=str(exc),
                )
            )
    return receipts
