"""Runtime support for the trusted Strands tool surface."""

from custom_tools.runtime_context import bound_task_id
import asyncio
import concurrent.futures
import logging
from typing import TYPE_CHECKING, Any, Literal, NoReturn, Optional

from access_control.entities import PersonPrincipal
from access_control.identity import IdentityRejected
from access_control.ownership import PRIVATE_UPDATE, named_task_access, objective_access
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_agents.pending_work_runtime import AgentStopping, run_as_owned_task
from custom_agents.task_manager_objectives import ObjectiveSaveFailed
from custom_agents.schedule_store import (
    ScheduleStore,
)
from id_generation import (
    new_id,
)
from storage.objective_repository import ObjectiveView

if TYPE_CHECKING:
    from custom_agents.strands_agent import UniversalAgent


logger = logging.getLogger(__name__)


# The control kinds; the tool waits a little longer than their request, so the request's own deadline ends first.
CONTROL_KINDS = {"pause": "agent.pause", "resume": "agent.resume", "exit": "agent.exit"}
CONTROL_WAIT_MARGIN_SECONDS = 5.0


def control_reply_seconds() -> float:
    """How long a control request may take: its kind's lifetime in the contract.

    Read when needed: the contract's generated models cost command-line processes that
    import the tools half a second (``tests/test_gateway_message_host.py``).
    """

    from custom_messages.wire.kinds import KINDS

    return float(max(KINDS[kind].expiry_seconds for kind in CONTROL_KINDS.values()))
_CHECK_AGAIN = "Check its state with query_agent_state(live=true) before asking again."


def _is_self(agent: "UniversalAgent", target_agent: str, target_id: str) -> bool:
    own = {str(agent.id), str(getattr(agent, "name", "") or "")} - {""}
    return target_id == str(agent.id) or target_agent in own


async def _send_control_instruction_payload(
    agent: "UniversalAgent", target_agent: str, instruction: str
) -> str:
    """Pause, resume or stop another agent (``agent.pause``, ``.resume``, ``.exit`` to its address).

    ``target_agent`` is the agent's name or id; names come from the team's agent records
    (``custom_agents.team_directory``). Returns what happened, in words, and says when the
    outcome is unknown: no answer within the request's lifetime, or a refusal after the
    handler started (``handler_failed``), may still be followed by the change. The calling
    agent itself is refused without sending: no agent pauses, resumes or stops itself
    this way (the team lead's own stop would end the manager without the approval a
    restart needs).
    """

    from custom_agents.agent_requests import AgentUnreachable, ask_agent
    from custom_messages.wire.refusals import HANDLER_FAILED
    from custom_transport.protocol1.live import NO_RESPONDERS, RequestRefused, ServiceUnavailable
    from id_generation import new_id

    target_id = agent.runtime_housekeeping.agent_id_by_name.get(target_agent, target_agent)
    if _is_self(agent, target_agent, target_id):
        logger.warning("An agent asked to control itself; nothing was sent. event=agent_control_self_refused "
                       "agent_id=%s instruction=%s", agent.id, instruction)
        restart = (" To restart the manager, plan a restart with plan_runtime_restart."
                   if instruction == "exit" else "")
        return f"{target_agent} is you: an agent does not {instruction} itself with this tool. Nothing was sent.{restart}"
    kind = CONTROL_KINDS[instruction]
    reply_seconds = control_reply_seconds()

    def unknown(why: str, error: BaseException) -> str:
        logger.warning("An agent control's outcome is unknown. event=agent_control_outcome_unknown agent_id=%s "
                       "target=%s instruction=%s error_type=%s error=%s", agent.id, target_id, instruction,
                       type(error).__name__, error)
        return f"{target_agent} {why}, so whether it will {instruction} is unknown. {_CHECK_AGAIN}"

    def unchanged(why: str, error: BaseException) -> str:
        logger.warning("An agent control was not carried out. event=agent_control_unanswered agent_id=%s target=%s "
                       "instruction=%s error_type=%s error=%s", agent.id, target_id, instruction,
                       type(error).__name__, error)
        return f"{target_agent} {why}; nothing was changed there."

    try:
        reply = await ask_agent(agent, kind, {"request_id": new_id("agent_control")}, target_id,
                                timeout=reply_seconds)
    except AgentUnreachable as error:
        return unchanged(f"could not be asked ({error})", error)
    except ServiceUnavailable as error:
        if error.reason == NO_RESPONDERS:
            return unchanged("is not reachable (nothing serves its address)", error)
        return unknown(f"did not answer within {reply_seconds:g} seconds", error)
    except RequestRefused as error:
        if error.code == HANDLER_FAILED:
            return unknown("started handling the request but failed", error)
        return unchanged(f"refused the request ({error.code})", error)
    except Exception as error:  # noqa: BLE001 - such as a reply that fails verification: it may have been handled
        return unknown("gave an answer that could not be read", error)
    outcome = reply.get("outcome")
    if outcome != "ok":
        return f"{target_agent} did not {instruction}: {reply.get('message') or outcome}. Nothing was changed there."
    return f"{target_agent}: {str(reply.get('state', 'done')).replace('_', ' ')}."


def _on_event_loop_thread() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


_SEND_REFUSALS = {
    "event_loop_thread": "the tool ran on the agent's event loop instead of a worker thread",
    "agent_not_running": "the agent is not running",
}
_SHUTTING_DOWN = "the agent is shutting down, so the message was not sent"


def _refuse_tool_send(agent: "UniversalAgent", coroutine: Any, reason: str) -> NoReturn:
    coroutine.close()
    logger.error(
        "An agent tool could not send: it must run in a worker thread of a running agent. "
        "event=agent_tool_send_refused agent_id=%s reason=%s",
        getattr(agent, "id", None),
        reason,
    )
    raise RuntimeError(f"The message was not sent: {_SEND_REFUSALS[reason]}.")


def _run_agent_coroutine(
    agent: "UniversalAgent", coroutine: Any, *, timeout: float = 15.0
) -> Any:
    """Run an agent coroutine from a sync tool's worker thread and wait for it.

    Strands runs sync tools in a worker thread, so a send has finished, or
    failed, before the tool reports it. The send runs on the agent's loop as
    owned work (``pending_work_runtime.run_as_owned_task``): it is refused once
    the agent is stopping, and shutdown cancels and joins it, so a tool whose
    turn was cancelled cannot publish after shutdown started. A send that does
    not finish within ``timeout`` is cancelled, never left running while the
    tool reports a failure. A call from the event loop thread, or with no
    running agent loop, is refused: the send could only run unowned, or on a
    private loop without the agent's connection.
    """
    if _on_event_loop_thread():
        _refuse_tool_send(agent, coroutine, "event_loop_thread")
    runtime_loop = agent.turn_execution.runtime_loop
    if runtime_loop is None or not runtime_loop.is_running():
        _refuse_tool_send(agent, coroutine, "agent_not_running")
    future = asyncio.run_coroutine_threadsafe(
        run_as_owned_task(agent, coroutine, name=f"tool-send:{getattr(agent, 'id', None)}"),
        runtime_loop,
    )
    # The tool shows these errors' text to the model, so each says why plainly
    # (a bare TimeoutError or CancelledError prints as an empty string).
    try:
        return future.result(timeout=timeout)
    except TimeoutError:
        future.cancel()
        logger.warning(
            "An agent tool's send did not finish in time and was cancelled. "
            "event=agent_tool_send_timed_out agent_id=%s timeout_seconds=%s",
            getattr(agent, "id", None),
            timeout,
        )
        raise TimeoutError(f"the send did not finish within {timeout:g} s and was cancelled") from None
    except (AgentStopping, concurrent.futures.CancelledError):
        raise AgentStopping(_SHUTTING_DOWN) from None


def _require_manager_tool(agent: "UniversalAgent", tool_name: str) -> Optional[str]:
    if getattr(agent, "named_agent_type", None) == TEAM_ARCHITECT_AGENT_TYPE:
        return None
    return f"{tool_name} is manager-only; specialists should use task-local task history and digest tools."


class _UnverifiedTask(Exception):
    """The active task has no valid identity, so it reaches no Objective."""


def _task_person(agent: "UniversalAgent") -> Optional[PersonPrincipal]:
    """Whom the active task works for, with roles, from its verified identity only.

    None is work for no person. A task without a valid signed context or
    schedule run identity raises ``_UnverifiedTask`` instead of counting as
    work for no person, which may change the team's Objectives and read the
    tasks of other work for no person.
    """

    from custom_agents.access_runtime import runtime_access, task_person

    try:
        person, _task_id = task_person(agent, runtime_access(agent))
    except (IdentityRejected, RuntimeError) as exc:
        logger.warning(
            "A tool refused a task without a verified identity. "
            "event=task_identity_unverified agent_id=%s task_id=%s reason=%s",
            getattr(agent, "id", None),
            bound_task_id(),
            exc,
        )
        raise _UnverifiedTask(str(exc)) from exc
    return person


def _objective_view(agent: "UniversalAgent") -> Optional[ObjectiveView]:
    """The Objectives the active task may list, or None when it may list none."""

    try:
        person = _task_person(agent)
    except _UnverifiedTask:
        return None
    return ObjectiveView(person_id=person.person_id if person is not None else None)


def _objective_in_view(agent: "UniversalAgent", objective_id: str, *, action: str) -> bool:
    """Whether the active task may read or change (``action``) one Objective.

    Missing and inaccessible Objectives both fail here, so callers cannot
    distinguish another person's record from an unknown id.
    """

    objective = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.objective_coordinator.get_objective, objective_id
    )
    if objective is None:
        return False
    try:
        person = _task_person(agent)
    except _UnverifiedTask:
        return False
    return objective_access(
        person_id=person.person_id if person is not None else None,
        owner_id=objective.owner_canonical_user_id,
        objective_id=objective.objective_id,
        action=action,
        roles=person.roles if person is not None else (),
    ).allowed


def _resolve_objective_id_for_tool(
    agent: "UniversalAgent",
    objective_id: str = "",
    task_id: str = "",
    plan_id: str = "",
    *,
    action: str,
) -> Optional[str]:
    """The Objective a tool call means, if the active task may ``action`` it.

    Found by ``objective_id``, ``plan_id`` or ``task_id``, else from the
    current task. An Objective out of the task's view (another person's, or a
    team Objective it may only read) resolves to None, like one that does not
    exist, so the reply does not reveal it (``ownership.objective_access``).
    """

    resolved: Optional[str]
    if objective_id:
        resolved = objective_id
    elif plan_id:
        resolved = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.objective_coordinator.get_plan_objective_id, plan_id
        )
    else:
        resolved_task_id = task_id or bound_task_id()
        resolved = (
            agent.task_manager.operations_runtime.run_sync(
                agent.task_manager.objective_coordinator.get_task_objective_id, resolved_task_id
            )
            if resolved_task_id
            else None
        )
    if not resolved:
        return None
    return resolved if _objective_in_view(agent, resolved, action=action) else None


def _objective_to_link(
    agent: "UniversalAgent", objective_id: str, task_id: str
) -> tuple[Optional[str], Optional[str]]:
    """The Objective a new schedule or heartbeat item links to, or why it cannot.

    Only the team lead links Objectives. Linking changes the Objective, so the
    task must be allowed to change it. A named Objective it may not change is
    refused as unknown; with none named, the current task's Objective is
    linked when the task may change it, and otherwise nothing is.
    """

    if getattr(agent, "named_agent_type", None) != TEAM_ARCHITECT_AGENT_TYPE:
        return None, None
    resolved = _resolve_objective_id_for_tool(agent, objective_id, task_id, "", action=PRIVATE_UPDATE)
    named = str(objective_id or "").strip()
    if named and not resolved:
        return None, f"Unknown Objective {named!r} for this manager."
    return resolved, None


def _named_task_refusal(
    agent: "UniversalAgent", task_id: str, *, action: str = PRIVATE_UPDATE
) -> Optional[str]:
    """Why the active task may not name ``task_id``, or None.

    For tools that take a task id from the model, to read that task
    (``action=PRIVATE_READ``) or use it as a source of work. Even the current
    task must have a verified identity. Another task must
    work for the same person (``ownership.named_task_access``); its person
    is recorded at admission, read from the archive once it has finished.
    """

    task_id = str(task_id or "").strip()
    if not task_id:
        return None
    try:
        person = _task_person(agent)
    except _UnverifiedTask:
        return "This task has no verified identity, so it cannot name other tasks."
    found, owner = _task_owner(agent, task_id)
    if found and named_task_access(
        person_id=person.person_id if person is not None else None,
        owner_id=owner,
        task_id=task_id,
        action=action,
    ).allowed:
        return None
    return f"Task {task_id} was not found among this person's tasks."


def _task_owner(agent: "UniversalAgent", task_id: str) -> tuple[bool, Optional[str]]:
    """Whether the task exists (live here, or archived by any agent of the team), and its person."""

    manager = agent.task_manager
    info = manager.operations_runtime.run_sync(manager.get_task_info, task_id)
    if info is not None:
        return True, info.owner_person_id
    # Task ids are unique, and a finished task may have been archived by an
    # earlier process of this agent type under another agent id.
    archived = manager.task_archive_repository.get_archived_task(
        task_id, owner_agent_id=None, include_all_agents=True
    )
    if archived is None:
        return False, None
    return True, archived.owner_canonical_user_id


def _link_to_objective(
    agent: "UniversalAgent",
    kind: Literal["schedule", "heartbeat"],
    objective_id: Optional[str],
    item_id: str,
    **link_options: Any,
) -> dict[str, str]:
    """Record a schedule or heartbeat item that now exists on its Objective, if it has one.

    Returns fields for the tool's reply:
    none, or ``objective_link_warning`` when the Objective could not record
    the item. The item stays, since it was made as asked, but an Objective
    that does not list it does not pause or stop it, so the reply says so
    instead of reporting a complete link.
    """

    if not objective_id:
        return {}
    manager = agent.task_manager
    try:
        link = (
            manager.objective_coordinator.link_schedule_to_objective
            if kind == "schedule"
            else manager.objective_coordinator.link_heartbeat_to_objective
        )
        manager.operations_runtime.run_sync(link, objective_id, item_id, **link_options)
    except Exception as exc:
        # The item is already durable. A failed Objective/history write must
        # not report its creation as failed and cause a duplicate on retry.
        logger.exception(
            "Could not confirm a saved item's Objective link. event=objective_link_failed kind=%s item_id=%s objective_id=%s",
            kind,
            item_id,
            objective_id,
        )
        warning = (
            (
                f"{item_id} was saved, but Objective {objective_id} could not record it, so pausing "
                "or closing the Objective will not pause or stop it. Tell the person."
            )
            if isinstance(exc, ObjectiveSaveFailed)
            else (
                f"{item_id} was saved, but its link to Objective {objective_id} could not be confirmed. "
                "Inspect the Objective's links before relying on it to pause or stop this item. Do not create the item again."
            )
        )
        return {"objective_link_warning": warning}
    return {}


def _resolve_heartbeat_source_id(
    agent: "UniversalAgent", explicit_source_id: str = ""
) -> str:
    if explicit_source_id.strip():
        return explicit_source_id.strip()
    current_task_id = bound_task_id()
    task_info = (
        agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.get_task_info, current_task_id
        )
        if current_task_id
        else None
    )
    task_meta = getattr(task_info, "meta", None)
    gateway_context = getattr(task_meta, "gateway_context", None)
    source_id = getattr(gateway_context, "heartbeat_source_id", None)
    if source_id:
        return source_id
    raise ValueError(
        "No heartbeat_source_id was provided and the current task has no gateway heartbeat context."
    )


def _new_conversation_id() -> str:
    return new_id("conversation_id")


def _get_current_task_info(agent: "UniversalAgent"):
    current_task_id = bound_task_id()
    if not current_task_id:
        raise ValueError("No task currently in progress.")
    task_info = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.get_task_info, current_task_id
    )
    if task_info is None:
        raise ValueError(f"Current task info missing for task_id={current_task_id}.")
    return task_info


def _schedule_store(agent: "UniversalAgent") -> ScheduleStore:
    store = agent.stores.schedule_store
    if store is None:
        raise ValueError("ScheduleStore not initialized on this agent.")
    return store
