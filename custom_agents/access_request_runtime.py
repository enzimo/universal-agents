"""Pausing and resuming tasks around durable access-request waits.

``request_access``, ``apply_change``, ``request_access_workflow_approvals``,
``propose_access_change``, and ``mcp_connections(action="propose")`` record a
durable ``access_request`` wait via ``durable_wait_runtime.pause_for_durable_wait``.
This module owns the resolution side:

- **resumes** the task when the gateway reports a decision
  (``AccessRequestResolvedV1``). The message carries only ids: the decision is
  read from the access store and must belong to this agent's type and task.
  Resolution always goes through the single atomic durable path
  (``paused_wait_resume.resume_from_note``), which needs the task's exact
  wait blocker and refuses a task that is executing or finished, so an early
  decision arriving before the pausing turn commits ``WAITING`` is a safe
  no-op and is picked up by ``resume_if_all_decided`` once ``WAITING`` is
  durable;
- waits for **every** request of a batch: a workflow's batch of approvals
  pauses once for several requests (``ACCESS_REQUEST_IDS_KEY``), and the task
  resumes only after the last of them is decided;
- **finds decisions whose notice never arrived** (``resume_decided_access_waits``,
  on the agent's scheduler pass): rebinds the task's requests to this agent id
  (``AccessRepository.rebind_requests``) after restarts/takeovers and resumes
  the task through the same durable path when all waited requests are decided;
- **recovers when a waited row is gone**: a waited request whose row no longer
  exists in the access store does not hold the task; once no request of the
  pause is still waiting, the task resumes from a note naming the missing ids,
  with one structured warning (``event=access_request_missing_row``).

Nothing here grants access: the grants were created when the person decided,
and every later call is decided again at the access decision point.
"""

from __future__ import annotations

import json
import logging
from functools import partial
from typing import Any

from access_control.proposals import ACCESS_PROPOSAL_KIND
from custom_agents import paused_wait_resume
from custom_agents.task_human_interaction_blockers import (
    ACCESS_REQUEST_BLOCKER,
    clear_human_interaction_blocker,
    get_human_interaction_blocker,
)
from custom_messages.contracts.access_v2 import AccessRequestResolvedV1, AccessRequestStatus, AccessRequestV1
from custom_messages.contracts.task_v1 import access_interrupt_request_ids
from custom_messages.enums import TaskHistoryType

logger = logging.getLogger(__name__)

ACCESS_DECISION_RESPONSE_KIND = "access_request_decision"


def decision_response(request: AccessRequestV1) -> dict[str, Any]:
    """Structured summary of one decided access request for the resumed turn."""

    payload: dict[str, Any] = {
        "kind": ACCESS_DECISION_RESPONSE_KIND,
        "access_request_id": request.request_id,
        "status": request.status.value,
    }
    if request.decision is not None:
        payload["decision"] = request.decision.value
    if request.decision_note:
        payload["note"] = request.decision_note
    if request.change is not None:
        payload["change_id"] = request.change.change_id
        payload["change_kind"] = request.change.kind
        payload["applied"] = request.applied_at_utc is not None
        if request.apply_error:
            payload["apply_error"] = request.apply_error
    return payload


def _read_requests_with_missing(agent: Any, request_ids: list[str]) -> tuple[list[AccessRequestV1], list[str]]:
    from custom_agents.access_runtime import runtime_requests

    store = runtime_requests(agent).service.store
    found: list[AccessRequestV1] = []
    missing: list[str] = []
    for request_id in request_ids:
        request = store.get_request(request_id)
        if request is None:
            missing.append(request_id)
        else:
            found.append(request)
    return found, missing


def _missing_request_summary(request_id: str) -> dict[str, Any]:
    return {
        "kind": ACCESS_DECISION_RESPONSE_KIND,
        "access_request_id": request_id,
        "status": "missing",
        "note": "This access request row no longer exists in the access store.",
    }


def _missing_request_resume_note(missing_ids: list[str], decided: list[AccessRequestV1]) -> str:
    """Build the durable resume note when one or more waited access-request rows no longer exist."""

    ids = ", ".join(missing_ids)
    if not decided:
        return (
            f"The access request(s) this task was waiting on ({ids}) no longer exist in the access store. "
            "Do not assume access was granted or applied. Ask for access again if you still need it, "
            "or explain the situation to the requester and continue."
        )
    summaries = [decision_response(item) for item in decided] + [
        _missing_request_summary(request_id) for request_id in missing_ids
    ]
    return (
        f"One or more access requests this task paused for no longer exist in the access store ({ids}), "
        "while the remaining request(s) were decided. Do not assume any missing request was granted or applied; "
        "ask again for anything missing that you still need or tell the requester, call apply_change for each "
        "approved staged change, follow any reviewer notes, and do not ask again for anything denied. Decisions: "
        + json.dumps(summaries, sort_keys=True)
    )


def _log_missing_access_requests(
    agent: Any, *, task_id: str, missing_ids: list[str], request_ids: list[str]
) -> None:
    logger.warning(
        "Waited access request row(s) no longer exist in the access store; resumed task with a missing-request note. "
        "event=access_request_missing_row task_id=%s agent_id=%s missing_request_ids=%s request_ids=%s",
        task_id,
        getattr(agent, "id", "-"),
        ",".join(missing_ids),
        ",".join(request_ids),
    )


def _still_waiting(agent: Any, request_ids: list[str]) -> list[str]:
    """Requests of one pause that nobody has decided yet (read from the access store)."""

    found, _ = _read_requests_with_missing(agent, request_ids)
    return [
        request.request_id
        for request in found
        if request.status is AccessRequestStatus.WAITING
    ]


async def _batch_still_waiting(agent: Any, request: AccessRequestV1, request_ids: list[str]) -> bool:
    """Whether other requests of the same pause still wait for a person (logged)."""

    others = [request_id for request_id in request_ids if request_id != request.request_id]
    if not others:
        return False
    waiting = await agent.task_manager.operations_runtime.run(partial(_still_waiting, agent, others))
    if waiting:
        logger.info(
            "One request of a batch was decided; the task waits for the rest. event=access_batch_partly_decided "
            "request_id=%s task_id=%s still_waiting=%s",
            request.request_id,
            request.task_id,
            ",".join(waiting),
        )
    return bool(waiting)


def _decided_request(agent: Any, message: AccessRequestResolvedV1) -> AccessRequestV1 | None:
    """The decided request the message names, when it is this agent's; None otherwise (logged)."""

    from custom_agents.access_runtime import AuthorizationOff, runtime_requests

    try:
        request = runtime_requests(agent).service.store.get_request(message.request_id)
    except AuthorizationOff:
        request = None
    problem = None
    if request is None or request.team_id != agent.team_id:
        problem = "unknown_request"
    elif request.status is AccessRequestStatus.WAITING:
        problem = "still_waiting"
    elif request.requester_agent_type != getattr(agent, "named_agent_type", None) or not request.task_id:
        # The task's own blocker must also name the request (checked when
        # resuming), so another agent of the type cannot resume it.
        problem = "not_this_agents_task"
    if problem is not None:
        logger.warning(
            "Ignored an access decision notice. event=access_decision_notice_ignored why=%s request_id=%s agent_id=%s",
            problem,
            message.request_id,
            agent.id,
        )
        return None
    return request


def _single_request_resume_directive(request: AccessRequestV1) -> str:
    """Build the durable resume directive for a single decided access, change, or proposal request."""

    summary = json.dumps(decision_response(request), sort_keys=True)
    if request.change is None:
        return (
            "Your access request was decided while this task was paused. Continue the task using this "
            "decision; call the tool you needed again only if it was granted: " + summary
        )
    if request.change.kind == ACCESS_PROPOSAL_KIND:
        if (
            request.status is AccessRequestStatus.GRANTED
            and request.applied_at_utc is not None
            and not request.apply_error
        ):
            return (
                "Your access proposal was approved and applied while this task was paused. "
                "Call get_proposal_status if you need full details, follow any reviewer note, "
                "and continue the task: " + summary
            )
        if request.status is AccessRequestStatus.GRANTED:
            return (
                "Your access proposal was approved while this task was paused, but applying it "
                "failed or did not complete (items were not applied). Read apply_error, call "
                "get_proposal_status if you need full details, and report the failure instead of "
                "assuming the proposal took effect: " + summary
            )
        return (
            "Your access proposal was not approved while this task was paused (nothing was applied). "
            "Follow any reviewer note and continue the task without the denied items: " + summary
        )
    if request.status is AccessRequestStatus.GRANTED:
        return (
            "Your staged change request was approved while this task was paused. Call apply_change again with "
            f"change_id={request.change.change_id!r} to apply the approved plan (it finds this approval), "
            "and follow any reviewer note: " + summary
        )
    return (
        "Your staged change request was decided while this task was paused. Do not apply a denied change; "
        "follow any reviewer note and continue the task: " + summary
    )


def _resume_directive_with_missing(
    agent: Any, request: AccessRequestV1, waited: list[str]
) -> tuple[str, list[str]]:
    """Build the durable resume directive for a decided single or batch wait, returning any missing batch ids."""

    if len(waited) <= 1:
        return _single_request_resume_directive(request), []
    try:
        loaded, missing = _read_requests_with_missing(agent, waited)
        if missing:
            return _missing_request_resume_note(missing, loaded), missing
        summaries = [decision_response(item) for item in loaded]
    except Exception:  # noqa: BLE001 - fall back to request ids if store lookup fails
        summaries = [{"access_request_id": req_id} for req_id in waited]
    return (
        "The access requests this task paused for were decided while it was paused. Continue the task; "
        "for each approved staged change call apply_change with its change_id (it finds its approved request), "
        "follow any reviewer notes, and do not ask again for anything denied. Decisions: "
        + json.dumps(summaries, sort_keys=True),
        [],
    )


async def handle_access_request_resolved(agent: Any, *, message: AccessRequestResolvedV1) -> None:
    """Resume the task that waits on the decided request (see module docstring)."""

    run = agent.task_manager.operations_runtime.run
    request = await run(partial(_decided_request, agent, message))
    if request is None:
        return
    from custom_agents.tool_setup_run_runtime import on_access_decided

    # A set_up_tools run waits for this request together with its setup pages.
    if await on_access_decided(agent, request):
        return
    await _resume_waiting_task(agent, request)


async def _resume_waiting_task(agent: Any, request: AccessRequestV1) -> bool:
    """Atomically resume a task waiting on ``request`` via ``paused_wait_resume.resume_from_note``."""

    manager = agent.task_manager
    run = manager.operations_runtime.run
    task_id = str(request.task_id)
    blocker = await run(partial(get_human_interaction_blocker, manager), task_id)
    waited = access_interrupt_request_ids(blocker) if blocker else []
    if not blocker or blocker.get("kind") != ACCESS_REQUEST_BLOCKER or request.request_id not in waited:
        logger.info(
            "No task waits on this access decision. event=access_decision_no_waiting_task request_id=%s task_id=%s",
            request.request_id,
            task_id,
        )
        return False
    task_info = await run(manager.get_task_info, task_id)
    if task_info is None or await run(manager.is_terminal_state, task_info.state):
        await run(partial(clear_human_interaction_blocker, manager), task_id)
        return False
    if await run(manager.is_executing_state, task_info.state):
        logger.info(
            "Skipped access wait resume while task is executing (will be picked up once WAITING commits). "
            "event=access_decision_task_executing request_id=%s task_id=%s state=%s",
            request.request_id,
            task_id,
            task_info.state.value,
        )
        return False
    if await _batch_still_waiting(agent, request, waited):
        return False
    directive, missing = await run(partial(_resume_directive_with_missing, agent, request, waited))
    wait_id = str(blocker.get("wait_id") or request.request_id)
    history_details: dict[str, Any] = {
        "event": "access_request_task_resume",
        "request_id": request.request_id,
        "status": request.status.value,
    }
    if missing:
        history_details["missing_request_ids"] = list(missing)
    resumed = await paused_wait_resume.resume_from_note(
        agent,
        task_id=task_id,
        kind=ACCESS_REQUEST_BLOCKER,
        wait_id=wait_id,
        note=directive,
        history="Access request decided; the task resumes.",
        history_details=history_details,
        entry_type=TaskHistoryType.TASK_EVENT,
        wake=True,
    )
    if resumed and missing:
        _log_missing_access_requests(agent, task_id=task_id, missing_ids=missing, request_ids=waited)
    return resumed


async def _resume_with_missing_requests(
    agent: Any,
    *,
    task_id: str,
    request_ids: list[str],
    missing_ids: list[str],
    decided: list[AccessRequestV1],
) -> bool:
    """Resume a task whose waited access request row(s) no longer exist in the access store."""

    manager = agent.task_manager
    run = manager.operations_runtime.run
    blocker = await run(partial(get_human_interaction_blocker, manager), task_id)
    waited = access_interrupt_request_ids(blocker) if blocker else []
    if (
        not blocker
        or blocker.get("kind") != ACCESS_REQUEST_BLOCKER
        or not waited
        or set(waited) != set(request_ids)
    ):
        return False
    task_info = await run(manager.get_task_info, task_id)
    if task_info is None or await run(manager.is_terminal_state, task_info.state):
        await run(partial(clear_human_interaction_blocker, manager), task_id)
        return False
    if await run(manager.is_executing_state, task_info.state):
        return False
    note = _missing_request_resume_note(missing_ids, decided)
    wait_id = str(blocker.get("wait_id") or missing_ids[0])
    resumed = await paused_wait_resume.resume_from_note(
        agent,
        task_id=task_id,
        kind=ACCESS_REQUEST_BLOCKER,
        wait_id=wait_id,
        note=note,
        history="Waited access request row no longer exists; the task resumes.",
        history_details={
            "event": "access_request_missing_row",
            "missing_request_ids": list(missing_ids),
            "request_ids": list(request_ids),
        },
        entry_type=TaskHistoryType.TASK_EVENT,
        wake=True,
    )
    if resumed:
        _log_missing_access_requests(agent, task_id=task_id, missing_ids=missing_ids, request_ids=request_ids)
    return resumed


async def resume_if_all_decided(agent: Any, *, task_id: str, request_ids: list[str]) -> bool:
    """Check immediately after ``WAITING`` commits whether every waited request was already decided or missing."""

    from custom_agents.access_runtime import AuthorizationOff

    if not request_ids:
        return False
    run = agent.task_manager.operations_runtime.run
    try:
        loaded, missing = await run(partial(_read_requests_with_missing, agent, request_ids))
    except AuthorizationOff:
        return False
    if any(req.status is AccessRequestStatus.WAITING for req in loaded):
        return False
    if missing:
        return await _resume_with_missing_requests(
            agent,
            task_id=task_id,
            request_ids=request_ids,
            missing_ids=missing,
            decided=loaded,
        )
    if not loaded:
        return False
    logger.info(
        "Access request(s) were already decided before WAITING committed; resuming immediately. "
        "event=access_decision_already_settled task_id=%s agent_id=%s request_ids=%s",
        task_id,
        getattr(agent, "id", "-"),
        ",".join(request_ids),
    )
    return await _resume_waiting_task(agent, loaded[-1])


# How often an agent looks for decided requests whose notice never arrived.
DECIDED_ACCESS_CHECK_SECONDS = 60.0


def _access_waits(agent: Any) -> list[tuple[str, list[str]]]:
    """This agent's unfinished tasks that wait on access requests, with their request ids."""

    manager = agent.task_manager
    waits = []
    for info in manager.list_task_infos():
        if manager.is_terminal_state(info.state) or manager.is_executing_state(info.state):
            continue
        blocker = get_human_interaction_blocker(manager, info.task.task_id)
        if blocker and blocker.get("kind") == ACCESS_REQUEST_BLOCKER:
            waits.append((info.task.task_id, access_interrupt_request_ids(blocker)))
    return waits


def _settle_requests(
    agent: Any, request_ids: list[str]
) -> tuple[list[AccessRequestV1], list[str], list[str]]:
    """The requests (pointed at this agent first), any missing ids, and the ids that moved."""

    from custom_agents.access_runtime import runtime_requests

    store = runtime_requests(agent).service.store
    moved = store.rebind_requests(
        agent.team_id, request_ids, agent_type=agent.named_agent_type, to_agent_id=agent.id
    )
    found, missing = _read_requests_with_missing(agent, request_ids)
    return found, missing, moved


async def resume_decided_access_waits(agent: Any, *, now: float | None = None) -> int:
    """Resume this agent's tasks whose access requests were decided without a notice reaching it.

    Runs on every scheduler pass, at most every ``DECIDED_ACCESS_CHECK_SECONDS``
    (see module docstring). Returns how many tasks it resumed.
    """

    import time

    from custom_agents.access_runtime import AuthorizationOff

    moment = time.monotonic() if now is None else now
    if moment < getattr(agent, "_decided_access_check_after", 0.0):
        return 0
    agent._decided_access_check_after = moment + DECIDED_ACCESS_CHECK_SECONDS
    run = agent.task_manager.operations_runtime.run
    resumed = 0
    for task_id, request_ids in await run(partial(_access_waits, agent)):
        if not request_ids:
            continue
        try:
            resumed += await _resume_if_decided(agent, task_id, request_ids)
        except AuthorizationOff:
            return resumed
    return resumed


async def _resume_if_decided(agent: Any, task_id: str, request_ids: list[str]) -> int:
    """Point one waiting task's requests here; resume it when all are decided or missing (1 if resumed).

    Checks persisted task custody before rebinding so a stale holder skips tasks
    another agent took over or released. Because custody lives in the runtime
    state store while access requests live in the access store, the check and
    rebind cannot share a single transaction; that few-millisecond cross-store
    window is accepted.
    """

    from custom_agents.task_custody import holds_task_custody

    run = agent.task_manager.operations_runtime.run
    if not await run(partial(holds_task_custody, agent, task_id)):
        logger.info(
            "Skipping access wait recovery for a task another agent now holds or released. "
            "event=access_wait_recovery_skipped_custody_lost task_id=%s agent_id=%s",
            task_id,
            agent.id,
        )
        return 0
    requests, missing, moved = await run(partial(_settle_requests, agent, request_ids))
    if moved:
        logger.warning(
            "Pointed a task's access requests at the agent that now holds it. "
            "event=access_requests_rebound task_id=%s agent_id=%s request_ids=%s",
            task_id,
            agent.id,
            ",".join(moved),
        )
    if any(request.status is AccessRequestStatus.WAITING for request in requests):
        return 0
    if missing:
        resumed = await _resume_with_missing_requests(
            agent,
            task_id=task_id,
            request_ids=request_ids,
            missing_ids=missing,
            decided=requests,
        )
        return 1 if resumed else 0
    if not requests:
        return 0
    logger.warning(
        "Found an access decision whose notice never reached this agent; resuming the task. "
        "event=access_decision_found_without_notice task_id=%s agent_id=%s request_ids=%s",
        task_id,
        agent.id,
        ",".join(request_ids),
    )
    resumed = await _resume_waiting_task(agent, requests[-1])
    return 1 if resumed else 0


__all__ = [
    "ACCESS_DECISION_RESPONSE_KIND",
    "DECIDED_ACCESS_CHECK_SECONDS",
    "decision_response",
    "handle_access_request_resolved",
    "resume_decided_access_waits",
    "resume_if_all_decided",
]
