"""Pausing and resuming tasks around access requests, in the agent's process.

``request_access`` pauses its task with a Strands interrupt, and
``task_steering_runtime`` records an ``access_request`` blocker instead of
asking the requester (``ACCESS_REQUEST_INTERRUPT_KIND``). This module:

- **resumes** the task when ``team_services`` delivers a signed protocol 1
  ``access.decision`` on ``work.control.<agent>`` (``handle_access_decision``).
  The frame carries the recorded outcome (Decision 37), while trusted code
  always re-reads ``AccessRequestV1`` from the access store and trusts only
  what the access service recorded (so ``access.decision`` can never grant
  anything unrecorded). A live interrupted turn persists its deterministic
  recovery directive durably before JetStream ACK (matching Step 8 F6) and
  stages its interrupt response; after a restart (no live turn) the task
  resumes from the exact same directive text;
- waits for **every** request of a batch: a workflow's batch of approvals
  pauses once for several requests (``ACCESS_REQUEST_IDS_KEY``), and the task
  resumes only after the last of them is decided (after a restart, its
  directive lists each request's decision and, when refused when applied,
  the reason);
- **finds decisions whose notice never arrived** (``resume_decided_access_waits``,
  on the agent's scheduler pass): an agent's id is new after every restart, and
  a restarted agent of the same type takes over its predecessor's waiting tasks
  (``runtime_recovery``). The check points the task's requests at this agent
  (``AccessRepository.rebind_requests``) so later notices arrive, resumes
  the task when its requests are already decided, and repeats predecessor
  waiting-request cleanup (``withdraw_predecessor_waiting_requests_for_task``)
  for authoritatively held tasks so a late request submitted by a stale holder
  after custody confirmation cannot strand a card. A notice and the check may
  both see one decision; the second finds no blocker and does nothing.

A request belongs to an agent type and a task, not to one process: the
notice is accepted when its request was made by this agent's type for a task
that waits here (the blocker or live interrupt names the request).
Withdrawing the request of a task that ends first, and ending the task's
task-bound grants, is in ``access_runtime`` (``register_task_access_cleanup``).

Nothing here grants access: the grants were created when the person decided,
and every later call is decided again at the access decision point.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from datetime import datetime, timezone
from functools import partial
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from access_control.requests import refused_when_applied_text
from custom_agents.pending_work_runtime import schedule_pending_work
from custom_agents.protocol1_control_work import (
    pending_takeover_from_holder as resolve_pending_takeover_from_holder,
)
from custom_agents.requester_waits import INTERRUPT_RESPONSE_RECOVERY_EVENT
from custom_agents.task_human_interaction_blockers import (
    ACCESS_REQUEST_BLOCKER,
    clear_human_interaction_blocker,
    clear_stale_access_blocker,
    get_human_interaction_blocker,
)
from custom_agents.task_state_transitions import resume_access_wait_from_directive
from custom_messages.contracts.access_v2 import AccessRequestStatus, AccessRequestV1
from custom_messages.contracts.task_v1 import TaskSteering, access_interrupt_request_ids
from custom_messages.enums import (
    TaskHistoryImportance,
    TaskHistoryType,
    TaskSteeringStatus,
    TaskSteeringType,
)

if TYPE_CHECKING:
    from custom_agents.protocol1_control_work import DecodedAccessDecision

logger = logging.getLogger(__name__)

ACCESS_DECISION_RESPONSE_KIND = "access_request_decision"

_EXPECTED_STATES_BY_STATUS: dict[AccessRequestStatus, frozenset[str]] = {
    AccessRequestStatus.GRANTED: frozenset({"granted", "handed_down", "already_held"}),
    AccessRequestStatus.DENIED: frozenset({"denied"}),
    AccessRequestStatus.REFUSED: frozenset({"refused"}),
    AccessRequestStatus.WITHDRAWN: frozenset({"withdrawn"}),
}


def decision_response(request: AccessRequestV1) -> dict[str, Any]:
    """The interrupt answer: derived strictly from the stored ``AccessRequestV1`` (C04).

    Never includes wire-only fields absent on restart, so live recovery
    directives and ``_resume_without_live_turn`` produce byte-identical strings
    for exact-block deduplication in ``add_runtime_resume_directive``.
    A request refused when applied carries its reason; a denied request with a
    stored decision note carries that note.
    """

    response: dict[str, Any] = {
        "kind": ACCESS_DECISION_RESPONSE_KIND,
        "access_request_id": request.request_id,
        "status": request.status.value,
    }
    if request.status is AccessRequestStatus.REFUSED:
        response["reason"] = refused_when_applied_text(request)
    elif request.status is AccessRequestStatus.DENIED:
        note = (request.decision_note or "").strip()
        if note:
            response["note"] = note
    return response


def _matching_interrupt_session(agent: Any, task_id: str, request_id: str) -> tuple[Any | None, Any | None]:
    session = getattr(agent, "_interrupted_turn_sessions", {}).get(task_id)
    if session is None:
        return None, None
    interrupt = next(
        (item for item in session.interrupts if request_id in access_interrupt_request_ids(item.reason)),
        None,
    )
    if interrupt is None:
        return None, None
    return session, interrupt


def _matching_interrupt(agent: Any, task_id: str, request_id: str) -> Any | None:
    _session, interrupt = _matching_interrupt_session(agent, task_id, request_id)
    return interrupt


def _processed_steering_ids(agent: Any) -> set[str]:
    seen = getattr(agent, "_processed_task_steering_ids", None)
    if not isinstance(seen, set):
        seen = set()
        agent._processed_task_steering_ids = seen
    return seen


def _pending_interrupt_responses(agent: Any) -> dict[str, TaskSteering]:
    pending = getattr(agent, "_pending_interrupt_responses", None)
    if not isinstance(pending, dict):
        pending = {}
        agent._pending_interrupt_responses = pending
    return pending


@contextlib.asynccontextmanager
async def _task_lock_for(agent: Any, task_id: str) -> Any:
    """Serialize access-decision handling and recovery per task with Protocol1ControlCoordinator (F1)."""

    control_coord = getattr(agent, "_protocol1_control_coordinator", None)
    if control_coord is not None and callable(getattr(control_coord, "_task_lock_for", None)):
        async with control_coord._task_lock_for(task_id, agent=agent):
            yield
        return
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    custody_coord = getattr(bridge, "custody_coordinator", None) or getattr(
        agent, "_protocol1_custody_coordinator", None
    )
    if custody_coord is not None and callable(getattr(custody_coord, "_task_lock", None)):
        async with custody_coord._task_lock(task_id):
            yield
        return
    locks = getattr(agent, "_access_decision_task_locks", None)
    if not isinstance(locks, dict):
        locks = {}
        agent._access_decision_task_locks = locks
    lock = locks.get(task_id)
    if lock is None:
        lock = asyncio.Lock()
        locks[task_id] = lock
    async with lock:
        yield


def _already_resumed_request(task_info: Any, request_id: str) -> bool:
    """True when ``task_info`` already recorded a resume history entry for ``request_id``."""

    task = getattr(task_info, "task", None)
    history = getattr(task, "execution_history", None) or getattr(task_info, "history", None) or ()
    for entry in history:
        details = getattr(entry, "details", None)
        if not isinstance(details, dict):
            continue
        if details.get("request_id") == request_id and details.get("event") in {
            INTERRUPT_RESPONSE_RECOVERY_EVENT,
            "access_request_task_resume",
        }:
            return True
    return False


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

    found, _missing = _read_requests_with_missing(agent, request_ids)
    return [request.request_id for request in found if request.status is AccessRequestStatus.WAITING]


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


async def _build_access_resume_directive(
    agent: Any,
    request: AccessRequestV1,
    waited: list[str],
) -> str:
    """Build the deterministic resume directive shared by live recovery and restart resume (C04)."""

    if len(waited) > 1:
        found, missing = await agent.task_manager.operations_runtime.run(
            partial(_read_requests_with_missing, agent, waited)
        )
        if missing:
            _log_missing_access_requests(
                agent, task_id=str(request.task_id or "-"), missing_ids=missing, request_ids=waited
            )
            return _missing_request_resume_note(missing, found)
        decisions = [decision_response(item) for item in found]
        return (
            "The access requests this task paused for were decided while it was paused. Continue the task; "
            "for each granted staged change call apply_change with its change_id (it finds its approved request). "
            "Do not ask again for anything denied; ask again for a request refused when applied only with the "
            "corrected target its reason names. Decisions: " + json.dumps(decisions, sort_keys=True)
        )
    return (
        "Your access request was decided while this task was paused. Continue the task using this "
        "decision; call the tool you needed again only if it was granted: "
        + json.dumps(decision_response(request), sort_keys=True)
    )


def _decided_request_for_decision(agent: Any, decision: DecodedAccessDecision) -> AccessRequestV1 | None:
    """Load and verify the stored ``AccessRequestV1`` named by ``decision`` (trusting only the store)."""

    from custom_agents.access_runtime import AuthorizationOff, runtime_requests

    try:
        request = runtime_requests(agent).service.store.get_request(decision.request_id)
    except AuthorizationOff:
        request = None
    problem = None
    if request is None or request.team_id != agent.team_id:
        problem = "unknown_request"
    elif request.status is AccessRequestStatus.WAITING:
        problem = "still_waiting"
    elif (
        not request.requester_agent_type
        or request.requester_agent_type != getattr(agent, "named_agent_type", None)
        or not request.task_id
    ):
        problem = "not_this_agents_task"
    elif str(request.task_id) != decision.task_id:
        problem = "task_id_mismatch"
    if problem is not None:
        logger.warning(
            "Ignored an access.decision notice. event=access_decision_notice_ignored "
            "why=%s request_id=%s task_id=%s agent_id=%s",
            problem,
            decision.request_id,
            decision.task_id,
            agent.id,
        )
        return None
    assert request is not None
    expected_states = _EXPECTED_STATES_BY_STATUS.get(request.status, frozenset())
    if decision.state not in expected_states:
        logger.warning(
            "Wire access.decision state disagreed with stored AccessRequestV1 status; trusting the access store. "
            "event=access_decision_state_mismatch request_id=%s task_id=%s wire_state=%s store_status=%s agent_id=%s",
            request.request_id,
            decision.task_id,
            decision.state,
            request.status.value,
            agent.id,
        )
    return request


async def _clear_stale_access_blocker(agent: Any, task_id: str) -> None:
    manager = agent.task_manager
    await manager.operations_runtime.run(partial(clear_stale_access_blocker, manager), task_id)


async def _resume_live_interrupt(
    agent: Any,
    request: AccessRequestV1,
    *,
    task_id: str,
    session: Any,
    interrupt: Any,
) -> str:
    """Durably persist the recovery directive, then stage the live interrupt answer (C04, Step 8 F6)."""

    waited = access_interrupt_request_ids(interrupt.reason)
    if await _batch_still_waiting(agent, request, waited):
        return "batch_waiting"

    dedupe_key = f"access_resume:{interrupt.interrupt_id}"
    seen = _processed_steering_ids(agent)
    if dedupe_key in seen or bool(getattr(session, "resuming", False)):
        logger.info(
            "Ignored duplicate access.decision for a live interrupt already resuming. "
            "event=access_decision_duplicate_live_resume request_id=%s task_id=%s interrupt_id=%s resuming=%s",
            request.request_id,
            task_id,
            interrupt.interrupt_id,
            bool(getattr(session, "resuming", False)),
        )
        return "duplicate_live_resume"

    manager = agent.task_manager
    run = manager.operations_runtime.run
    recovery_directive = await _build_access_resume_directive(agent, request, waited)
    steering = TaskSteering(
        steering_id=f"access_resume_{request.request_id}",
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=task_id,
        conversation_id=request.conversation_id,
        target_agent_id=agent.id,
        interrupt_responses=[{"interrupt_id": interrupt.interrupt_id, "response": decision_response(request)}],
        status=TaskSteeringStatus.PENDING,
        # One resume per pause: the last two decisions of a batch may both see the batch finished.
        idempotency_key=dedupe_key,
    )

    # Persist the deterministic recovery directive and history entry BEFORE staging in-memory
    # resume and BEFORE JetStream ACK (Step 8 F6), so a crash before _resume_interrupted_task_turn
    # recovers the exact same directive on restart without stacking duplicates (C04).
    await run(manager.append_runtime_resume_directive, task_id, recovery_directive)
    await run(
        manager.append_history_entry,
        task_id,
        "Access decision recorded for live resume.",
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": INTERRUPT_RESPONSE_RECOVERY_EVENT,
            "steering_id": steering.steering_id,
            "request_id": request.request_id,
            "status": request.status.value,
        },
    )

    current_session = getattr(agent, "_interrupted_turn_sessions", {}).get(task_id)
    if current_session is None:
        return await _resume_without_live_turn(agent, request, directive_already_appended=True)
    if dedupe_key in seen or bool(getattr(current_session, "resuming", False)):
        return "duplicate_live_resume"

    current_session.pending_recovery_directive = recovery_directive
    _pending_interrupt_responses(agent)[task_id] = steering
    seen.add(dedupe_key)
    schedule_pending_work(agent)
    logger.info(
        "Staged protocol 1 access.decision for live interrupt resume. "
        "event=access_decision_live_resumed request_id=%s task_id=%s status=%s agent_id=%s",
        request.request_id,
        task_id,
        request.status.value,
        agent.id,
    )
    return "resumed_live"


async def handle_access_decision(
    agent: Any,
    *,
    decision: DecodedAccessDecision,
    pending_takeover_from_holder: str | None = None,
) -> str:
    """Resume the task waiting on a verified protocol 1 ``access.decision`` (A3, C02, C04, Phase 4 Step 7 R2)."""

    from custom_agents.change_review_runtime import (
        handle_change_review_decision,
        is_change_review_decision,
    )

    pending_takeover_from_holder_arg = pending_takeover_from_holder

    remote_decider = getattr(agent, "_remote_access_decider", None)
    if remote_decider is not None:
        raw_status = decision.get("status") if isinstance(decision, Mapping) else getattr(decision, "status", None)
        raw_access_list = (
            raw_status.get("access_list")
            if isinstance(raw_status, Mapping)
            else getattr(raw_status, "access_list", None)
        )
        if isinstance(raw_access_list, Mapping):
            decision_task_id = str(
                decision.get("task_id") if isinstance(decision, Mapping) else getattr(decision, "task_id", "")
            ).strip()
            existing_list = remote_decider.current_task_list(decision_task_id) if decision_task_id else None
            remote_decider.install_task_access_list(
                raw_access_list,
                expected_holder=str(getattr(agent, "id", "") or ""),
                expected_task_id=decision_task_id,
                expected_root_task_id=existing_list.root_task_id if existing_list is not None else None,
                expected_person_ref=existing_list.person if existing_list is not None else None,
                is_system_work=(existing_list is not None and existing_list.person is None),
                at_prefix="/body/status/access_list",
            )

    manager = agent.task_manager
    run = manager.operations_runtime.run
    if await run(partial(is_change_review_decision, agent, decision)):
        return await handle_change_review_decision(
            agent,
            decision=decision,
            pending_takeover_from_holder=pending_takeover_from_holder_arg,
        )
    request = await run(partial(_decided_request_for_decision, agent, decision))
    if request is None:
        return "ignored"

    task_id = str(request.task_id)
    task_info = await run(manager.get_task_info, task_id)
    pending_holder = (
        pending_takeover_from_holder_arg
        if pending_takeover_from_holder_arg is not None
        else resolve_pending_takeover_from_holder(agent, task_id, include_adopted=True, task_info=task_info)
    )
    # C02: Check task_info and in-flight custody takeover BEFORE calling on_access_decided so a
    # set_up_tools run is deferred while adoption restores task_info instead of being stopped.
    if task_info is None and pending_holder is not None:
        from custom_transport.protocol1.durable_receiver import DeferDelivery

        logger.info(
            "Deferring access.decision while custody takeover adoption is in flight. "
            "event=access_decision_deferred_pending_takeover request_id=%s task_id=%s from_holder=%s agent_id=%s",
            request.request_id,
            task_id,
            pending_holder,
            agent.id,
        )
        raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")

    from custom_agents.tool_setup_run_runtime import on_access_decided

    # A set_up_tools run waits for this request together with its setup pages.
    if await on_access_decided(agent, request):
        return "tool_setup_run_handled"

    if task_info is None:
        await _clear_stale_access_blocker(agent, task_id)
        archived = await run(manager.get_task_from_db, task_id)
        if archived is not None:
            logger.info(
                "Ignored access.decision for an archived task. "
                "event=access_decision_task_terminal request_id=%s task_id=%s agent_id=%s",
                request.request_id,
                task_id,
                agent.id,
            )
            return "task_terminal"
        logger.info(
            "No task waits on this access decision. event=access_decision_no_waiting_task request_id=%s task_id=%s",
            request.request_id,
            task_id,
        )
        return "no_waiting_task"

    if await run(manager.is_terminal_state, task_info.state):
        await _clear_stale_access_blocker(agent, task_id)
        logger.info(
            "Ignored access.decision for a terminal task. "
            "event=access_decision_task_terminal request_id=%s task_id=%s state=%s agent_id=%s",
            request.request_id,
            task_id,
            task_info.state.value,
            agent.id,
        )
        return "task_terminal"

    session, interrupt = _matching_interrupt_session(agent, task_id, request.request_id)
    if session is not None and interrupt is not None:
        return await _resume_live_interrupt(
            agent,
            request,
            task_id=task_id,
            session=session,
            interrupt=interrupt,
        )

    return await _resume_without_live_turn(agent, request, task_info=task_info)


async def _resume_without_live_turn(
    agent: Any,
    request: AccessRequestV1,
    *,
    directive_already_appended: bool = False,
    task_info: Any = None,
) -> str:
    """After a restart the paused turn is gone; resume the task from a directive.

    Commits the directive append (when not already appended), ``ACCESS_REQUEST_BLOCKER``
    removal, history entry, ``ProgressState.ACCEPTED`` transition, and front-of-queue
    enqueue in a single atomic ``_persist_runtime_state()`` write (C10) so a crash or
    transient DB error cannot strand a WAITING task across JetStream redelivery.
    """

    manager = agent.task_manager
    run = manager.operations_runtime.run
    task_id = str(request.task_id)
    blocker = await run(partial(get_human_interaction_blocker, manager), task_id)
    waited = access_interrupt_request_ids(blocker) if blocker else []
    if not blocker or blocker.get("kind") != ACCESS_REQUEST_BLOCKER or request.request_id not in waited:
        current_info = task_info if task_info is not None else await run(manager.get_task_info, task_id)
        if (
            current_info is not None
            and await run(manager.is_executing_state, current_info.state)
            and not _already_resumed_request(current_info, request.request_id)
        ):
            from custom_transport.protocol1.durable_receiver import DeferDelivery

            logger.info(
                "Deferring early access.decision while the executing task stages its access wait. "
                "event=access_decision_deferred_wait_not_staged request_id=%s task_id=%s state=%s agent_id=%s",
                request.request_id,
                task_id,
                current_info.state.value,
                agent.id,
            )
            raise DeferDelivery(delay_seconds=0.5, reason="access_wait_not_staged")
        logger.info(
            "No task waits on this access decision. event=access_decision_no_waiting_task request_id=%s task_id=%s",
            request.request_id,
            task_id,
        )
        return "no_waiting_task"
    task_info = await run(manager.get_task_info, task_id)
    if task_info is None or await run(manager.is_terminal_state, task_info.state):
        await run(partial(clear_human_interaction_blocker, manager), task_id)
        return "task_terminal"
    if await _batch_still_waiting(agent, request, waited):
        return "batch_waiting"
    directive = (
        None
        if directive_already_appended
        else await _build_access_resume_directive(agent, request, waited)
    )
    outcome = await run(
        partial(
            resume_access_wait_from_directive,
            manager,
            task_id,
            request_id=request.request_id,
            directive=directive,
            history="Access request decided; the task resumes.",
            history_details={
                "event": "access_request_task_resume",
                "request_id": request.request_id,
                "status": request.status.value,
            },
            timestamp=datetime.now(timezone.utc).isoformat(),
            front=True,
        )
    )
    if outcome == "resumed_from_directive":
        schedule_pending_work(agent)
    elif outcome == "no_waiting_task":
        logger.info(
            "No task waits on this access decision. event=access_decision_no_waiting_task request_id=%s task_id=%s",
            request.request_id,
            task_id,
        )
    return str(outcome)


# How often an agent looks for decided requests whose notice never arrived.
DECIDED_ACCESS_CHECK_SECONDS = 60.0


def _access_waits(agent: Any) -> list[tuple[str, list[str]]]:
    """This agent's unfinished tasks that wait on access requests, with their request ids."""

    manager = agent.task_manager
    waits = []
    for info in manager.list_task_infos():
        if manager.is_terminal_state(info.state):
            continue
        blocker = get_human_interaction_blocker(manager, info.task.task_id)
        if blocker and blocker.get("kind") == ACCESS_REQUEST_BLOCKER:
            waits.append((info.task.task_id, access_interrupt_request_ids(blocker)))
    return waits


def _unfinished_confirmed_task_ids(agent: Any) -> list[str]:
    """This agent's unfinished tasks whose custody confirmation has already cleared."""

    manager = agent.task_manager
    return [
        info.task.task_id
        for info in manager.list_task_infos()
        if not manager.is_terminal_state(info.state) and not getattr(info, "awaiting_custody", False)
    ]


def _settle_requests(
    agent: Any, task_id: str, request_ids: list[str]
) -> tuple[list[AccessRequestV1], list[str], list[str]]:
    """The found requests (rebound to this agent while it holds custody), missing ids, and ids that moved."""

    from custom_agents.access_runtime import rebind_waiting_task_requests

    store, moved = rebind_waiting_task_requests(agent, task_id, request_ids)
    if store is None:
        return [], [], []
    found: list[AccessRequestV1] = []
    missing: list[str] = []
    for request_id in request_ids:
        request = store.get_request(request_id)
        if request is None:
            missing.append(request_id)
        else:
            found.append(request)
    return found, missing, moved


async def _resume_missing_access_wait(
    agent: Any,
    *,
    task_id: str,
    request_ids: list[str],
    missing_ids: list[str],
    decided: list[AccessRequestV1],
) -> bool:
    """Resume a task whose waited access request row(s) vanished from the access store (no row still WAITING)."""

    manager = agent.task_manager
    run = manager.operations_runtime.run
    note = _missing_request_resume_note(missing_ids, decided)
    outcome = await run(
        partial(
            resume_access_wait_from_directive,
            manager,
            task_id,
            request_id=missing_ids[0],
            directive=note,
            history="Waited access request row(s) no longer exist; the task resumes from a note.",
            history_details={
                "event": "access_request_missing_row",
                "missing_request_ids": list(missing_ids),
                "request_ids": list(request_ids),
            },
            timestamp=datetime.now(timezone.utc).isoformat(),
            front=True,
        )
    )
    if outcome == "resumed_from_directive":
        sessions = getattr(agent, "_interrupted_turn_sessions", None)
        if isinstance(sessions, dict):
            session = sessions.pop(task_id, None)
            if session is not None and getattr(session, "strands", None) is not None:
                session.strands.replace_before_next_turn = True
        _pending_interrupt_responses(agent).pop(task_id, None)
        schedule_pending_work(agent)
        _log_missing_access_requests(agent, task_id=task_id, missing_ids=missing_ids, request_ids=request_ids)
        return True
    return False


async def _sweep_finished_task_requests_for_lead(agent: Any) -> None:
    """Catch any waiting requests or setup runs whose finished task missed its archive callback."""

    if not bool(getattr(agent, "is_team_lead", False)):
        return
    archive = getattr(agent.task_manager, "task_archive_repository", None)
    runtime_state_store = getattr(agent.task_manager, "runtime_state_store", None)
    if archive is None and runtime_state_store is None:
        return
    from custom_agents.access_runtime import (
        AuthorizationOff,
        _warned_no_custody_request_ids,
        runtime_requests,
        withdraw_requests_of_finished_tasks,
    )
    from storage.tool_setup_run_repository import run_repository_for_agent

    def _run_sweep() -> list[str]:
        reqs = None
        try:
            reqs = runtime_requests(agent)
        except AuthorizationOff:
            reqs = None
        setup_repo = run_repository_for_agent(agent, optional=True)
        team_id = str(getattr(agent, "team_id", "") or "")
        if reqs is None and (setup_repo is None or not team_id):
            return []
        return withdraw_requests_of_finished_tasks(
            reqs,
            archive,
            team_id=team_id,
            runtime_state_store=runtime_state_store,
            setup_run_repository=setup_repo,
            warned_no_custody_request_ids=_warned_no_custody_request_ids(agent),
        )

    try:
        await agent.task_manager.operations_runtime.run(_run_sweep)
    except Exception:  # noqa: BLE001 - recovery pass continues; next pass retries
        logger.exception(
            "Could not sweep waiting access requests of finished tasks. "
            "event=finished_task_requests_sweep_failed agent_id=%s",
            getattr(agent, "id", None),
        )


async def _cleanup_predecessor_requests_for_confirmed_tasks(agent: Any) -> None:
    """Withdraw stale predecessor waiting requests on confirmed unfinished tasks, isolating errors."""

    from custom_agents.access_runtime import withdraw_predecessor_waiting_requests_for_task

    run = agent.task_manager.operations_runtime.run
    try:
        confirmed_task_ids = await run(partial(_unfinished_confirmed_task_ids, agent))
    except Exception:  # noqa: BLE001 - continue to finished-task sweep
        logger.exception(
            "Could not list confirmed tasks for predecessor request cleanup. "
            "event=predecessor_request_task_list_failed agent_id=%s",
            getattr(agent, "id", None),
        )
        return
    for task_id in confirmed_task_ids:
        try:
            await run(partial(withdraw_predecessor_waiting_requests_for_task, agent, task_id, trigger="recovery"))
        except Exception:  # noqa: BLE001 - isolate task failure so finished-task sweep still runs
            logger.exception(
                "Could not clean up predecessor waiting requests for a task. "
                "event=predecessor_request_cleanup_failed agent_id=%s task_id=%s",
                getattr(agent, "id", None),
                task_id,
            )


async def resume_decided_access_waits(agent: Any, *, now: float | None = None) -> int:
    """Resume this agent's tasks whose access requests were decided without a notice reaching it.

    Runs on every scheduler pass, at most every ``DECIDED_ACCESS_CHECK_SECONDS``
    (see module docstring). Also withdraws any stale predecessor waiting
    requests still bound to an earlier holder on tasks this agent
    authoritatively holds, and sweeps finished-task leftovers on the team lead.
    Each phase and task is isolated so an earlier error is logged and cannot
    skip the periodic sweep. Returns how many tasks it resumed.
    """

    import time

    from custom_agents.access_runtime import AuthorizationOff

    moment = time.monotonic() if now is None else now
    if moment < getattr(agent, "_decided_access_check_after", 0.0):
        return 0
    agent._decided_access_check_after = moment + DECIDED_ACCESS_CHECK_SECONDS
    run = agent.task_manager.operations_runtime.run
    resumed = 0
    try:
        waits = await run(partial(_access_waits, agent))
    except Exception:  # noqa: BLE001 - continue to predecessor cleanup and finished-task sweep
        logger.exception(
            "Could not list waiting access tasks during periodic recovery. "
            "event=access_waits_list_failed agent_id=%s",
            getattr(agent, "id", None),
        )
        waits = []
    auth_off = False
    for task_id, request_ids in waits:
        if not request_ids:
            continue
        try:
            resumed += await _resume_if_decided(agent, task_id, request_ids)
        except AuthorizationOff:
            auth_off = True
            break
        except Exception:  # noqa: BLE001 - isolate task failure so remaining tasks and sweep still run
            logger.exception(
                "Could not check decided access requests for a waiting task. "
                "event=access_wait_resume_check_failed agent_id=%s task_id=%s",
                getattr(agent, "id", None),
                task_id,
            )
    if not auth_off:
        await _cleanup_predecessor_requests_for_confirmed_tasks(agent)
    await _sweep_finished_task_requests_for_lead(agent)
    return resumed


async def resume_live_access_interrupt_if_decided(agent: Any, task_id: str) -> bool:
    """Resume a just-staged live access interrupt when all waited requests are already decided (F1)."""

    from custom_agents.access_runtime import AuthorizationOff

    async with _task_lock_for(agent, task_id):
        session = getattr(agent, "_interrupted_turn_sessions", {}).get(task_id)
        if session is None:
            return False
        access_interrupt = next(
            (item for item in session.interrupts if access_interrupt_request_ids(item.reason)),
            None,
        )
        if access_interrupt is None:
            return False
        waited_ids = access_interrupt_request_ids(access_interrupt.reason)
        if not waited_ids:
            return False

        def _load_waited() -> tuple[list[AccessRequestV1], list[str]]:
            return _read_requests_with_missing(agent, waited_ids)

        try:
            requests, missing_ids = await agent.task_manager.operations_runtime.run(_load_waited)
        except AuthorizationOff:
            return False
        if missing_ids or not requests or any(req.status is AccessRequestStatus.WAITING for req in requests):
            return False
        outcome = await _resume_live_interrupt(
            agent,
            requests[-1],
            task_id=task_id,
            session=session,
            interrupt=access_interrupt,
        )
        return outcome in {"resumed_live", "resumed_from_directive"}


async def _resume_if_decided(agent: Any, task_id: str, request_ids: list[str]) -> int:
    """Point one waiting task's requests here; resume it when all are decided or missing (1 if resumed)."""

    run = agent.task_manager.operations_runtime.run
    requests, missing_ids, moved = await run(partial(_settle_requests, agent, task_id, request_ids))
    if moved:
        logger.warning(
            "Pointed a task's access requests at the agent that now holds it. "
            "event=access_requests_rebound task_id=%s agent_id=%s request_ids=%s",
            task_id,
            agent.id,
            ",".join(moved),
        )
    if (not requests and not missing_ids) or any(
        request.status is AccessRequestStatus.WAITING for request in requests
    ):
        return 0
    async with _task_lock_for(agent, task_id):
        if missing_ids:
            resumed = await _resume_missing_access_wait(
                agent,
                task_id=task_id,
                request_ids=request_ids,
                missing_ids=missing_ids,
                decided=requests,
            )
            return 1 if resumed else 0
        matched_session: Any | None = None
        matched_interrupt: Any | None = None
        matched_request: AccessRequestV1 | None = None
        for request in requests:
            session, interrupt = _matching_interrupt_session(agent, task_id, request.request_id)
            if session is not None and interrupt is not None:
                matched_session = session
                matched_interrupt = interrupt
                matched_request = request
                break
        if matched_session is not None and matched_interrupt is not None and matched_request is not None:
            logger.warning(
                "Found an access decision for a live interrupted turn whose notice never arrived; resuming it. "
                "event=access_decision_found_without_notice task_id=%s agent_id=%s request_ids=%s live=true",
                task_id,
                agent.id,
                ",".join(request_ids),
            )
            outcome = await _resume_live_interrupt(
                agent,
                matched_request,
                task_id=task_id,
                session=matched_session,
                interrupt=matched_interrupt,
            )
            return 1 if outcome in {"resumed_live", "resumed_from_directive"} else 0
        logger.warning(
            "Found an access decision whose notice never reached this agent; resuming the task. "
            "event=access_decision_found_without_notice task_id=%s agent_id=%s request_ids=%s",
            task_id,
            agent.id,
            ",".join(request_ids),
        )
        outcome = await _resume_without_live_turn(agent, requests[-1])
        return 1 if outcome == "resumed_from_directive" else 0


def register_protocol1_access_decision_hook() -> None:
    """Register ``handle_access_decision`` for protocol 1 ``access.decision`` without a module cycle."""

    from custom_agents.protocol1_control_work import register_access_decision_handler

    register_access_decision_handler(handle_access_decision)


__all__ = [
    "ACCESS_DECISION_RESPONSE_KIND",
    "decision_response",
    "handle_access_decision",
    "register_protocol1_access_decision_hook",
    "resume_decided_access_waits",
    "resume_live_access_interrupt_if_decided",
]
