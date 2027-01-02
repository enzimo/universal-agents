"""Pausing and resuming tasks around change reviews, in the agent's process (Phase 4 Step 7 R2).

``ask_about_change`` sends a signed protocol 1 ``access.request`` with
``what.type == "change_review"`` and pauses its task with a local Strands
interrupt (``CHANGE_REVIEW_INTERRUPT_KIND``). ``task_steering_runtime`` records
a ``change_review`` blocker instead of asking the requester. This module:

- **resumes** the task when ``team_services`` delivers a signed protocol 1
  ``access.decision`` (``change_decided``, ``change_not_decided``, ``withdrawn``,
  or ``refused``) on ``work.control.<agent>`` (``handle_change_review_decision``).
  When the team's ``ChangeCaseStore`` is readable locally, trusted code re-reads
  the stored ``ChangeCaseRecord`` and trusts only what was persisted; on a remote
  worker host without direct DB access, the verified ``access.decision`` frame
  carries ``choice``, ``note``, and ``seen_version`` as specified by the protocol
  1 contract. Live interrupted turns persist a deterministic recovery directive
  BEFORE JetStream ACK (Step 8 F6) so live recovery and restart resume produce
  byte-identical directives;
- **finds decisions whose notice never arrived** (``resume_decided_change_reviews``,
  on the agent's scheduler pass): rebinds open ``asked`` reviews to the current
  holder via ``ChangeCaseStore.rebind_reviews_for_task`` and resumes any task
  whose stored case is already decided, expired, or withdrawn;
- **withdraws** open change reviews when their task ends or stops
  (``withdraw_task_change_reviews``).

Works regardless of whether authorization is enabled or disabled.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from functools import partial
from typing import Any

from custom_agents._ports import PENDING_WORK_RUNTIME_PORT
from runtime_settings.requester_waits import INTERRUPT_RESPONSE_RECOVERY_EVENT
from custom_agents._ports import TASK_HUMAN_BLOCKERS_PORT
from runtime_settings.task_blocker_rules import (
    CHANGE_REVIEW_DECISION_RESPONSE_KIND,
    blocker_change_review_request_id,
    is_change_review_blocker,
)
from custom_agents._ports import TASK_STATE_TRANSITIONS_PORT
from custom_messages.contracts.task_v1 import (
    CHANGE_REVIEW_CASE_ID_KEY,
    CHANGE_REVIEW_REQUEST_ID_KEY,
    TaskSteering,
    change_review_interrupt_request_id,
)
from custom_messages.enums import (
    TaskHistoryImportance,
    TaskHistoryType,
    TaskSteeringStatus,
    TaskSteeringType,
)
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.change_cases import ChangeCaseRecord, ChangeCaseStore
from storage.change_ledger import CaseState

logger = logging.getLogger(__name__)

# How often an agent checks the store for decided change reviews whose notice never arrived.
DECIDED_CHANGE_REVIEW_CHECK_SECONDS = 60.0

_TERMINAL_CASE_STATES = frozenset(
    {
        CaseState.KEPT,
        CaseState.USED,
        CaseState.STOPPED,
        CaseState.EXPIRED,
        CaseState.WITHDRAWN,
    }
)
_CASE_STATE_TO_CHOICE: dict[CaseState, str] = {
    CaseState.KEPT: "keep_current",
    CaseState.USED: "use_change",
    CaseState.STOPPED: "stop_request",
}
_WITHDRAWN_BY_VALUES = frozenset({"lead", "task_ended", "person_message"})
_CHANGE_DECISION_STATES = frozenset({"change_decided", "change_not_decided"})


def change_case_store_for_agent(agent: Any) -> ChangeCaseStore | None:
    """Return a cached ``ChangeCaseStore`` for ``agent``'s configured team DB, or ``None`` if unavailable."""

    cached = getattr(agent, "_change_case_store", None)
    if isinstance(cached, ChangeCaseStore):
        return cached
    storage_settings = getattr(agent, "storage_settings", None)
    if storage_settings is None:
        manager = getattr(agent, "task_manager", None)
        storage_settings = getattr(manager, "storage_settings", None)
        if storage_settings is None:
            runtime_state_store = getattr(manager, "runtime_state_store", None)
            storage_settings = getattr(runtime_state_store, "storage_settings", None)
    if storage_settings is None:
        return None
    backend = getattr(storage_settings, "backend", None)
    if backend not in (STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_POSTGRES):
        return None
    if backend == STORAGE_BACKEND_SQLITE and not getattr(storage_settings, "sqlite_path", None):
        return None
    if backend == STORAGE_BACKEND_POSTGRES and not getattr(storage_settings, "postgres_dsn", None):
        return None
    try:
        store = ChangeCaseStore(storage_settings)
    except Exception:  # noqa: BLE001 - remote/memory-only test hosts may not have a team DB
        logger.debug("ChangeCaseStore unavailable for agent %s.", getattr(agent, "id", "-"), exc_info=True)
        return None
    try:
        agent._change_case_store = store
    except (AttributeError, TypeError):
        pass
    return store


def decision_response_from_case(case: ChangeCaseRecord) -> dict[str, Any]:
    """Build the deterministic interrupt answer strictly from a stored ``ChangeCaseRecord``."""

    review_request_id = str(case.review_request_id or "")
    base: dict[str, Any] = {
        "kind": CHANGE_REVIEW_DECISION_RESPONSE_KIND,
        CHANGE_REVIEW_REQUEST_ID_KEY: review_request_id,
        "case_id": case.case_id,
    }
    if case.state in _CASE_STATE_TO_CHOICE:
        choice = str(case.decision or "").strip() or _CASE_STATE_TO_CHOICE[case.state]
        response = {**base, "status": "change_decided", "choice": choice}
        if choice == "use_change" and case.version_shown:
            response["seen_version"] = str(case.version_shown)
        note = str(case.decision_note or "").strip()
        if note:
            response["note"] = note
        return response
    if case.state is CaseState.EXPIRED:
        return {**base, "status": "change_not_decided"}
    response = {**base, "status": "withdrawn"}
    decided_by = str(case.decided_by or "").strip()
    note = str(case.decision_note or "").strip()
    if decided_by in _WITHDRAWN_BY_VALUES:
        response["by"] = decided_by
    elif note in _WITHDRAWN_BY_VALUES:
        response["by"] = note
    if note and note not in _WITHDRAWN_BY_VALUES:
        response["note"] = note
    return response


def decision_response_from_wire(decision: Any, *, case_id: str) -> dict[str, Any]:
    """Build the exact same deterministic interrupt answer from a verified ``access.decision`` frame."""

    base: dict[str, Any] = {
        "kind": CHANGE_REVIEW_DECISION_RESPONSE_KIND,
        CHANGE_REVIEW_REQUEST_ID_KEY: decision.request_id,
        "case_id": case_id,
    }
    if decision.state == "change_decided":
        choice = str(decision.choice or "").strip()
        response = {**base, "status": "change_decided", "choice": choice}
        if choice == "use_change" and decision.seen_version:
            response["seen_version"] = str(decision.seen_version)
        note = str(decision.note or "").strip()
        if note:
            response["note"] = note
        return response
    if decision.state == "change_not_decided":
        return {**base, "status": "change_not_decided"}
    if decision.state == "withdrawn":
        response = {**base, "status": "withdrawn"}
        if decision.withdrawn_by:
            response["by"] = str(decision.withdrawn_by)
        return response
    response = {**base, "status": "refused"}
    if decision.refused_code:
        response["code"] = str(decision.refused_code)
    if decision.refused_message:
        response["message"] = str(decision.refused_message)
    return response


def _instruction_for_response(response: Mapping[str, Any]) -> str:
    status = str(response.get("status") or "").strip()
    choice = str(response.get("choice") or "").strip()
    if status == "change_decided":
        if choice == "use_change":
            seen_version = str(response.get("seen_version") or "").strip()
            if seen_version:
                return (
                    f"The person chose to use your planned change. Re-send the exact same planned change "
                    f"once now (seen_version={seen_version})."
                )
            return "The person chose to use your planned change. Re-send the exact same planned change once now."
        if choice == "keep_current":
            return "The person chose to keep the current stored record. Leave it as it is and continue the task."
        if choice == "stop_request":
            return "The person chose to stop this request. Do not make further changes."
    if status == "change_not_decided":
        return (
            "Nobody decided this change review before its deadline; the change was not made. "
            "Continue the task and tell the person in your reply."
        )
    if status == "withdrawn":
        by = str(response.get("by") or "").strip()
        if by == "person_message":
            return (
                "This change review was withdrawn because the person sent a new message in the thread. "
                "Read the person's message before deciding what to do next."
            )
        return "This change review was withdrawn before a decision was made; the change was not made."
    if status == "refused":
        return str(response.get("message") or "This change review request was refused.")
    return "Continue the task using this change-review outcome."


def format_change_review_tool_result(response: Mapping[str, Any]) -> str:
    """Serialize a change-review decision response as compact JSON for ``ask_about_change``."""

    payload: dict[str, Any] = {
        "status": str(response.get("status") or "waiting"),
        "request_id": str(response.get(CHANGE_REVIEW_REQUEST_ID_KEY) or response.get("request_id") or ""),
        "case_id": str(response.get("case_id") or ""),
    }
    for key in ("choice", "seen_version", "note", "by", "code", "message"):
        value = response.get(key)
        if value is not None and str(value).strip():
            payload[key] = str(value).strip()
    payload["instruction"] = _instruction_for_response(response)
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def build_change_review_resume_directive(response: Mapping[str, Any]) -> str:
    """Build the deterministic resume directive shared by live recovery and restart resume."""

    clean = {k: v for k, v in response.items() if v is not None}
    instruction = _instruction_for_response(clean)
    return (
        "Your change review was resolved while this task was paused. "
        f"{instruction} Decision: {json.dumps(clean, sort_keys=True, ensure_ascii=False)}"
    )


def _matching_interrupt_session(agent: Any, task_id: str, request_id: str) -> tuple[Any | None, Any | None]:
    session = agent.turn_execution.interrupted_turn_sessions.get(task_id)
    if session is None:
        return None, None
    interrupt = next(
        (item for item in session.interrupts if change_review_interrupt_request_id(item.reason) == request_id),
        None,
    )
    if interrupt is None:
        return None, None
    return session, interrupt


def _already_resumed_change_review(task_info: Any, request_id: str) -> bool:
    task = getattr(task_info, "task", None)
    history = getattr(task, "execution_history", None) or getattr(task_info, "history", None) or ()
    for entry in history:
        details = getattr(entry, "details", None)
        if not isinstance(details, dict):
            continue
        if details.get("request_id") == request_id and details.get("event") in {
            INTERRUPT_RESPONSE_RECOVERY_EVENT,
            "change_review_task_resume",
        }:
            return True
    return False


def is_change_review_decision(agent: Any, decision: Any) -> bool:
    """Whether ``decision`` belongs to a change review rather than an access request."""

    if decision.state in _CHANGE_DECISION_STATES:
        return True
    if decision.state == "withdrawn" and decision.withdrawn_by == "person_message":
        return True
    if decision.state == "refused" and decision.refused_code == "not_own_case":
        return True
    inflight = getattr(agent, "_inflight_change_review_calls", None)
    if isinstance(inflight, Mapping) and decision.request_id in inflight.values():
        return True
    _session, interrupt = _matching_interrupt_session(agent, decision.task_id, decision.request_id)
    if interrupt is not None:
        return True
    manager = getattr(agent, "task_manager", None)
    if manager is not None:
        blocker = TASK_HUMAN_BLOCKERS_PORT.require().get_human_interaction_blocker(manager, decision.task_id)
        if is_change_review_blocker(blocker, decision.request_id):
            return True
    store = change_case_store_for_agent(agent)
    team_id = str(getattr(agent, "team_id", "") or "")
    if store is not None and team_id:
        try:
            if store.get_by_review_request_id(team_id, decision.request_id) is not None:
                return True
        except Exception:  # noqa: BLE001
            logger.debug(
                "Could not check ChangeCaseStore while routing access.decision request_id=%s.",
                decision.request_id,
                exc_info=True,
            )
    return False


def _load_case_for_decision(agent: Any, decision: Any) -> tuple[ChangeCaseRecord | None, str | None]:
    """Load and validate a stored ``ChangeCaseRecord`` when the local DB has it.

    Returns ``(case, problem)``. When the local store has no row for
    ``decision.request_id`` (for example, a remote worker host), returns
    ``(None, None)`` so the caller can fall back to the verified wire decision
    if a matching local pause/blocker exists.
    """

    store = change_case_store_for_agent(agent)
    team_id = str(getattr(agent, "team_id", "") or "")
    if store is None or not team_id:
        return None, None
    case = store.get_by_review_request_id(team_id, decision.request_id)
    if case is None:
        return None, None
    if case.team_id != team_id:
        return None, "team_mismatch"
    if case.state not in _TERMINAL_CASE_STATES:
        return None, "still_waiting"
    if case.task_id and str(case.task_id) != decision.task_id:
        return None, "task_id_mismatch"
    agent_type = getattr(agent, "named_agent_type", None)
    if case.requester_agent_type and agent_type and case.requester_agent_type != agent_type:
        return None, "not_this_agents_task"
    return case, None


async def _clear_stale_blocker(agent: Any, task_id: str) -> None:
    manager = agent.task_manager
    await manager.operations_runtime.run(partial(TASK_HUMAN_BLOCKERS_PORT.require().clear_stale_change_review_blocker, manager), task_id)


async def _resume_live_change_review_interrupt(
    agent: Any,
    response: dict[str, Any],
    *,
    task_id: str,
    conversation_id: str | None,
    session: Any,
    interrupt: Any,
) -> str:
    """Durably persist the recovery directive, then stage the live interrupt answer (Step 8 F6)."""

    request_id = str(response.get(CHANGE_REVIEW_REQUEST_ID_KEY) or "")
    dedupe_key = f"change_review_resume:{interrupt.interrupt_id}"
    seen = agent.turn_execution.processed_task_steering_ids
    if dedupe_key in seen or bool(getattr(session, "resuming", False)):
        logger.info(
            "Ignored duplicate change-review access.decision for a live interrupt already resuming. "
            "event=change_review_decision_duplicate_live_resume request_id=%s task_id=%s interrupt_id=%s",
            request_id,
            task_id,
            interrupt.interrupt_id,
        )
        return "duplicate_live_resume"

    manager = agent.task_manager
    run = manager.operations_runtime.run
    recovery_directive = build_change_review_resume_directive(response)
    steering = TaskSteering(
        steering_id=f"change_review_resume_{request_id}",
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=task_id,
        conversation_id=conversation_id,
        target_agent_id=agent.id,
        interrupt_responses=[{"interrupt_id": interrupt.interrupt_id, "response": response}],
        status=TaskSteeringStatus.PENDING,
        idempotency_key=dedupe_key,
    )

    await run(manager.append_runtime_resume_directive, task_id, recovery_directive)
    await run(
        manager.append_history_entry,
        task_id,
        "Change review decision recorded for live resume.",
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": INTERRUPT_RESPONSE_RECOVERY_EVENT,
            "steering_id": steering.steering_id,
            "request_id": request_id,
            "case_id": str(response.get("case_id") or ""),
            "status": str(response.get("status") or ""),
            "choice": str(response.get("choice") or ""),
        },
    )

    current_session = agent.turn_execution.interrupted_turn_sessions.get(task_id)
    if current_session is None:
        return await _resume_change_review_without_live_turn(
            agent,
            response,
            task_id=task_id,
            directive_already_appended=True,
        )
    if dedupe_key in seen or bool(getattr(current_session, "resuming", False)):
        return "duplicate_live_resume"

    current_session.pending_recovery_directive = recovery_directive
    agent.turn_execution.pending_interrupt_responses[task_id] = steering
    seen.add(dedupe_key)
    PENDING_WORK_RUNTIME_PORT.require().schedule_pending_work(agent)
    logger.info(
        "Staged protocol 1 change-review access.decision for live interrupt resume. "
        "event=change_review_decision_live_resumed request_id=%s case_id=%s task_id=%s status=%s choice=%s agent_id=%s",
        request_id,
        str(response.get("case_id") or ""),
        task_id,
        str(response.get("status") or ""),
        str(response.get("choice") or "-"),
        agent.id,
    )
    return "resumed_live"


async def _resume_change_review_without_live_turn(
    agent: Any,
    response: dict[str, Any],
    *,
    task_id: str,
    directive_already_appended: bool = False,
    task_info: Any = None,
) -> str:
    """After a restart the paused turn is gone; resume the task from a deterministic directive."""

    manager = agent.task_manager
    run = manager.operations_runtime.run
    request_id = str(response.get(CHANGE_REVIEW_REQUEST_ID_KEY) or "")
    blocker = await run(partial(TASK_HUMAN_BLOCKERS_PORT.require().get_human_interaction_blocker, manager), task_id)
    if not is_change_review_blocker(blocker, request_id):
        current_info = task_info if task_info is not None else await run(manager.get_task_info, task_id)
        if (
            current_info is not None
            and await run(manager.is_executing_state, current_info.state)
            and not _already_resumed_change_review(current_info, request_id)
        ):
            from storage.protocol1_durable_types import DeferDelivery

            logger.info(
                "Deferring early change-review access.decision while the executing task stages its wait. "
                "event=change_review_decision_deferred_wait_not_staged request_id=%s task_id=%s state=%s agent_id=%s",
                request_id,
                task_id,
                current_info.state.value,
                agent.id,
            )
            raise DeferDelivery(delay_seconds=0.5, reason="change_review_wait_not_staged")
        logger.info(
            "No task waits on this change-review decision. "
            "event=change_review_decision_no_waiting_task request_id=%s task_id=%s",
            request_id,
            task_id,
        )
        return "no_waiting_task"

    task_info = await run(manager.get_task_info, task_id)
    if task_info is None or await run(manager.is_terminal_state, task_info.state):
        await run(partial(TASK_HUMAN_BLOCKERS_PORT.require().clear_human_interaction_blocker, manager), task_id)
        return "task_terminal"

    directive = None if directive_already_appended else build_change_review_resume_directive(response)
    outcome = await run(
        partial(
            TASK_STATE_TRANSITIONS_PORT.require().resume_change_review_wait_from_directive,
            manager,
            task_id,
            request_id=request_id,
            directive=directive,
            history="Change review decided; the task resumes.",
            history_details={
                "event": "change_review_task_resume",
                "request_id": request_id,
                "case_id": str(response.get("case_id") or ""),
                "status": str(response.get("status") or ""),
                "choice": str(response.get("choice") or ""),
            },
            timestamp=datetime.now(timezone.utc).isoformat(),
            front=True,
        )
    )
    if outcome == "resumed_from_directive":
        PENDING_WORK_RUNTIME_PORT.require().schedule_pending_work(agent)
    elif outcome == "no_waiting_task":
        logger.info(
            "No task waits on this change-review decision. "
            "event=change_review_decision_no_waiting_task request_id=%s task_id=%s",
            request_id,
            task_id,
        )
    return str(outcome)


async def handle_change_review_decision(
    agent: Any,
    *,
    decision: Any,
    pending_takeover_from_holder: str | None = None,
) -> str:
    """Resume the task waiting on a verified protocol 1 change-review ``access.decision``."""

    from custom_agents._ports import PROTOCOL1_CONTROL_WORK_PORT

    manager = agent.task_manager
    run = manager.operations_runtime.run
    task_id = decision.task_id
    case, problem = await run(partial(_load_case_for_decision, agent, decision))
    if problem is not None:
        logger.warning(
            "Ignored a change-review access.decision notice. event=change_review_decision_notice_ignored "
            "why=%s request_id=%s task_id=%s agent_id=%s",
            problem,
            decision.request_id,
            task_id,
            agent.id,
        )
        return "ignored"

    task_info = await run(manager.get_task_info, task_id)
    pending_holder = (
        pending_takeover_from_holder
        if pending_takeover_from_holder is not None
        else PROTOCOL1_CONTROL_WORK_PORT.require().pending_takeover_from_holder(agent, task_id, include_adopted=True, task_info=task_info)
    )
    if task_info is None and pending_holder is not None:
        from storage.protocol1_durable_types import DeferDelivery

        logger.info(
            "Deferring change-review access.decision while custody takeover adoption is in flight. "
            "event=change_review_decision_deferred_pending_takeover request_id=%s task_id=%s from_holder=%s agent_id=%s",
            decision.request_id,
            task_id,
            pending_holder,
            agent.id,
        )
        raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")

    session, interrupt = _matching_interrupt_session(agent, task_id, decision.request_id)
    blocker = await run(partial(TASK_HUMAN_BLOCKERS_PORT.require().get_human_interaction_blocker, manager), task_id) if task_info is not None else None
    blocker_matches = is_change_review_blocker(blocker, decision.request_id)

    if case is not None:
        response = decision_response_from_case(case)
        conversation_id = case.conversation_id or getattr(getattr(task_info, "meta", None), "conversation_id", None)
    else:
        case_id = ""
        if interrupt is not None and isinstance(interrupt.reason, dict):
            case_id = str(interrupt.reason.get(CHANGE_REVIEW_CASE_ID_KEY) or "").strip()
        elif blocker_matches and isinstance(blocker, dict):
            case_id = str(blocker.get(CHANGE_REVIEW_CASE_ID_KEY) or "").strip()
        if interrupt is None and not blocker_matches:
            if (
                task_info is not None
                and await run(manager.is_executing_state, task_info.state)
                and not _already_resumed_change_review(task_info, decision.request_id)
            ):
                from storage.protocol1_durable_types import DeferDelivery

                raise DeferDelivery(delay_seconds=0.5, reason="change_review_wait_not_staged")
            logger.warning(
                "Ignored a change-review access.decision notice with no matching stored case or pause. "
                "event=change_review_decision_notice_ignored why=unknown_case request_id=%s task_id=%s agent_id=%s",
                decision.request_id,
                task_id,
                agent.id,
            )
            return "ignored"
        response = decision_response_from_wire(decision, case_id=case_id)
        conversation_id = getattr(getattr(task_info, "meta", None), "conversation_id", None)

    if task_info is None:
        await _clear_stale_blocker(agent, task_id)
        archived = await run(manager.get_task_from_db, task_id)
        if archived is not None:
            logger.info(
                "Ignored change-review access.decision for an archived task. "
                "event=change_review_decision_task_terminal request_id=%s task_id=%s agent_id=%s",
                decision.request_id,
                task_id,
                agent.id,
            )
            return "task_terminal"
        logger.info(
            "No task waits on this change-review decision. "
            "event=change_review_decision_no_waiting_task request_id=%s task_id=%s",
            decision.request_id,
            task_id,
        )
        return "no_waiting_task"

    if await run(manager.is_terminal_state, task_info.state):
        await _clear_stale_blocker(agent, task_id)
        logger.info(
            "Ignored change-review access.decision for a terminal task. "
            "event=change_review_decision_task_terminal request_id=%s task_id=%s state=%s agent_id=%s",
            decision.request_id,
            task_id,
            task_info.state.value,
            agent.id,
        )
        return "task_terminal"

    if session is not None and interrupt is not None:
        return await _resume_live_change_review_interrupt(
            agent,
            response,
            task_id=task_id,
            conversation_id=conversation_id,
            session=session,
            interrupt=interrupt,
        )

    return await _resume_change_review_without_live_turn(
        agent,
        response,
        task_id=task_id,
        task_info=task_info,
    )


async def resume_live_change_review_interrupt_if_decided(agent: Any, task_id: str) -> bool:
    """Resume a just-staged live change-review interrupt if the stored case was already decided (F1)."""

    store = change_case_store_for_agent(agent)
    team_id = str(getattr(agent, "team_id", "") or "")
    if store is None or not team_id:
        return False
    from custom_agents._ports import VERIFIED_SENDER_ACCESS_PORT

    async with VERIFIED_SENDER_ACCESS_PORT.require().task_lock_for(agent, task_id):
        session = agent.turn_execution.interrupted_turn_sessions.get(task_id)
        if session is None:
            return False
        interrupt = next(
            (item for item in session.interrupts if change_review_interrupt_request_id(item.reason)),
            None,
        )
        if interrupt is None:
            return False
        request_id = change_review_interrupt_request_id(interrupt.reason)
        if not request_id:
            return False
        case = await agent.task_manager.operations_runtime.run(
            partial(store.get_by_review_request_id, team_id, request_id)
        )
        if case is None or case.state not in _TERMINAL_CASE_STATES:
            return False
        response = decision_response_from_case(case)
        outcome = await _resume_live_change_review_interrupt(
            agent,
            response,
            task_id=task_id,
            conversation_id=case.conversation_id or None,
            session=session,
            interrupt=interrupt,
        )
        return outcome in {"resumed_live", "resumed_from_directive"}


def _change_review_waits(agent: Any) -> list[tuple[str, str, str]]:
    """This agent's unfinished tasks waiting on a change review: ``(task_id, review_request_id, case_id)``."""

    from storage.task_runtime_state import is_task_finished_for_manager

    manager = agent.task_manager
    waits: list[tuple[str, str, str]] = []
    for info in manager.list_task_infos():
        if is_task_finished_for_manager(manager, info.task.task_id, info.state):
            continue
        blocker = TASK_HUMAN_BLOCKERS_PORT.require().get_human_interaction_blocker(manager, info.task.task_id)
        if is_change_review_blocker(blocker):
            assert isinstance(blocker, dict)
            rid = blocker_change_review_request_id(blocker)
            cid = str(blocker.get(CHANGE_REVIEW_CASE_ID_KEY) or "").strip()
            if rid:
                waits.append((info.task.task_id, rid, cid))
    return waits


def rebind_change_reviews_for_task(agent: Any, task_id: str) -> list[str]:
    """Point open ``asked`` change reviews of ``task_id`` at ``agent.id`` while it holds custody."""

    from custom_agents._ports import TASK_CUSTODY_PORT

    store = change_case_store_for_agent(agent)
    team_id = str(getattr(agent, "team_id", "") or "")
    agent_id = str(getattr(agent, "id", "") or "")
    if store is None or not team_id or not agent_id or not TASK_CUSTODY_PORT.require().holds_task_custody(agent, task_id):
        return []
    moved = store.rebind_reviews_for_task(team_id, task_id, agent_id, now=datetime.now(timezone.utc))
    if moved:
        logger.warning(
            "Pointed a task's change reviews at the agent that now holds it. "
            "event=change_reviews_rebound task_id=%s agent_id=%s request_ids=%s",
            task_id,
            agent_id,
            ",".join(moved),
        )
    return moved


def withdraw_task_change_reviews(
    agent: Any,
    task_id: str,
    *,
    expected_requester_agent_id: str | None = None,
    by: str = "task_ended",
) -> list[ChangeCaseRecord]:
    """Withdraw open ``asked`` change reviews owned by ``task_id`` when it ends or stops."""

    store = change_case_store_for_agent(agent)
    team_id = str(getattr(agent, "team_id", "") or "")
    if store is None or not team_id or not task_id:
        return []
    try:
        withdrawn = store.withdraw_reviews_for_task(
            team_id,
            task_id,
            now=datetime.now(timezone.utc),
            expected_requester_agent_id=expected_requester_agent_id,
            by=by,
        )
    except Exception:  # noqa: BLE001 - task cleanup must continue
        logger.exception(
            "Could not withdraw open change reviews for an ended task. "
            "event=change_review_task_end_withdraw_failed task_id=%s agent_id=%s",
            task_id,
            getattr(agent, "id", "-"),
        )
        return []
    if withdrawn:
        logger.info(
            "Withdrew open change reviews for an ended task. "
            "event=change_reviews_withdrawn_on_task_end task_id=%s agent_id=%s count=%s case_ids=%s",
            task_id,
            getattr(agent, "id", "-"),
            len(withdrawn),
            ",".join(item.case_id for item in withdrawn),
        )
    return withdrawn


async def resume_decided_change_reviews(agent: Any, *, now: float | None = None) -> int:
    """Scheduler-pass safety net: rebind open reviews and resume tasks whose cases are already decided."""

    moment = time.monotonic() if now is None else now
    if moment < getattr(agent, "_decided_change_review_check_after", 0.0):
        return 0
    agent._decided_change_review_check_after = moment + DECIDED_CHANGE_REVIEW_CHECK_SECONDS
    store = change_case_store_for_agent(agent)
    team_id = str(getattr(agent, "team_id", "") or "")
    if store is None or not team_id:
        return 0
    run = agent.task_manager.operations_runtime.run
    try:
        waits = await run(partial(_change_review_waits, agent))
    except Exception:  # noqa: BLE001
        logger.exception(
            "Could not list waiting change-review tasks during periodic recovery. "
            "event=change_review_waits_list_failed agent_id=%s",
            getattr(agent, "id", None),
        )
        return 0

    resumed = 0
    for task_id, review_request_id, case_id in waits:
        try:
            resumed += await _resume_change_review_if_decided(agent, store, team_id, task_id, review_request_id, case_id)
        except Exception:  # noqa: BLE001
            logger.exception(
                "Could not check decided change review for a waiting task. "
                "event=change_review_wait_resume_check_failed agent_id=%s task_id=%s request_id=%s",
                getattr(agent, "id", None),
                task_id,
                review_request_id,
            )
    return resumed


async def _resume_change_review_if_decided(
    agent: Any,
    store: ChangeCaseStore,
    team_id: str,
    task_id: str,
    review_request_id: str,
    case_id: str,
) -> int:
    run = agent.task_manager.operations_runtime.run
    await run(partial(rebind_change_reviews_for_task, agent, task_id))

    def _load() -> ChangeCaseRecord | None:
        found = store.get_by_review_request_id(team_id, review_request_id)
        if found is None and case_id:
            found = store.get_case(team_id, case_id)
        return found

    case = await run(_load)
    if case is None or case.state not in _TERMINAL_CASE_STATES:
        return 0
    response = decision_response_from_case(case)
    # Bind the waiting blocker's review_request_id unconditionally so a case_id fallback
    # match recovers any stale blocker (F5).
    response[CHANGE_REVIEW_REQUEST_ID_KEY] = review_request_id
    from custom_agents._ports import VERIFIED_SENDER_ACCESS_PORT

    async with VERIFIED_SENDER_ACCESS_PORT.require().task_lock_for(agent, task_id):
        session, interrupt = _matching_interrupt_session(agent, task_id, review_request_id)
        if session is not None and interrupt is not None:
            logger.warning(
                "Found a change-review decision for a live interrupted turn whose notice never arrived; resuming it. "
                "event=change_review_decision_found_without_notice task_id=%s agent_id=%s request_id=%s live=true",
                task_id,
                agent.id,
                review_request_id,
            )
            outcome = await _resume_live_change_review_interrupt(
                agent,
                response,
                task_id=task_id,
                conversation_id=case.conversation_id or None,
                session=session,
                interrupt=interrupt,
            )
            return 1 if outcome in {"resumed_live", "resumed_from_directive"} else 0
        logger.warning(
            "Found a change-review decision whose notice never reached this agent; resuming the task. "
            "event=change_review_decision_found_without_notice task_id=%s agent_id=%s request_id=%s",
            task_id,
            agent.id,
            review_request_id,
        )
        outcome = await _resume_change_review_without_live_turn(
            agent,
            response,
            task_id=task_id,
        )
        return 1 if outcome == "resumed_from_directive" else 0


__all__ = [
    "DECIDED_CHANGE_REVIEW_CHECK_SECONDS",
    "build_change_review_resume_directive",
    "change_case_store_for_agent",
    "decision_response_from_case",
    "decision_response_from_wire",
    "format_change_review_tool_result",
    "handle_change_review_decision",
    "is_change_review_decision",
    "rebind_change_reviews_for_task",
    "resume_decided_change_reviews",
    "resume_live_change_review_interrupt_if_decided",
    "withdraw_task_change_reviews",
]
