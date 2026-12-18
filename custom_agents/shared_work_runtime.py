"""Agent-side runtime lifecycle for ``shared_work(action="wait")`` pauses and ``wait.ended`` delivery (A3, CP9).

Follows release/0.10's local Strands interrupt runtime (matching ``timed_wait_runtime`` and
``tool_setup_run_runtime``):

- **Begin** (``stage_shared_work_wait`` / ``finish_shared_work_wait``, called around the
  ``WAITING`` transition in ``task_steering_runtime.send_interrupt_request_for_result``):
  writes the ``shared_work_wait_started`` history entry and the ``shared_work_wait`` blocker
  record atomically via ``record_blocker_with_history`` *before* ``ProgressState.WAITING`` is
  saved, then wakes the scheduler loop so the end-time fallback timer knows about ``ends_by``.
- **Inbound ``wait.ended``** (``handle_wait_ended``, called from ``protocol1_control_work``
  after verifying ``team_services`` sender + team + agent audience):
  - **Early arrival (C03)**: when ``wait.ended`` races ahead of the turn unwinding into
    ``ProgressState.WAITING`` (task is non-terminal, wait has not ended yet, and no matching
    ``shared_work_wait`` blocker is persisted yet), raises ``DeferDelivery`` so JetStream
    redelivers once the turn pauses.
  - **Matching active wait**: hands the structured answer to the live paused turn
    (``paused_wait_resume.hand_answer_to_paused_turn``) or, after a restart/dropped turn,
    resumes via ``paused_wait_resume.resume_from_note``. If ``ended.why == "claim_granted"``
    and ``claim.ends_at`` is already in the past, marks ``claim_already_expired=True`` so
    the model is told the claim already expired before it resumed.
  - **Already ended or terminal task**: if a late ``claim_granted`` arrives after the
    end-time fallback already resumed the task (or after the task ended), releases the
    unwanted claim with ``shared_work.release`` (best effort) and acknowledges the frame.
- **End-time fallback** (``resume_due_shared_work_waits``): if ``ends_by`` plus a short grace
  passes without ``wait.ended``, resumes the task with ``why="timed_out"`` and records
  ``shared_work_wait_ended`` so any later ``claim_granted`` is released immediately.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Optional

from runtime_settings.timed_wait_rules import parse_utc
from custom_agents.agent_requests import ask_team
from custom_agents.liveness_observation import MAX_SCHEDULER_SLEEP_SECONDS
from custom_agents._ports import PAUSED_WAIT_RESUME_PORT
from storage.task_records import WaitLogSpec
from custom_agents._ports import PENDING_WORK_RUNTIME_PORT
from ua_kernel.shared_work_text import (
    EXTERNAL_TEXT_NOTICE,
    SHARED_WORK_WAIT_ENDED_EVENT,
    SHARED_WORK_WAIT_KIND,
    SHARED_WORK_WAIT_RESPONSE_KIND,
    SHARED_WORK_WAIT_STARTED_EVENT,
    sanitize_seen_note,
)
from custom_agents.task_authority import (
    extract_authority_token_from_meta,
    match_root_task_authority,
)
from custom_agents._ports import TASK_HUMAN_BLOCKERS_PORT
from runtime_settings.task_blocker_rules import (
    SHARED_WORK_WAIT_BLOCKER,
    answer_held,
    is_shared_work_wait_blocker,
)
from custom_agents._ports import TASK_STATE_TRANSITIONS_PORT
from custom_messages.contracts.task_v1 import TaskSteering
from custom_messages.enums import ProgressState, TaskSteeringStatus, TaskSteeringType
from id_generation import new_id

logger = logging.getLogger(__name__)

# Grace after ends_by before local end-time fallback resumes a wait without wait.ended.
FALLBACK_GRACE_SECONDS = 5.0
# Stuck-task grace window beyond ends_by before task_waiting_on_nothing flags an unresumed wait.
OVERDUE_GRACE_SECONDS = 60.0
# C39(a) / C42: Narrow defer budget for unmatched waits and other-blocker waits (well below
# agent_control max_deliveries=20), plus a generous pausing budget when the running step has
# registered this exact (task_id, wait_id) and is about to pause on it (~6 min with 30s cap).
MAX_WAIT_ENDED_DEFERS = 6
MAX_WAIT_ENDED_DEFER_SECONDS = 60.0
MAX_PAUSING_WAIT_ENDED_DEFERS = 18
_MAX_ENDED_BEFORE_PAUSE_MARKERS = 512

_SHARED_WORK_WAIT_LOG = WaitLogSpec(
    label="shared-work-wait",
    dropped_event="shared_work_wait_paused_turn_dropped",
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _lock(agent: Any, task_id: str) -> asyncio.Lock:
    locks: dict[str, asyncio.Lock] | None = getattr(agent, "_shared_work_wait_locks", None)
    if locks is None:
        locks = {}
        agent._shared_work_wait_locks = locks
    return locks.setdefault(task_id, asyncio.Lock())


def _wake_scheduler(agent: Any) -> None:
    wake = agent.pending_work.scheduler_wake
    if wake is not None:
        wake.set()


def _pausing_waits_set(agent: Any) -> set[tuple[str, str]]:
    s: set[tuple[str, str]] | None = getattr(agent, "_shared_work_waits_pausing", None)
    if s is None:
        s = set()
        agent._shared_work_waits_pausing = s
    return s


def mark_wait_pausing(agent: Any, task_id: str, wait_id: str) -> None:
    """Mark ``(task_id, wait_id)`` as registered at svc.team and about to pause this step (C42)."""

    if task_id and wait_id:
        _pausing_waits_set(agent).add((str(task_id), str(wait_id)))


def clear_wait_pausing(agent: Any, task_id: str, wait_id: str) -> None:
    """Clear the pausing marker once the wait is staged or aborted without pausing (C42)."""

    s: set[tuple[str, str]] | None = getattr(agent, "_shared_work_waits_pausing", None)
    if s is not None:
        s.discard((str(task_id), str(wait_id)))


def is_wait_pausing(agent: Any, task_id: str, wait_id: str) -> bool:
    """True while the active step is still unwinding toward pausing on ``wait_id`` (C42)."""

    s: set[tuple[str, str]] | None = getattr(agent, "_shared_work_waits_pausing", None)
    return bool(s and (str(task_id), str(wait_id)) in s)


def _ended_before_pause_map(agent: Any) -> dict[tuple[str, str], tuple[dict[str, Any], bool]]:
    m: dict[tuple[str, str], tuple[dict[str, Any], bool]] | None = getattr(
        agent, "_shared_work_waits_ended_before_pause", None
    )
    if m is None:
        m = {}
        agent._shared_work_waits_ended_before_pause = m
    return m


def _mark_wait_ended_before_pause(
    agent: Any,
    task_id: str,
    wait_id: str,
    *,
    ended: Mapping[str, Any],
    handed_on: bool,
) -> None:
    """Record a local backstop ending when a wait ran out its defer budget before staging (C42, C47)."""

    if not task_id or not wait_id:
        return
    m = _ended_before_pause_map(agent)
    key = (str(task_id), str(wait_id))
    if len(m) >= _MAX_ENDED_BEFORE_PAUSE_MARKERS and key not in m:
        m.clear()
    m[key] = (dict(ended), bool(handed_on))


def _pop_wait_ended_before_pause(
    agent: Any, task_id: str, wait_id: str
) -> Optional[tuple[dict[str, Any], bool]]:
    m: dict[tuple[str, str], tuple[dict[str, Any], bool]] | None = getattr(
        agent, "_shared_work_waits_ended_before_pause", None
    )
    if m is None:
        return None
    return m.pop((str(task_id), str(wait_id)), None)


def ends_by_of(blocker: Mapping[str, Any]) -> Optional[datetime]:
    raw = blocker.get("ends_by")
    if not isinstance(raw, str) or not raw.strip():
        return None
    return parse_utc(raw)


def shared_work_wait_running(blocker: Mapping[str, Any], now: datetime) -> bool:
    """True while the wait's saved ``ends_by`` plus overdue grace has not passed (task_wait_reasons)."""

    ends_by = ends_by_of(blocker)
    if ends_by is None:
        return False
    moment = now.astimezone(timezone.utc)
    return ends_by + timedelta(seconds=OVERDUE_GRACE_SECONDS) > moment


def is_shared_work_wait_fallback_due(blocker: Mapping[str, Any], now: datetime) -> bool:
    """True once ``ends_by`` plus fallback grace has elapsed without ``wait.ended``."""

    ends_by = ends_by_of(blocker)
    if ends_by is None:
        return True
    moment = now.astimezone(timezone.utc)
    return ends_by + timedelta(seconds=FALLBACK_GRACE_SECONDS) <= moment


def is_claim_already_expired(ended: Mapping[str, Any], *, now: datetime) -> bool:
    """True when ``ended.why == 'claim_granted'`` but the granted claim's ``ends_at`` is already past."""

    if str(ended.get("why") or "") != "claim_granted":
        return False
    claim = ended.get("claim")
    if not isinstance(claim, Mapping):
        return False
    ends_at = parse_utc(claim.get("ends_at"))
    if ends_at is None:
        return False
    return ends_at <= now.astimezone(timezone.utc)


def find_started_shared_work_wait(task_info: Any, call_id: str) -> Optional[dict[str, Any]]:
    """Return the saved ``shared_work_wait_started`` details for ``call_id``, if any."""

    if task_info is None or not call_id:
        return None
    history = getattr(getattr(task_info, "task", None), "execution_history", None) or ()
    for entry in reversed(history):
        details = getattr(entry, "details", None)
        if (
            isinstance(details, Mapping)
            and details.get("event") == SHARED_WORK_WAIT_STARTED_EVENT
            and str(details.get("call_id") or "") == call_id
        ):
            return dict(details)
    return None


def wait_ended_already_recorded(task_info: Any, wait_id: str) -> bool:
    """True when task history already records ``shared_work_wait_ended`` for ``wait_id``."""

    if task_info is None or not wait_id:
        return False
    history = getattr(getattr(task_info, "task", None), "execution_history", None) or ()
    for entry in reversed(history):
        details = getattr(entry, "details", None)
        if (
            isinstance(details, Mapping)
            and details.get("event") == SHARED_WORK_WAIT_ENDED_EVENT
            and str(details.get("wait_id") or "") == wait_id
        ):
            return True
    return False


def _history_records_grant(task_info: Any, wait_id: str, claim_id: str) -> bool:
    """True when history records a non-fallback ``claim_granted`` for ``(wait_id, claim_id)`` (C45)."""

    if task_info is None or not wait_id or not claim_id:
        return False
    history = getattr(getattr(task_info, "task", None), "execution_history", None) or ()
    for entry in reversed(history):
        details = getattr(entry, "details", None)
        if (
            isinstance(details, Mapping)
            and details.get("event") == SHARED_WORK_WAIT_ENDED_EVENT
            and str(details.get("wait_id") or "") == wait_id
            and str(details.get("why") or "") == "claim_granted"
            and str(details.get("claim_id") or "") == claim_id
            and not bool(details.get("fallback"))
        ):
            return True
    return False


def wait_target_summary(target: Mapping[str, Any]) -> str:
    """Short plain-language summary of what a ``shared_work`` wait waits on."""

    kind = str(target.get("type") or "")
    if kind == "resource":
        res = str(target.get("resource") or "")
        return f"Waiting for resource {res}" if res else "Waiting for a shared resource"
    if kind == "request":
        root_id = str(target.get("root_task_id") or "")
        return f"Waiting for another request ({root_id})" if root_id else "Waiting for another request"
    return "Waiting for another request"


def format_wait_ended_tool_result(
    response: Any,
    *,
    wait_id: str = "",
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Turn a resumed ``shared_work_wait`` interrupt response into the JSON tool reply for the model."""

    moment = (now or utc_now()).astimezone(timezone.utc)
    if not isinstance(response, Mapping):
        return {
            "outcome": "wait_ended",
            "wait_id": wait_id,
            "why": "ended_early",
            "message": str(response or "The shared-work wait ended before a decision arrived."),
        }
    ended_raw = response.get("ended")
    ended: dict[str, Any] = dict(ended_raw) if isinstance(ended_raw, Mapping) else {}
    why = str(ended.get("why") or response.get("why") or "ended_early")
    resolved_wait_id = str(response.get("wait_id") or wait_id)
    expired = bool(response.get("claim_already_expired")) or is_claim_already_expired(ended, now=moment)

    payload: dict[str, Any] = {
        "outcome": "wait_ended",
        "wait_id": resolved_wait_id,
        "why": why,
        "resumed_at": str(response.get("resumed_at") or moment.isoformat()),
    }
    if response.get("fallback"):
        payload["fallback"] = True

    if why == "claim_granted":
        claim = ended.get("claim")
        if isinstance(claim, Mapping):
            payload["claim"] = dict(claim)
        if expired:
            payload["claim_already_expired"] = True
            payload["message"] = (
                "Your wait was granted a claim, but that claim had already expired before this task resumed. "
                "Check or claim the resource again before making changes."
            )
        else:
            payload["message"] = "The resource is now claimed for this request."
    elif why == "request_ended":
        other_root = str(ended.get("other_root_task_id") or "")
        if other_root:
            payload["other_root_task_id"] = other_root
        payload["message"] = "The other request you waited on has ended."
    elif why == "limit_reached":
        still = str(ended.get("still") or "").strip()
        if still:
            payload["still"] = still
        if still == "waiting_for_person":
            payload["message"] = (
                "The wait reached its time limit; the other request is still waiting for a person."
            )
        elif still == "running":
            payload["message"] = "The wait reached its time limit; the other request is still running."
        elif still == "claimed":
            payload["message"] = "The wait reached its time limit; the resource is still claimed."
        else:
            payload["message"] = "The wait reached its time limit without becoming free."
    elif why == "timed_out":
        if response.get("handed_on"):
            payload["message"] = (
                "The grant arrived while this step was still finishing and was handed on before the wait paused. "
                "Re-check or claim the resource before making changes."
            )
        else:
            payload["message"] = "The wait reached its end time without becoming free."
    elif why == "record_removed":
        payload["message"] = "The record you were waiting on was removed."
    elif why == "access_lost":
        payload["message"] = "Access to the resource you were waiting on was lost."
    elif why == "cancelled":
        payload["message"] = "The wait was cancelled."
    else:
        payload["message"] = f"The shared-work wait ended ({why})."

    # Quote any notes returned alongside a granted claim via the single shared sanitizer (§7.5, F11).
    notes = ended.get("notes")
    if isinstance(notes, list) and notes:
        quoted_notes = []
        any_quoted = False
        for item in notes:
            if isinstance(item, Mapping):
                sanitized, item_quoted = sanitize_seen_note(item, from_other_request=False)
                quoted_notes.append(sanitized)
                any_quoted = any_quoted or item_quoted
        if quoted_notes:
            payload["notes"] = quoted_notes
        if ended.get("notes_total") is not None:
            payload["notes_total"] = ended.get("notes_total")
        if any_quoted:
            payload["external_text_notice"] = EXTERNAL_TEXT_NOTICE
    shared_work_ctx = str(response.get("shared_work_context") or "").strip()
    if shared_work_ctx:
        payload["shared_work_context"] = shared_work_ctx
    return payload


def format_wait_ended_resume_note(
    blocker: Mapping[str, Any],
    ended: Mapping[str, Any],
    *,
    now: Optional[datetime] = None,
    fallback: bool = False,
) -> str:
    """Durable plain-language resume note for ``resume_from_note`` after restart or dropped turn."""

    moment = (now or utc_now()).astimezone(timezone.utc)
    wait_id = str(blocker.get("wait_id") or "")
    raw_target = blocker.get("on")
    target: Mapping[str, Any] = raw_target if isinstance(raw_target, Mapping) else {}
    target_desc = wait_target_summary(target)
    why = str(ended.get("why") or "timed_out")

    if why == "claim_granted":
        raw_claim = ended.get("claim")
        claim: Mapping[str, Any] = raw_claim if isinstance(raw_claim, Mapping) else {}
        cid = str(claim.get("claim_id") or "")
        ends_at = str(claim.get("ends_at") or "")
        resources = claim.get("resources") or ()
        res_text = ", ".join(str(r) for r in resources) if isinstance(resources, (list, tuple)) else str(resources)
        if is_claim_already_expired(ended, now=moment):
            return (
                f"Shared-work wait {wait_id} ({target_desc}) was granted claim {cid or '(unknown)'} "
                f"on [{res_text}], but that claim already expired at {ends_at} before this task resumed. "
                "Do not assume you hold the claim; check or claim the resource again before editing."
            )
        return (
            f"Shared-work wait {wait_id} ({target_desc}) ended: claim {cid} was granted on [{res_text}] "
            f"until {ends_at}. Continue your work and release the claim when finished."
        )
    if why == "request_ended":
        other_root = str(ended.get("other_root_task_id") or target.get("root_task_id") or "")
        return (
            f"Shared-work wait {wait_id} ({target_desc}) ended: request {other_root} finished. "
            "Continue your work."
        )
    if why == "limit_reached":
        still = str(ended.get("still") or "").strip()
        still_note = {
            "waiting_for_person": " (the other request is still waiting for a person)",
            "running": " (the other request is still running)",
            "claimed": " (the resource is still claimed)",
        }.get(still, "")
        return (
            f"Shared-work wait {wait_id} ({target_desc}) reached its time limit{still_note}. "
            "Re-check current claims before deciding whether to retry, wait again, or inform the person."
        )
    if why == "timed_out":
        suffix = " (local end-time fallback)" if fallback else ""
        return (
            f"Shared-work wait {wait_id} ({target_desc}) timed out{suffix} without becoming free. "
            "Re-check current claims before deciding whether to retry, wait again, or inform the person."
        )
    if why == "record_removed":
        return f"Shared-work wait {wait_id} ({target_desc}) ended because the target record was removed."
    if why == "access_lost":
        return f"Shared-work wait {wait_id} ({target_desc}) ended because access to the target resource was lost."
    return f"Shared-work wait {wait_id} ({target_desc}) ended ({why}). Continue from the current state."


# -- stage & finish (around ProgressState.WAITING) -------------------------------------------


async def stage_shared_work_wait(
    agent: Any,
    *,
    task_id: str,
    interrupt_id: str,
    reason: Mapping[str, Any],
    msg_meta: Any,
) -> str:
    """Persist the ``shared_work_wait`` blocker and started history entry BEFORE ``WAITING`` is saved."""

    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    wait_id = str(reason.get("wait_id") or "").strip()
    call_id = str(reason.get("call_id") or "").strip()
    tool_use_id = str(reason.get("tool_use_id") or "").strip()
    ends_by = str(reason.get("ends_by") or "").strip()
    on_raw = reason.get("on")
    on_obj = dict(on_raw) if isinstance(on_raw, Mapping) else {}
    summary = str(reason.get("summary") or wait_target_summary(on_obj))

    blocker: dict[str, Any] = {
        "kind": SHARED_WORK_WAIT_BLOCKER,
        "wait_id": wait_id,
        "interrupt_id": interrupt_id,
        "call_id": call_id,
        "tool_use_id": tool_use_id,
        "ends_by": ends_by,
        "on": on_obj,
        "summary": summary,
        "correlation_id": getattr(msg_meta, "msg_correlation_id", None),
        "conversation_id": getattr(msg_meta, "conversation_id", None),
    }

    async with _lock(agent, task_id):
        clear_wait_pausing(agent, task_id, wait_id)
        early_end = _pop_wait_ended_before_pause(agent, task_id, wait_id)
        if early_end is not None:
            immediate: dict[tuple[str, str], tuple[dict[str, Any], bool]] | None = getattr(
                agent, "_shared_work_waits_resume_immediately", None
            )
            if immediate is None:
                immediate = {}
                agent._shared_work_waits_resume_immediately = immediate
            immediate[(str(task_id), str(wait_id))] = early_end
        task_info = await run_ops(manager.get_task_info, task_id)
        already_started = find_started_shared_work_wait(task_info, call_id) if call_id else None
        now_iso = utc_now().isoformat()
        if already_started is not None:
            await run_ops(partial(TASK_HUMAN_BLOCKERS_PORT.require().record_human_interaction_blocker, manager), task_id, blocker)
        else:
            await run_ops(
                partial(TASK_STATE_TRANSITIONS_PORT.require().record_blocker_with_history, manager),
                task_id,
                blocker,
                history_summary=f"Paused waiting on shared work ({summary}).",
                history_details={
                    "event": SHARED_WORK_WAIT_STARTED_EVENT,
                    "wait_id": wait_id,
                    "interrupt_id": interrupt_id,
                    "call_id": call_id,
                    "tool_use_id": tool_use_id,
                    "ends_by": ends_by,
                    "on": on_obj,
                    "started_at": now_iso,
                },
            )
    return wait_id


async def finish_shared_work_wait(agent: Any, wait_id: str, *, task_id: str = "") -> None:
    """Wake the scheduler once ``WAITING`` is flushed; resume immediately if wait ended before staging (C42, C47)."""

    if not wait_id:
        return
    immediate: dict[tuple[str, str], tuple[dict[str, Any], bool]] | None = getattr(
        agent, "_shared_work_waits_resume_immediately", None
    )
    key = (str(task_id), str(wait_id))
    if task_id and immediate is not None and key in immediate:
        early_ended, handed_on = immediate.pop(key)
        manager = getattr(agent, "task_manager", None)
        if manager is not None and hasattr(manager, "operations_runtime"):
            run_ops = manager.operations_runtime.run
            async with _lock(agent, task_id):
                task_info = await run_ops(manager.get_task_info, task_id)
                blocker = await run_ops(partial(TASK_HUMAN_BLOCKERS_PORT.require().get_human_interaction_blocker, manager), task_id)
                if (
                    task_info is not None
                    and not await run_ops(manager.is_terminal_state, task_info.state)
                    and is_shared_work_wait_blocker(blocker, wait_id)
                ):
                    assert blocker is not None
                    await _resume_matched_wait(
                        agent,
                        task_id=task_id,
                        task_info=task_info,
                        blocker=blocker,
                        wait_id=wait_id,
                        ended=early_ended,
                        now=utc_now(),
                        fallback=handed_on,
                        handed_on=handed_on,
                        wake=True,
                    )
                    return
    _wake_scheduler(agent)


# -- unwanted late-grant release -------------------------------------------------------------


async def _release_unwanted_grant(
    agent: Any,
    *,
    task_id: str,
    task_info: Any,
    claim_id: str,
    wait_id: str,
    why_unwanted: str,
) -> bool:
    """Best-effort ``shared_work.release`` when ``claim_granted`` arrives after the wait already ended."""

    if not claim_id:
        return False
    meta = getattr(task_info, "meta", None)
    token = extract_authority_token_from_meta(meta, allow_schedule_permit=False) if meta is not None else None
    tm = getattr(agent, "task_manager", None)
    if tm is not None:
        ops_coord = getattr(tm, "runtime_operations_coordinator", None)
        if ops_coord is None:
            logger.warning(
                "TaskManager is missing runtime_operations_coordinator while resolving root_task_id for late shared_work grant; using task_id. "
                "event=shared_work_missing_runtime_operations_coordinator task_id=%s",
                task_id,
            )
            root_id = str(task_id).strip() or task_id
        else:
            root_id = str(ops_coord.resolve_root_task_id(task_id)).strip() or task_id
    else:
        root_id = str(task_id).strip() or task_id
    matched = match_root_task_authority(token, expected_root_task_id=root_id)
    if matched is None:
        logger.warning(
            "Late shared_work claim_granted arrived for an ended/unknown task with no root_task authority to release it. "
            "event=shared_work_late_grant_no_authority agent_id=%s task_id=%s wait_id=%s claim_id=%s reason=%s",
            getattr(agent, "id", "-"),
            task_id,
            wait_id,
            claim_id,
            why_unwanted,
        )
        return False

    body = {
        "request_id": new_id("sw_rel"),
        "task_id": task_id,
        "claim_id": claim_id,
    }
    try:
        reply = await ask_team(agent, "shared_work.release", body, authority=matched)
        outcome = reply.get("outcome") if isinstance(reply, Mapping) else None
        logger.info(
            "Released late unwanted shared_work grant. "
            "event=shared_work_late_grant_released agent_id=%s task_id=%s wait_id=%s claim_id=%s reason=%s outcome=%s",
            getattr(agent, "id", "-"),
            task_id,
            wait_id,
            claim_id,
            why_unwanted,
            outcome,
        )
        return outcome == "ok"
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to release late unwanted shared_work grant. "
            "event=shared_work_late_grant_release_failed agent_id=%s task_id=%s wait_id=%s claim_id=%s reason=%s error=%s",
            getattr(agent, "id", "-"),
            task_id,
            wait_id,
            claim_id,
            why_unwanted,
            exc,
        )
        return False


def _defer_budget_exhausted(
    *,
    delivery_attempt: int,
    stored_at: Optional[datetime],
    now: datetime,
) -> bool:
    """True once a deferred ``wait.ended`` reached its narrow delivery/age budget (C39(a))."""

    if delivery_attempt >= MAX_WAIT_ENDED_DEFERS:
        return True
    if stored_at is not None:
        age = (now.astimezone(timezone.utc) - stored_at.astimezone(timezone.utc)).total_seconds()
        if age >= MAX_WAIT_ENDED_DEFER_SECONDS:
            return True
    return False


def _pending_is_fallback_timeout_for_wait(agent: Any, task_id: str, wait_id: str) -> bool:
    """True if the live held pending answer for ``task_id`` is a local fallback ``timed_out`` for ``wait_id``."""

    pending = agent.turn_execution.pending_interrupt_responses.get(task_id)
    if pending is None:
        return False
    for item in getattr(pending, "interrupt_responses", None) or ():
        resp = item.get("response") if isinstance(item, Mapping) else None
        if not isinstance(resp, Mapping):
            continue
        if (
            resp.get("kind") == SHARED_WORK_WAIT_RESPONSE_KIND
            and str(resp.get("wait_id") or "") == wait_id
            and bool(resp.get("fallback"))
        ):
            return True
    return False


def _pending_matches_claim_grant(agent: Any, task_id: str, wait_id: str, claim_id: str) -> bool:
    """True if the held pending answer already carries a ``claim_granted`` for this exact ``wait_id`` & ``claim_id`` (C44)."""

    if not claim_id:
        return False
    pending = agent.turn_execution.pending_interrupt_responses.get(task_id)
    if pending is None:
        return False
    for item in getattr(pending, "interrupt_responses", None) or ():
        resp = item.get("response") if isinstance(item, Mapping) else None
        if not isinstance(resp, Mapping):
            continue
        if (
            resp.get("kind") == SHARED_WORK_WAIT_RESPONSE_KIND
            and str(resp.get("wait_id") or "") == wait_id
            and not bool(resp.get("fallback"))
        ):
            ended = resp.get("ended")
            if isinstance(ended, Mapping) and str(ended.get("why") or "") == "claim_granted":
                held_claim = ended.get("claim")
                if isinstance(held_claim, Mapping) and str(held_claim.get("claim_id") or "") == claim_id:
                    return True
    return False


# -- resuming live paused turns or from durable note -----------------------------------------


def _build_wait_ended_steering(
    agent: Any,
    *,
    task_id: str,
    interrupt_id: str,
    wait_id: str,
    ended: Mapping[str, Any],
    now: datetime,
    fallback: bool = False,
    handed_on: bool = False,
) -> TaskSteering:
    now_iso = now.isoformat()
    expired = is_claim_already_expired(ended, now=now)
    response_body: dict[str, Any] = {
        "kind": SHARED_WORK_WAIT_RESPONSE_KIND,
        "wait_id": wait_id,
        "ended": dict(ended),
        "claim_already_expired": expired,
        "fallback": fallback,
        "resumed_at": now_iso,
    }
    if handed_on:
        response_body["handed_on"] = True
    return TaskSteering(
        steering_id=f"shared_work_wait_resume_{wait_id}",
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=task_id,
        target_agent_id=agent.id,
        interrupt_responses=[
            {
                "interrupt_id": interrupt_id,
                "response": response_body,
            }
        ],
        status=TaskSteeringStatus.PENDING,
        idempotency_key=f"shared_work_wait_resume:{wait_id}",
    )


async def _resume_matched_wait(
    agent: Any,
    *,
    task_id: str,
    task_info: Any,
    blocker: Mapping[str, Any],
    wait_id: str,
    ended: Mapping[str, Any],
    now: datetime,
    fallback: bool = False,
    handed_on: bool = False,
    wake: bool = True,
) -> bool:
    """Resume a task whose active blocker matches ``wait_id`` via live turn or durable note."""

    interrupt_id = str(blocker.get("interrupt_id") or "").strip()
    now_iso = now.isoformat()
    why = str(ended.get("why") or "timed_out")
    claim_obj = ended.get("claim") if isinstance(ended.get("claim"), Mapping) else None
    claim_id = str(claim_obj.get("claim_id") or "") if claim_obj is not None else ""
    expired = is_claim_already_expired(ended, now=now)

    if interrupt_id and PAUSED_WAIT_RESUME_PORT.require().paused_turn_waits(agent, task_id, interrupt_id):
        if answer_held(blocker, str(agent.id)):
            # C44: Duplicate delivery of the exact same claim_granted while its real answer is
            # already held must NOT release the claim the task is about to use!
            if (
                not fallback
                and why == "claim_granted"
                and claim_id
                and _pending_matches_claim_grant(agent, task_id, wait_id, claim_id)
            ):
                logger.info(
                    "Ignored duplicate wait.ended for already-held claim_granted. "
                    "event=shared_work_wait_duplicate_grant_held task_id=%s wait_id=%s claim_id=%s",
                    task_id,
                    wait_id,
                    claim_id,
                )
                return True
            # C39(c): If a real claim_granted arrives while a local fallback timed_out answer is
            # still waiting on a busy lane, replace the held pending answer in place (keeping the
            # existing answer_held mark intact, zero unmark window); otherwise release any unwanted
            # grant so it is never silently dropped.
            if (
                not fallback
                and why == "claim_granted"
                and not expired
                and _pending_is_fallback_timeout_for_wait(agent, task_id, wait_id)
            ):
                steering = _build_wait_ended_steering(
                    agent,
                    task_id=task_id,
                    interrupt_id=interrupt_id,
                    wait_id=wait_id,
                    ended=ended,
                    now=now,
                    fallback=False,
                )
                agent.turn_execution.pending_interrupt_responses[task_id] = steering
                PENDING_WORK_RUNTIME_PORT.require().schedule_pending_work(agent)
                logger.info(
                    "Replaced held local fallback timed_out answer with real claim_granted. "
                    "event=shared_work_wait_answer_held task_id=%s wait_id=%s why=%s claim_id=%s replaced=True",
                    task_id,
                    wait_id,
                    why,
                    claim_id,
                )
                return True
            if not fallback and why == "claim_granted" and claim_id:
                await _release_unwanted_grant(
                    agent,
                    task_id=task_id,
                    task_info=task_info,
                    claim_id=claim_id,
                    wait_id=wait_id,
                    why_unwanted="answer_already_held",
                )
            return False
        steering = _build_wait_ended_steering(
            agent,
            task_id=task_id,
            interrupt_id=interrupt_id,
            wait_id=wait_id,
            ended=ended,
            now=now,
            fallback=fallback,
            handed_on=handed_on,
        )
        held = await PAUSED_WAIT_RESUME_PORT.require().hand_answer_to_paused_turn(
            agent,
            task_id=task_id,
            kind=SHARED_WORK_WAIT_BLOCKER,
            wait_id=wait_id,
            steering=steering,
            interrupt_id=interrupt_id,
            replace_pending=False,
            at=now_iso,
        )
        if held:
            logger.info(
                "Shared-work wait ended; answer waits for the task's lane. "
                "event=shared_work_wait_answer_held task_id=%s wait_id=%s why=%s fallback=%s expired=%s replaced=False",
                task_id,
                wait_id,
                why,
                fallback,
                expired,
            )
            return True

    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    if await run_ops(manager.is_executing_state, task_info.state):
        if not fallback:
            from storage.protocol1_durable_types import DeferDelivery

            raise DeferDelivery(0.25, reason=f"shared_work_wait_task_executing:{wait_id}")
        return False

    note = format_wait_ended_resume_note(blocker, ended, now=now, fallback=fallback)
    resumed = await PAUSED_WAIT_RESUME_PORT.require().resume_from_note(
        agent,
        task_id=task_id,
        kind=SHARED_WORK_WAIT_BLOCKER,
        wait_id=wait_id,
        note=note,
        history=f"Shared-work wait {wait_id} ended ({why}); task resumed from saved note.",
        history_details={
            "event": SHARED_WORK_WAIT_ENDED_EVENT,
            "wait_id": wait_id,
            "interrupt_id": interrupt_id,
            "call_id": blocker.get("call_id"),
            "on": dict(blocker["on"]) if isinstance(blocker.get("on"), Mapping) else None,
            "why": why,
            "claim_id": claim_id or None,
            "claim_ends_at": str(claim_obj.get("ends_at") or "") or None if claim_obj is not None else None,
            "claim_already_expired": expired,
            "fallback": fallback,
            "resumed_at": now_iso,
            "how": "note",
        },
        wake=wake,
        at=now_iso,
    )
    if resumed:
        logger.info(
            "Shared-work wait ended; task resumed from saved note. "
            "event=shared_work_wait_resumed task_id=%s wait_id=%s why=%s fallback=%s expired=%s how=note",
            task_id,
            wait_id,
            why,
            fallback,
            expired,
        )
    return resumed


# -- inbound wait.ended handler (from work.control.<agent>) ----------------------------------


async def handle_wait_ended(
    agent: Any,
    *,
    wait_id: str,
    task_id: str,
    ended: Mapping[str, Any],
    frame_expires_at: Optional[datetime] = None,
    delivery_attempt: int = 1,
    stored_at: Optional[datetime] = None,
    now: Optional[datetime] = None,
) -> bool:
    """Handle one verified ``wait.ended`` delivery from ``svc.team`` on ``work.control.<agent>``.

    Raises ``DeferDelivery`` within a narrow budget (``MAX_WAIT_ENDED_DEFERS`` /
    ``MAX_WAIT_ENDED_DEFER_SECONDS``) when ``wait.ended`` arrives before the task finishes
    pausing into ``ProgressState.WAITING`` (C03, C39(a)). Once the budget is exhausted, releases
    any unwanted ``claim_granted`` and returns False so the frame is acknowledged cleanly rather
    than dead-lettered at ``max_deliveries``.
    """

    moment = (now or utc_now()).astimezone(timezone.utc)
    manager = getattr(agent, "task_manager", None)
    if manager is None:
        return False
    run_ops = manager.operations_runtime.run
    why = str(ended.get("why") or "")
    claim_obj = ended.get("claim") if isinstance(ended.get("claim"), Mapping) else None
    granted_claim_id = str(claim_obj.get("claim_id") or "") if why == "claim_granted" and claim_obj else ""

    async with _lock(agent, task_id):
        task_info = await run_ops(manager.get_task_info, task_id)
        if task_info is None:
            # Note (C45): an archived task whose record is no longer in task_manager cannot be
            # distinguished from an unknown task here, so a redelivered grant for an archived task
            # may still be released.
            if granted_claim_id:
                await _release_unwanted_grant(
                    agent,
                    task_id=task_id,
                    task_info=None,
                    claim_id=granted_claim_id,
                    wait_id=wait_id,
                    why_unwanted="task_unknown",
                )
            return False

        is_terminal = await run_ops(manager.is_terminal_state, task_info.state)
        if is_terminal:
            if granted_claim_id and _history_records_grant(task_info, wait_id, granted_claim_id):
                logger.info(
                    "Ignoring redelivered shared_work claim_granted already recorded in terminal task history. "
                    "event=shared_work_wait_duplicate_grant_recorded task_id=%s wait_id=%s claim_id=%s state=%s",
                    task_id,
                    wait_id,
                    granted_claim_id,
                    task_info.state.value,
                )
                return True
            if granted_claim_id:
                await _release_unwanted_grant(
                    agent,
                    task_id=task_id,
                    task_info=task_info,
                    claim_id=granted_claim_id,
                    wait_id=wait_id,
                    why_unwanted=f"task_terminal:{task_info.state.value}",
                )
            return False

        # Already resumed by an earlier wait.ended or end-time fallback -> keep matching grant (C45),
        # release any different/fallback late unwanted grant.
        if wait_ended_already_recorded(task_info, wait_id):
            if granted_claim_id and _history_records_grant(task_info, wait_id, granted_claim_id):
                logger.info(
                    "Ignoring redelivered shared_work claim_granted already recorded in task history. "
                    "event=shared_work_wait_duplicate_grant_recorded task_id=%s wait_id=%s claim_id=%s",
                    task_id,
                    wait_id,
                    granted_claim_id,
                )
                return True
            if granted_claim_id:
                await _release_unwanted_grant(
                    agent,
                    task_id=task_id,
                    task_info=task_info,
                    claim_id=granted_claim_id,
                    wait_id=wait_id,
                    why_unwanted="wait_already_ended",
                )
            return False

        blocker = await run_ops(partial(TASK_HUMAN_BLOCKERS_PORT.require().get_human_interaction_blocker, manager), task_id)
        if is_shared_work_wait_blocker(blocker, wait_id):
            assert blocker is not None
            return await _resume_matched_wait(
                agent,
                task_id=task_id,
                task_info=task_info,
                blocker=blocker,
                wait_id=wait_id,
                ended=ended,
                now=moment,
                fallback=False,
                wake=True,
            )

        # C03 / C39(a) / C42 early arrival:
        # - If this exact (task_id, wait_id) is actively pausing in the current step, keep deferring
        #   up to MAX_PAUSING_WAIT_ENDED_DEFERS (~6 min, just below max_deliveries=20) so a slow
        #   sibling tool in the same step never causes a premature release & 35-min hang!
        # - Otherwise (unmatched/abandoned wait, or other-blocker wait), use the narrow 6-delivery /
        #   60-second budget so unmatched grants are released cleanly without dead-lettering.
        is_executing = await run_ops(manager.is_executing_state, task_info.state)
        actively_pausing = (
            is_executing or task_info.state in (ProgressState.ACCEPTED, ProgressState.PARTIAL)
        ) and is_wait_pausing(agent, task_id, wait_id)
        if actively_pausing:
            budget_exhausted = delivery_attempt >= MAX_PAUSING_WAIT_ENDED_DEFERS
        else:
            budget_exhausted = _defer_budget_exhausted(
                delivery_attempt=delivery_attempt,
                stored_at=stored_at,
                now=moment,
            )
        if not budget_exhausted and (
            frame_expires_at is None or moment < frame_expires_at.astimezone(timezone.utc)
        ):
            from storage.protocol1_durable_types import DeferDelivery

            if is_executing or task_info.state in (ProgressState.ACCEPTED, ProgressState.PARTIAL):
                logger.info(
                    "Deferring early wait.ended until task finishes pausing into WAITING. "
                    "event=shared_work_wait_ended_deferred task_id=%s wait_id=%s state=%s attempt=%s pausing=%s",
                    task_id,
                    wait_id,
                    task_info.state.value,
                    delivery_attempt,
                    actively_pausing,
                )
                raise DeferDelivery(0.25, reason=f"shared_work_wait_not_paused_yet:{wait_id}")
            raise DeferDelivery(0.5, reason=f"shared_work_wait_other_blocker:{wait_id}")

        if granted_claim_id:
            await _release_unwanted_grant(
                agent,
                task_id=task_id,
                task_info=task_info,
                claim_id=granted_claim_id,
                wait_id=wait_id,
                why_unwanted="defer_budget_exhausted" if budget_exhausted else "blocker_mismatch_expired",
            )
            _mark_wait_ended_before_pause(
                agent,
                task_id,
                wait_id,
                ended={"why": "timed_out"},
                handed_on=True,
            )
        elif actively_pausing:
            _mark_wait_ended_before_pause(
                agent,
                task_id,
                wait_id,
                ended=dict(ended),
                handed_on=False,
            )
        return False


# -- end-time fallback & dropped-turn recovery -----------------------------------------------


async def resume_due_shared_work_waits(
    agent: Any,
    *,
    now: Optional[datetime] = None,
    wake: bool = True,
) -> int:
    """Resume any task whose ``shared_work_wait`` passed ``ends_by + FALLBACK_GRACE_SECONDS``."""

    manager = getattr(agent, "task_manager", None)
    task_state = getattr(manager, "task_state", None)
    if manager is None or task_state is None or not hasattr(task_state, "human_interaction_blockers"):
        return 0
    ops_runtime = getattr(manager, "operations_runtime", None)
    if ops_runtime is None or not hasattr(ops_runtime, "run"):
        return 0
    run_ops = ops_runtime.run
    moment = (now or utc_now()).astimezone(timezone.utc)
    snapshot_blockers: dict[str, dict[str, Any]] = await run_ops(
        lambda: {
            tid: dict(rec)
            for tid, rec in manager.task_state.human_interaction_blockers.items()
            if is_shared_work_wait_blocker(rec)
        }
    )
    resumed_count = 0
    for task_id, initial_blocker in snapshot_blockers.items():
        if not is_shared_work_wait_fallback_due(initial_blocker, moment):
            continue
        async with _lock(agent, task_id):
            task_info = await run_ops(manager.get_task_info, task_id)
            if task_info is None or await run_ops(manager.is_terminal_state, task_info.state):
                continue
            blocker = await run_ops(partial(TASK_HUMAN_BLOCKERS_PORT.require().get_human_interaction_blocker, manager), task_id)
            if blocker is None or not is_shared_work_wait_blocker(blocker):
                continue
            if not is_shared_work_wait_fallback_due(blocker, moment):
                continue
            wait_id = str(blocker.get("wait_id") or "").strip()
            if not wait_id:
                continue
            if await _resume_matched_wait(
                agent,
                task_id=task_id,
                task_info=task_info,
                blocker=blocker,
                wait_id=wait_id,
                ended={"why": "timed_out"},
                now=moment,
                fallback=True,
                wake=wake,
            ):
                resumed_count += 1
    return resumed_count


def _next_fallback_delay_sync(manager: Any, holder_id: str, moment: datetime) -> Optional[float]:
    """Read blockers on the TaskOperationRuntime lane (C40) and return soonest fallback delay."""

    task_state = getattr(manager, "task_state", None)
    blockers = getattr(task_state, "human_interaction_blockers", None)
    if not isinstance(blockers, Mapping):
        return None
    soonest: Optional[float] = None
    for blocker in blockers.values():
        if not is_shared_work_wait_blocker(blocker):
            continue
        if answer_held(blocker, holder_id):
            continue
        ends_by = ends_by_of(blocker)
        if ends_by is None:
            delay = 0.0
        else:
            delay = max(0.0, (ends_by + timedelta(seconds=FALLBACK_GRACE_SECONDS) - moment).total_seconds())
        delay = min(delay, float(MAX_SCHEDULER_SLEEP_SECONDS))
        if soonest is None or delay < soonest:
            soonest = delay
    return soonest


async def seconds_until_next_shared_work_fallback(
    agent: Any,
    *,
    now: Optional[datetime] = None,
) -> Optional[float]:
    """Delay until the earliest unheld ``shared_work_wait`` fallback fires, read on the task-operation lane (C40)."""

    manager = getattr(agent, "task_manager", None)
    ops = getattr(manager, "operations_runtime", None)
    if manager is None or ops is None or not hasattr(ops, "run"):
        return None
    moment = (now or utc_now()).astimezone(timezone.utc)
    holder_id = str(getattr(agent, "id", ""))
    result: Optional[float] = await ops.run(partial(_next_fallback_delay_sync, manager, holder_id, moment))
    return result


async def resume_without_paused_turn(
    agent: Any,
    task_id: str,
    steering: TaskSteering,
    *,
    why: str,
) -> bool:
    """When a held ``shared_work_wait`` answer finds its paused turn gone/unconvertible, resume from note."""

    matching_response: Optional[Mapping[str, Any]] = None
    for item in steering.interrupt_responses or ():
        resp = item.get("response")
        if isinstance(resp, Mapping) and resp.get("kind") == SHARED_WORK_WAIT_RESPONSE_KIND:
            matching_response = resp
            break
    if matching_response is None:
        return False

    wait_id = str(matching_response.get("wait_id") or "").strip()
    if not wait_id:
        return False
    ended_raw = matching_response.get("ended")
    ended: dict[str, Any] = dict(ended_raw) if isinstance(ended_raw, Mapping) else {"why": "timed_out"}
    fallback = bool(matching_response.get("fallback"))
    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    moment = utc_now()

    async with _lock(agent, task_id):
        blocker = await run_ops(partial(TASK_HUMAN_BLOCKERS_PORT.require().get_human_interaction_blocker, manager), task_id)
        if not is_shared_work_wait_blocker(blocker, wait_id):
            return False
        assert blocker is not None
        interrupt_id = str(blocker.get("interrupt_id") or "")
        PAUSED_WAIT_RESUME_PORT.require().drop_paused_turn(agent, task_id, interrupt_id, why=why, log=_SHARED_WORK_WAIT_LOG)
        await run_ops(partial(TASK_HUMAN_BLOCKERS_PORT.require().remove_answer_mark, manager), task_id, SHARED_WORK_WAIT_BLOCKER, wait_id)
        task_info = await run_ops(manager.get_task_info, task_id)
        if task_info is None or await run_ops(manager.is_terminal_state, task_info.state):
            return False
        return await _resume_matched_wait(
            agent,
            task_id=task_id,
            task_info=task_info,
            blocker=blocker,
            wait_id=wait_id,
            ended=ended,
            now=moment,
            fallback=fallback,
            wake=True,
        )


__all__ = [
    "FALLBACK_GRACE_SECONDS",
    "MAX_PAUSING_WAIT_ENDED_DEFERS",
    "MAX_WAIT_ENDED_DEFERS",
    "MAX_WAIT_ENDED_DEFER_SECONDS",
    "OVERDUE_GRACE_SECONDS",
    "SHARED_WORK_WAIT_ENDED_EVENT",
    "SHARED_WORK_WAIT_KIND",
    "SHARED_WORK_WAIT_RESPONSE_KIND",
    "SHARED_WORK_WAIT_STARTED_EVENT",
    "clear_wait_pausing",
    "ends_by_of",
    "find_started_shared_work_wait",
    "finish_shared_work_wait",
    "format_wait_ended_resume_note",
    "format_wait_ended_tool_result",
    "handle_wait_ended",
    "is_claim_already_expired",
    "is_shared_work_wait_fallback_due",
    "is_wait_pausing",
    "mark_wait_pausing",
    "resume_due_shared_work_waits",
    "resume_without_paused_turn",
    "seconds_until_next_shared_work_fallback",
    "shared_work_wait_running",
    "stage_shared_work_wait",
    "utc_now",
    "wait_ended_already_recorded",
    "wait_target_summary",
]
