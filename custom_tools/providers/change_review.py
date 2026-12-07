"""Agent tool for asking the person to decide a change-review case (Phase 4 Step 7 R2).

When another writer changed a stored record while a request worked on it, the
store refuses the change with ``change_conflict`` or ``needs_person_decision``
and returns a ``case_id`` and a redacted brief. The task's holder (lead or
worker) calls ``ask_about_change(case_id, question)`` to ask the person the
request works for.

``ask_about_change`` sends a signed protocol 1 ``access.request`` with
``what.type == "change_review"`` to ``team_services`` and pauses the task with
a local Strands interrupt (``CHANGE_REVIEW_INTERRUPT_KIND``) until the person
decides in the Inbox or chat, the review expires, or a message in the thread
withdraws it. Works regardless of whether authorization is enabled or disabled.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from typing import Any

from strands import tool
from strands.interrupt import InterruptException
from strands.types.tools import ToolContext

from custom_messages.contracts.task_v1 import (
    CHANGE_REVIEW_CASE_ID_KEY,
    CHANGE_REVIEW_INTERRUPT_KIND,
    CHANGE_REVIEW_REQUEST_ID_KEY,
)
from custom_tools.provider_contract import ToolProvider
from custom_tools.providers._runtime import _run_agent_coroutine
from custom_tools.providers.access import _extract_wire_authority
from custom_tools.runtime_context import active_task_context, get_agent_ref
from id_generation import new_id
from storage.change_ledger import CaseState

logger = logging.getLogger(__name__)

CHANGE_REVIEW_INTERRUPT_NAME = "change_review"
CHANGE_REVIEW_WIRE_WAIT_SECONDS = 5.0
MAX_QUESTION_CHARS = 2000

_TERMINAL_CASE_STATES = frozenset(
    {
        CaseState.KEPT,
        CaseState.USED,
        CaseState.STOPPED,
        CaseState.EXPIRED,
        CaseState.WITHDRAWN,
    }
)


def _json(data: Mapping[str, Any]) -> str:
    return json.dumps(dict(data), sort_keys=True, ensure_ascii=False)


def _refused(code: str, message: str, *, case_id: str = "", request_id: str = "") -> str:
    payload: dict[str, Any] = {
        "status": "refused",
        "code": code,
        "message": message,
        "instruction": message,
    }
    if case_id:
        payload["case_id"] = case_id
    if request_id:
        payload["request_id"] = request_id
    return _json(payload)


def _wire_change_review_request_id(task_id: str, case_id: str, tool_use_id: str | None) -> str:
    """Derive a deterministic contract-valid ``record_id`` for wire ``access.request(change_review)``."""

    if tool_use_id:
        seed = f"{task_id}:{case_id}:{tool_use_id}".encode("utf-8")
        return f"cr_{hashlib.sha256(seed).hexdigest()[:24]}"
    return new_id("cr")


def _inflight_calls(agent: Any) -> dict[tuple[str, str], str]:
    calls = getattr(agent, "_inflight_change_review_calls", None)
    if not isinstance(calls, dict):
        calls = {}
        try:
            agent._inflight_change_review_calls = calls
        except Exception:  # noqa: BLE001
            pass
    return calls


def _format_wire_status(*, request_id: str, case_id: str, wire_status: Mapping[str, Any]) -> str:
    from custom_agents.change_review_runtime import format_change_review_tool_result

    state = str(wire_status.get("state") or "").strip()
    if state == "refused":
        code = str(wire_status.get("code") or "not_allowed").strip()
        message = str(wire_status.get("message") or "Change review request refused.").strip()
        return _refused(code, message, case_id=case_id, request_id=request_id)
    response: dict[str, Any] = {
        CHANGE_REVIEW_REQUEST_ID_KEY: request_id,
        "case_id": case_id,
        "status": state,
    }
    for key in ("choice", "seen_version", "note", "by"):
        value = wire_status.get(key)
        if value is not None and str(value).strip():
            response[key] = str(value).strip()
    return format_change_review_tool_result(response)


def _interrupt_for_change_review(
    *,
    tool_context: ToolContext,
    agent: Any,
    task_id: str,
    tool_use_id: str | None,
    review_request_id: str,
    case_id: str,
) -> str:
    from custom_agents.change_review_runtime import (
        change_case_store_for_agent,
        decision_response_from_case,
        format_change_review_tool_result,
    )

    if tool_use_id:
        _inflight_calls(agent)[(task_id, tool_use_id)] = review_request_id
    response = tool_context.interrupt(
        CHANGE_REVIEW_INTERRUPT_NAME,
        reason={
            "kind": CHANGE_REVIEW_INTERRUPT_KIND,
            CHANGE_REVIEW_REQUEST_ID_KEY: review_request_id,
            CHANGE_REVIEW_CASE_ID_KEY: case_id,
            "summary": f"Waiting for the person to decide change review for case {case_id}.",
        },
    )
    if tool_use_id:
        _inflight_calls(agent).pop((task_id, tool_use_id), None)
    store = change_case_store_for_agent(agent)
    team_id = str(getattr(agent, "team_id", "") or "")
    if store is not None and team_id:
        stored = store.get_by_review_request_id(team_id, review_request_id) or store.get_case(team_id, case_id)
        if stored is not None and stored.state in _TERMINAL_CASE_STATES:
            return format_change_review_tool_result(decision_response_from_case(stored))
    if isinstance(response, Mapping):
        enriched = dict(response)
        enriched.setdefault(CHANGE_REVIEW_REQUEST_ID_KEY, review_request_id)
        enriched.setdefault("case_id", case_id)
        return format_change_review_tool_result(enriched)
    return _json({"status": "waiting", "request_id": review_request_id, "case_id": case_id})


@tool(context=True)
def ask_about_change(case_id: str, question: str, tool_context: ToolContext) -> str:
    """Ask the person this request works for to decide a refused record change.

    Use this after a store refuses a change with ``change_conflict`` or
    ``needs_person_decision`` and gives you a ``case_id``. Explain clearly in
    plain language what changed and what you planned to save; the person chooses
    whether to keep the current record, use your planned change, or stop this
    request. This call pauses the task until the person decides, the review
    expires, or the person sends a new message in the thread.
    """

    clean_case_id = str(case_id or "").strip()
    if not clean_case_id:
        return _refused("invalid_input", "Give the case_id from the change refusal.")
    clean_question = str(question or "").strip()
    if not clean_question:
        return _refused("invalid_input", "Give a plain-language question for the person.", case_id=clean_case_id)
    if len(clean_question) > MAX_QUESTION_CHARS:
        clean_question = clean_question[:MAX_QUESTION_CHARS]

    agent = get_agent_ref()
    if agent is None:
        return _refused("agent_unavailable", "No agent is running this tool.", case_id=clean_case_id)
    task_id, meta = active_task_context(agent)
    if not task_id:
        return _refused("no_active_task", "ask_about_change requires an active task.", case_id=clean_case_id)
    tool_use_id = str((getattr(tool_context, "tool_use", None) or {}).get("toolUseId") or "").strip() or None

    # On live Strands resume (including remote hosts without direct DB access),
    # re-enter tool_context.interrupt without sending a second access.request.
    if tool_use_id:
        inflight_request_id = _inflight_calls(agent).get((task_id, tool_use_id))
        if inflight_request_id:
            return _interrupt_for_change_review(
                tool_context=tool_context,
                agent=agent,
                task_id=task_id,
                tool_use_id=tool_use_id,
                review_request_id=inflight_request_id,
                case_id=clean_case_id,
            )

    # When the team's ChangeCaseStore is locally readable and this request owns
    # the case, return an already-recorded decision immediately or join an
    # already-asked review without opening a duplicate (C09).
    from custom_agents.change_review_runtime import (
        change_case_store_for_agent,
        decision_response_from_case,
        format_change_review_tool_result,
    )
    from custom_agents.change_writers import verified_work

    store = change_case_store_for_agent(agent)
    team_id = str(getattr(agent, "team_id", "") or "")
    work = verified_work(agent)
    owner_request_id = work.request_id or work.work_id
    if store is not None and team_id:
        local_case = store.get_case(team_id, clean_case_id)
        if local_case is not None and owner_request_id and local_case.request_id == owner_request_id:
            if local_case.state in _TERMINAL_CASE_STATES:
                return format_change_review_tool_result(decision_response_from_case(local_case))
            if local_case.state is CaseState.ASKED and local_case.review_request_id:
                return _interrupt_for_change_review(
                    tool_context=tool_context,
                    agent=agent,
                    task_id=task_id,
                    tool_use_id=tool_use_id,
                    review_request_id=local_case.review_request_id,
                    case_id=clean_case_id,
                )

    bridge = getattr(agent, "_protocol1_work_bridge", None)
    wire_sender = getattr(bridge, "send_change_review_request", None) if bridge is not None else None
    if not callable(wire_sender):
        logger.warning(
            "Refused ask_about_change because the team's protocol 1 message connection is not running. "
            "event=change_review_bridge_missing agent_id=%s task_id=%s case_id=%s",
            getattr(agent, "id", "-"),
            task_id,
            clean_case_id,
        )
        return _refused(
            "bridge_unavailable",
            "Change reviews need the team's message connection; it is not running.",
            case_id=clean_case_id,
        )

    review_request_id = _wire_change_review_request_id(task_id, clean_case_id, tool_use_id)
    authority = _extract_wire_authority(meta)
    try:
        wire_status = _run_agent_coroutine(
            agent,
            wire_sender(
                request_id=review_request_id,
                task_id=task_id,
                case_id=clean_case_id,
                question=clean_question,
                authority=authority,
                wait_timeout_seconds=CHANGE_REVIEW_WIRE_WAIT_SECONDS,
            ),
            timeout=CHANGE_REVIEW_WIRE_WAIT_SECONDS + 10.0,
        )
    except InterruptException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Could not send change-review access.request. event=change_review_request_send_failed "
            "agent_id=%s task_id=%s case_id=%s request_id=%s error_type=%s",
            getattr(agent, "id", "-"),
            task_id,
            clean_case_id,
            review_request_id,
            type(exc).__name__,
            exc_info=exc,
        )
        return _refused(
            "send_failed",
            f"Could not open the change review: {exc}",
            case_id=clean_case_id,
            request_id=review_request_id,
        )

    if isinstance(wire_status, Mapping):
        state = str(wire_status.get("state") or "").strip()
        if state and state != "waiting":
            return _format_wire_status(
                request_id=review_request_id,
                case_id=clean_case_id,
                wire_status=wire_status,
            )

    return _interrupt_for_change_review(
        tool_context=tool_context,
        agent=agent,
        task_id=task_id,
        tool_use_id=tool_use_id,
        review_request_id=review_request_id,
        case_id=clean_case_id,
    )


PROVIDER = ToolProvider("change_review", (ask_about_change,))

__all__ = [
    "CHANGE_REVIEW_INTERRUPT_NAME",
    "CHANGE_REVIEW_WIRE_WAIT_SECONDS",
    "PROVIDER",
    "ask_about_change",
]
