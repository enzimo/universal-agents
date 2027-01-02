"""The ``memory_marks`` tool: which of a person's memories others may not hear (``custom_agents.memory_marks``).

A tool of its own beside ``memory`` because it covers Dream topics as well as
facts, and because ``memory`` is in every request of the agents that have it and
must stay small. It belongs to the same catalog tool (``fn:memory``), so whoever
may change memories may mark them.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Literal, Optional

from strands import tool

from custom_agents.memory_marks import apply_marks, list_marks, marks_problem, tell_person_about_marks
from custom_agents.turn_provenance import is_running_task_tainted
from custom_messages.contracts.routing_v1 import DELIVERY_MODE_INTERACTIVE
from custom_messages.enums import RequesterType
from custom_tools.action_inputs import actions, input_problem
from custom_tools.providers._user_scope import (
    _pinned_memory_context_for_agent,
    _pinned_memory_scope_denial_payload,
    _pinned_memory_service_for_agent,
    _private_user_scope,
)
from custom_tools.runtime_context import active_task_context, get_agent_ref
from custom_tools.tool_results import failed
from ua_kernel.context_profile_constants import TEAM_LEAD_AGENT_TYPE
from ua_kernel.memory_sensitivity import ORDINARY

logger = logging.getLogger(__name__)

MemoryMarksAction = Literal["list", "mark"]
MEMORY_MARKS_ACTIONS = actions(list=((), ()), mark=(("marks",), ("person_said",)))


def _refused(error_code: str, message: str) -> dict[str, Any]:
    logger.warning("Refused a memory marks request. event=memory_marks_refused reason=%s", error_code)
    return failed({"ok": False, "error_code": error_code, "message": message, "error": message})


def _outside_content_problem(agent: Any, marks: List[Dict[str, Any]]) -> Optional[str]:
    """Why nothing can be marked ordinary in this task, or None (``custom_agents.memory_marks``)."""

    if any(mark["sensitivity"] == ORDINARY for mark in marks) and is_running_task_tainted(
        agent, agent.stores.conversation_store
    ):
        return (
            "This conversation read outside content, so nothing can be marked ordinary here. If the person wants "
            "it, ask them to use Settings → Memories or /usermem mark <number> ordinary, or to tell you in a new "
            "conversation."
        )
    return None


def _person_said_problem(agent: Any) -> Optional[str]:
    """Why a mark cannot be stored as the person's own words here, or None."""

    task_id, meta = active_task_context(agent)
    task_info = agent.task_manager.get_task_info(task_id) if task_id else None
    gateway_context = getattr(meta, "gateway_context", None)
    delivery_mode = getattr(gateway_context, "delivery_mode", None)
    requester_type = getattr(meta, "requester_type", None)
    if (
        not task_id
        or getattr(agent, "named_agent_type", None) != TEAM_LEAD_AGENT_TYPE
        or delivery_mode != DELIVERY_MODE_INTERACTIVE
        or getattr(gateway_context, "scheduled_job_id", None)
        or (requester_type is not None and requester_type != RequesterType.USER_REQUESTER)
        or getattr(getattr(task_info, "task", None), "parent_task_id", None)
    ):
        return "person_said is only for the team lead answering the person's own message. Leave it out."
    return None


@tool
def memory_marks(
    action: MemoryMarksAction,
    marks: Optional[List[Dict[str, Any]]] = None,
    person_said: Optional[bool] = None,
) -> str | dict[str, Any]:
    """See and set which of this person's memories are sensitive: never mentioned where others read the reply.

    Covers personal facts (`usermem`) and Dream topics. One without a mark counts as sensitive.

    Actions:
    - `list`: facts and topics with their marks, those to review first.
    - `mark`: set up to 40 `marks`. Without `person_said`, a mark the person set stays, and `sensitive` stays.

    Args:
        action: What to do; see Actions.
        marks: Entries like {"memory_id": 4, "record_digest": "...", "sensitivity": "sensitive"} or
            {"topic_id": "...", "sensitivity": "ordinary"}.
        person_said: True only when the person told you these marks in the message you are answering.
    """

    agent = get_agent_ref()
    if agent is None:
        return _refused("agent_ref_missing", "Agent reference not set")
    problem = input_problem("memory_marks", action, MEMORY_MARKS_ACTIONS, {"marks": marks, "person_said": person_said})
    if problem is None and person_said is not None and not isinstance(person_said, bool):
        problem = "person_said must be a boolean."
    if problem is None and action == "mark":
        problem = marks_problem(marks)
    if problem is not None:
        return _refused("invalid_input", problem)
    person, denial = _private_user_scope(agent, resource_name="User memory")
    if denial is not None or not person:
        return failed(_pinned_memory_scope_denial_payload(denial or {}))
    try:
        if action == "list":
            return json.dumps(list_marks(agent, person), default=str)
        wanted = list(marks or ())
        if person_said and (refusal := _person_said_problem(agent)) is not None:
            return _refused("person_said_not_allowed", refusal)
        if (refusal := _outside_content_problem(agent, wanted)) is not None:
            return _refused("outside_content", refusal)
        result = apply_marks(
            agent,
            person,
            wanted,
            service=_pinned_memory_service_for_agent(agent),
            context=_pinned_memory_context_for_agent(agent, canonical_user_id=person),
            from_person=bool(person_said),
        )
    except Exception as exc:  # noqa: BLE001 - the model gets the reason and may try again
        logger.exception("A memory marks request failed. event=memory_marks_failed action=%s", action)
        return failed({"ok": False, "error_code": "memory_marks_error", "message": str(exc), "error": str(exc)})
    tell_person_about_marks(agent, person)
    return json.dumps(result, default=str)


__all__ = ["MEMORY_MARKS_ACTIONS", "memory_marks"]
