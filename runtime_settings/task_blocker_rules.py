"""Pure constants and predicates for human-interaction task blockers (DP9c layer).

Shared by ``custom_agents.task_human_interaction_blockers``, ``team_services.task_activity``,
and task-wait/steering helpers without importing task-runtime persistence.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from custom_messages.contracts.task_v1 import (
    ACCESS_REQUEST_INTERRUPT_KIND,
    CHANGE_REVIEW_INTERRUPT_KIND,
    access_interrupt_request_ids,
    change_review_interrupt_request_id,
)
from custom_messages.records.tool_setup_runs import TOOL_SETUP_RUN_KIND
from runtime_settings.timed_wait_rules import TIMED_WAIT_KIND
from ua_kernel.shared_work_text import SHARED_WORK_WAIT_KIND

# A task blocked on a wait records the same kind as its interrupt.
ACCESS_REQUEST_BLOCKER = ACCESS_REQUEST_INTERRUPT_KIND
CHANGE_REVIEW_BLOCKER = CHANGE_REVIEW_INTERRUPT_KIND
CHANGE_REVIEW_DECISION_RESPONSE_KIND = "change_review_decision"
SETUP_RUN_BLOCKER = TOOL_SETUP_RUN_KIND
TIMED_WAIT_BLOCKER = TIMED_WAIT_KIND
SHARED_WORK_WAIT_BLOCKER = SHARED_WORK_WAIT_KIND

# Waits trusted code ends in this process, mapped to the record field that
# identifies one wait of that kind.
_WAIT_ID_KEYS: Mapping[str, str] = {
    SETUP_RUN_BLOCKER: "run_id",
    TIMED_WAIT_BLOCKER: "interrupt_id",
    SHARED_WORK_WAIT_BLOCKER: "wait_id",
}

# The mark of a record whose answer waits in memory for the task's lane: when
# (UTC, ISO 8601) and which agent process holds the answer. Agent ids are new
# for each process, so a mark from another id is left over from before a
# restart (``custom_agents.task_wait_reasons``).
ANSWER_HELD_AT_KEY = "answer_held_at"
ANSWER_HELD_BY_KEY = "answer_held_by"

# Shared plain-language blocker prose used by team_services.task_activity and
# custom_agents.manager_control_runtime (ARC-6).
PAUSE_BLOCKER_FALLBACK = "Waiting for operator guidance."
ACCESS_REQUESTS_BLOCKER = "Waiting for a person to decide access request(s) in the Inbox: {ids}."
CHANGE_REVIEW_BLOCKER_TEXT = "Waiting for the person to decide a change review in the Inbox: {case_id}."
REQUIRED_INPUT_BLOCKER = "Waiting for required input."
WAITING_BLOCKER = "Waiting for delegated work or required input."


def wait_id_key(kind: str) -> str:
    """The record and log field that identifies one locally-ended wait of ``kind``."""

    return _WAIT_ID_KEYS[kind]


def blocker_request_ids(blocker: dict[str, Any]) -> list[str]:
    """The access requests a blocker waits on (several for one batch pause)."""

    if str(blocker.get("kind") or "") != ACCESS_REQUEST_BLOCKER:
        return []
    return access_interrupt_request_ids(blocker)


def blocker_change_review_request_id(blocker: Mapping[str, Any] | None) -> str:
    """The wire review request id a ``change_review`` blocker waits on, or empty string."""

    if not blocker or str(blocker.get("kind") or "") != CHANGE_REVIEW_BLOCKER:
        return ""
    return change_review_interrupt_request_id(dict(blocker))


def is_change_review_blocker(blocker: Mapping[str, Any] | None, request_id: str | None = None) -> bool:
    """A ``change_review`` record; with ``request_id``, only the one for that review request."""

    rid = blocker_change_review_request_id(blocker)
    if not rid:
        return False
    return request_id is None or rid == request_id


def is_wait_blocker(blocker: Mapping[str, Any] | None, kind: str, wait_id: str | None = None) -> bool:
    """A record of a wait trusted code ends (``tool_setup_run`` or ``timed_wait``); with ``wait_id``, only that wait."""

    id_key = _WAIT_ID_KEYS.get(kind)
    if not id_key or not blocker or blocker.get("kind") != kind:
        return False
    return wait_id is None or blocker.get(id_key) == wait_id


def is_setup_run_blocker(blocker: Mapping[str, Any] | None, run_id: str | None = None) -> bool:
    """A ``set_up_tools`` record; with ``run_id``, only the one for that run."""

    return is_wait_blocker(blocker, SETUP_RUN_BLOCKER, run_id)


def is_timed_wait_blocker(blocker: Mapping[str, Any] | None, interrupt_id: str | None = None) -> bool:
    """A ``wait`` / ``long_wait`` record; with ``interrupt_id``, only the one for that interrupt."""

    return is_wait_blocker(blocker, TIMED_WAIT_BLOCKER, interrupt_id)


def is_shared_work_wait_blocker(blocker: Mapping[str, Any] | None, wait_id: str | None = None) -> bool:
    """A ``shared_work(action="wait")`` record; with ``wait_id``, only the one for that wait."""

    return is_wait_blocker(blocker, SHARED_WORK_WAIT_BLOCKER, wait_id)


def answer_held(blocker: Mapping[str, Any] | None, holder_id: str | None = None) -> bool:
    """A setup-run or timed-wait record whose answer waits for the task's lane; with ``holder_id``, held by that agent."""

    if not blocker or blocker.get("kind") not in _WAIT_ID_KEYS or not blocker.get(ANSWER_HELD_AT_KEY):
        return False
    return holder_id is None or blocker.get(ANSWER_HELD_BY_KEY) == holder_id


__all__ = [
    "ACCESS_REQUESTS_BLOCKER",
    "ACCESS_REQUEST_BLOCKER",
    "ANSWER_HELD_AT_KEY",
    "ANSWER_HELD_BY_KEY",
    "CHANGE_REVIEW_BLOCKER",
    "CHANGE_REVIEW_BLOCKER_TEXT",
    "CHANGE_REVIEW_DECISION_RESPONSE_KIND",
    "PAUSE_BLOCKER_FALLBACK",
    "REQUIRED_INPUT_BLOCKER",
    "SETUP_RUN_BLOCKER",
    "SHARED_WORK_WAIT_BLOCKER",
    "TIMED_WAIT_BLOCKER",
    "WAITING_BLOCKER",
    "answer_held",
    "blocker_change_review_request_id",
    "blocker_request_ids",
    "is_change_review_blocker",
    "is_setup_run_blocker",
    "is_shared_work_wait_blocker",
    "is_timed_wait_blocker",
    "is_wait_blocker",
    "wait_id_key",
]
