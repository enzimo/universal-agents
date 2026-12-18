"""Whether a task waits for its requester's answer: one rule for the agent and the team services.

A turn that pauses for input from whoever asked for the task (a clarifying question
for the person, or an interrupt passed up to the requesting agent) records
``INTERRUPT_REQUEST_EVENT`` in the task's history, with
``INTERRUPT_WAITS_ON_REQUESTER_KEY`` true when the answer has to come from the
requester (``custom_agents.task_steering_runtime.send_interrupt_request_for_result``).
Waits that trusted code ends in the agent's own process (access decisions, tool
setup runs, timed waits) record it false.

The task waits for that answer until it starts running again (``last_started_at``).
Three readers share this rule, so it lives in this small module with no runtime
imports:

- the stuck-task check (``custom_agents.task_wait_reasons``) excuses such a task;
- the holder routes a person's ``task.steer`` guidance for such a task through the
  interrupt-answer path (``custom_agents.protocol1_control_work``, Step 8 C02);
- the team services read the holder's saved record of the task
  (``team_services.task_activity``) to answer a person's ``tasks.steer`` while the
  task waits for their answer even when the holder's type has mid-turn steering off,
  as the gateway's old interrupt answer did.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

from runtime_settings.timed_wait_rules import parse_utc
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ProgressState

INTERRUPT_REQUEST_EVENT = "task_steering_interrupt_request"
INTERRUPT_WAITS_ON_REQUESTER_KEY = "waits_on_requester"
INTERRUPT_RESUMED_EVENT = "task_steering_interrupt_resumed"
INTERRUPT_RESPONSE_RECOVERY_EVENT = "task_steering_interrupt_response_recovery"
ANSWER_TAKEN_EVENTS = frozenset({INTERRUPT_RESUMED_EVENT, INTERRUPT_RESPONSE_RECOVERY_EVENT})
GUIDANCE_ACCEPTED_EVENT = "task_steering_proactive_guidance_accepted"
GUIDANCE_APPLIED_EVENT = "task_steering_proactive_guidance_applied"
GUIDANCE_TAKEN_EVENTS = frozenset({GUIDANCE_ACCEPTED_EVENT, GUIDANCE_APPLIED_EVENT})
STEERING_HOLD_APPLIED_EVENT = "task_steering_hold_applied"
STEERING_RELEASE_APPLIED_EVENT = "task_steering_release_applied"
STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT = "task_steering_hold_timed_out_locally"
SYNTHETIC_REFUSAL_CLEAR_REASON = "guidance_cleared_hold_before_refusal"

# A running state means a turn runs or is about to (``TaskManager.is_executing_state``;
# ``tests/test_task_wait_reasons.py`` keeps them equal).
RUNNING_STATES = frozenset(
    {ProgressState.FINALIZING_PLAN, ProgressState.IN_PROGRESS, ProgressState.PREPARING, ProgressState.RETRYING}
)


def _last_started(states: Iterable[tuple[Any, Any]]) -> datetime | None:
    started = []
    for state, moment in states:
        try:
            progress = ProgressState(state)
        except ValueError:
            continue
        if progress in RUNNING_STATES and (parsed := parse_utc(moment)) is not None:
            started.append(parsed)
    return max(started) if started else None


def _asked_requester_since(history: Iterable[tuple[Mapping[str, Any], Any]], started: datetime | None) -> bool:
    """Whether a (details, timestamp) history entry asked the requester after ``started`` and has not been answered."""

    latest_asked: datetime | None = None
    latest_answered: datetime | None = None
    for details, timestamp in history:
        event = details.get("event")
        if event == INTERRUPT_REQUEST_EVENT and details.get(INTERRUPT_WAITS_ON_REQUESTER_KEY) is True:
            asked = parse_utc(timestamp)
            if asked is not None and (latest_asked is None or asked > latest_asked):
                latest_asked = asked
        elif event in ANSWER_TAKEN_EVENTS:
            answered = parse_utc(timestamp)
            if answered is not None and (latest_answered is None or answered > latest_answered):
                latest_answered = answered
    if latest_asked is None:
        return False
    cutoff = max((moment for moment in (started, latest_answered) if moment is not None), default=None)
    return cutoff is None or latest_asked > cutoff


def last_started_at(task: Task) -> datetime | None:
    """When the task last moved into a running state, or None if it never ran."""

    return _last_started(task.task_state or [])


def waits_on_requester(task: Task) -> bool:
    """An interrupt sent to the requester after the task last started (module docstring)."""

    history = ((entry.details or {}, entry.timestamp) for entry in task.execution_history or [])
    return _asked_requester_since(history, last_started_at(task))


def saved_task_waits_on_requester(task: Mapping[str, Any]) -> bool:
    """``waits_on_requester`` for a task's saved JSON (``TaskSnapshotRecord.task``), without parsing it whole."""

    states = [
        (item[0], item[1])
        for item in task.get("task_state") or []
        if isinstance(item, (list, tuple)) and len(item) == 2
    ]
    history = (
        (entry.get("details") or {}, entry.get("timestamp"))
        for entry in task.get("execution_history") or []
        if isinstance(entry, Mapping)
    )
    return _asked_requester_since(history, _last_started(states))


__all__ = [
    "ANSWER_TAKEN_EVENTS",
    "GUIDANCE_ACCEPTED_EVENT",
    "GUIDANCE_APPLIED_EVENT",
    "GUIDANCE_TAKEN_EVENTS",
    "INTERRUPT_REQUEST_EVENT",
    "INTERRUPT_RESPONSE_RECOVERY_EVENT",
    "INTERRUPT_RESUMED_EVENT",
    "INTERRUPT_WAITS_ON_REQUESTER_KEY",
    "RUNNING_STATES",
    "STEERING_HOLD_APPLIED_EVENT",
    "STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT",
    "STEERING_RELEASE_APPLIED_EVENT",
    "SYNTHETIC_REFUSAL_CLEAR_REASON",
    "last_started_at",
    "saved_task_waits_on_requester",
    "waits_on_requester",
]
