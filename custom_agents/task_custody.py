"""Admission-time custody check against authoritative ``team_services_task_custody``.

Authoritative task custody lives in ``team_services`` (``team_services_task_custody``);
there is no host-side custody table and admission never moves custody in SQL. Instead,
before admitting a delivered task locally, this module reads ``team_services_task_custody``
(via ``RuntimeStateStore.get_task_custody``) to avoid admitting an obvious duplicate copy:

- drops it (acknowledged, logged) while a live agent already holds custody;
- admits it when no agent holds it, when this agent already holds it, when the lead
  re-sent it after that holder handed it back (``redispatch_notice``), or when the
  recorded holder is gone (``custom_agents.agent_liveness``).

Actual custody confirmation or reassignment happens through ``team_services``
(``task.claimed`` -> ``custody.confirmed`` / ``custody.moved``, or ``custody.decide``
for gone-holder recovery). The local snapshot save still checks the team's finished-task
archive (``completed_tasks``) and raises ``TaskCustodyFinished`` if the task was
archived before admission committed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Any, Optional

from custom_agents.agent_liveness import LivenessPurpose, owner_liveness
from storage.team_custody_repository import STATE_CLAIMED, TERMINAL_CUSTODY_STATES

logger = logging.getLogger(__name__)

# Why admission went the way it did (logged as ``reason``).
CUSTODY_FREE = "free"
CUSTODY_MINE = "already_mine"
CUSTODY_HANDED_BACK = "handed_back_by_holder"
CUSTODY_HOLDER_GONE = "holder_gone"
CUSTODY_HELD = "held_by_live_agent"
# The task was finished before the admission's own transaction (an archive row).
CUSTODY_FINISHED_MEANWHILE = "finished_meanwhile"


@dataclass(frozen=True)
class CustodyDecision:
    admit: bool
    reason: str
    # The current holder recorded in team_services_task_custody, if any.
    holder_agent_id: Optional[str] = None

    @property
    def takeover_from(self) -> Optional[str]:
        """Prior holder when admitting a handed-back or gone-holder copy, else None."""
        return self.holder_agent_id if self.admit and self.reason in {CUSTODY_HANDED_BACK, CUSTODY_HOLDER_GONE} else None


def holder_gone(agent: Any, holder_agent_id: str, *, now: Optional[datetime] = None) -> bool:
    """Whether a task's holder has provably stopped: the team's owner-liveness rule.

    One seam (``agent_liveness.owner_liveness``, logged with purpose
    ``custody_admission``): the holder's launch record decides when it has
    one, otherwise its heartbeat and process identity. Under that rule a live
    process counts as alive even after it announced its exit.
    """

    return owner_liveness(agent, holder_agent_id, purpose=LivenessPurpose.CUSTODY_ADMISSION, now=now).gone


def decide_admission(agent: Any, task_id: str, prior_worker_agent_id: Optional[str]) -> CustodyDecision:
    """Decide whether this agent may admit ``task_id`` (read-only custody lookup; run on the task lane)."""

    team_id = str(agent.team_id or "")
    if not team_id:
        return CustodyDecision(True, CUSTODY_FREE)
    row = agent.task_manager.runtime_state_store.get_task_custody(team_id, [task_id]).get(task_id)
    if row is None:
        return CustodyDecision(True, CUSTODY_FREE)
    holder = row.holder_agent_id
    if holder == agent.id:
        return CustodyDecision(True, CUSTODY_MINE, holder)
    if prior_worker_agent_id and prior_worker_agent_id == holder:
        return CustodyDecision(True, CUSTODY_HANDED_BACK, holder)
    if holder_gone(agent, holder):
        return CustodyDecision(True, CUSTODY_HOLDER_GONE, holder)
    return CustodyDecision(False, CUSTODY_HELD, holder)


async def check_admission(agent: Any, task_id: str, msg_meta: Any) -> CustodyDecision:
    """Decide and log; a refused copy is acknowledged by the caller and dropped."""

    notice = getattr(msg_meta, "redispatch_notice", None)
    decision: CustodyDecision = await agent.task_manager.operations_runtime.run(
        partial(decide_admission, agent, task_id, getattr(notice, "prior_worker_agent_id", None))
    )
    if not decision.admit:
        log_dropped_copy(agent, task_id, decision.reason, decision.holder_agent_id)
    elif decision.takeover_from:
        agent._logger.info(
            "Admitting a task whose prior holder handed it back or is gone; "
            "custody confirmation follows through team_services. event=task_custody_admit_after_prior_holder "
            "agent_id=%s task_id=%s previous_holder_agent_id=%s reason=%s",
            agent.id,
            task_id,
            decision.takeover_from,
            decision.reason,
        )
    return decision


def authoritatively_holds_custody(agent: Any, task_id: str) -> bool:
    """Whether ``team_services_task_custody`` explicitly names ``agent`` as the active holder of ``task_id``.

    Unlike ``holds_task_custody`` (which treats tasks without a custody row as
    locally held), this check returns False when no custody row exists, when
    ``team_id`` is empty, or when the store cannot be read. Used before
    confirm-time cleanup withdraws another holder's waiting requests.
    """

    info = agent.task_manager.get_task_info(task_id)
    if info is None or getattr(info, "awaiting_custody", False):
        return False
    team_id = str(getattr(agent, "team_id", "") or "")
    if not team_id:
        return False
    runtime_store = getattr(agent.task_manager, "runtime_state_store", None)
    get_states = getattr(runtime_store, "get_team_custody_states", None)
    if not callable(get_states):
        return False
    try:
        states = get_states(team_id, [task_id])
    except Exception as exc:  # noqa: BLE001 - fail closed; never withdraw another holder's request
        logger.warning(
            "Could not verify authoritative task custody; skipping predecessor request cleanup. "
            "event=task_custody_check_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            agent.id,
            type(exc).__name__,
            exc_info=exc,
        )
        return False
    row = states.get(task_id)
    if row is None:
        return False
    return (
        row.state == STATE_CLAIMED
        and row.holder_agent_id == agent.id
        and not row.stop_requested
    )


def custody_allows_archived_task_request_cleanup(agent: Any, task_id: str) -> bool:
    """Whether ``team_services_task_custody`` allows withdrawing foreign waiting requests when archiving ``task_id``.

    Fails closed (returns ``False``) when ``team_id`` is empty, the custody store
    is unavailable or raises, or no custody row exists. Returns ``True`` only when
    the task has been marked ``stop_requested``, its custody row is already in a
    terminal state, or this agent is the recorded ``STATE_CLAIMED`` holder. Never
    allows a stale copy to withdraw requests while another live agent holds
    custody or while the task is still queued/handed back without a stop request.
    """

    team_id = str(getattr(agent, "team_id", "") or "")
    if not team_id:
        return False
    runtime_store = getattr(agent.task_manager, "runtime_state_store", None)
    get_states = getattr(runtime_store, "get_team_custody_states", None)
    if not callable(get_states):
        return False
    try:
        states = get_states(team_id, [task_id])
    except Exception as exc:  # noqa: BLE001 - fail closed; never withdraw another holder's live request
        logger.warning(
            "Could not verify task custody during archive; skipping foreign request cleanup. "
            "event=archived_task_custody_check_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            agent.id,
            type(exc).__name__,
            exc_info=exc,
        )
        return False
    row = states.get(task_id)
    if row is None:
        return False
    return (
        bool(row.stop_requested)
        or row.state in TERMINAL_CUSTODY_STATES
        or (row.state == STATE_CLAIMED and row.holder_agent_id == agent.id)
    )


def custody_row_allows_finished_task_recovery(
    row: Any, *, archived_owner_agent_id: Optional[str]
) -> bool:
    """Whether an archived task's custody row permits recovery withdrawal of waiting requests.

    When no custody row exists (non-protocol-1 local task), the archive row alone
    is authoritative. When a custody row exists, recovery withdraws waiting
    requests only if the task is marked ``stop_requested``, already in a terminal
    custody state, or still ``STATE_CLAIMED`` by the same agent that archived it.
    A stale copy archived while another live agent holds custody (or while the
    task is still queued or handed back without a stop request) fails closed.
    """

    if row is None:
        return True
    return (
        bool(row.stop_requested)
        or row.state in TERMINAL_CUSTODY_STATES
        or (
            row.state == STATE_CLAIMED
            and bool(archived_owner_agent_id)
            and row.holder_agent_id == archived_owner_agent_id
        )
    )


def holds_task_custody(agent: Any, task_id: str) -> bool:
    """Whether this agent currently holds custody of ``task_id`` (run on the task lane).

    Reads authoritative ``team_services_task_custody`` via
    ``RuntimeStateStore.get_team_custody_states``. Tasks with no custody row
    (local non-protocol1 tasks or locally-started scheduled runs) count as held
    while present locally and not ``awaiting_custody``. Fails closed on store
    errors so a stale holder never rebinds or recovers a moved task.
    """

    info = agent.task_manager.get_task_info(task_id)
    if info is None or getattr(info, "awaiting_custody", False):
        return False
    team_id = str(agent.team_id or "")
    if not team_id:
        return True
    try:
        states = agent.task_manager.runtime_state_store.get_team_custody_states(team_id, [task_id])
    except Exception as exc:  # noqa: BLE001 - fail closed; the next recovery pass tries again
        logger.warning(
            "Could not verify task custody; skipping recovery for this pass. "
            "event=task_custody_check_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            agent.id,
            type(exc).__name__,
            exc_info=exc,
        )
        return False
    row = states.get(task_id)
    if row is None:
        return True
    return (
        row.state == STATE_CLAIMED
        and row.holder_agent_id == agent.id
        and not row.stop_requested
    )


def log_dropped_copy(agent: Any, task_id: str, reason: str, holder_agent_id: Optional[str]) -> None:
    agent._logger.warning(
        "Dropped a copy of a task another agent holds. event=task_copy_dropped_held_elsewhere "
        "agent_id=%s task_id=%s holder_agent_id=%s reason=%s",
        agent.id,
        task_id,
        holder_agent_id,
        reason,
    )


__all__ = [
    "CUSTODY_FINISHED_MEANWHILE",
    "CUSTODY_FREE",
    "CUSTODY_HANDED_BACK",
    "CUSTODY_HELD",
    "CUSTODY_HOLDER_GONE",
    "CUSTODY_MINE",
    "CustodyDecision",
    "authoritatively_holds_custody",
    "check_admission",
    "custody_allows_archived_task_request_cleanup",
    "custody_row_allows_finished_task_recovery",
    "decide_admission",
    "holder_gone",
    "holds_task_custody",
    "log_dropped_copy",
]
