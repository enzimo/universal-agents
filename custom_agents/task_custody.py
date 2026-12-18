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

from ua_kernel.agent_constants import (
    ARCHIVE_CLEANUP_NONE,
    ARCHIVE_CLEANUP_TASK_ENDED,
    ARCHIVE_CLEANUP_TASK_MOVED,
)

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
        agent.logger.info(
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


def archived_task_request_cleanup_mode(
    row: Any,
    *,
    archiving_agent_id: Optional[str],
    requester_agent_id: Optional[str],
    custody_lookup_failed: bool = False,
) -> str:
    """How archive-time cleanup and finished-task recovery may withdraw one waiting request (or setup run).

    Shared by ``_clean_up_archived_task`` and ``withdraw_requests_of_finished_tasks``
    so both paths enforce one fail-closed custody rule for own and foreign waits alike:

    - ``ARCHIVE_CLEANUP_NONE``: leave untouched (custody lookup failed, missing
      requester, foreign request with no custody row, or a live non-terminal
      unstopped task held by another agent / queued / handed back — even for
      a stale predecessor's own request that the live holder may adopt).
    - ``ARCHIVE_CLEANUP_TASK_ENDED``: withdraw with task-ended wording when
      ``row.stop_requested`` is True, ``row.state`` is in
      ``TERMINAL_CUSTODY_STATES``, ``row`` is ``STATE_CLAIMED`` by
      ``archiving_agent_id`` for its own request, or ``row is None`` (local
      non-Protocol-1 task) for the archiving agent's own request.
    - ``ARCHIVE_CLEANUP_TASK_MOVED``: withdraw with non-blocking
      ``CUSTODY_MOVE_WITHDRAWAL_REASON`` when ``archiving_agent_id`` holds
      ``STATE_CLAIMED`` without ``stop_requested`` and a predecessor's foreign
      request is still waiting (so parent workflow steps are not poisoned).
    """

    if custody_lookup_failed or not requester_agent_id:
        return ARCHIVE_CLEANUP_NONE
    is_own = bool(archiving_agent_id) and requester_agent_id == archiving_agent_id
    if row is None:
        return ARCHIVE_CLEANUP_TASK_ENDED if is_own else ARCHIVE_CLEANUP_NONE
    if bool(row.stop_requested) or row.state in TERMINAL_CUSTODY_STATES:
        return ARCHIVE_CLEANUP_TASK_ENDED
    if row.state == STATE_CLAIMED and bool(archiving_agent_id) and row.holder_agent_id == archiving_agent_id:
        return ARCHIVE_CLEANUP_TASK_ENDED if is_own else ARCHIVE_CLEANUP_TASK_MOVED
    return ARCHIVE_CLEANUP_NONE


def load_archived_task_custody_row(agent: Any, task_id: str) -> tuple[Any, bool]:
    """Read ``team_services_task_custody`` for ``task_id`` during archive cleanup: ``(row, lookup_failed)``.

    Fails closed (``(None, True)``) when ``team_id`` is empty or the custody store
    raises. Returns ``(None, False)`` when no custody store is wired or no custody
    row exists for ``task_id`` (local non-Protocol-1 tasks).
    """

    team_id = str(getattr(agent, "team_id", "") or "")
    if not team_id:
        return None, True
    runtime_store = getattr(agent.task_manager, "runtime_state_store", None)
    get_states = getattr(runtime_store, "get_team_custody_states", None)
    if not callable(get_states):
        return None, False
    try:
        states = get_states(team_id, [task_id])
    except Exception as exc:  # noqa: BLE001 - fail closed; never withdraw another holder's live request
        logger.warning(
            "Could not verify task custody during archive; skipping waiting request cleanup. "
            "event=archived_task_custody_check_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            agent.id,
            type(exc).__name__,
            exc_info=exc,
        )
        return None, True
    return states.get(task_id), False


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
    agent.logger.warning(
        "Dropped a copy of a task another agent holds. event=task_copy_dropped_held_elsewhere "
        "agent_id=%s task_id=%s holder_agent_id=%s reason=%s",
        agent.id,
        task_id,
        holder_agent_id,
        reason,
    )


__all__ = [
    "ARCHIVE_CLEANUP_NONE",
    "ARCHIVE_CLEANUP_TASK_ENDED",
    "ARCHIVE_CLEANUP_TASK_MOVED",
    "CUSTODY_FINISHED_MEANWHILE",
    "CUSTODY_FREE",
    "CUSTODY_HANDED_BACK",
    "CUSTODY_HELD",
    "CUSTODY_HOLDER_GONE",
    "CUSTODY_MINE",
    "CustodyDecision",
    "archived_task_request_cleanup_mode",
    "authoritatively_holds_custody",
    "check_admission",
    "decide_admission",
    "holder_gone",
    "holds_task_custody",
    "load_archived_task_custody_row",
    "log_dropped_copy",
]
