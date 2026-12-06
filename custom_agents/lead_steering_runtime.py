"""Priority lead steering turn coordinator, C10 undecided-turn guard, and B4 restart recovery (Phase 4 Step 5).

Manages the lead-side lifecycle of intent-driven steering turns:

- **Priority scheduling (11A.4, A4):** When ``team_services`` signals that a steering session
  is ready for the lead (via ``task.steer`` with ``person_steering_id``, ``task.account``, or
  B4 recovery), places the root task at the front of its queue (moving a ``WAITING`` root back
  to ``ACCEPTED`` so it runs next after any currently executing turn on that request).
- **Code-built fenced steering context:** Supplies ``build_lead_steering_context`` to
  ``LLMTurnExecutor._prepare_turn`` whenever a lead root task has open steering sessions.
- **C10 single undecided follow-up:** If a lead steering turn finishes without calling
  ``steering.decide`` for an open session, schedules at most ONE follow-up priority turn and
  logs ``event=steering_turn_undecided`` (never looping infinitely).
- **B4 restart recovery:** ``recover_lead_steering_turns_after_restart`` scans
  ``TeamCustodyRepository.active_steering_hold_roots`` during lead recovery and schedules
  priority steering turns for any open sessions that survived a restart.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import weakref
from datetime import datetime, timezone
from typing import Any, Optional

from custom_agents.lead_steering_context import build_lead_steering_context
from custom_agents.protocol1_control_work import get_team_custody_repository
from custom_agents.task_queue_safety import enqueue_priority_task
from custom_messages.enums import ProgressState, TaskHistoryImportance, TaskHistoryType
from storage.team_custody_repository import TeamCustodyRepository
from storage.team_steering_sql import (
    ACTIVE_HOLD_SESSION_STATES,
    STEERING_STATE_WITH_LEAD,
)

_LOGGER = logging.getLogger(__name__)

_OPEN_LEAD_DECISION_STATES = ACTIVE_HOLD_SESSION_STATES
_RECOVERY_WAKE_STATES = frozenset({STEERING_STATE_WITH_LEAD})

_FALLBACK_COORDINATORS: weakref.WeakKeyDictionary[Any, LeadSteeringTurnCoordinator] = (
    weakref.WeakKeyDictionary()
)
_FALLBACK_LOCK = threading.Lock()


class LeadSteeringTurnCoordinator:
    """Per-lead in-memory tracker for priority steering turns and C10 single undecided follow-ups."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._priority_roots: set[str] = set()
        self._active_steering_sessions_at_turn_start: dict[str, set[str]] = {}
        self._decided_sessions: dict[str, set[str]] = {}
        self._undecided_followups_used: dict[str, set[str]] = {}

    def mark_priority_requested(self, root_task_id: str) -> None:
        with self._lock:
            self._priority_roots.add(root_task_id)

    def is_priority_requested(self, root_task_id: str) -> bool:
        with self._lock:
            return root_task_id in self._priority_roots

    def consume_priority_requested(self, root_task_id: str) -> bool:
        with self._lock:
            if root_task_id in self._priority_roots:
                self._priority_roots.discard(root_task_id)
                return True
            return False

    def record_turn_open_sessions(self, root_task_id: str, session_ids: set[str]) -> None:
        with self._lock:
            if session_ids:
                self._active_steering_sessions_at_turn_start[root_task_id] = set(session_ids)
            else:
                self._active_steering_sessions_at_turn_start.pop(root_task_id, None)

    def pop_turn_open_sessions(self, root_task_id: str) -> set[str]:
        with self._lock:
            return self._active_steering_sessions_at_turn_start.pop(root_task_id, set())

    def record_decision(self, root_task_id: str, person_steering_id: str) -> None:
        with self._lock:
            self._decided_sessions.setdefault(root_task_id, set()).add(person_steering_id)

    def was_decided(self, root_task_id: str, person_steering_id: str) -> bool:
        with self._lock:
            return person_steering_id in self._decided_sessions.get(root_task_id, ())

    def claim_undecided_followup(self, root_task_id: str, person_steering_id: str) -> bool:
        """Return ``True`` once per ``(root_task_id, person_steering_id)`` for C10 single retry."""

        with self._lock:
            used = self._undecided_followups_used.setdefault(root_task_id, set())
            if person_steering_id in used:
                return False
            used.add(person_steering_id)
            return True

    def clear_for_root(self, root_task_id: str) -> None:
        with self._lock:
            self._priority_roots.discard(root_task_id)
            self._active_steering_sessions_at_turn_start.pop(root_task_id, None)
            self._decided_sessions.pop(root_task_id, None)
            self._undecided_followups_used.pop(root_task_id, None)


def get_lead_steering_coordinator(agent: Any) -> LeadSteeringTurnCoordinator:
    """Return the per-agent ``LeadSteeringTurnCoordinator``, creating it on first use."""

    existing = getattr(agent, "_lead_steering_coordinator", None)
    if isinstance(existing, LeadSteeringTurnCoordinator):
        return existing
    with _FALLBACK_LOCK:
        existing = getattr(agent, "_lead_steering_coordinator", None)
        if isinstance(existing, LeadSteeringTurnCoordinator):
            return existing
        try:
            cached = _FALLBACK_COORDINATORS.get(agent)
        except TypeError:
            cached = None
        if cached is not None:
            return cached
        coord = LeadSteeringTurnCoordinator()
        try:
            setattr(agent, "_lead_steering_coordinator", coord)
            return coord
        except Exception:  # noqa: BLE001
            try:
                _FALLBACK_COORDINATORS[agent] = coord
            except TypeError:
                pass
            return coord


def record_lead_steering_decision(
    agent: Any,
    *,
    root_task_id: str,
    person_steering_id: str,
    decision_type: str,
) -> None:
    """Record that the lead decided or extended ``person_steering_id`` on ``root_task_id`` (C10)."""

    _ = decision_type
    get_lead_steering_coordinator(agent).record_decision(root_task_id, person_steering_id)


def _promote_root_to_priority_queue(manager: Any, root_task_id: str) -> bool:
    """Move a runnable or WAITING root task to the front of its queue without breaking blockers."""

    info = manager.get_task_info(root_task_id)
    if info is None:
        return False
    is_terminal = getattr(manager, "is_terminal_state", None)
    if callable(is_terminal) and is_terminal(info.state):
        return False
    blockers = getattr(getattr(manager, "task_state", None), "human_interaction_blockers", None) or {}
    if root_task_id in blockers:
        return False
    if info.state == ProgressState.WAITING:
        update_state = getattr(manager, "update_main_task_state", None)
        now_iso = datetime.now(timezone.utc).isoformat()
        if callable(update_state):
            update_state(root_task_id, ProgressState.ACCEPTED, now_iso)
        else:
            info.state = ProgressState.ACCEPTED
    return enqueue_priority_task(manager, root_task_id)


def request_priority_steering_turn(
    agent: Any,
    root_task_id: str,
    *,
    reason: str = "steering_accounts_ready",
    logger: logging.Logger = _LOGGER,
) -> bool:
    """Schedule a priority steering turn for ``root_task_id`` next after any running turn (11A.4, A4)."""

    if not bool(getattr(agent, "is_team_lead", False)):
        return False
    cleaned_root = str(root_task_id or "").strip()
    if not cleaned_root:
        return False
    coord = get_lead_steering_coordinator(agent)
    coord.mark_priority_requested(cleaned_root)
    manager = getattr(agent, "task_manager", None)
    if manager is None:
        return False
    info = manager.get_task_info(cleaned_root)
    if info is None:
        return False
    is_executing = getattr(manager, "is_executing_state", None)
    if callable(is_executing) and is_executing(info.state):
        # A turn on this root is running right now; priority_requested ensures the
        # steering turn runs next immediately once this turn finishes.
        logger.info(
            "Marked root task for priority steering turn after current turn completes. "
            "event=lead_steering_priority_deferred_running agent_id=%s root_task_id=%s reason=%s",
            getattr(agent, "id", "-"),
            cleaned_root,
            reason,
        )
        return True
    promoted = _promote_root_to_priority_queue(manager, cleaned_root)
    if promoted:
        logger.info(
            "Queued priority lead steering turn at front of lane. "
            "event=lead_steering_priority_queued agent_id=%s root_task_id=%s reason=%s",
            getattr(agent, "id", "-"),
            cleaned_root,
            reason,
        )
        with contextlib.suppress(Exception):
            from custom_agents.pending_work_runtime import schedule_pending_work

            schedule_pending_work(agent)
    return promoted


def build_turn_steering_instruction(
    agent: Any,
    task_id: Optional[str],
    *,
    custody_repo: Optional[TeamCustodyRepository] = None,
) -> Optional[str]:
    """Build the code-built fenced steering context for a lead turn and record open sessions (11A.4, C10)."""

    if not task_id or not bool(getattr(agent, "is_team_lead", False)):
        return None
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    repo = custody_repo or get_team_custody_repository(agent)
    if repo is None or not team_id:
        return None
    open_sessions = repo.list_open_steering_sessions_for_root(team_id, task_id)
    coord = get_lead_steering_coordinator(agent)
    coord.consume_priority_requested(task_id)
    if not open_sessions:
        coord.record_turn_open_sessions(task_id, set())
        return None
    coord.record_turn_open_sessions(
        task_id,
        {s.person_steering_id for s in open_sessions if s.state in _OPEN_LEAD_DECISION_STATES},
    )
    return build_lead_steering_context(
        agent,
        root_task_id=task_id,
        custody_repo=repo,
        sessions=open_sessions,
    )


def handle_post_steering_turn_check(
    agent: Any,
    task_id: Optional[str],
    *,
    custody_repo: Optional[TeamCustodyRepository] = None,
    logger: logging.Logger = _LOGGER,
) -> bool:
    """Enforce C10 single undecided follow-up and queued priority follow-ups after a lead turn ends.

    Returns ``True`` if a priority follow-up steering turn was scheduled.
    """

    if not task_id or not bool(getattr(agent, "is_team_lead", False)):
        return False
    coord = get_lead_steering_coordinator(agent)
    had_open = coord.pop_turn_open_sessions(task_id)
    if coord.is_priority_requested(task_id):
        return request_priority_steering_turn(agent, task_id, reason="steering_arrived_mid_turn", logger=logger)

    if not had_open:
        return False
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    repo = custody_repo or get_team_custody_repository(agent)
    if repo is None or not team_id:
        return False
    still_open = [
        s
        for s in repo.list_open_steering_sessions_for_root(team_id, task_id)
        if s.person_steering_id in had_open
        and s.state in _OPEN_LEAD_DECISION_STATES
        and s.holds_sent > 0
        and not coord.was_decided(task_id, s.person_steering_id)
    ]
    if not still_open:
        return False

    needs_followup: list[str] = []
    for session in still_open:
        if coord.claim_undecided_followup(task_id, session.person_steering_id):
            needs_followup.append(session.person_steering_id)
            logger.warning(
                "Lead steering turn finished without deciding open steering session; scheduling one follow-up turn. "
                "event=steering_turn_undecided agent_id=%s root_task_id=%s person_steering_id=%s state=%s",
                getattr(agent, "id", "-"),
                task_id,
                session.person_steering_id,
                session.state,
            )
        else:
            logger.warning(
                "Lead steering turn remained undecided after single follow-up; not scheduling another retry. "
                "event=steering_turn_undecided_limit_reached agent_id=%s root_task_id=%s person_steering_id=%s",
                getattr(agent, "id", "-"),
                task_id,
                session.person_steering_id,
            )
    if not needs_followup:
        return False

    manager = getattr(agent, "task_manager", None)
    if manager is not None and callable(getattr(manager, "append_history_entry", None)):
        with contextlib.suppress(Exception):
            manager.append_history_entry(
                task_id,
                f"Lead steering turn did not decide open steering session(s) {', '.join(needs_followup)}; scheduling one follow-up steering turn.",
                entry_type=TaskHistoryType.TASK_EVENT,
                importance=TaskHistoryImportance.HIGH,
                details={
                    "event": "steering_turn_undecided",
                    "person_steering_ids": list(needs_followup),
                },
            )
    return request_priority_steering_turn(agent, task_id, reason="c10_undecided_followup", logger=logger)


def recover_lead_steering_turns_after_restart(
    agent: Any,
    *,
    custody_repo: Optional[TeamCustodyRepository] = None,
    logger: logging.Logger = _LOGGER,
) -> list[str]:
    """Re-queue priority lead steering turns for open steering sessions surviving restart (B4)."""

    if not bool(getattr(agent, "is_team_lead", False)):
        return []
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    repo = custody_repo or get_team_custody_repository(agent)
    manager = getattr(agent, "task_manager", None)
    if repo is None or not team_id or manager is None:
        return []
    candidate_roots = set(repo.active_steering_hold_roots(team_id))
    get_infos = getattr(manager, "get_locally_executable_task_infos", None)
    if callable(get_infos):
        for info in get_infos():
            if not getattr(info.task, "parent_task_id", None):
                candidate_roots.add(str(info.task.task_id))

    scheduled: list[str] = []
    for root_id in sorted(candidate_roots):
        info = manager.get_task_info(root_id)
        if info is None:
            continue
        is_terminal = getattr(manager, "is_terminal_state", None)
        if callable(is_terminal) and is_terminal(info.state):
            continue
        open_sessions = repo.list_open_steering_sessions_for_root(team_id, root_id)
        if any(s.state in _RECOVERY_WAKE_STATES for s in open_sessions):
            if request_priority_steering_turn(
                agent,
                root_id,
                reason="restart_recovery_b4",
                logger=logger,
            ):
                scheduled.append(root_id)
    return scheduled


__all__ = [
    "LeadSteeringTurnCoordinator",
    "build_turn_steering_instruction",
    "get_lead_steering_coordinator",
    "handle_post_steering_turn_check",
    "record_lead_steering_decision",
    "recover_lead_steering_turns_after_restart",
    "request_priority_steering_turn",
]
