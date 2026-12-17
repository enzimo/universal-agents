"""Priority lead steering turn coordinator, C10 undecided-turn guard, and B4 restart recovery (Phase 4 Step 5).

Manages the lead-side lifecycle of intent-driven steering turns:

- **Priority scheduling (11A.4, A4, C34):** When ``team_services`` signals that a steering session
  is ready for the lead (via ``task.steer`` with ``person_steering_id``, ``task.account``, or
  B4 recovery), places the root task at the front of its queue inside a single
  ``operations_runtime.run`` operation (moving a ``WAITING`` root back to ``ACCEPTED`` so it
  runs next after any currently executing turn on that request).
- **Code-built fenced steering & worker-intent context:** Supplies async
  ``build_turn_steering_instruction`` and ``build_turn_worker_intent_instruction`` to
  ``LLMTurnExecutor._prepare_turn`` with synchronous store reads offloaded via
  ``asyncio.to_thread`` and ``TaskManager`` reads marshaled on the operations lane.
- **C10 single undecided follow-up (C35):** Runs ``handle_post_steering_turn_check`` after the
  host turn's state has settled (never while still ``IN_PROGRESS``). If a lead steering turn
  finishes without calling ``steering.decide`` for an open session, schedules at most ONE
  follow-up priority turn and logs ``event=steering_turn_undecided``.
- **B4 restart recovery:** ``recover_lead_steering_turns_after_restart`` scans
  ``TeamCustodyRepository.active_steering_hold_roots`` during lead recovery and schedules
  priority steering turns for any open sessions that survived a restart.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import threading
import weakref
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from custom_agents.lead_steering_context import (
    build_lead_steering_context,
    build_worker_intent_context,
)
from custom_agents.protocol1_control_work import get_team_custody_repository
from custom_agents.task_queue_safety import enqueue_priority_task
from custom_messages.enums import ProgressState, TaskHistoryImportance, TaskHistoryType
from storage.team_custody_repository import TeamCustodyRepository
from storage.team_steering_sql import (
    ACTIVE_HOLD_SESSION_STATES,
    STEERING_STATE_WITH_LEAD,
    TARGET_MODE_UNREACHABLE,
)

_LOGGER = logging.getLogger(__name__)

_OPEN_LEAD_DECISION_STATES = ACTIVE_HOLD_SESSION_STATES
_RECOVERY_WAKE_STATES = frozenset({STEERING_STATE_WITH_LEAD})

_FALLBACK_COORDINATORS: weakref.WeakKeyDictionary[Any, LeadSteeringTurnCoordinator] = (
    weakref.WeakKeyDictionary()
)
_FALLBACK_LOCK = threading.Lock()


async def _run_tm_op(manager: Any, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Marshal a TaskManager operation through ``operations_runtime.run`` when available (C34)."""

    ops = getattr(manager, "operations_runtime", None)
    run = getattr(ops, "run", None)
    if callable(run):
        return await run(fn, *args, **kwargs)
    return fn(*args, **kwargs)


class LeadSteeringTurnCoordinator:
    """Per-lead in-memory tracker for priority steering turns and C10 single undecided follow-ups."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._priority_roots: set[str] = set()
        self._active_steering_sessions_at_turn_start: dict[str, set[str]] = {}
        self._decided_sessions: dict[str, set[str]] = {}
        self._extended_this_turn: dict[str, set[str]] = {}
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

    def record_extension(self, root_task_id: str, person_steering_id: str) -> None:
        """Acknowledge an ``extend_hold`` for the current turn only so later turns still enforce C10 (F11)."""

        with self._lock:
            self._extended_this_turn.setdefault(root_task_id, set()).add(person_steering_id)

    def pop_turn_extended_sessions(self, root_task_id: str) -> set[str]:
        with self._lock:
            return self._extended_this_turn.pop(root_task_id, set())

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
            self._extended_this_turn.pop(root_task_id, None)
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
    """Record that the lead decided or extended ``person_steering_id`` on ``root_task_id`` (C10, F11)."""

    coord = get_lead_steering_coordinator(agent)
    if decision_type == "extend_hold":
        coord.record_extension(root_task_id, person_steering_id)
    else:
        coord.record_decision(root_task_id, person_steering_id)


def _inspect_and_promote_root_to_priority_queue(manager: Any, root_task_id: str) -> str:
    """Atomically inspect state, wake a WAITING root, and promote it to queue index 0 (C34).

    Must execute inside ``manager.operations_runtime.run`` (via ``functools.partial``).
    Returns one of ``"queued"``, ``"executing"``, ``"missing"``, ``"terminal"``,
    ``"blocked"``, or ``"not_ready"``.
    """

    info = manager.get_task_info(root_task_id)
    if info is None:
        return "missing"
    is_terminal = getattr(manager, "is_terminal_state", None)
    if callable(is_terminal) and is_terminal(info.state):
        return "terminal"
    is_executing = getattr(manager, "is_executing_state", None)
    if callable(is_executing) and is_executing(info.state):
        return "executing"
    blockers = getattr(getattr(manager, "task_state", None), "human_interaction_blockers", None) or {}
    if root_task_id in blockers:
        return "blocked"
    if info.state == ProgressState.WAITING:
        update_state = getattr(manager, "update_main_task_state", None)
        now_iso = datetime.now(timezone.utc).isoformat()
        if callable(update_state):
            update_state(root_task_id, ProgressState.ACCEPTED, now_iso)
        else:
            info.state = ProgressState.ACCEPTED
    return "queued" if enqueue_priority_task(manager, root_task_id) else "not_ready"


async def request_priority_steering_turn(
    agent: Any,
    root_task_id: str,
    *,
    reason: str = "steering_accounts_ready",
    logger: logging.Logger = _LOGGER,
) -> bool:
    """Schedule a priority steering turn for ``root_task_id`` next after any running turn (11A.4, A4, C34)."""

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
    outcome = await _run_tm_op(
        manager,
        functools.partial(_inspect_and_promote_root_to_priority_queue, manager, cleaned_root),
    )
    if outcome == "executing":
        # A turn on this root is running right now; priority_requested ensures the
        # steering turn runs next once the host turn finishes settling its state (C35).
        logger.info(
            "Marked root task for priority steering turn after current turn completes. "
            "event=lead_steering_priority_deferred_running agent_id=%s root_task_id=%s reason=%s",
            getattr(agent, "id", "-"),
            cleaned_root,
            reason,
        )
        return True
    if outcome == "queued":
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
        return True
    if outcome == "terminal":
        coord.clear_for_root(cleaned_root)
    return False


async def build_turn_steering_instruction(
    agent: Any,
    task_id: Optional[str],
    *,
    custody_repo: Optional[TeamCustodyRepository] = None,
) -> Optional[str]:
    """Build the code-built fenced steering context for a lead turn and record open sessions (11A.4, C10, C34)."""

    if not task_id or not bool(getattr(agent, "is_team_lead", False)):
        return None
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    repo = custody_repo or get_team_custody_repository(agent)
    if repo is None or not team_id:
        return None
    open_sessions = await asyncio.to_thread(repo.list_open_steering_sessions_for_root, team_id, task_id)
    coord = get_lead_steering_coordinator(agent)
    coord.consume_priority_requested(task_id)
    if not open_sessions:
        coord.record_turn_open_sessions(task_id, set())
        return None
    coord.record_turn_open_sessions(
        task_id,
        {s.person_steering_id for s in open_sessions if s.state in _OPEN_LEAD_DECISION_STATES},
    )
    manager = getattr(agent, "task_manager", None)
    task_info = (
        await _run_tm_op(manager, manager.get_task_info, task_id)
        if manager is not None and callable(getattr(manager, "get_task_info", None))
        else None
    )
    rendered_view_sessions = (
        getattr(agent, "_consumed_turn_guidance_view_sessions", None) or {}
    ).pop(task_id, frozenset())
    return await asyncio.to_thread(
        build_lead_steering_context,
        agent,
        root_task_id=task_id,
        custody_repo=repo,
        sessions=open_sessions,
        task_info=task_info,
        rendered_view_session_ids=rendered_view_sessions,
    )


async def build_turn_worker_intent_instruction(
    agent: Any,
    task_id: Optional[str],
) -> Optional[str]:
    """Build fenced ``CURRENT REQUEST INTENT`` prompt instruction for a worker subtask turn (11A.4, A4, C32)."""

    if not task_id or bool(getattr(agent, "is_team_lead", False)):
        return None
    return await asyncio.to_thread(
        build_worker_intent_context,
        agent,
        task_id=task_id,
    )


def _session_needs_lead_decision(repo: Any, team_id: str, session: Any) -> bool:
    """Whether ``session`` still requires a lead ``steering.decide`` (held subtasks or undecided unreachable targets; C44)."""

    if getattr(session, "holds_sent", 0) > 0:
        return True
    list_targets = getattr(repo, "list_steering_targets", None)
    if not callable(list_targets):
        return False
    targets = list_targets(team_id, session.person_steering_id)
    return any(
        getattr(t, "delivery_mode", None) == TARGET_MODE_UNREACHABLE
        and getattr(t, "decision_action", None) is None
        for t in targets
    )


async def handle_post_steering_turn_check(
    agent: Any,
    task_id: Optional[str],
    *,
    custody_repo: Optional[TeamCustodyRepository] = None,
    logger: logging.Logger = _LOGGER,
) -> bool:
    """Enforce C10 single undecided follow-up and queued priority follow-ups after a lead turn settles (C34, C35).

    Must be called AFTER the host turn has settled ``task_id``'s state (e.g., to ``WAITING``,
    ``ACCEPTED``, ``PAUSED``, or terminal) so a mid-turn priority arrival or C10 follow-up
    promotes the root immediately rather than seeing a stale ``IN_PROGRESS`` state.
    Returns ``True`` if a priority follow-up steering turn was scheduled.
    """

    if not task_id or not bool(getattr(agent, "is_team_lead", False)):
        return False
    coord = get_lead_steering_coordinator(agent)
    had_open = coord.pop_turn_open_sessions(task_id)
    extended_this_turn = coord.pop_turn_extended_sessions(task_id)
    if coord.is_priority_requested(task_id):
        return await request_priority_steering_turn(
            agent, task_id, reason="steering_arrived_mid_turn", logger=logger
        )

    if not had_open:
        return False
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    repo = custody_repo or get_team_custody_repository(agent)
    if repo is None or not team_id:
        return False
    open_sessions = await asyncio.to_thread(
        repo.list_open_steering_sessions_for_root, team_id, task_id
    )
    still_open: list[Any] = []
    for session in open_sessions:
        if (
            session.person_steering_id not in had_open
            or session.state not in _OPEN_LEAD_DECISION_STATES
            or session.person_steering_id in extended_this_turn
            or coord.was_decided(task_id, session.person_steering_id)
        ):
            continue
        if await asyncio.to_thread(_session_needs_lead_decision, repo, team_id, session):
            still_open.append(session)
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
            await _run_tm_op(
                manager,
                manager.append_history_entry,
                task_id,
                f"Lead steering turn did not decide open steering session(s) {', '.join(needs_followup)}; scheduling one follow-up steering turn.",
                entry_type=TaskHistoryType.TASK_EVENT,
                importance=TaskHistoryImportance.HIGH,
                details={
                    "event": "steering_turn_undecided",
                    "person_steering_ids": list(needs_followup),
                },
            )
    return await request_priority_steering_turn(
        agent, task_id, reason="c10_undecided_followup", logger=logger
    )


async def maybe_run_post_steering_turn_check(
    agent: Any,
    task_id: Optional[str],
    *,
    logger: logging.Logger = _LOGGER,
) -> bool:
    """Best-effort post-settlement steering check invoked by turn hosts after state settles (C35)."""

    if not task_id or not bool(getattr(agent, "is_team_lead", False)):
        return False
    try:
        return await handle_post_steering_turn_check(agent, task_id, logger=logger)
    except Exception:  # noqa: BLE001 - never mask settled turn outcome
        logger.warning(
            "Post-settlement lead steering turn check failed. "
            "event=lead_post_steering_turn_check_failed agent_id=%s task_id=%s",
            getattr(agent, "id", "-"),
            task_id,
            exc_info=True,
        )
        return False


async def recover_lead_steering_turns_after_restart(
    agent: Any,
    *,
    custody_repo: Optional[TeamCustodyRepository] = None,
    logger: logging.Logger = _LOGGER,
) -> list[str]:
    """Re-queue priority lead steering turns for open steering sessions surviving restart (B4, C34)."""

    if not bool(getattr(agent, "is_team_lead", False)):
        return []
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    repo = custody_repo or get_team_custody_repository(agent)
    manager = getattr(agent, "task_manager", None)
    if repo is None or not team_id or manager is None:
        return []
    candidate_roots = set(await asyncio.to_thread(repo.active_steering_hold_roots, team_id))
    get_infos = getattr(manager, "get_locally_executable_task_infos", None)
    if callable(get_infos):
        infos = await _run_tm_op(manager, get_infos)
        for info in infos:
            if not getattr(info.task, "parent_task_id", None):
                candidate_roots.add(str(info.task.task_id))

    scheduled: list[str] = []
    for root_id in sorted(candidate_roots):
        info = await _run_tm_op(manager, manager.get_task_info, root_id)
        if info is None:
            continue
        is_terminal = getattr(manager, "is_terminal_state", None)
        if callable(is_terminal) and await _run_tm_op(manager, is_terminal, info.state):
            continue
        open_sessions = await asyncio.to_thread(
            repo.list_open_steering_sessions_for_root, team_id, root_id
        )
        if any(s.state in _RECOVERY_WAKE_STATES for s in open_sessions):
            if await request_priority_steering_turn(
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
    "build_turn_worker_intent_instruction",
    "get_lead_steering_coordinator",
    "handle_post_steering_turn_check",
    "maybe_run_post_steering_turn_check",
    "record_lead_steering_decision",
    "recover_lead_steering_turns_after_restart",
    "request_priority_steering_turn",
]
