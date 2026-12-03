"""What a person's request is doing and what it waits for, as the team services read it (Step 8 C09).

``tasks.inventory`` (the gateway's active-work listing) and ``tasks.progress`` (where the
request in one conversation stands) show the same facts for a request's root task, so
both read them here, and ``tasks.probe`` and ``tasks.steer`` use the same read for the
task's state and whether it waits for the person's answer. Before Step 8 the team lead
built these from its own memory (``custom_agents.manager_control_runtime``); the team
services build them from three stores they share with the agents:

1. The custody row (``team_services_task_custody``): custody state, the progress state
   from the holder's ``task.progress`` copies, the holder and when the row last changed.
2. The holder's saved records of the root task
   (``RuntimeStateRepository.read_held_task_records``): one primary-key read of that
   holder's rows for that task, never another agent's snapshot and never a scan of the
   team's snapshots. They give the latest task history entry (latest activity), the
   task's saved progress state, ``objective_work_session_id``, a pending recoverable
   pause, the latest clarifying question still unanswered, the task's wait record
   (access request, timed wait, tool setup run) and whether the task waits for its
   requester's answer (``custom_agents.requester_waits``).
3. Waiting access requests asked from any task of the request
   (``AccessRepository.list_waiting_requests_for_tasks``, index ``access_requests_task``),
   so a worker's request waiting in the Inbox shows too.

The blocker follows the lead's former order: a pending pause's reason, then an
unanswered clarifying question, then the access requests waiting in the Inbox, then a
timed wait's summary or another wait record ("Waiting for required input."), then the
generic "Waiting for delegated work or required input." for a root whose state is
``waiting`` or ``paused``.

What cannot be rebuilt outside the holder, and how it shows:

- Anything the holder has not saved yet (a turn running right now, a pause, question
  or wait it has not saved): the records show the holder's last save, so it shows
  after the holder's next save.
- A root no agent holds (queued or handed back) has no saved records: its state comes
  from custody and its blocker only from waiting access requests.
- Whether the lead runs the request in its parallel lane: not sent on the wire.

A store that cannot be read is logged with the root's identifiers and the facts it
would give are left out; the rest of the reply still answers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence

from custom_agents.requester_waits import saved_task_waits_on_requester
from custom_agents.task_human_interaction_blockers import (
    answer_held,
    blocker_request_ids,
    is_timed_wait_blocker,
)
from custom_agents.timed_waits import parse_utc, wait_status_summary
from custom_messages.contracts.access_v2 import AccessRequestV1
from custom_messages.enums import MessageMetaType
from storage.runtime_state_repository import HeldTaskRecords
from storage.team_custody_repository import (
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_COMPLETED,
    STATE_EXPIRED_UNSENT,
    STATE_FAILED,
    STATE_HANDED_BACK,
    STATE_PARTIAL,
    STATE_QUEUED,
    STATE_REJECTED,
    STATE_WITHDRAWN,
    TeamTaskCustodyRecord,
)

_LOGGER = logging.getLogger(__name__)

# Saved status of a recoverable pause still waiting for the person (``RecoverablePauseRecord``).
_PENDING_PAUSE = "pending"

PAUSE_BLOCKER_FALLBACK = "Waiting for operator guidance."
ACCESS_REQUESTS_BLOCKER = "Waiting for a person to decide access request(s) in the Inbox: {ids}."
REQUIRED_INPUT_BLOCKER = "Waiting for required input."
WAITING_BLOCKER = "Waiting for delegated work or required input."
STOP_REQUESTED_ACTIVITY = "Stop requested; waiting for active holder to finish cancelling."
STATE_ACTIVITY = "Task state is {state}."
STATE_CHANGED_ACTIVITY = "Task state changed to {state}."

# Progress states a root shows with the generic waiting blocker (``WAITING_BLOCKER``).
_WAITING_STATES = frozenset({"waiting", "paused"})

VALID_PROGRESS_STATES = frozenset(
    {
        "abandoned",
        "accepted",
        "cancelled",
        "completed",
        "finalizing_plan",
        "failed",
        "in_progress",
        "not_started",
        "partial",
        "paused",
        "preparing",
        "retrying",
        "undefined",
        "waiting",
    }
)

_FALLBACK_PROGRESS_STATE: Mapping[str, str] = {
    STATE_QUEUED: "not_started",
    STATE_CLAIMED: "in_progress",
    STATE_HANDED_BACK: "retrying",
    STATE_COMPLETED: "completed",
    STATE_PARTIAL: "partial",
    STATE_FAILED: "failed",
    STATE_CANCELLED: "cancelled",
    STATE_REJECTED: "abandoned",
    STATE_EXPIRED_UNSENT: "abandoned",
    STATE_WITHDRAWN: "cancelled",
}


def custody_progress_state(record: TeamTaskCustodyRecord) -> str:
    """The wire ``progress_state`` custody alone gives for a row."""

    if record.progress_state in VALID_PROGRESS_STATES:
        return record.progress_state
    return _FALLBACK_PROGRESS_STATE.get(record.state, "undefined")


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _collapse(value: Any, max_len: int) -> Optional[str]:
    text = " ".join(str(value or "").split()).strip()
    if not text:
        return None
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


class WaitingAccessRequests(Protocol):
    """The access store's lookup of waiting requests by asking task (``storage.access_repository``)."""

    def list_waiting_requests_for_tasks(self, team_id: str, task_ids: Sequence[str]) -> list[AccessRequestV1]: ...


class HeldTaskRecordsReader(Protocol):
    """The runtime store's per-task read of a holder's saved records (``storage.runtime_state_repository``)."""

    def read_held_task_records(self, owner_agent_id: str, task_id: str) -> HeldTaskRecords: ...


@dataclass(frozen=True)
class RootActivity:
    """The facts shown for one request's root task (module docstring)."""

    root_task_id: str
    state: str
    latest_activity_at: datetime
    latest_activity: str
    blocker: Optional[str] = None
    objective_work_session_id: Optional[str] = None
    # The holder's saved record of the task says it waits for its requester's answer.
    waits_on_requester: bool = False
    # Whether the holder's saved records of the root were found.
    held_records_found: bool = False


@dataclass(frozen=True)
class RootTree:
    """One request: its root row (or the newest row when the root row is not readable) and its tasks."""

    root_task_id: str
    root_row: TeamTaskCustodyRecord
    rows: Sequence[TeamTaskCustodyRecord]


class TaskActivityReader:
    """Reads ``RootActivity`` for request roots from custody, held records and access requests."""

    def __init__(
        self,
        *,
        team_id: str,
        held_records: Optional[HeldTaskRecordsReader] = None,
        access_requests: Optional[WaitingAccessRequests] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
        activity_max_len: int = 500,
    ) -> None:
        self._team_id = team_id
        self._held_records = held_records
        self._access_requests = access_requests
        self._clock = clock
        self._logger = logger
        self._activity_max_len = activity_max_len

    def read_roots(self, trees: Sequence[RootTree], *, activity_max_len: Optional[int] = None) -> dict[str, RootActivity]:
        """``RootActivity`` per root id; one access-request query for all of ``trees``."""

        if not trees:
            return {}
        waiting = self._waiting_requests_by_task([row.task_id for tree in trees for row in tree.rows])
        return {
            tree.root_task_id: self._read_root(tree, waiting, activity_max_len or self._activity_max_len)
            for tree in trees
        }

    def read_root(self, tree: RootTree, *, activity_max_len: Optional[int] = None) -> RootActivity:
        return self.read_roots([tree], activity_max_len=activity_max_len)[tree.root_task_id]

    def read_held(self, row: TeamTaskCustodyRecord) -> Optional[HeldTaskRecords]:
        """The holder's saved records of ``row``'s task, or None when nobody holds it or the read failed."""

        if self._held_records is None or row.state != STATE_CLAIMED or not row.holder_agent_id:
            return None
        try:
            held = self._held_records.read_held_task_records(row.holder_agent_id, row.task_id)
        except Exception:
            self._logger.warning(
                "Could not read the holder's saved records of a task; its activity and blocker are left out. "
                "event=team_task_activity_held_read_failed team=%s task_id=%s holder=%s",
                self._team_id,
                row.task_id,
                row.holder_agent_id,
                exc_info=True,
            )
            return None
        return held if held.task is not None else None

    # -- internals --------------------------------------------------------------------

    def _waiting_requests_by_task(self, task_ids: Iterable[str]) -> dict[str, list[str]]:
        if self._access_requests is None:
            return {}
        wanted = sorted(set(task_ids))
        if not wanted:
            return {}
        try:
            requests = self._access_requests.list_waiting_requests_for_tasks(self._team_id, wanted)
        except Exception:
            self._logger.warning(
                "Could not read waiting access requests for task listings; their blocker is left out. "
                "event=team_task_activity_access_read_failed team=%s task_count=%d",
                self._team_id,
                len(wanted),
                exc_info=True,
            )
            return {}
        by_task: dict[str, list[str]] = {}
        for request in requests:
            if request.task_id:
                by_task.setdefault(request.task_id, []).append(request.request_id)
        return by_task

    def _read_root(self, tree: RootTree, waiting: Mapping[str, list[str]], max_len: int) -> RootActivity:
        root_row = tree.root_row
        held = self.read_held(root_row) if root_row.task_id == tree.root_task_id else None
        saved = held.task if held is not None else None
        saved_task: Mapping[str, Any] = (saved or {}).get("task") or {}
        state = self._state(root_row, saved)
        latest_at, latest = self._latest_activity(tree, saved_task, state, max_len)
        request_ids: list[str] = []
        for row in tree.rows:
            request_ids.extend(waiting.get(row.task_id, ()))
        blocker = self._blocker(root_row, held, state, request_ids)
        meta = (saved or {}).get("meta") or {}
        session_id = meta.get("objective_work_session_id") if isinstance(meta, Mapping) else None
        return RootActivity(
            root_task_id=tree.root_task_id,
            state=state,
            latest_activity_at=latest_at,
            latest_activity=latest,
            blocker=blocker,
            objective_work_session_id=str(session_id) if session_id else None,
            waits_on_requester=bool(saved_task) and saved_task_waits_on_requester(saved_task),
            held_records_found=saved is not None,
        )

    @staticmethod
    def _state(root_row: TeamTaskCustodyRecord, saved: Optional[Mapping[str, Any]]) -> str:
        # The holder's saved state is newer than custody's progress state, which changes only
        # with task.progress copies; custody decides once the row is closed or a stop is pending.
        saved_state = str((saved or {}).get("state") or "")
        if root_row.is_open and not root_row.stop_requested and saved_state in VALID_PROGRESS_STATES:
            return saved_state
        return custody_progress_state(root_row)

    def _latest_activity(
        self,
        tree: RootTree,
        saved_task: Mapping[str, Any],
        state: str,
        max_len: int,
    ) -> tuple[datetime, str]:
        newest_row = max(row.updated_at for row in tree.rows)
        history = [entry for entry in saved_task.get("execution_history") or [] if isinstance(entry, Mapping)]
        if history:
            latest = max(history, key=lambda entry: str(entry.get("timestamp") or ""))
            summary = _collapse(latest.get("summary"), max_len)
            moment = parse_utc(latest.get("timestamp"))
            if summary:
                return (moment or newest_row), summary
        states = [item for item in saved_task.get("task_state") or [] if isinstance(item, (list, tuple)) and len(item) == 2]
        if states:
            last_state, moment_text = states[-1]
            text = _collapse(STATE_CHANGED_ACTIVITY.format(state=last_state), max_len)
            if text:
                return (parse_utc(moment_text) or newest_row), text
        if tree.root_row.stop_requested:
            return _utc(newest_row), STOP_REQUESTED_ACTIVITY
        return _utc(newest_row), STATE_ACTIVITY.format(state=state.replace("_", " "))

    def _blocker(
        self,
        root_row: TeamTaskCustodyRecord,
        held: Optional[HeldTaskRecords],
        state: str,
        waiting_request_ids: Sequence[str],
    ) -> Optional[str]:
        if held is not None:
            pause = self._pending_pause(held)
            if pause is not None:
                return _collapse(pause.get("friendly_reason"), 2000) or PAUSE_BLOCKER_FALLBACK
            question = self._pending_question(held)
            if question:
                return question
        human = held.human_interaction_blocker if held is not None else None
        request_ids = list(dict.fromkeys([*(blocker_request_ids(dict(human)) if human else []), *waiting_request_ids]))
        if request_ids:
            return ACCESS_REQUESTS_BLOCKER.format(ids=", ".join(request_ids))
        if human is not None:
            if is_timed_wait_blocker(human):
                return wait_status_summary(
                    human,
                    now=_utc(self._clock()),
                    held=answer_held(human, root_row.holder_agent_id),
                )
            return REQUIRED_INPUT_BLOCKER
        if state in _WAITING_STATES:
            return WAITING_BLOCKER
        return None

    @staticmethod
    def _pending_pause(held: HeldTaskRecords) -> Optional[Mapping[str, Any]]:
        pending = [pause for pause in held.recoverable_pauses if pause.get("status") == _PENDING_PAUSE]
        if not pending:
            return None
        return max(pending, key=lambda pause: str(pause.get("created_at") or ""))

    @staticmethod
    def _pending_question(held: HeldTaskRecords) -> Optional[str]:
        # TaskManager.get_latest_pending_task_query: the latest query, while it is a request.
        if not held.task_queries:
            return None
        latest = held.task_queries[-1]
        if latest.get("query_type") != MessageMetaType.REQUEST.value:
            return None
        return _collapse(latest.get("message"), 2000)


__all__ = [
    "ACCESS_REQUESTS_BLOCKER",
    "HeldTaskRecordsReader",
    "PAUSE_BLOCKER_FALLBACK",
    "REQUIRED_INPUT_BLOCKER",
    "RootActivity",
    "RootTree",
    "STATE_ACTIVITY",
    "STOP_REQUESTED_ACTIVITY",
    "TaskActivityReader",
    "VALID_PROGRESS_STATES",
    "WAITING_BLOCKER",
    "WaitingAccessRequests",
    "custody_progress_state",
]
