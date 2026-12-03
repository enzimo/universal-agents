"""Team-services task operations on ``svc.team`` and the shared ``TeamTaskStopper`` (Step 8 A1-A3).

- ``TeamTaskStopper``: shared cancellation engine used by ``tasks.cancel``, Objective
  lifecycle stops/deletions, and ``people.set_standing``. Discovers open task trees
  strictly through indexed ``team_services_task_custody`` queries (C07), writes durable
  restart cancellation barriers, withdraws unclaimed work from streams, and dispatches
  signed ``task.stop`` frames to active holders via the shared stop state machine (C06).
- ``TaskOperations``: serves the gateway's commands on running work, authorizing every one
  through ``team_services.people.command_person`` and ``access_control.ownership``:

  - ``tasks.inventory``: open roots (with what each waits for, ``team_services.task_activity``),
    paginated children and Decision 78 schedule rows with ``action`` types.
  - ``tasks.cancel``: idempotent by ``request_id`` (below).
  - ``tasks.progress``: where the person's request in one conversation stands.
  - ``tasks.probe``: whether a task the person owns is still open (the gateway's check
    of a clarifying question's parent task, ``assistant_gateway.application.clarification``).
  - ``tasks.steer``: a person's guidance for their running request, stored with its
    signed ``task.steer`` before it is accepted (``team_services.person_steering``).

Child-stop idempotency rule (C06):
  ``TeamTaskStopper`` stops the root (with ``cascade_to_subtasks=True``) AND every open
  child row in the same ``root_task_id`` tree directly. Unclaimed children are withdrawn
  immediately without waiting for the lead; claimed children receive signed ``task.stop``
  with deterministic ``stop_id = f"{command_id}:{child.task_id}"`` so worker execution
  halts immediately even when the lead is slow or dead. If the lead also cascades its own
  ``task.stop`` to the same worker, the worker's ``Protocol1ControlCoordinator`` already
  ignores repeated stops for a stopping/stopped task idempotently, and custody keeps
  ``stop_requested_at = COALESCE(stop_requested_at, now)``.

Cancellation receipts (C11):
  ``cancelled_task_count`` counts only rows the team services withdrew themselves (queued
  or handed back), which are cancelled for certain. Every row whose holder was only sent
  ``task.stop`` (the root's lead included) counts in ``stop_signals_sent`` and in
  ``unconfirmed_worker_count``: it stops when its holder answers, or when a dead holder's
  custody window ends (``sweep_dead_holder_stop_requested``). ``state`` is ``confirmed``
  when the restart barrier was saved and every withdrawal and stop signal was stored.

Repeated ``tasks.cancel`` (C10):
  The stops commit row by row before the reply is stored, so a repeat with the same
  ``request_id`` can come before the reply exists (the first run is still going, or the
  team services restarted between the stops and storing the reply). A repeat first
  looks for the stored reply. Without one it runs the stop again: rows still claimed are
  found and signalled again (holders ignore a repeated stop), and rows it already
  withdrew are no longer open. When nothing open matches any more, the restart barriers
  recorded under the command's id before its first stop
  (``RuntimeStateRepository.list_task_cancellations_for_command``) rebuild the receipts
  from the rows' custody now, instead of answering ``no_matching_work``. A reply that
  cannot be stored is still sent: the stops happened, and a repeat rebuilds it the same
  way. Without a saved barrier (``barrier_not_saved``) a repeat that finds nothing open
  answers ``no_matching_work``; that receipt already told the person the stop was not
  fully recorded.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from access_control.ownership import (
    PRIVATE_READ,
    PRIVATE_UPDATE,
    RESOURCE_TASK,
    private_access,
)
from access_control.people_directory import PeopleDirectory
from custom_agents.durable_owner_scope import manager_durable_scope_id
from custom_agents.person_schedule_controls import schedule_owned_by
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame, body_model
from custom_messages.wire.sizes import REPLY_BODY_MAX_BYTES, encoded_size
from custom_messages.wire.values import parse_timestamp
from storage.operation_outcomes import CommandOutcome, OutcomeKeyTaken
from storage.plan_repository import PlanRepository
from storage.runtime_state_repository import RuntimeStateRepository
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
    PersonSteerRefused,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)
from team_services.custody import TeamCustodyService
from team_services.outcomes import CommandOnce
from team_services.people import CommandPerson, command_person
from team_services.person_steering import PersonSteeringService
from team_services.service import OperationFamily
from team_services.task_activity import (
    RootActivity,
    RootTree,
    TaskActivityReader,
    custody_progress_state,
)

_LOGGER = logging.getLogger(__name__)

TASK_KINDS = (
    "tasks.inventory",
    "tasks.cancel",
    "tasks.progress",
    "tasks.probe",
    "tasks.steer",
)

_MAX_MESSAGE_CHARS = 500
_MAX_SCHEDULE_ROWS = 100
_MAX_CANCEL_RECEIPTS = 100

_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_AGENT_TYPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,23}$")
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")

# Custody states as ``tasks.progress`` shows a child's queue status.
_QUEUE_STATUS: Mapping[str, str] = {
    STATE_QUEUED: "queued",
    STATE_HANDED_BACK: "queued",
    STATE_CLAIMED: "running",
    STATE_COMPLETED: "finished",
    STATE_PARTIAL: "finished",
    STATE_FAILED: "failed",
    STATE_REJECTED: "failed",
    STATE_EXPIRED_UNSENT: "failed",
    STATE_CANCELLED: "cancelled",
    STATE_WITHDRAWN: "cancelled",
}
# Rows a stop has closed for certain (rebuilt receipts, C10).
_STOPPED_STATES = frozenset({STATE_WITHDRAWN, STATE_CANCELLED})
_MAX_PROGRESS_CHILDREN = 100
_PROGRESS_ACTIVITY_MAX = 240
_PLAN_TEXT_MAX = 500


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _short_text(value: str, *, max_len: int = _MAX_MESSAGE_CHARS) -> str:
    collapsed = " ".join(str(value or "").split()).strip()
    if not collapsed:
        return "Request could not be completed."
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 1] + "…"


def _message_reply(outcome: str, message: str) -> dict[str, Any]:
    return {"outcome": outcome, "message": _short_text(message)}


def _valid_record_id(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = str(value).strip()
    return text if text and _RECORD_ID_RE.match(text) else None


def _valid_agent_id(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = str(value).strip()
    return text if text and _AGENT_ID_RE.match(text) else None


def _valid_agent_type(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = str(value).strip()
    return text if text and _AGENT_TYPE_RE.match(text) else None


def _format_optional_timestamp(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    try:
        parsed = parse_timestamp(str(raw))
        return format_timestamp(parsed)
    except Exception:
        try:
            dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            return format_timestamp(_utc(dt))
        except Exception:
            return None


def _schedule_action_for(schedule: ScheduledMessage) -> dict[str, str]:
    """Return the Decision 78 ``schedule_action`` object for a stored schedule.

    All currently persisted ``ScheduledMessage`` records invoke a model turn on
    ``schedule.payload`` (matching ``team_services/schedules.py``).
    """

    _ = schedule
    return {"type": "task"}


def _owner_person_id_for_row(
    row: TeamTaskCustodyRecord,
    people: PeopleDirectory,
) -> Optional[str]:
    if not row.person_ref:
        return None
    person = people.person_by_ref(row.person_ref)
    return None if person is None else person.person_id


def _person_owns_row(
    person: CommandPerson,
    row: TeamTaskCustodyRecord,
    people: PeopleDirectory,
    *,
    action: str,
) -> bool:
    owner_id = _owner_person_id_for_row(row, people)
    return private_access(
        person_id=person.person_id,
        owner_id=owner_id,
        resource_type=RESOURCE_TASK,
        resource_id=row.task_id,
        action=action,
        team_id=person.team_id,
        roles=person.roles,
    ).allowed


def _row_belongs_to_person_or_root(
    person: CommandPerson,
    row: TeamTaskCustodyRecord,
    people: PeopleDirectory,
    *,
    verified_roots: set[str],
    action: str,
) -> bool:
    if row.person_ref is not None:
        return _person_owns_row(person, row, people, action=action)
    return row.root_task_id in verified_roots


def _group_trees(
    open_rows: Sequence[TeamTaskCustodyRecord],
    all_tree_rows: Sequence[TeamTaskCustodyRecord],
    *,
    person: CommandPerson,
    people: PeopleDirectory,
    action: str,
) -> dict[str, list[TeamTaskCustodyRecord]]:
    """Group authorized rows by ``root_task_id`` while preventing cross-person leakage."""

    verified_roots: set[str] = set()
    for row in open_rows:
        if _person_owns_row(person, row, people, action=action):
            verified_roots.add(row.root_task_id)

    grouped: dict[str, list[TeamTaskCustodyRecord]] = {}
    for row in all_tree_rows:
        if row.root_task_id not in verified_roots:
            continue
        if not _row_belongs_to_person_or_root(
            person, row, people, verified_roots=verified_roots, action=action
        ):
            continue
        grouped.setdefault(row.root_task_id, []).append(row)

    # Ensure every verified root has its own open rows even if all_tree_rows was empty.
    for row in open_rows:
        if row.root_task_id not in verified_roots:
            continue
        existing = grouped.setdefault(row.root_task_id, [])
        if all(item.task_id != row.task_id for item in existing):
            existing.append(row)

    # Drop any tree where the root row itself belongs to another person.
    authorized_trees: dict[str, list[TeamTaskCustodyRecord]] = {}
    for root_id, rows in grouped.items():
        root_row = next((r for r in rows if r.task_id == root_id), None)
        if root_row is not None and not _person_owns_row(person, root_row, people, action=action):
            continue
        authorized_trees[root_id] = rows
    return authorized_trees


class TeamTaskStopper:
    """Shared task-tree cancellation engine on ``team_services`` (A1, C01, C06, C07)."""

    def __init__(
        self,
        *,
        team_id: str,
        custody_repository: TeamCustodyRepository,
        custody_service: TeamCustodyService,
        people: PeopleDirectory,
        runtime_state_repository: Optional[RuntimeStateRepository] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._custody_repository = custody_repository
        self._custody_service = custody_service
        self._people = people
        self._runtime_state_repository = runtime_state_repository
        self._clock = clock
        self._logger = logger

    def _discover_matching_open_trees(
        self,
        *,
        person: CommandPerson,
        selector: Mapping[str, Any],
    ) -> dict[str, list[TeamTaskCustodyRecord]]:
        by = str(selector.get("by") or "")
        if by == "task":
            target_task_id = str(selector.get("task_id") or "").strip()
            if not target_task_id:
                return {}
            target = self._custody_repository.get(self._team_id, target_task_id)
            if target is None:
                return {}
            if not _person_owns_row(person, target, self._people, action=PRIVATE_UPDATE):
                return {}
            if not target.is_open:
                if target.task_id != target.root_task_id:
                    return {}
                open_tree = self._custody_repository.list_by_root_tasks(
                    self._team_id, [target.root_task_id], open_only=True
                )
                if not open_tree:
                    return {}
                return _group_trees(
                    open_tree,
                    open_tree,
                    person=person,
                    people=self._people,
                    action=PRIVATE_UPDATE,
                )
            tree_rows = self._custody_repository.list_by_root_tasks(
                self._team_id, [target.root_task_id], open_only=True
            )
            return _group_trees(
                [target],
                tree_rows,
                person=person,
                people=self._people,
                action=PRIVATE_UPDATE,
            )

        person_ref = self._people.person_ref(person.person_id)
        if not person_ref:
            return {}
        open_rows = self._custody_repository.list_open_for_person(self._team_id, person_ref)
        if not open_rows:
            return {}
        root_ids = sorted({row.root_task_id for row in open_rows})
        tree_rows = self._custody_repository.list_by_root_tasks(
            self._team_id, root_ids, open_only=True
        )
        trees = _group_trees(
            open_rows,
            tree_rows,
            person=person,
            people=self._people,
            action=PRIVATE_UPDATE,
        )
        if by == "all":
            return trees
        if by == "conversation":
            conv_id = str(selector.get("conversation_id") or "").strip()
            if not conv_id:
                return {}
            return {
                root_id: rows
                for root_id, rows in trees.items()
                if any(row.conversation_id == conv_id for row in rows)
            }
        if by == "delivery":
            delivery_ref = str(selector.get("delivery_ref") or "").strip()
            if not delivery_ref:
                return {}
            return {
                root_id: rows
                for root_id, rows in trees.items()
                if any(row.delivery_ref == delivery_ref for row in rows)
            }
        return {}

    def _discover_objective_open_trees(
        self,
        *,
        objective_id: str,
        person: CommandPerson,
        linked_task_ids: Sequence[str] = (),
    ) -> dict[str, list[TeamTaskCustodyRecord]]:
        person_ref = self._people.person_ref(person.person_id)
        if not person_ref:
            return {}
        matched_by_id: dict[str, TeamTaskCustodyRecord] = {
            row.task_id: row
            for row in self._custody_repository.list_open_by_objective(
                self._team_id, objective_id, person_ref=person_ref
            )
        }
        cleaned_linked = sorted(
            {str(task_id).strip() for task_id in linked_task_ids if str(task_id or "").strip()}
        )
        if cleaned_linked:
            # C17: Tasks promoted into an Objective keep objective_id=None on their
            # custody row; include open person-owned rows linked on ObjectiveRecord.
            for row in self._custody_repository.get_many(self._team_id, cleaned_linked).values():
                if row.is_open and _person_owns_row(
                    person, row, self._people, action=PRIVATE_UPDATE
                ):
                    matched_by_id.setdefault(row.task_id, row)
        matched = list(matched_by_id.values())
        if not matched:
            return {}
        root_ids = sorted({row.root_task_id for row in matched})
        tree_rows = self._custody_repository.list_by_root_tasks(
            self._team_id, root_ids, open_only=True
        )
        return _group_trees(
            matched,
            tree_rows,
            person=person,
            people=self._people,
            action=PRIVATE_UPDATE,
        )

    def _discover_person_open_trees(
        self,
        *,
        person_id: str,
    ) -> dict[str, list[TeamTaskCustodyRecord]]:
        person_ref = self._people.person_ref(person_id)
        if not person_ref:
            return {}
        open_rows = self._custody_repository.list_open_for_person(self._team_id, person_ref)
        if not open_rows:
            return {}
        root_ids = sorted({row.root_task_id for row in open_rows})
        tree_rows = self._custody_repository.list_by_root_tasks(
            self._team_id, root_ids, open_only=True
        )
        grouped: dict[str, list[TeamTaskCustodyRecord]] = {}
        for row in tree_rows:
            if row.person_ref is not None and row.person_ref != person_ref:
                continue
            grouped.setdefault(row.root_task_id, []).append(row)
        for row in open_rows:
            existing = grouped.setdefault(row.root_task_id, [])
            if all(item.task_id != row.task_id for item in existing):
                existing.append(row)
        return grouped

    def _record_restart_barrier(
        self,
        *,
        root_task_id: str,
        task_ids: list[str],
        canonical_user_id: Optional[str],
        command_id: str,
        reason: str,
        now: datetime,
    ) -> bool:
        if self._runtime_state_repository is None:
            return True
        try:
            self._runtime_state_repository.record_task_cancellations(
                team_id=self._team_id,
                root_task_id=root_task_id,
                task_ids=task_ids,
                canonical_user_id=canonical_user_id,
                command_id=command_id,
                reason=reason,
                cancelled_at=format_timestamp(_utc(now)),
            )
            return True
        except Exception:
            self._logger.exception(
                "Could not persist restart cancellation barrier; proceeding with active stop signals. "
                "event=team_task_stop_barrier_failed team=%s root_task_id=%s command_id=%s",
                self._team_id,
                root_task_id,
                command_id,
            )
            return False

    async def stop_root_tree(
        self,
        *,
        root_task_id: str,
        open_rows: Sequence[TeamTaskCustodyRecord],
        canonical_user_id: Optional[str],
        command_id: str,
        reason: str,
        scrub_authority: bool = False,
    ) -> dict[str, Any]:
        """Stop one root execution graph: persist restart barrier, withdraw queued work, signal claimed holders."""

        now = self._clock()
        bounded_reason = _short_text(reason, max_len=_MAX_MESSAGE_CHARS)
        ordered_rows = sorted(
            open_rows,
            key=lambda row: (0 if row.task_id == root_task_id else 1, row.task_id),
        )
        barrier_task_ids = [root_task_id] + [
            row.task_id for row in ordered_rows if row.task_id != root_task_id
        ]
        barrier_saved = await asyncio.to_thread(
            self._record_restart_barrier,
            root_task_id=root_task_id,
            task_ids=barrier_task_ids,
            canonical_user_id=canonical_user_id,
            command_id=command_id,
            reason=bounded_reason,
            now=now,
        )

        cancelled_task_count = 0
        stop_signals_sent = 0
        unconfirmed_worker_count = 0
        any_failed = False

        for row in ordered_rows:
            is_root = row.task_id == root_task_id
            row_stop_id = command_id if is_root else f"{command_id}:{row.task_id}"
            try:
                result = await self._custody_service.stop_task_from_service(
                    row.task_id,
                    stop_id=row_stop_id,
                    reason=bounded_reason,
                    cascade_to_subtasks=True,
                    now=now,
                    scrub_authority=scrub_authority,
                )
            except Exception:
                any_failed = True
                self._logger.exception(
                    "Failed to stop task inside execution graph. "
                    "event=team_task_stop_row_failed team=%s root_task_id=%s task_id=%s command_id=%s",
                    self._team_id,
                    root_task_id,
                    row.task_id,
                    command_id,
                )
                continue

            # C11: only a withdrawal is certain; a holder that was sent task.stop (the root's lead
            # included) is unconfirmed until it answers (module docstring).
            if result.action == "withdrawn":
                cancelled_task_count += 1
            elif result.action == "forwarded_to_holder":
                stop_signals_sent += 1
                unconfirmed_worker_count += 1

        if any_failed:
            state = "failed"
        elif not barrier_saved:
            state = "barrier_not_saved"
        else:
            state = "confirmed"

        return {
            "root_task_id": root_task_id,
            "cancelled_task_count": cancelled_task_count,
            "stop_signals_sent": stop_signals_sent,
            "unconfirmed_worker_count": unconfirmed_worker_count,
            "state": state,
        }

    async def _stop_trees(
        self,
        trees: Mapping[str, list[TeamTaskCustodyRecord]],
        *,
        canonical_user_id: Optional[str],
        command_id: str,
        reason: str,
        scrub_authority: bool = False,
    ) -> list[dict[str, Any]]:
        receipts: list[dict[str, Any]] = []
        ordered_roots = sorted(
            trees.items(),
            key=lambda item: (
                max((row.updated_at for row in item[1]), default=datetime.min.replace(tzinfo=timezone.utc)),
                item[0],
            ),
            reverse=True,
        )
        for root_task_id, open_rows in ordered_roots:
            receipts.append(
                await self.stop_root_tree(
                    root_task_id=root_task_id,
                    open_rows=open_rows,
                    canonical_user_id=canonical_user_id,
                    command_id=command_id,
                    reason=reason,
                    scrub_authority=scrub_authority,
                )
            )
        return receipts

    async def stop_matching(
        self,
        *,
        person: CommandPerson,
        selector: Mapping[str, Any],
        command_id: str,
        reason: str,
    ) -> list[dict[str, Any]]:
        trees = await asyncio.to_thread(
            self._discover_matching_open_trees,
            person=person,
            selector=selector,
        )
        if not trees:
            return []
        return await self._stop_trees(
            trees,
            canonical_user_id=person.person_id,
            command_id=command_id,
            reason=reason,
        )

    async def stop_by_objective(
        self,
        objective_id: str,
        *,
        person: CommandPerson,
        command_id: str,
        reason: str,
        linked_task_ids: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Stop all open task trees for an Objective (including promoted tasks) and merge prior retry barriers (C16, C17, C19)."""

        prior_by_root = await asyncio.to_thread(
            self._barriers_by_root, command_id=command_id, person_id=person.person_id
        )
        trees = await asyncio.to_thread(
            self._discover_objective_open_trees,
            objective_id=objective_id,
            person=person,
            linked_task_ids=linked_task_ids,
        )
        live = (
            await self._stop_trees(
                trees,
                canonical_user_id=person.person_id,
                command_id=command_id,
                reason=reason,
            )
            if trees
            else []
        )
        if not prior_by_root:
            return live
        acted_by_root = {root_id: {row.task_id for row in rows} for root_id, rows in trees.items()}
        return await asyncio.to_thread(
            self._merge_prior_barriers,
            live,
            prior_by_root=prior_by_root,
            acted_by_root=acted_by_root,
        )

    async def stop_for_person(
        self,
        person_id: str,
        *,
        command_id: str,
        reason: str,
        scrub_authority: bool = True,
    ) -> list[dict[str, Any]]:
        """Stop every open task tree for a departing person before data cleanup (C01)."""

        trees = await asyncio.to_thread(
            self._discover_person_open_trees,
            person_id=person_id,
        )
        if not trees:
            return []
        return await self._stop_trees(
            trees,
            canonical_user_id=person_id,
            command_id=command_id,
            reason=reason,
            scrub_authority=scrub_authority,
        )


    def _barriers_by_root(self, *, command_id: str, person_id: str) -> dict[str, list[str]]:
        if self._runtime_state_repository is None:
            return {}
        list_fn = getattr(self._runtime_state_repository, "list_task_cancellations_for_command", None)
        if not callable(list_fn):
            return {}
        try:
            rows = list_fn(team_id=self._team_id, command_id=command_id)
        except Exception:
            self._logger.warning(
                "Could not read prior stop barriers; continuing to stop open work. "
                "event=team_task_stop_prior_barriers_unreadable team=%s command_id=%s",
                self._team_id,
                command_id,
                exc_info=True,
            )
            return {}
        by_root: dict[str, list[str]] = {}
        for row in rows:
            if row.canonical_user_id == person_id:
                by_root.setdefault(row.root_task_id, []).append(row.task_id)
        return by_root

    def _receipt_from_barriers(self, root_task_id: str, task_ids: Sequence[str]) -> dict[str, Any]:
        rows = self._custody_repository.get_many(self._team_id, list(task_ids)).values()
        stopped = sum(1 for row in rows if row.state in _STOPPED_STATES)
        signalled = [row for row in rows if row.state == STATE_CLAIMED and row.stop_requested]
        return {
            "root_task_id": root_task_id,
            "cancelled_task_count": stopped,
            "stop_signals_sent": len(signalled),
            "unconfirmed_worker_count": len(signalled),
            "state": "confirmed",
        }

    def rebuild_receipts(self, *, command_id: str, person_id: str) -> list[dict[str, Any]]:
        """Receipts for the trees a stop command already stopped, from its barriers and custody now (C10).

        Only barriers recorded for ``person_id`` count, so a reused command id never shows
        another person's work. Empty when no barrier store is configured or none was saved.
        """

        by_root = self._barriers_by_root(command_id=command_id, person_id=person_id)
        return [self._receipt_from_barriers(root_task_id, by_root[root_task_id]) for root_task_id in sorted(by_root)]

    def _merge_prior_barriers(
        self,
        live_receipts: Sequence[Mapping[str, Any]],
        *,
        prior_by_root: Mapping[str, Sequence[str]],
        acted_by_root: Mapping[str, set[str]],
    ) -> list[dict[str, Any]]:
        """Merge roots and already-stopped rows from an earlier unstored attempt (C10, C16)."""

        merged: list[dict[str, Any]] = [dict(item) for item in live_receipts]
        by_root = {item["root_task_id"]: item for item in merged}
        for root_task_id in sorted(prior_by_root):
            prior_ids = prior_by_root[root_task_id]
            existing = by_root.get(root_task_id)
            if existing is None:
                rebuilt = self._receipt_from_barriers(root_task_id, prior_ids)
                by_root[root_task_id] = rebuilt
                merged.append(rebuilt)
                continue
            acted = acted_by_root.get(root_task_id, set())
            unseen_ids = [task_id for task_id in prior_ids if task_id not in acted]
            if not unseen_ids:
                continue
            rows = self._custody_repository.get_many(self._team_id, unseen_ids).values()
            existing["cancelled_task_count"] += sum(1 for row in rows if row.state in _STOPPED_STATES)
        return merged

    async def stop_matching_with_retry_merge(
        self,
        *,
        person: CommandPerson,
        selector: Mapping[str, Any],
        command_id: str,
        reason: str,
    ) -> list[dict[str, Any]]:
        """Stop matching open trees and merge any already-withdrawn work from a prior unstored retry (C10, C16)."""

        prior_by_root = await asyncio.to_thread(
            self._barriers_by_root, command_id=command_id, person_id=person.person_id
        )
        trees = await asyncio.to_thread(
            self._discover_matching_open_trees,
            person=person,
            selector=selector,
        )
        live = (
            await self._stop_trees(
                trees,
                canonical_user_id=person.person_id,
                command_id=command_id,
                reason=reason,
            )
            if trees
            else []
        )
        if not prior_by_root:
            return live
        acted_by_root = {root_id: {row.task_id for row in rows} for root_id, rows in trees.items()}
        return await asyncio.to_thread(
            self._merge_prior_barriers,
            live,
            prior_by_root=prior_by_root,
            acted_by_root=acted_by_root,
        )


MidTurnSteeringFor = Callable[[Optional[str]], Mapping[str, Any]]


def _steer_reply(outcome: str, message: str) -> dict[str, Any]:
    return {"outcome": outcome, "message": _short_text(message)}


# tasks.steer answers (Step 8 A3). The baseline lead answered TaskSteering with these statuses:
# ACCEPTED -> ok, STALE (task terminal or gone) -> request_finished, REJECTED (disabled) -> feature_off,
# and a task not yet admitted was retried by the gateway -> not_started.
STEER_NOT_STARTED = "The request has not started yet; your message is sent as soon as it starts."
STEER_NOT_RECORDED = "Your message could not be recorded yet; it is sent again shortly."
STEER_REQUEST_FINISHED = "The request already finished; send your message again as a new request."
STEER_STOPPING = "The request is being stopped; send your message again as a new request."
STEER_FEATURE_OFF = "The agent working on this request does not take new messages while it works."
STEER_NOT_YOURS = "You can only send messages to your own running requests."
STEER_ROOT_ONLY = "Messages go to the running request itself, not to one of its parts."
STEER_EMPTY = "A message for a running request needs text."
STEER_FILE_REFUSED = "A file sent with your message could not be checked; send the message again."
STEER_KEY_TAKEN = "This message's id was already used; send it again."


class TaskOperations:
    """Serves the gateway's commands on running work on ``svc.team`` (A1-A3; module docstring)."""

    def __init__(
        self,
        *,
        team_id: str,
        custody_repository: TeamCustodyRepository,
        custody_service: TeamCustodyService,
        stopper: TeamTaskStopper,
        people: PeopleDirectory,
        schedule_store: Optional[ScheduleStore] = None,
        plan_repository: Optional[PlanRepository] = None,
        activity: Optional[TaskActivityReader] = None,
        steering: Optional[PersonSteeringService] = None,
        mid_turn_steering_for: Optional[MidTurnSteeringFor] = None,
        attachment_owned_by: Optional[Callable[..., Any]] = None,
        lead_agent_type: str = "TeamArchitect",
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._custody_repository = custody_repository
        self._custody_service = custody_service
        self._stopper = stopper
        self._people = people
        self._schedule_store = schedule_store
        self._plan_repository = plan_repository
        self._activity = activity or TaskActivityReader(team_id=team_id, clock=clock, logger=logger)
        self._steering = steering
        self._mid_turn_steering_for = mid_turn_steering_for
        self._attachment_owned_by = attachment_owned_by
        self._lead_agent_type = lead_agent_type
        self._durable_scope = manager_durable_scope_id(
            team_id=team_id,
            named_agent_type=lead_agent_type,
        )
        self._clock = clock
        self._logger = logger

    def family(self) -> OperationFamily:
        return OperationFamily(
            handlers={kind: self.handle for kind in TASK_KINDS},
            side_by_side=frozenset(TASK_KINDS),
        )

    async def handle(self, verified: VerifiedFrame) -> dict[str, Any]:
        kind = verified.frame.kind
        if kind == "tasks.inventory":
            return await self._handle_inventory(verified)
        if kind == "tasks.cancel":
            return await self._handle_cancel(verified)
        if kind == "tasks.progress":
            return await self._handle_progress(verified)
        if kind == "tasks.probe":
            return await self._handle_probe(verified)
        if kind == "tasks.steer":
            return await self._handle_steer(verified)
        raise ValueError(f"Unsupported task operation kind: {kind}")

    # -- shared reads -------------------------------------------------------------------

    def _owned_trees(self, person: CommandPerson) -> dict[str, list[TeamTaskCustodyRecord]]:
        """The person's open request trees with every row (open or closed) the person may read."""

        person_ref = self._people.person_ref(person.person_id)
        open_rows = (
            self._custody_repository.list_open_for_person(self._team_id, person_ref)
            if person_ref
            else []
        )
        root_ids = sorted({row.root_task_id for row in open_rows})
        tree_rows = (
            self._custody_repository.list_by_root_tasks(self._team_id, root_ids, open_only=False)
            if root_ids
            else []
        )
        return _group_trees(open_rows, tree_rows, person=person, people=self._people, action=PRIVATE_READ)

    @staticmethod
    def _root_tree(root_task_id: str, rows: Sequence[TeamTaskCustodyRecord]) -> RootTree:
        root_row = next((row for row in rows if row.task_id == root_task_id), None)
        representative = root_row or max(rows, key=lambda row: (row.updated_at, row.task_id))
        return RootTree(root_task_id=root_task_id, root_row=representative, rows=tuple(rows))

    # -- tasks.inventory --------------------------------------------------------------

    async def _handle_inventory(self, verified: VerifiedFrame) -> dict[str, Any]:
        check = await asyncio.to_thread(command_person, verified, self._people, self._logger)
        if check.person is None:
            return _message_reply("runtime_error", check.reason)
        body = verified.raw["body"]
        try:
            return await asyncio.to_thread(self._build_inventory, check.person, body)
        except Exception:
            self._logger.exception(
                "Task inventory failed. event=team_tasks_inventory_failed team=%s person=%s",
                self._team_id,
                check.person.person_id,
            )
            return _message_reply("runtime_error", "Active work could not be listed.")

    def _build_inventory(self, person: CommandPerson, body: Mapping[str, Any]) -> dict[str, Any]:
        offset = max(0, int(body["offset"]))
        limit = max(1, min(100, int(body["limit"])))
        child_offset = max(0, int(body["child_offset"]))
        child_limit = max(1, min(200, int(body["child_limit"])))

        trees = self._owned_trees(person)
        ordered_trees = sorted(
            trees.items(),
            key=lambda item: (
                max((row.updated_at for row in item[1]), default=datetime.min.replace(tzinfo=timezone.utc)),
                item[0],
            ),
            reverse=True,
        )
        schedules = self._wire_schedules(person)
        total = len(ordered_trees)
        page = [self._root_tree(root_id, rows) for root_id, rows in ordered_trees[offset : offset + limit]]
        # C09: one shared read of what each root on the page does and waits for.
        activity = self._activity.read_roots(page)

        shown_roots: list[dict[str, Any]] = []
        size = encoded_size(
            {"outcome": "ok", "roots": [], "schedules": schedules, "total": total, "next_offset": total}
        )
        for tree in page:
            wire_root = self._wire_root(
                tree, activity[tree.root_task_id], child_offset=child_offset, child_limit=child_limit
            )
            row_size = encoded_size(wire_root) + 1
            if size + row_size > REPLY_BODY_MAX_BYTES:
                if not shown_roots:
                    raise ValueError("One task inventory root exceeds the reply size limit.")
                break
            size += row_size
            shown_roots.append(wire_root)

        reply: dict[str, Any] = {
            "outcome": "ok",
            "roots": shown_roots,
            "schedules": schedules,
            "total": total,
        }
        if shown_roots and offset + len(shown_roots) < total:
            reply["next_offset"] = offset + len(shown_roots)
        body_model("tasks.inventory.reply")[0].validate_python(reply)
        return reply

    def _wire_root(
        self,
        tree: RootTree,
        activity: RootActivity,
        *,
        child_offset: int,
        child_limit: int,
    ) -> dict[str, Any]:
        root_task_id = tree.root_task_id
        representative = tree.root_row
        children_rows = sorted(
            (row for row in tree.rows if row.task_id != root_task_id),
            key=lambda row: row.task_id,
        )
        children_total = len(children_rows)
        child_page = children_rows[child_offset : child_offset + child_limit]
        root_payload: dict[str, Any] = {
            "root_task_id": root_task_id,
            "state": activity.state,
            "latest_activity_at": format_timestamp(_utc(activity.latest_activity_at)),
            "latest_activity": _short_text(activity.latest_activity, max_len=500),
            "children": [self._wire_child(child) for child in child_page],
            "children_total": children_total,
        }
        if child_page and child_offset + len(child_page) < children_total:
            root_payload["next_child_offset"] = child_offset + len(child_page)
        if activity.blocker:
            # The contract's text_content: inline text (a blocker is at most 2000 characters).
            root_payload["blocker"] = {"type": "inline", "text": _short_text(activity.blocker, max_len=2000)}
        for key, value in (
            ("conversation_id", representative.conversation_id),
            ("objective_id", representative.objective_id),
            ("objective_work_session_id", activity.objective_work_session_id),
            ("plan_id", self._lookup_plan_id(root_task_id)),
        ):
            valid = _valid_record_id(value)
            if valid is not None:
                root_payload[key] = valid
        return root_payload

    def _wire_child(self, child: TeamTaskCustodyRecord) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "task_id": child.task_id,
            "state": custody_progress_state(child),
            "last_updated_at": format_timestamp(_utc(child.updated_at)),
        }
        agent_id = self._child_agent_id(child)
        if agent_id is not None:
            entry["agent_id"] = agent_id
        agent_type = self._child_agent_type(child)
        if agent_type is not None:
            entry["agent_type"] = agent_type
        return entry

    @staticmethod
    def _child_agent_id(child: TeamTaskCustodyRecord) -> Optional[str]:
        agent_id = _valid_agent_id(child.holder_agent_id)
        if agent_id is None and child.target_kind == "agent":
            agent_id = _valid_agent_id(child.target_id)
        return agent_id

    @staticmethod
    def _child_agent_type(child: TeamTaskCustodyRecord) -> Optional[str]:
        agent_type = _valid_agent_type(child.holder_agent_type)
        if agent_type is None and child.target_kind == "pool":
            agent_type = _valid_agent_type(child.target_id)
        return agent_type

    def _lookup_plan(self, root_task_id: str) -> Any:
        if self._plan_repository is None or not self._durable_scope:
            return None
        try:
            return self._plan_repository.get_plan_by_root_task(root_task_id, owner_agent_id=self._durable_scope)
        except Exception:
            self._logger.warning(
                "Could not read the plan of a request root. event=team_tasks_plan_lookup_failed team=%s root_task_id=%s",
                self._team_id,
                root_task_id,
                exc_info=True,
            )
            return None

    def _lookup_plan_id(self, root_task_id: str) -> Optional[str]:
        plan = self._lookup_plan(root_task_id)
        return _valid_record_id(getattr(plan, "plan_id", None)) if plan is not None else None

    def _wire_schedules(self, person: CommandPerson) -> list[dict[str, Any]]:
        if self._schedule_store is None:
            return []
        try:
            stored = self._schedule_store.list_scheduled_messages(team_id=person.team_id)
        except Exception:
            self._logger.exception(
                "Could not read schedules for task inventory. "
                "event=team_tasks_inventory_schedules_failed team=%s person=%s",
                self._team_id,
                person.person_id,
            )
            return []

        owned = [
            schedule
            for schedule in stored
            if schedule_owned_by(schedule, person_id=person.person_id, action=PRIVATE_READ)
        ]
        owned.sort(key=lambda item: (item.next_fire_at or "", item.schedule_id))

        rows: list[dict[str, Any]] = []
        for schedule in owned[:_MAX_SCHEDULE_ROWS]:
            schedule_id = _valid_record_id(schedule.schedule_id)
            if schedule_id is None:
                continue
            item: dict[str, Any] = {
                "schedule_id": schedule_id,
                "action": _schedule_action_for(schedule),
                "enabled": bool(schedule.enabled),
            }
            if schedule.schedule_name and str(schedule.schedule_name).strip():
                item["name"] = _short_text(str(schedule.schedule_name), max_len=500)
            next_fire = _format_optional_timestamp(schedule.next_fire_at)
            if next_fire is not None:
                item["next_fire_at"] = next_fire
            objective_id = _valid_record_id(schedule.objective_id)
            if objective_id is not None:
                item["objective_id"] = objective_id
            rows.append(item)
        return rows

    # -- tasks.cancel -----------------------------------------------------------------

    async def _handle_cancel(self, verified: VerifiedFrame) -> dict[str, Any]:
        check = await asyncio.to_thread(command_person, verified, self._people, self._logger)
        body = verified.raw["body"]

        once: Optional[CommandOnce] = None
        if check.person_id is not None:
            once = self._command_once(
                verified,
                check.person_id,
                key_taken=lambda error: _message_reply("runtime_error", str(error)),
                not_stored=_message_reply(
                    "runtime_error",
                    "The stop request could not be recorded. Check active work before sending it again.",
                ),
            )
            stored = await asyncio.to_thread(once.stored_reply)
            if stored is not None:
                return stored

        if check.person is None:
            return _message_reply("runtime_error", check.reason)

        request_id = str(body["request_id"])
        reason = str(body.get("reason") or "Stop requested by user.")
        selector = body["selector"]

        try:
            receipts = await self._stopper.stop_matching_with_retry_merge(
                person=check.person,
                selector=selector,
                command_id=request_id,
                reason=reason,
            )
        except Exception:
            self._logger.exception(
                "Task cancel failed. event=team_tasks_cancel_failed team=%s person=%s request_id=%s",
                self._team_id,
                check.person.person_id,
                request_id,
            )
            return _message_reply("runtime_error", "Active work could not be stopped.")

        if not receipts:
            reply: dict[str, Any] = _message_reply(
                "no_matching_work",
                "No active work matched your stop request.",
            )
        else:
            reply = {
                "outcome": "ok",
                "receipts": receipts[:_MAX_CANCEL_RECEIPTS],
                "all_confirmed": all(item["state"] == "confirmed" for item in receipts),
            }

        body_model("tasks.cancel.reply")[0].validate_python(reply)
        if once is None:
            return reply
        return await asyncio.to_thread(self._store_cancel_reply, once, reply)

    def _store_cancel_reply(self, once: CommandOnce, reply: dict[str, Any]) -> dict[str, Any]:
        """Store the reply; a stop reply that cannot be stored is still sent (module docstring, C10)."""

        if reply["outcome"] != "ok":
            return once.final(reply)
        try:
            stored = self._custody_repository.save_command_refusal(once.outcome, reply)
        except Exception:
            self._logger.exception(
                "Could not store a tasks.cancel reply; sending it anyway, a repeat rebuilds it. "
                "event=team_tasks_cancel_reply_not_stored team=%s retry_key=%s",
                self._team_id,
                once.outcome.retry_key,
            )
            return reply
        if stored is None:
            return reply
        try:
            return once.outcome.answer_from(stored)
        except OutcomeKeyTaken as taken:
            return _message_reply("runtime_error", str(taken))

    def _command_once(
        self,
        verified: VerifiedFrame,
        person_id: str,
        *,
        key_taken: Callable[[OutcomeKeyTaken], dict[str, Any]],
        not_stored: dict[str, Any],
        reply_for: Callable[[Any], dict[str, Any]] = lambda reply: reply,
    ) -> CommandOnce:
        outcome = CommandOutcome(
            team_id=self._team_id,
            retry_key=str(verified.raw["idempotency_key"]),
            person_id=person_id,
            kind=verified.frame.kind,
            body_digest=str(verified.raw["body_digest"]),
            now=self._clock(),
            reply_for=reply_for,
            logger=self._logger,
        )
        return CommandOnce(
            self._custody_repository,
            outcome,
            reply_from_receipt=lambda reply: reply,
            key_taken=key_taken,
            not_stored=not_stored,
            logger=self._logger,
        )

    # -- tasks.progress ---------------------------------------------------------------

    async def _handle_progress(self, verified: VerifiedFrame) -> dict[str, Any]:
        check = await asyncio.to_thread(command_person, verified, self._people, self._logger)
        if check.person is None:
            return _message_reply("not_allowed", check.reason)
        body = verified.raw["body"]
        try:
            reply = await asyncio.to_thread(self._build_progress, check.person, body)
        except Exception:
            self._logger.exception(
                "Task progress failed; letting LiveHost return handler_failed. "
                "event=team_tasks_progress_failed team=%s person=%s conversation_id=%s",
                self._team_id,
                check.person.person_id,
                body.get("conversation_id"),
            )
            raise
        body_model("tasks.progress.reply")[0].validate_python(reply)
        return reply

    def _build_progress(self, person: CommandPerson, body: Mapping[str, Any]) -> dict[str, Any]:
        conversation_id = str(body["conversation_id"])
        delivery_ref = str(body.get("delivery_ref") or "") or None
        trees = self._owned_trees(person)
        matching = [
            self._root_tree(root_id, rows)
            for root_id, rows in trees.items()
            if any(
                row.task_id == root_id
                and row.is_open
                and self._progress_root_matches(row, conversation_id=conversation_id, delivery_ref=delivery_ref)
                for row in rows
            )
        ]
        if not matching:
            return {"outcome": "ok", "state": "idle", "children": []}
        tree = max(matching, key=lambda item: (item.root_row.updated_at, item.root_task_id))
        activity = self._activity.read_root(tree, activity_max_len=_PROGRESS_ACTIVITY_MAX)
        reply: dict[str, Any] = {
            "outcome": "ok",
            "state": "active",
            "root_task_id": tree.root_task_id,
            "root_state": activity.state,
            "last_activity_at": format_timestamp(_utc(activity.latest_activity_at)),
            "last_activity": _short_text(activity.latest_activity, max_len=_PROGRESS_ACTIVITY_MAX),
            "children": self._progress_children(tree),
        }
        if activity.blocker:
            reply["blocker"] = _short_text(activity.blocker, max_len=2000)
        self._add_plan_progress(reply, tree.root_task_id)
        return reply

    @staticmethod
    def _progress_root_matches(
        row: TeamTaskCustodyRecord, *, conversation_id: str, delivery_ref: Optional[str]
    ) -> bool:
        # The lead's former rule (manager_control_runtime._task_owner_matches): the same
        # conversation, and when either side names a chat, both name the same one.
        if row.conversation_id != conversation_id:
            return False
        if delivery_ref or row.delivery_ref:
            return bool(delivery_ref and row.delivery_ref and delivery_ref == row.delivery_ref)
        return True

    def _progress_children(self, tree: RootTree) -> list[dict[str, Any]]:
        children: list[dict[str, Any]] = []
        for child in sorted((row for row in tree.rows if row.task_id != tree.root_task_id), key=lambda row: row.task_id):
            entry: dict[str, Any] = {
                "task_id": child.task_id,
                "state": custody_progress_state(child),
                "queue_status": _QUEUE_STATUS.get(child.state, "queued"),
                "last_updated_at": format_timestamp(_utc(child.updated_at)),
            }
            agent_type = self._child_agent_type(child)
            if agent_type is not None:
                entry["agent_type"] = agent_type
            holder = _valid_agent_id(child.holder_agent_id)
            if holder is not None:
                entry["holder"] = holder
            children.append(entry)
            if len(children) >= _MAX_PROGRESS_CHILDREN:
                break
        return children

    def _add_plan_progress(self, reply: dict[str, Any], root_task_id: str) -> None:
        plan = self._lookup_plan(root_task_id)
        if plan is None:
            return
        active_step = next(
            (step for step in getattr(plan, "plan_steps", None) or [] if getattr(step, "status", None) == "in_progress"),
            None,
        )
        phase = getattr(active_step, "title", None) or getattr(plan, "current_focus", None) or getattr(
            plan, "plan_summary", None
        )
        status = getattr(getattr(plan, "status", None), "value", getattr(plan, "status", None))
        if phase and str(phase).strip():
            reply["plan_phase"] = _short_text(str(phase), max_len=_PLAN_TEXT_MAX)
        if status and str(status).strip():
            reply["plan_status"] = _short_text(str(status), max_len=_PLAN_TEXT_MAX)

    # -- tasks.probe ------------------------------------------------------------------

    async def _handle_probe(self, verified: VerifiedFrame) -> dict[str, Any]:
        check = await asyncio.to_thread(command_person, verified, self._people, self._logger)
        unknown: dict[str, Any] = {"outcome": "ok", "known": False}
        if check.person is None:
            return unknown
        task_id = str(verified.raw["body"]["task_id"])
        try:
            reply = await asyncio.to_thread(self._build_probe, check.person, task_id)
        except Exception:
            self._logger.exception(
                "Task probe failed; letting LiveHost return handler_failed so waiting questions stay open. "
                "event=team_tasks_probe_failed team=%s person=%s task_id=%s",
                self._team_id,
                check.person.person_id,
                task_id,
            )
            raise
        return reply or unknown

    def _build_probe(self, person: CommandPerson, task_id: str) -> Optional[dict[str, Any]]:
        # Known only while open and the person's own (contract: it never says whether another
        # person's task exists). A closed parent ends the gateway's waiting question.
        row = self._custody_repository.get(self._team_id, task_id)
        if row is None or not row.is_open or not _person_owns_row(person, row, self._people, action=PRIVATE_READ):
            return None
        activity = self._activity.read_root(RootTree(root_task_id=row.task_id, root_row=row, rows=(row,)))
        return {
            "outcome": "ok",
            "known": True,
            "state": activity.state,
            "last_update_at": format_timestamp(_utc(activity.latest_activity_at)),
        }

    # -- tasks.steer ------------------------------------------------------------------

    async def _handle_steer(self, verified: VerifiedFrame) -> dict[str, Any]:
        check = await asyncio.to_thread(command_person, verified, self._people, self._logger)
        body = verified.raw["body"]
        if check.person_id is None:
            return _steer_reply("not_allowed", check.reason)
        once = self._command_once(
            verified,
            check.person_id,
            key_taken=lambda _error: _steer_reply("not_allowed", STEER_KEY_TAKEN),
            not_stored=_steer_reply("not_started", STEER_NOT_RECORDED),
            reply_for=lambda _row: {"outcome": "ok", "state": "accepted", "holds_sent": 0, "duplicate": False},
        )
        stored = await asyncio.to_thread(once.stored_reply)
        if stored is not None:
            return {**stored, "duplicate": True} if stored.get("outcome") == "ok" else stored
        if check.person is None:
            return await asyncio.to_thread(once.final, _steer_reply("not_allowed", check.reason))

        decision = await asyncio.to_thread(self._check_steer, check.person, body)
        if isinstance(decision, dict):
            return await asyncio.to_thread(once.final, decision)
        if not await self._attachments_owned(decision, body):
            return await asyncio.to_thread(once.final, _steer_reply("not_allowed", STEER_FILE_REFUSED))
        if self._steering is None:
            return _steer_reply("not_started", STEER_NOT_RECORDED)

        sent: list[Any] = []
        steering = self._steering

        def _attempt() -> dict[str, Any]:
            reply, entry = steering.accept_guidance(row=decision, body=body, command_outcome=once.outcome)
            sent.append(entry)
            return reply

        reply = await asyncio.to_thread(once.run, _attempt, lambda error: self._steer_refusal(error, body))
        for entry in sent:
            await steering.publish(entry)
        return reply

    def _check_steer(self, person: CommandPerson, body: Mapping[str, Any]) -> TeamTaskCustodyRecord | dict[str, Any]:
        """The claimed custody row the guidance goes to, or the command's answer (module docstring)."""

        if not str(body.get("text") or "").strip():
            return _steer_reply("not_allowed", STEER_EMPTY)
        task_id = str(body["task_id"])
        row = self._custody_repository.get(self._team_id, task_id)
        if row is None:
            # The request's task.request copy may not have reached work.team yet: the gateway retries.
            return _steer_reply("not_started", STEER_NOT_STARTED)
        if not _person_owns_row(person, row, self._people, action=PRIVATE_UPDATE):
            return _steer_reply("not_allowed", STEER_NOT_YOURS)
        if row.task_id != row.root_task_id:
            # A person's guidance goes to the request (its root task), as before Step 8: the
            # holder of the root passes it on, and a worker's question is its requester's to answer.
            return _steer_reply("not_allowed", STEER_ROOT_ONLY)
        if row.is_terminal:
            return _steer_reply("request_finished", STEER_REQUEST_FINISHED)
        if row.stop_requested:
            return _steer_reply("request_finished", STEER_STOPPING)
        if row.state != STATE_CLAIMED or not row.holder_agent_id:
            return _steer_reply("not_started", STEER_NOT_STARTED)
        if not self._holder_takes_guidance(row):
            return _steer_reply("feature_off", STEER_FEATURE_OFF)
        return row

    def _holder_takes_guidance(self, row: TeamTaskCustodyRecord) -> bool:
        """The holder's agent type takes mid-turn guidance, or the task waits for the person's answer (C03).

        The setting is the holder type's ``mid_turn_steering`` (``runtime_settings.agents``),
        as the holder checks it (``task_steering_runtime.mid_turn_steering_enabled``). An
        answer to the task's own question was taken with the setting off before Step 8
        (the gateway's interrupt answer), so a task whose saved record waits for its
        requester takes it either way (``custom_agents.requester_waits``).
        """

        if self._mid_turn_steering_for is None:
            return True
        agent_type = row.holder_agent_type or self._lead_agent_type
        if bool(self._mid_turn_steering_for(agent_type).get("enabled", True)):
            return True
        activity = self._activity.read_root(RootTree(root_task_id=row.task_id, root_row=row, rows=(row,)))
        return activity.waits_on_requester

    async def _attachments_owned(self, row: TeamTaskCustodyRecord, body: Mapping[str, Any]) -> bool:
        attachments = [item for item in body.get("attachments") or [] if isinstance(item, Mapping)]
        if not attachments:
            return True
        if self._attachment_owned_by is None or not row.person_ref:
            self._logger.warning(
                "Refused a person's guidance with files that cannot be checked here. "
                "event=team_tasks_steer_files_unchecked team=%s task_id=%s",
                self._team_id,
                row.task_id,
            )
            return False
        for item in attachments:
            blob = item.get("blob")
            if not isinstance(blob, Mapping) or not await self._attachment_owned_by(blob, person_ref=row.person_ref):
                self._logger.warning(
                    "Refused a person's guidance with a file that is not theirs or is gone. "
                    "event=team_tasks_steer_file_refused team=%s task_id=%s attachment_id=%s",
                    self._team_id,
                    row.task_id,
                    item.get("attachment_id"),
                )
                return False
        return True

    def _steer_refusal(self, error: Exception, body: Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(error, PersonSteerRefused):
            if error.code == "request_finished":
                return _steer_reply("request_finished", STEER_REQUEST_FINISHED)
            return _steer_reply("not_started", STEER_NOT_STARTED)
        self._logger.error(
            "A person's guidance could not be stored; asking the gateway to send it again. "
            "event=team_tasks_steer_failed team=%s task_id=%s steer_id=%s",
            self._team_id,
            body.get("task_id"),
            body.get("steer_id"),
            exc_info=error,
        )
        return _steer_reply("not_started", STEER_NOT_RECORDED)


__all__ = [
    "TASK_KINDS",
    "TaskOperations",
    "TeamTaskStopper",
]
