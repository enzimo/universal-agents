"""Team-services task operations on ``svc.team`` and shared ``TeamTaskStopper``.

Implements Step 8 CP1a:
- ``TeamTaskStopper``: shared cancellation engine used by ``tasks.cancel``, Objective
  lifecycle stops/deletions, and ``people.set_standing``. Discovers open task trees
  strictly through indexed ``team_services_task_custody`` queries (C07), writes durable
  restart cancellation barriers, withdraws unclaimed work from streams, and dispatches
  signed ``task.stop`` frames to active holders via the shared stop state machine (C06).
- ``TaskOperations``: serves ``tasks.inventory`` (open roots, paginated children, and
  Decision 78 schedule rows with ``action`` types) and ``tasks.cancel`` (idempotent via
  ``CommandOnce`` and ``storage.operation_outcomes``), authorizing every read and stop
  exclusively through ``team_services.people.command_person`` and
  ``access_control.ownership.private_access``.

Child-stop idempotency rule (C06):
  ``TeamTaskStopper`` stops the root (with ``cascade_to_subtasks=True``) AND every open
  child row in the same ``root_task_id`` tree directly. Unclaimed children are withdrawn
  immediately without waiting for the lead; claimed children receive signed ``task.stop``
  with deterministic ``stop_id = f"{command_id}:{child.task_id}"`` so worker execution
  halts immediately even when the lead is slow or dead. If the lead also cascades its own
  ``task.stop`` to the same worker, the worker's ``Protocol1ControlCoordinator`` already
  ignores repeated stops for a stopping/stopped task idempotently, and custody keeps
  ``stop_requested_at = COALESCE(stop_requested_at, now)``.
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
from storage.operation_outcomes import CommandOutcome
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
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)
from team_services.custody import TeamCustodyService
from team_services.outcomes import CommandOnce
from team_services.people import CommandPerson, command_person
from team_services.service import OperationFamily

_LOGGER = logging.getLogger(__name__)

TASK_KINDS = (
    "tasks.inventory",
    "tasks.cancel",
)

_MAX_MESSAGE_CHARS = 500
_MAX_SCHEDULE_ROWS = 100
_MAX_CANCEL_RECEIPTS = 100

_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_AGENT_TYPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,23}$")
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")

_VALID_PROGRESS_STATES = frozenset(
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


def _progress_state_for(record: TeamTaskCustodyRecord) -> str:
    if record.progress_state in _VALID_PROGRESS_STATES:
        return record.progress_state
    return _FALLBACK_PROGRESS_STATE.get(record.state, "undefined")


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
    ) -> dict[str, list[TeamTaskCustodyRecord]]:
        person_ref = self._people.person_ref(person.person_id)
        if not person_ref:
            return {}
        matched = self._custody_repository.list_open_by_objective(
            self._team_id, objective_id, person_ref=person_ref
        )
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

            if result.action == "withdrawn":
                cancelled_task_count += 1
            elif result.action == "forwarded_to_holder":
                cancelled_task_count += 1
                stop_signals_sent += 1
                if not is_root:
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
    ) -> list[dict[str, Any]]:
        trees = await asyncio.to_thread(
            self._discover_objective_open_trees,
            objective_id=objective_id,
            person=person,
        )
        if not trees:
            return []
        return await self._stop_trees(
            trees,
            canonical_user_id=person.person_id,
            command_id=command_id,
            reason=reason,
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


class TaskOperations:
    """Serves gateway task inventory and cancellation commands on ``svc.team`` (A1)."""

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
        raise ValueError(f"Unsupported task operation kind: {kind}")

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
        trees = _group_trees(
            open_rows,
            tree_rows,
            person=person,
            people=self._people,
            action=PRIVATE_READ,
        )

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

        shown_roots: list[dict[str, Any]] = []
        base_size = encoded_size(
            {
                "outcome": "ok",
                "roots": [],
                "schedules": schedules,
                "total": total,
                "next_offset": total,
            }
        )
        size = base_size
        for root_task_id, rows in ordered_trees[offset : offset + limit]:
            wire_root = self._wire_root(
                root_task_id,
                rows,
                child_offset=child_offset,
                child_limit=child_limit,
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
        root_task_id: str,
        rows: Sequence[TeamTaskCustodyRecord],
        *,
        child_offset: int,
        child_limit: int,
    ) -> dict[str, Any]:
        root_row = next((row for row in rows if row.task_id == root_task_id), None)
        representative = root_row or rows[0]
        children_rows = sorted(
            (row for row in rows if row.task_id != root_task_id),
            key=lambda row: row.task_id,
        )
        children_total = len(children_rows)
        child_page = children_rows[child_offset : child_offset + child_limit]
        wire_children = [self._wire_child(child) for child in child_page]

        latest_updated = max(row.updated_at for row in rows)
        root_payload: dict[str, Any] = {
            "root_task_id": root_task_id,
            "state": _progress_state_for(representative),
            "latest_activity_at": format_timestamp(_utc(latest_updated)),
            "children": wire_children,
            "children_total": children_total,
        }
        if child_page and child_offset + len(child_page) < children_total:
            root_payload["next_child_offset"] = child_offset + len(child_page)

        conv_id = _valid_record_id(representative.conversation_id)
        if conv_id is not None:
            root_payload["conversation_id"] = conv_id
        objective_id = _valid_record_id(representative.objective_id)
        if objective_id is not None:
            root_payload["objective_id"] = objective_id
        plan_id = self._lookup_plan_id(root_task_id)
        if plan_id is not None:
            root_payload["plan_id"] = plan_id

        if representative.stop_requested:
            root_payload["latest_activity"] = "Stop requested; waiting for active holder to finish cancelling."
        else:
            root_payload["latest_activity"] = (
                f"Task state is {_progress_state_for(representative).replace('_', ' ')}."
            )
        return root_payload

    def _wire_child(self, child: TeamTaskCustodyRecord) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "task_id": child.task_id,
            "state": _progress_state_for(child),
            "last_updated_at": format_timestamp(_utc(child.updated_at)),
        }
        agent_id = _valid_agent_id(child.holder_agent_id)
        if agent_id is None and child.target_kind == "agent":
            agent_id = _valid_agent_id(child.target_id)
        if agent_id is not None:
            entry["agent_id"] = agent_id

        agent_type = _valid_agent_type(child.holder_agent_type)
        if agent_type is None and child.target_kind == "pool":
            agent_type = _valid_agent_type(child.target_id)
        if agent_type is not None:
            entry["agent_type"] = agent_type
        return entry

    def _lookup_plan_id(self, root_task_id: str) -> Optional[str]:
        if self._plan_repository is None or not self._durable_scope:
            return None
        try:
            plan = self._plan_repository.get_plan_by_root_task(
                root_task_id,
                owner_agent_id=self._durable_scope,
            )
        except Exception:
            self._logger.warning(
                "Could not read plan for task inventory root. "
                "event=team_tasks_inventory_plan_lookup_failed team=%s root_task_id=%s",
                self._team_id,
                root_task_id,
                exc_info=True,
            )
            return None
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
            outcome = CommandOutcome(
                team_id=self._team_id,
                retry_key=str(verified.raw["idempotency_key"]),
                person_id=check.person_id,
                kind=verified.frame.kind,
                body_digest=str(verified.raw["body_digest"]),
                now=self._clock(),
                reply_for=lambda reply: reply,
                logger=self._logger,
            )
            once = CommandOnce(
                self._custody_repository,
                outcome,
                reply_from_receipt=lambda reply: reply,
                key_taken=lambda error: _message_reply("runtime_error", str(error)),
                not_stored=_message_reply(
                    "runtime_error",
                    "The stop request could not be recorded. Check active work before sending it again.",
                ),
                logger=self._logger,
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
            receipts = await self._stopper.stop_matching(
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
            capped = receipts[:_MAX_CANCEL_RECEIPTS]
            reply = {
                "outcome": "ok",
                "receipts": capped,
                "all_confirmed": all(item["state"] == "confirmed" for item in receipts),
            }

        body_model("tasks.cancel.reply")[0].validate_python(reply)
        if once is not None:
            return await asyncio.to_thread(once.final, reply)
        return reply


__all__ = [
    "TASK_KINDS",
    "TaskOperations",
    "TeamTaskStopper",
]
