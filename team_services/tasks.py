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
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from access_control.ownership import (
    PRIVATE_READ,
    PRIVATE_UPDATE,
    RESOURCE_TASK,
    private_access,
)
from access_control.people_directory import PeopleDirectory
from ua_kernel.durable_owner_scope import manager_durable_scope_id
from access_control.schedule_ownership import schedule_owned_by
from team_services._ports import TASK_ACTIVITY_READER_FACTORY_PORT
from ua_kernel.ports.team_services import ScheduleStoreLookupHandle, TaskActivityReaderProtocol
from custom_messages.contracts.access_v2 import AccessRequestStatus
from custom_messages.contracts.conversation_reference_v1 import (
    ConversationReferenceValidationError,
    encode_referenced_conversations,
)
from custom_messages.contracts.knowledge_view_v1 import (
    KnowledgeViewValidationError,
    encode_knowledge_view,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame, body_model, wire_dump, wire_optional
from custom_messages.wire.models import (
    AccessWithdrawBody,
    RequestsPauseBody,
    RequestsResumeBody,
    TasksCancelBody,
    TasksInventoryBody,
    TasksProbeBody,
    TasksProgressBody,
    TasksSteerBody,
)
from custom_messages.wire.sizes import REPLY_BODY_MAX_BYTES, encoded_size
from custom_messages.wire.values import parse_timestamp
from storage.access_repository import AccessRepository, AccessStoreConflict
from storage.coordination_repository import (
    CoordinationRepository,
    RootCoordinationSnapshot,
    parse_utc as _parse_coord_utc,
    read_roots_coordination_for_inventory,
)
from storage.plan_repository import PlanRepository
from storage.runtime_state_repository import RuntimeStateRepository
from storage.team_custody_fsm import (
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
)
from storage.team_custody_repository import (
    PersonSteerRefused,
    RequestControlRefused,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)
from storage.team_steering_sql import (
    STEERING_STATE_COLLECTING,
    STEERING_STATE_DECIDED,
    STEERING_STATE_PASSED_ON,
    STEERING_STATE_TIMED_OUT,
    STEERING_STATE_WITH_LEAD,
    TARGET_MODE_HELD,
)
from team_services.access_decisions import (
    format_lead_withdraw_note,
    lead_withdraw_note_tag,
)
from team_services.custody import TeamCustodyService
from storage.command_outcomes import CommandOnce
from team_services.people import CommandPerson, command_person
from team_services.person_steering import (
    PersonSteeringService,
    verify_attachments_owned_by_person,
)
from storage.protocol1_durable_types import OperationFamily
from team_services.steering_decisions import (
    SteeringDecisionService,
    verify_lead_root_authority,
)
from storage.task_activity_types import TaskActivityReaderHandle
from storage.task_activity_types import RootActivity, RootTree, custody_progress_state
from team_services.wire_helpers import (
    coordination_claim_wire as _coordination_claim_wire,
    coordination_wait_target_wire as _coordination_wait_target_wire,
)
from custom_messages.wire_helpers import (
    DEFAULT_EMPTY_MESSAGE_FALLBACK,
    message_reply as _message_reply,
    valid_agent_id as _valid_agent_id,
    valid_agent_type as _valid_agent_type,
    valid_record_id as _valid_record_id,
)
from custom_messages.wire_text import (
    DEFAULT_MESSAGE_MAX_CHARS as _MAX_MESSAGE_CHARS,
    short_text,
    utc as _utc,
)

_LOGGER = logging.getLogger(__name__)

TASK_KINDS = (
    "tasks.inventory",
    "tasks.cancel",
    "tasks.progress",
    "tasks.probe",
    "tasks.steer",
    "steering.decide",
    "intent.set",
    "requests.pause",
    "requests.resume",
    "access.withdraw",
)

LEAD_HOST_ROLE = "lead_host"
_ACCESS_DECIDED_STATES: Mapping[AccessRequestStatus, str] = {
    AccessRequestStatus.GRANTED: "granted",
    AccessRequestStatus.DENIED: "denied",
    AccessRequestStatus.WITHDRAWN: "withdrawn",
    AccessRequestStatus.REFUSED: "refused",
}

_MAX_CANCEL_RECEIPTS = 100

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


def _short_text(value: str, *, max_len: int = _MAX_MESSAGE_CHARS) -> str:
    return short_text(value, max_len=max_len, fallback=DEFAULT_EMPTY_MESSAGE_FALLBACK)


def _format_optional_timestamp(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    try:
        parsed = parse_timestamp(str(raw))
        return format_timestamp(parsed)
    except (ValueError, TypeError):
        try:
            dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            return format_timestamp(_utc(dt))
        except (ValueError, TypeError):
            return None


def _schedule_action_for(schedule: ScheduledMessage) -> dict[str, str]:
    """Return the Decision 78 ``schedule_action`` object for a stored schedule."""

    action_type = getattr(schedule, "action_type", "task") or "task"
    return {"type": "fixed_message" if action_type == "fixed_message" else "task"}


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

    @staticmethod
    def _row_stop_id(command_id: str, root_task_id: str, task_id: str) -> str:
        return command_id if task_id == root_task_id else f"{command_id}:{task_id}"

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
        """Stop one root execution graph: persist restart barrier, withdraw queued work, signal claimed holders.

        ``cancelled_task_count`` counts only rows stopped by this command itself
        (matched via ``stopped_by_stop_id``), so it is a conservative lower bound
        when a claimed holder cancels subtasks using its own ``work.team`` stops.
        """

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
            row_stop_id = self._row_stop_id(command_id, root_task_id, row.task_id)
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
            elif (
                result.action == "already_terminal"
                and result.record is not None
                and result.record.state in _STOPPED_STATES
                and result.record.stopped_by_stop_id == row_stop_id
            ):
                # CON-5 / F13: count already-stopped rows only when custody records this
                # command's own row_stop_id, never rows stopped by another command or actor.
                cancelled_task_count += 1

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

    async def _stop_with_retry_merge(
        self,
        *,
        person: CommandPerson,
        command_id: str,
        reason: str,
        discover: Callable[[], dict[str, list[TeamTaskCustodyRecord]]],
    ) -> list[dict[str, Any]]:
        """Stop discovered open trees and merge already-stopped work from an earlier unstored retry (C10, C16, ARC-6)."""

        prior_by_root = await asyncio.to_thread(
            self._barriers_by_root, command_id=command_id, person_id=person.person_id
        )
        trees = await asyncio.to_thread(discover)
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
            command_id=command_id,
            prior_by_root=prior_by_root,
            acted_by_root=acted_by_root,
        )

    async def stop_matching(
        self,
        *,
        person: CommandPerson,
        selector: Mapping[str, Any],
        command_id: str,
        reason: str,
    ) -> list[dict[str, Any]]:
        """Stop matching open trees and merge any already-withdrawn work from a prior unstored retry (C10, C16)."""

        return await self._stop_with_retry_merge(
            person=person,
            command_id=command_id,
            reason=reason,
            discover=lambda: self._discover_matching_open_trees(person=person, selector=selector),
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

        return await self._stop_with_retry_merge(
            person=person,
            command_id=command_id,
            reason=reason,
            discover=lambda: self._discover_objective_open_trees(
                objective_id=objective_id,
                person=person,
                linked_task_ids=linked_task_ids,
            ),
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

    def _receipt_from_barriers(
        self,
        root_task_id: str,
        task_ids: Sequence[str],
        *,
        command_id: str,
    ) -> dict[str, Any]:
        """Rebuild one receipt from prior barriers; ``cancelled_task_count`` counts only rows stopped by ``command_id``."""

        rows = self._custody_repository.get_many(self._team_id, list(task_ids)).values()
        stopped = sum(
            1
            for row in rows
            if row.state in _STOPPED_STATES
            and row.stopped_by_stop_id == self._row_stop_id(command_id, root_task_id, row.task_id)
        )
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
        another person's work, and ``cancelled_task_count`` counts only rows whose custody
        ``stopped_by_stop_id`` matches ``command_id`` (a lower bound). Empty when no barrier
        store is configured or none was saved.
        """

        by_root = self._barriers_by_root(command_id=command_id, person_id=person_id)
        return [
            self._receipt_from_barriers(root_task_id, by_root[root_task_id], command_id=command_id)
            for root_task_id in sorted(by_root)
        ]

    def _merge_prior_barriers(
        self,
        live_receipts: Sequence[Mapping[str, Any]],
        *,
        command_id: str,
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
                rebuilt = self._receipt_from_barriers(root_task_id, prior_ids, command_id=command_id)
                by_root[root_task_id] = rebuilt
                merged.append(rebuilt)
                continue
            acted = acted_by_root.get(root_task_id, set())
            unseen_ids = [task_id for task_id in prior_ids if task_id not in acted]
            if not unseen_ids:
                continue
            rows = self._custody_repository.get_many(self._team_id, unseen_ids).values()
            existing["cancelled_task_count"] += sum(
                1
                for row in rows
                if row.state in _STOPPED_STATES
                and row.stopped_by_stop_id == self._row_stop_id(command_id, root_task_id, row.task_id)
            )
        return merged


MidTurnSteeringFor = Callable[[Optional[str]], Mapping[str, Any]]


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
        schedule_store: Optional[ScheduleStoreLookupHandle] = None,
        plan_repository: Optional[PlanRepository] = None,
        activity: Optional[TaskActivityReaderHandle | TaskActivityReaderProtocol] = None,
        steering: Optional[PersonSteeringService] = None,
        steering_decisions: Optional[SteeringDecisionService] = None,
        mid_turn_steering_for: Optional[MidTurnSteeringFor] = None,
        attachment_owned_by: Optional[Callable[..., Any]] = None,
        lead_agent_type: str = "TeamArchitect",
        team_view: Optional[Any] = None,
        access_repository: Optional[AccessRepository] = None,
        access_decisions: Optional[Any] = None,
        change_reviews: Optional[Any] = None,
        coordination_repository: Optional[CoordinationRepository] = None,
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
        self._change_reviews = change_reviews
        self._coordination_repository = coordination_repository
        self._activity = activity or TASK_ACTIVITY_READER_FACTORY_PORT.require().create_task_activity_reader(
            team_id=team_id, clock=clock, logger=logger
        )
        self._steering = steering
        self._steering_decisions = steering_decisions
        self._mid_turn_steering_for = mid_turn_steering_for
        self._attachment_owned_by = attachment_owned_by
        self._lead_agent_type = lead_agent_type
        self._team_view = team_view
        self._access_repository = access_repository
        self._access_decisions = access_decisions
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
        if kind == "steering.decide":
            return await self._handle_steering_decide(verified)
        if kind == "intent.set":
            return await self._handle_intent_set(verified)
        if kind == "requests.pause":
            return await self._handle_requests_pause(verified)
        if kind == "requests.resume":
            return await self._handle_requests_resume(verified)
        if kind == "access.withdraw":
            return await self._handle_access_withdraw(verified)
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
        body = verified.require_body(TasksInventoryBody)
        try:
            return await asyncio.to_thread(self._build_inventory, check.person, body)
        except Exception:
            self._logger.exception(
                "Task inventory failed. event=team_tasks_inventory_failed team=%s person=%s",
                self._team_id,
                check.person.person_id,
            )
            return _message_reply("runtime_error", "Active work could not be listed.")

    def _build_inventory(self, person: CommandPerson, body: TasksInventoryBody) -> dict[str, Any]:
        offset = max(0, int(body.offset))
        limit = max(1, min(100, int(body.limit)))
        child_offset = max(0, int(body.child_offset))
        child_limit = max(1, min(200, int(body.child_limit)))

        # DOC-1: contract specifies a combined sequence [roots..., schedules...], each ordered
        # ascending by id, with total counting both kinds and dynamic frame-budget packing.
        trees = self._owned_trees(person)
        ordered_trees = sorted(trees.items(), key=lambda item: item[0])
        schedules = self._wire_schedules(person)
        combined: list[tuple[str, Any]] = [
            ("root", self._root_tree(root_id, rows)) for root_id, rows in ordered_trees
        ]
        combined.extend(("schedule", item) for item in schedules)
        total = len(combined)

        window = combined[offset : offset + limit]
        window_roots = [payload for kind, payload in window if kind == "root"]
        # C09: one shared read of what each root on the page does and waits for.
        activity = self._activity.read_roots(window_roots) if window_roots else {}
        coordination_by_root: dict[str, RootCoordinationSnapshot] = {}
        if self._coordination_repository is not None and window_roots:
            with self._coordination_repository.connect() as conn:
                coordination_by_root = read_roots_coordination_for_inventory(
                    conn,
                    self._coordination_repository.dialect,
                    team_id=self._team_id,
                    root_task_ids=[tree.root_task_id for tree in window_roots],
                    now=_utc(self._clock()),
                )

        shown_roots: list[dict[str, Any]] = []
        shown_schedules: list[dict[str, Any]] = []
        size = encoded_size(
            {"outcome": "ok", "roots": [], "schedules": [], "total": total, "next_offset": total}
        )
        emitted = 0
        for entry_kind, payload in window:
            if entry_kind == "root":
                wire_root = self._wire_root(
                    payload,
                    activity[payload.root_task_id],
                    coordination=coordination_by_root.get(payload.root_task_id),
                    child_offset=child_offset,
                    child_limit=child_limit,
                )
                row_size = encoded_size(wire_root) + 1
                if size + row_size > REPLY_BODY_MAX_BYTES:
                    if emitted == 0:
                        raise ValueError("One task inventory root exceeds the reply size limit.")
                    break
                size += row_size
                shown_roots.append(wire_root)
            else:
                row_size = encoded_size(payload) + 1
                if size + row_size > REPLY_BODY_MAX_BYTES:
                    if emitted == 0:
                        raise ValueError("One task inventory schedule exceeds the reply size limit.")
                    break
                size += row_size
                shown_schedules.append(payload)
            emitted += 1

        reply: dict[str, Any] = {
            "outcome": "ok",
            "roots": shown_roots,
            "schedules": shown_schedules,
            "total": total,
        }
        if emitted and offset + emitted < total:
            reply["next_offset"] = offset + emitted
        body_model("tasks.inventory.reply")[0].validate_python(reply)
        return reply

    def _wire_root(
        self,
        tree: RootTree,
        activity: RootActivity,
        *,
        coordination: Optional[RootCoordinationSnapshot] = None,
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
        if coordination is not None:
            if coordination.claims:
                root_payload["claims"] = [_coordination_claim_wire(claim) for claim in coordination.claims]
                root_payload["claims_total"] = coordination.claims_total
            if coordination.earliest_wait is not None:
                wait = coordination.earliest_wait
                root_payload["waiting_for"] = {
                    "on": _coordination_wait_target_wire(wait, title=coordination.wait_target_title),
                    "ends_by": format_timestamp(_utc(_parse_coord_utc(wait.ends_by_utc))),
                }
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
        owned.sort(key=lambda item: item.schedule_id)

        rows: list[dict[str, Any]] = []
        for schedule in owned:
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
        body = verified.require_body(TasksCancelBody)

        once: Optional[CommandOnce] = None
        if check.person_id is not None:
            once = CommandOnce.for_frame(
                self._custody_repository,
                verified,
                team_id=self._team_id,
                person_id=check.person_id,
                clock=self._clock,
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

        request_id = str(body.request_id)
        reason = str(wire_optional(body.reason) or "Stop requested by user.")
        selector = wire_dump(body.selector)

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
            reply = {
                "outcome": "ok",
                "receipts": receipts[:_MAX_CANCEL_RECEIPTS],
                "all_confirmed": all(item["state"] == "confirmed" for item in receipts),
            }

        body_model("tasks.cancel.reply")[0].validate_python(reply)
        # CON-5: never cache replies that contain a failed receipt so retries under the same
        # request_id re-attempt the failed stops.
        if once is None or any(item.get("state") == "failed" for item in receipts):
            return reply
        return await asyncio.to_thread(
            once.store_applied,
            reply,
            log_event="team_tasks_cancel_reply_not_stored",
        )

    # -- tasks.progress ---------------------------------------------------------------

    async def _handle_progress(self, verified: VerifiedFrame) -> dict[str, Any]:
        check = await asyncio.to_thread(command_person, verified, self._people, self._logger)
        if check.person is None:
            return _message_reply("not_allowed", check.reason)
        body = verified.require_body(TasksProgressBody)
        try:
            reply = await asyncio.to_thread(self._build_progress, check.person, body)
        except Exception:
            self._logger.exception(
                "Task progress failed; letting LiveHost return handler_failed. "
                "event=team_tasks_progress_failed team=%s person=%s conversation_id=%s",
                self._team_id,
                check.person.person_id,
                body.conversation_id,
            )
            raise
        body_model("tasks.progress.reply")[0].validate_python(reply)
        return reply

    def _build_progress(self, person: CommandPerson, body: TasksProgressBody) -> dict[str, Any]:
        conversation_id = str(body.conversation_id)
        delivery_ref = str(wire_optional(body.delivery_ref) or "") or None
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
        self._add_steering_progress(reply, tree)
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

    def _add_steering_progress(self, reply: dict[str, Any], tree: RootTree) -> None:
        """Attach ``tasks.progress.reply.steering`` from the latest session on ``tree`` (C07)."""

        session = self._custody_repository.latest_steering_session_for_root(
            self._team_id, tree.root_task_id
        )
        if session is None:
            return
        targets = self._custody_repository.list_steering_targets(
            self._team_id, session.person_steering_id
        )
        rows_by_task = {row.task_id: row for row in tree.rows}

        if session.state in (STEERING_STATE_COLLECTING, STEERING_STATE_WITH_LEAD):
            wire_state = "with_lead"
        elif session.state in (STEERING_STATE_DECIDED, STEERING_STATE_PASSED_ON):
            wire_state = "passed_on"
        elif session.state == STEERING_STATE_TIMED_OUT:
            wire_state = "timed_out"
        else:
            wire_state = "with_lead"

        total = len(targets)
        if wire_state == "with_lead":
            held = sum(
                1
                for target in targets
                if target.delivery_mode == TARGET_MODE_HELD
                and target.decision_action is None
                and (
                    target.task_id not in rows_by_task
                    or rows_by_task[target.task_id].is_open
                )
            )
            reached = sum(1 for target in targets if target.steering_seen_at is not None)
        else:
            held = 0
            reached = sum(
                1
                for target in targets
                if target.steering_seen_at is not None
                or (
                    target.decision_action == "stop"
                    and (
                        target.task_id not in rows_by_task
                        or rows_by_task[target.task_id].is_terminal
                    )
                )
            )

        reply["steering"] = {
            "state": wire_state,
            "held": held,
            "reached": reached,
            "total": total,
        }

    # -- tasks.probe ------------------------------------------------------------------

    async def _handle_probe(self, verified: VerifiedFrame) -> dict[str, Any]:
        check = await asyncio.to_thread(command_person, verified, self._people, self._logger)
        unknown: dict[str, Any] = {"outcome": "ok", "known": False}
        if check.person is None:
            return unknown
        task_id = str(verified.require_body(TasksProbeBody).task_id)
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
        body = verified.require_body(TasksSteerBody)
        if check.person_id is None:
            return _message_reply("not_allowed", check.reason)
        once = CommandOnce.for_frame(
            self._custody_repository,
            verified,
            team_id=self._team_id,
            person_id=check.person_id,
            clock=self._clock,
            key_taken=lambda _error: _message_reply("not_allowed", STEER_KEY_TAKEN),
            not_stored=_message_reply("not_started", STEER_NOT_RECORDED),
            logger=self._logger,
            reply_for=lambda payload: {
                "outcome": "ok",
                "state": "accepted",
                "holds_sent": int(payload[1]) if isinstance(payload, tuple) and len(payload) >= 2 else 0,
                "duplicate": False,
            },
        )
        stored = await asyncio.to_thread(once.stored_reply)
        if stored is not None:
            return {**stored, "duplicate": True} if stored.get("outcome") == "ok" else stored
        if check.person is None:
            return await asyncio.to_thread(once.final, _message_reply("not_allowed", check.reason))

        decision = await asyncio.to_thread(self._check_steer, check.person, body)
        if isinstance(decision, dict):
            return await asyncio.to_thread(once.final, decision)
        if not await self._attachments_owned(decision, body):
            return await asyncio.to_thread(once.final, _message_reply("not_allowed", STEER_FILE_REFUSED))
        if self._steering is None:
            return _message_reply("not_started", STEER_NOT_RECORDED)

        # Phase 4 Step 7 (C06, C26): Withdraw open change reviews across the steered root's tree
        # BEFORE accepting/forwarding steering so a failed gateway withdrawal never leaves the
        # person's message blocked behind an ask_about_change wait.
        if self._change_reviews is not None:
            await self._change_reviews.withdraw_open_reviews_for_root_tree(
                root_task_id=decision.root_task_id,
                person_id=check.person.person_id,
            )

        sent: list[Any] = []
        custody_req_holder: list[Optional[str]] = [None]
        steering = self._steering
        waits_on_requester = await asyncio.to_thread(self._root_waits_on_requester, decision)

        def _attempt() -> dict[str, Any]:
            reply_val, entries, custody_req_id = steering.accept_guidance(
                row=decision,
                body=body,
                command_outcome=once.outcome,
                waits_on_requester=waits_on_requester,
            )
            sent.extend(entries)
            custody_req_holder[0] = custody_req_id
            return reply_val

        reply = await asyncio.to_thread(once.run, _attempt, lambda error: self._steer_refusal(error, body))
        if sent:
            await steering.publish_all(sent)
            steering.signal_scanner_wakeup()
        if reply.get("outcome") == "ok" and int(reply.get("holds_sent") or 0) > 0:
            await self._sync_request_view_if_configured(custody_req_holder[0])
        # COR-7 / DOC-8: when a concurrent retry loses to OutcomeAlreadyStored inside once.run,
        # sent is empty and the stored ok reply still has duplicate=False; return duplicate=True.
        if not sent and reply.get("outcome") == "ok":
            return {**reply, "duplicate": True}
        return reply

    def _root_waits_on_requester(self, row: TeamTaskCustodyRecord) -> bool:
        """Whether the root task currently waits for the person's answer (C01)."""

        activity = self._activity.read_root(RootTree(root_task_id=row.task_id, root_row=row, rows=(row,)))
        return bool(activity.waits_on_requester)

    def _check_steer(self, person: CommandPerson, body: TasksSteerBody) -> TeamTaskCustodyRecord | dict[str, Any]:
        """The claimed custody row the guidance goes to, or the command's answer (module docstring)."""

        if not str(body.text or "").strip():
            return _message_reply("not_allowed", STEER_EMPTY)
        raw_knowledge_view = wire_optional(body.knowledge_view)
        if raw_knowledge_view is not None:
            try:
                encode_knowledge_view(raw_knowledge_view)
            except KnowledgeViewValidationError as exc:
                self._logger.warning(
                    "Refusing tasks.steer with invalid knowledge_view. "
                    "event=tasks_steer_knowledge_view_invalid team=%s task_id=%s steer_id=%s",
                    self._team_id,
                    body.task_id,
                    body.steer_id,
                )
                return _message_reply("not_allowed", str(exc))
        raw_referenced = wire_optional(body.referenced_conversations)
        if raw_referenced is not None:
            try:
                encode_referenced_conversations(raw_referenced)
            except ConversationReferenceValidationError as exc:
                self._logger.warning(
                    "Refusing tasks.steer with invalid referenced_conversations. "
                    "event=tasks_steer_referenced_conversations_invalid team=%s task_id=%s steer_id=%s",
                    self._team_id,
                    body.task_id,
                    body.steer_id,
                )
                return _message_reply("not_allowed", str(exc))
        task_id = str(body.task_id)
        row = self._custody_repository.get(self._team_id, task_id)
        if row is None:
            # The request's task.request copy may not have reached work.team yet: the gateway retries.
            return _message_reply("not_started", STEER_NOT_STARTED)
        if not _person_owns_row(person, row, self._people, action=PRIVATE_UPDATE):
            return _message_reply("not_allowed", STEER_NOT_YOURS)
        if row.task_id != row.root_task_id:
            # A person's guidance goes to the request (its root task), as before Step 8: the
            # holder of the root passes it on, and a worker's question is its requester's to answer.
            return _message_reply("not_allowed", STEER_ROOT_ONLY)
        if row.is_terminal:
            return _message_reply("request_finished", STEER_REQUEST_FINISHED)
        if row.stop_requested:
            return _message_reply("request_finished", STEER_STOPPING)
        if row.state != STATE_CLAIMED or not row.holder_agent_id:
            return _message_reply("not_started", STEER_NOT_STARTED)
        if not self._holder_takes_guidance(row):
            return _message_reply("feature_off", STEER_FEATURE_OFF)
        return row

    def _holder_takes_guidance(self, row: TeamTaskCustodyRecord) -> bool:
        """The holder's agent type takes mid-turn guidance, or the task waits for the person's answer (C03).

        The setting is the holder type's ``mid_turn_steering`` (``runtime_settings.agents``),
        as the holder checks it (``task_steering_runtime.mid_turn_steering_enabled``). An
        answer to the task's own question was taken with the setting off before Step 8
        (the gateway's interrupt answer), so a task whose saved record waits for its
        requester takes it either way (``runtime_settings.requester_waits``).
        """

        if self._mid_turn_steering_for is None:
            return True
        agent_type = row.holder_agent_type or self._lead_agent_type
        if bool(self._mid_turn_steering_for(agent_type).get("enabled", True)):
            return True
        activity = self._activity.read_root(RootTree(root_task_id=row.task_id, root_row=row, rows=(row,)))
        return activity.waits_on_requester

    async def _attachments_owned(self, row: TeamTaskCustodyRecord, body: TasksSteerBody) -> bool:
        raw_attachments = wire_optional(body.attachments)
        attachments = [wire_dump(item) for item in raw_attachments] if raw_attachments else ()
        return await verify_attachments_owned_by_person(
            attachments,
            person_ref=row.person_ref,
            attachment_owned_by=self._attachment_owned_by,
            team_id=self._team_id,
            task_id=row.task_id,
            unchecked_event="team_tasks_steer_files_unchecked",
            refused_event="team_tasks_steer_file_refused",
            logger=self._logger,
        )

    def _steer_refusal(self, error: Exception, body: TasksSteerBody) -> dict[str, Any]:
        if isinstance(error, (KnowledgeViewValidationError, ConversationReferenceValidationError)):
            return _message_reply("not_allowed", str(error))
        if isinstance(error, PersonSteerRefused):
            if error.code == "request_finished":
                if error.row is not None and error.row.stop_requested:
                    return _message_reply("request_finished", STEER_STOPPING)
                return _message_reply("request_finished", STEER_REQUEST_FINISHED)
            return _message_reply("not_started", STEER_NOT_STARTED)
        self._logger.error(
            "A person's guidance could not be stored; asking the gateway to send it again. "
            "event=team_tasks_steer_failed team=%s task_id=%s steer_id=%s",
            self._team_id,
            body.task_id,
            body.steer_id,
            exc_info=error,
        )
        return _message_reply("not_started", STEER_NOT_RECORDED)

    # -- steering.decide and intent.set (Phase 4 Step 5 A2, CG-1) ---------------------

    async def _handle_steering_decide(self, verified: VerifiedFrame) -> dict[str, Any]:
        if self._steering_decisions is None:
            verify_lead_root_authority(verified)
            return _message_reply("not_found", "Steering decision service is not configured.")
        return await self._steering_decisions.handle_steering_decide(verified)

    async def _handle_intent_set(self, verified: VerifiedFrame) -> dict[str, Any]:
        if self._steering_decisions is None:
            verify_lead_root_authority(verified)
            return _message_reply("not_found", "Request intent service is not configured.")
        return await self._steering_decisions.handle_intent_set(verified)

    # -- requests.pause, requests.resume, access.withdraw (Phase 4 Step 3 A4) ---------

    def _verify_lead_root_authority(self, verified: VerifiedFrame) -> tuple[str, str, str]:
        """Verify ``lead_host`` sender + lead session + ``root_task`` authority token (A4, C06).

        Returns ``(lead_agent_id, token_root_task_id, actor_scope_key)``.
        """

        return verify_lead_root_authority(verified)

    async def _sync_request_view_if_configured(self, custody_request_id: Optional[str]) -> None:
        if self._team_view is None or not custody_request_id:
            return
        sync_fn = getattr(self._team_view, "sync_request", None)
        if not callable(sync_fn):
            return
        try:
            await sync_fn(custody_request_id, now=self._clock(), force=True)
        except Exception as exc:
            self._logger.warning(
                "TeamViewWriter.sync_request failed after request pause/resume transition. "
                "event=team_request_control_view_sync_failed team=%s request_id=%s error=%s",
                self._team_id,
                custody_request_id,
                exc,
            )

    async def _handle_requests_pause(self, verified: VerifiedFrame) -> dict[str, Any]:
        """Pause a lead's own open request, update ``UA1_TEAM_VIEW_<team>``, and cache reply by ``request_id`` (A4)."""

        lead_agent_id, token_root_id, actor_key = self._verify_lead_root_authority(verified)
        body = verified.require_body(RequestsPauseBody)
        target_root = str(body.root_task_id).strip()
        reason = wire_optional(body.reason)
        once = CommandOnce.for_frame(
            self._custody_repository,
            verified,
            team_id=self._team_id,
            person_id=actor_key,
            clock=self._clock,
            key_taken=lambda _e: _message_reply(
                "not_own_request", "That request_id belongs to another request."
            ),
            not_stored=_message_reply(
                "not_own_request", "Could not store pause outcome."
            ),
            logger=self._logger,
        )
        stored = await asyncio.to_thread(once.stored_reply)
        if stored is not None:
            return stored
        if target_root != token_root_id:
            self._logger.info(
                "Refused requests.pause for non-owning root_task_id. "
                "event=team_requests_pause_not_own team=%s lead=%s target_root=%s token_root=%s",
                self._team_id,
                lead_agent_id,
                target_root,
                token_root_id,
            )
            return await asyncio.to_thread(
                once.final,
                _message_reply("not_own_request", "A lead may pause only its own request."),
            )

        custody_req_holder: list[Optional[str]] = [None]

        def _attempt() -> dict[str, Any]:
            reply, custody_req_id = self._custody_repository.pause_request(
                team_id=self._team_id,
                root_task_id=target_root,
                reason=reason,
                now=self._clock(),
                command_outcome=once.outcome,
            )
            custody_req_holder[0] = custody_req_id
            return reply

        def _refusal(exc: Exception) -> dict[str, Any]:
            if isinstance(exc, RequestControlRefused):
                return _message_reply(exc.outcome, exc.message)
            self._logger.error(
                "Unexpected error while pausing request. event=team_requests_pause_failed team=%s root=%s",
                self._team_id,
                target_root,
                exc_info=exc,
            )
            return _message_reply("not_found", "Could not pause that request.")

        reply = await asyncio.to_thread(once.run, _attempt, _refusal)
        if reply.get("outcome") == "ok":
            await self._sync_request_view_if_configured(custody_req_holder[0])
        return reply

    async def _handle_requests_resume(self, verified: VerifiedFrame) -> dict[str, Any]:
        """Resume a lead's own paused request, update ``UA1_TEAM_VIEW_<team>``, and cache reply by ``request_id`` (A4)."""

        lead_agent_id, token_root_id, actor_key = self._verify_lead_root_authority(verified)
        body = verified.require_body(RequestsResumeBody)
        target_root = str(body.root_task_id).strip()
        reason = wire_optional(body.reason)
        once = CommandOnce.for_frame(
            self._custody_repository,
            verified,
            team_id=self._team_id,
            person_id=actor_key,
            clock=self._clock,
            key_taken=lambda _e: _message_reply(
                "not_own_request", "That request_id belongs to another request."
            ),
            not_stored=_message_reply(
                "not_own_request", "Could not store resume outcome."
            ),
            logger=self._logger,
        )
        stored = await asyncio.to_thread(once.stored_reply)
        if stored is not None:
            return stored
        if target_root != token_root_id:
            self._logger.info(
                "Refused requests.resume for non-owning root_task_id. "
                "event=team_requests_resume_not_own team=%s lead=%s target_root=%s token_root=%s",
                self._team_id,
                lead_agent_id,
                target_root,
                token_root_id,
            )
            return await asyncio.to_thread(
                once.final,
                _message_reply("not_own_request", "A lead may resume only its own request."),
            )

        custody_req_holder: list[Optional[str]] = [None]

        def _attempt() -> dict[str, Any]:
            reply, custody_req_id = self._custody_repository.resume_request(
                team_id=self._team_id,
                root_task_id=target_root,
                reason=reason,
                now=self._clock(),
                command_outcome=once.outcome,
            )
            custody_req_holder[0] = custody_req_id
            return reply

        def _refusal(exc: Exception) -> dict[str, Any]:
            if isinstance(exc, RequestControlRefused):
                return _message_reply(exc.outcome, exc.message)
            self._logger.error(
                "Unexpected error while resuming request. event=team_requests_resume_failed team=%s root=%s",
                self._team_id,
                target_root,
                exc_info=exc,
            )
            return _message_reply("not_found", "Could not resume that request.")

        reply = await asyncio.to_thread(once.run, _attempt, _refusal)
        if reply.get("outcome") == "ok":
            await self._sync_request_view_if_configured(custody_req_holder[0])
        return reply

    async def _handle_access_withdraw(self, verified: VerifiedFrame) -> dict[str, Any]:
        """Withdraw a waiting access request owned by the lead's root task and deliver decision/fact (A4, C06, C07)."""

        lead_agent_id, token_root_id, actor_key = self._verify_lead_root_authority(verified)
        body = verified.require_body(AccessWithdrawBody)
        access_request_id = str(body.access_request_id).strip()
        reason = str(wire_optional(body.reason) or "Withdrawn by team lead.").strip()[:500]
        once = CommandOnce.for_frame(
            self._custody_repository,
            verified,
            team_id=self._team_id,
            person_id=actor_key,
            clock=self._clock,
            key_taken=lambda _e: _message_reply(
                "not_own_request", "That request_id belongs to another request."
            ),
            not_stored=_message_reply(
                "not_found", "Could not store withdrawal outcome."
            ),
            logger=self._logger,
        )
        stored = await asyncio.to_thread(once.stored_reply)
        if stored is not None:
            return stored
        if self._change_reviews is not None:
            cr_case = await asyncio.to_thread(
                self._change_reviews.lookup_case_by_review_request, access_request_id
            )
            if cr_case is not None:
                reply = await self._change_reviews.handle_change_review_withdraw(
                    review_request_id=access_request_id,
                    token_root_id=token_root_id,
                    by="lead",
                )
                return await asyncio.to_thread(once.final, reply)
        if self._access_repository is None:
            return _message_reply("not_found", "Access request storage is unavailable.")

        access_repo = self._access_repository
        cmd_request_id = str(body.request_id).strip()
        withdraw_tag = lead_withdraw_note_tag(cmd_request_id)

        def _load_and_withdraw() -> tuple[dict[str, Any], Optional[Any]]:
            req = access_repo.get_request(access_request_id)
            if req is None or req.team_id != self._team_id:
                return (
                    _message_reply("not_found", f"Access request {access_request_id} was not found."),
                    None,
                )
            # C06: Verify access request belongs strictly to the lead's root_task authority.
            req_root_id: Optional[str] = None
            if req.task_id:
                custody_row = self._custody_repository.get(self._team_id, req.task_id)
                if custody_row is not None:
                    req_root_id = custody_row.root_task_id
            if not req_root_id:
                req_root_id = req.work_id or req.task_id
            if req_root_id != token_root_id:
                self._logger.info(
                    "Refused access.withdraw for access request belonging to another root task. "
                    "event=team_access_withdraw_not_own team=%s lead=%s access_request_id=%s "
                    "req_root=%s token_root=%s",
                    self._team_id,
                    lead_agent_id,
                    access_request_id,
                    req_root_id or "-",
                    token_root_id,
                )
                return (
                    _message_reply(
                        "not_own_request",
                        "A lead may withdraw access requests only for its own request.",
                    ),
                    None,
                )
            if req.status is not AccessRequestStatus.WAITING:
                # C34: Recognize an interrupted retry of THIS exact request_id so delivery
                # completes before once.final stores the reply.
                if req.status is AccessRequestStatus.WITHDRAWN and str(req.decision_note or "").startswith(
                    withdraw_tag
                ):
                    return ({"outcome": "ok", "state": "withdrawn"}, req)
                decided = _ACCESS_DECIDED_STATES.get(req.status, "withdrawn")
                return (
                    {"outcome": "ok", "state": "already_decided", "decided_state": decided},
                    None,
                )
            now_dt = self._clock()
            tagged_note = format_lead_withdraw_note(cmd_request_id, reason, max_chars=500)
            withdrawn_req = req.model_copy(
                update={
                    "status": AccessRequestStatus.WITHDRAWN,
                    "decision_note": tagged_note,
                    "decided_at_utc": now_dt,
                }
            )
            try:
                finished = access_repo.finish_request(withdrawn_req)
            except AccessStoreConflict:
                latest = access_repo.get_request(access_request_id)
                if (
                    latest is not None
                    and latest.status is AccessRequestStatus.WITHDRAWN
                    and str(latest.decision_note or "").startswith(withdraw_tag)
                ):
                    return ({"outcome": "ok", "state": "withdrawn"}, latest)
                latest_state = (
                    _ACCESS_DECIDED_STATES.get(latest.status, "withdrawn")
                    if latest is not None
                    else "withdrawn"
                )
                return (
                    {"outcome": "ok", "state": "already_decided", "decided_state": latest_state},
                    None,
                )
            return ({"outcome": "ok", "state": "withdrawn"}, finished)

        reply, withdrawn_record = await asyncio.to_thread(_load_and_withdraw)
        # C34: Deliver access.decision + ledger.fact BEFORE storing once.final so a failure
        # or crash leaves the command unstored and a retry with the same request_id delivers both!
        if withdrawn_record is not None and self._access_decisions is not None:
            deliver_fn = getattr(self._access_decisions, "deliver_lead_withdrawal", None)
            if callable(deliver_fn):
                await deliver_fn(withdrawn_record, lead_agent_id=lead_agent_id)
        return await asyncio.to_thread(once.store_applied, reply)


__all__ = [
    "TASK_KINDS",
    "TaskOperations",
    "TeamTaskStopper",
]
