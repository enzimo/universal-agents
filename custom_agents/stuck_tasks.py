"""Which tasks are stuck, and what the person each works for is told.

Runs on every pass of the team lead's scheduler loop (``scheduled_runtime``),
next to the stuck-schedule check, and reports through the same engine
(``custom_agents.stuck_work``): an Inbox notice and one chat message once a
condition has lasted its threshold (``agent.schedule_maintenance.stuck_tasks``),
and a notice when the task moves again. No model is involved.

The team lead reads every agent's saved work in its team (``active_task_runtime``,
read-only) and reports one incident per request and condition. A delegated
subtask is reported as the request it belongs to (its root task), so one stuck
request produces one message however many agents work on it. Conditions:

- ``task_owner_gone``: the agent holding unfinished work is gone by the one
  rule of ``custom_agents.agent_liveness`` (its start record ended, its process
  is gone, or, for an agent known only by its heartbeat, it announced its exit,
  has no status or was silent longer than the threshold) and no agent took the
  work over within the threshold. Administrators are told too.
- ``task_handback_unclaimed``: a worker that lost its lease handed the task
  back, the team lead sent it out again, and no agent picked it up.
  Administrators are told too.
- ``task_waiting_for_access_decision``: an access request for the task is still
  waiting. A reminder (such waits may last two days); administrators, who can
  decide, are told too.
- ``task_waiting_for_answer``: the task asked the person a question (a
  recoverable pause) that is still unanswered.
- ``task_no_progress``: in progress on a live agent with no new history entry.
- ``task_files_sent_before_upgrade``: unfinished work holds a file record that
  places the file outside this instance's ``state/uploads``
  (``conversation_attachments.points_into_upload_folder`` says no,
  the rule by which the file tools answer ``outside_upload_folders``; it
  decides from the record and reads no file, so a fault reading an upload is
  not logged on every pass): a file of the task's own, the ones the file
  tools offer by id (``conversation_attachments.TaskAttachments.own``): sent
  with the task, or kept for it from guidance, an answer or an escalation
  result; and the files of guidance the task accepted, which releases before
  0.9.12 kept only in the guidance's history entry (``_guidance_files``). Reported at once, to the person only, and closed with no message.
  Without a verified person (also every chat-app request on a team with
  gateway users off) the message goes only to the request's own chat, the
  chat the files came from, and administrators get the number of files. Only
  a request is reported, with the files of all its work: its subtasks and its plan steps and recovery tasks
  (tasks of the team lead with no parent, linked to the request in the lead's
  saved work), and their subtasks. Work still held after its request ended is
  not reported.
- ``task_waiting_on_nothing``: a live agent's task that is not running (waiting,
  paused or ready), not in its queue, and has no reason to wait in its saved
  work (``custom_agents.task_wait_reasons`` lists every reason). Nothing will
  continue it: it was left waiting by mistake. No saved record says when the
  last reason ended, so the wait counts from the first pass that sees it, and
  the person is told only after it has been seen on every pass for
  ``no_progress_after_seconds``; a pass that no longer sees it closes the untold
  incident. Accepted guidance adds history to such a task without moving it, so
  the last history entry cannot start the wait. The person is told to stop it
  and ask again, because a message to it would only be taken as guidance.

Files sent before the upgrade. Up to 0.9 the adapter host recorded the files of
chat apps it runs (``execution: "adapter_host"``) in its own transfer folder,
and the file tools opened them there. From 0.10 the gateway stores every file
in ``state/uploads`` and the tools open nothing else. At the first start the
upgrade step (``instance_upgrades.adapter_host_files``) moves those
files there and rewrites the gateway's records and the conversation turns,
but not held task records: the gateway signed each message's files with
their paths. So a request still running or queued at the upgrade cannot
open such a file with its tools or as a direct image input, and the person
is told which files to send again. The check itself opens, moves and copies
nothing: it reads the saved records only. A check that fails for one task is logged
(``event=stuck_task_upgrade_files_check_failed``) and skips that task, so it
never stops the other conditions. This is an upgrade step from 0.9: remove it
with the other upgrade steps from 0.9 once 0.11 ships (README_ARCHITECTURE.md,
"Upgrading an instance in place").

Who is told: the person in the root task's signed context (read with
``check_expiry=False``, which reads facts and authorizes nothing, because a
stuck task can outlive its context), or the owner of the schedule a run
belongs to. Without a verified person, the request's own chat (its gateway
reply route, never a configured person's chat) still gets the message, and
administrators are told. Administrators' notices never quote the request;
tasks are private.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from pydantic import ValidationError

from access_control.authority_verifier import VerifiedTaskToken
from ua_kernel.ports.identity import IdentityRejected
from custom_agents.instance_delivery_context import configured_owner_route, has_delivery_ref
from custom_agents.agent_liveness import LivenessPurpose, owner_liveness, retain_decisions
from runtime_settings.timed_wait_rules import parse_utc
from custom_agents.conversation_attachments import TaskAttachments, has_valid_blob_ref
from ua_kernel.durable_owner_scope import manager_durable_scope_id
from custom_agents.liveness_observation import heartbeat_checks_deferred
from custom_agents.task_steering_runtime import GUIDANCE_ACCEPTED_EVENT, GUIDANCE_STEERING_KEY
from custom_agents.stuck_work import report_stuck_work
from storage.stuck_work_types import ChatRoute, Recovery, StuckFinding, StuckMessage
from custom_agents.task_context_runtime import context_verifier
from custom_agents.task_wait_reasons import (
    PENDING_PAUSE,
    TERMINAL_STATES,
    OutsideRecords,
    SavedWork,
    UnreadableWaitRecord,
    wait_reason,
)
from custom_messages.contracts.access_v2 import AccessRequestStatus, TaskContextV1
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.runtime_snapshot_v3 import (
    RuntimeSnapshotV3,
    TaskSnapshotRecord,
    decode_runtime_snapshot,
)
from custom_messages.enums import ProgressState, SUBTASK_TERMINAL_STATES, TaskHistoryType
from runtime_settings.stuck_tasks import StuckTaskSettings
from storage.access_repository import AccessRepository
from storage.stuck_work_repository import StuckSubjectKind, StuckWorkIncidentV1
from storage.tool_setup_run_repository import ToolSetupRunRepository, UnreadableToolSetupRunError
from storage.worker_handback_repository import WorkerHandbackRepository
from time_presentation import format_user_timestamp

logger = logging.getLogger(__name__)

TASK_SUBJECT: StuckSubjectKind = "task"
TASK_OWNER_GONE = "task_owner_gone"
TASK_HANDBACK_UNCLAIMED = "task_handback_unclaimed"
TASK_WAITING_FOR_ACCESS = "task_waiting_for_access_decision"
TASK_WAITING_FOR_ANSWER = "task_waiting_for_answer"
TASK_NO_PROGRESS = "task_no_progress"
TASK_FILES_SENT_BEFORE_UPGRADE = "task_files_sent_before_upgrade"
TASK_WAITING_ON_NOTHING = "task_waiting_on_nothing"

EXECUTING_STATES = frozenset({ProgressState.IN_PROGRESS, ProgressState.RETRYING})
_LABEL_LENGTH = 80
# File names a person's notice shows; it counts the rest.
_SHOWN_FILES = 5
_MAX_SHOWN_NAME_CHARS = 120  # a file name as the notice shows it (_shown_name)


def request_chat_route(
    agent: Any, header: Any, meta: Any, person_id: str | None, agent_ids: set[str]
) -> ChatRoute | None:
    """The person's chat for a request: its reply route, else the configured user's chat.

    ``agent_ids`` are agents' own routes (the manager, the agents that held
    the work), never a chat. The configured user's chat belongs to a person,
    so it is used only for a verified ``person_id``: work verified for nobody
    (an unsigned request, or a chat app's request on a team with gateway users
    off) reaches only its own chat, the one it came from, or no chat.
    A ``GatewayContext`` without a non-empty ``delivery_ref`` (for instance a
    pre-upgrade 0.9 message whose legacy chat fields were dropped on decode)
    cannot be routed on protocol 1, so it falls through to the configured
    owner route (when that carries a ``delivery_ref``) or returns ``None``.
    """
    context = getattr(meta, "gateway_context", None)
    route = getattr(header, "response_routing_key", None)
    if context is not None and has_delivery_ref(context) and route and route not in agent_ids:
        return ChatRoute(route, context)
    configured = (
        configured_owner_route(getattr(agent, "instance_config_path", None), person_id)
        if person_id
        else None
    )
    if configured and has_delivery_ref(configured[1]):
        return ChatRoute(*configured)
    return None


def stuck_task_settings(agent: Any) -> StuckTaskSettings:
    return StuckTaskSettings.from_schedule_maintenance(getattr(agent, "schedule_maintenance", None))


_utc = parse_utc


@dataclass(frozen=True)
class HeldTask:
    """One unfinished task and the agent whose saved work holds it."""

    owner_agent_id: str
    owner_named_agent_type: str | None
    record: TaskSnapshotRecord


@dataclass(frozen=True)
class OwnerWork:
    """One agent's saved work, decoded."""

    owner_agent_id: str
    owner_named_agent_type: str | None
    updated_at: datetime | None
    snapshot: RuntimeSnapshotV3


def last_activity(record: TaskSnapshotRecord) -> datetime | None:
    """The newest of the task's last history entry and last state change."""
    times = [
        _utc(entry.timestamp) for entry in (record.task.execution_history or [])[-1:]
    ] + [_utc(state[1]) for state in (record.task.task_state or [])[-1:]]
    known = [time for time in times if time is not None]
    return max(known) if known else None


def last_moved(record: TaskSnapshotRecord) -> datetime | None:
    """When the task last changed state; history such as accepted guidance does not move it."""
    states = record.task.task_state or []
    return _utc(states[-1][1]) if states else None


class StuckTasks:
    """The task source for ``report_stuck_work``."""

    subject_kind: StuckSubjectKind = TASK_SUBJECT

    def __init__(self, agent: Any, settings: StuckTaskSettings) -> None:
        self.agent = agent
        self.settings = settings
        self.team_id = str(agent.team_id)
        # (request id, reason) of this pass's findings; ``recovery`` runs after
        # ``findings`` in the same pass and reads them.
        self._found: frozenset[tuple[str, str]] = frozenset()

    # -- reading saved work ---------------------------------------------------

    def owners(self) -> list[OwnerWork]:
        rows = self.agent.task_manager.runtime_state_store.peek_task_runtime_by_team(self.team_id)
        owners: list[OwnerWork] = []
        for row in rows:
            try:
                snapshot = decode_runtime_snapshot(row.runtime_state_json)
            except ValueError:
                logger.warning(
                    "Skipped saved work that cannot be read in the stuck-task check. "
                    "event=stuck_task_snapshot_unreadable owner_agent_id=%s",
                    row.owner_agent_id,
                )
                continue
            owners.append(
                OwnerWork(row.owner_agent_id, row.owner_named_agent_type, _utc(row.updated_at), snapshot)
            )
        return owners

    @staticmethod
    def _is_record_finished(snapshot: RuntimeSnapshotV3, record: TaskSnapshotRecord) -> bool:
        """Delegated subtask records finish in SUBTASK_TERMINAL_STATES (including PARTIAL); root tasks keep PARTIAL open."""
        if record.task_id in snapshot.subtask_to_parent_map:
            return record.state in SUBTASK_TERMINAL_STATES
        return record.state in TERMINAL_STATES

    @staticmethod
    def held_tasks(owners: Iterable[OwnerWork]) -> dict[str, HeldTask]:
        held: dict[str, HeldTask] = {}
        for owner in owners:
            for record in owner.snapshot.tasks:
                if not StuckTasks._is_record_finished(owner.snapshot, record):
                    held[record.task_id] = HeldTask(owner.owner_agent_id, owner.owner_named_agent_type, record)
        return held

    @staticmethod
    def root(held: dict[str, HeldTask], task: HeldTask) -> HeldTask:
        """The request a task belongs to: follow parents while some agent holds them."""
        seen = {task.record.task_id}
        current = task
        while (parent := current.record.task.parent_task_id) and parent in held and parent not in seen:
            seen.add(parent)
            current = held[parent]
        return current

    @staticmethod
    def made_for(owners: Iterable[OwnerWork]) -> dict[str, str]:
        """Each plan step and isolated recovery task, and the task it was made for.

        A plan step or recovery task is a task of the team lead with no parent
        that works for another task. These are the task manager's own links
        (``plan_step_task_links``, ``recovery_links``), the ones
        ``conversation_attachments._request_chain`` follows.
        """
        links: dict[str, str] = {}
        for owner in owners:
            links.update(
                {task_id: link.original_task_id for task_id, link in owner.snapshot.recovery_links.items()}
            )
            links.update(
                {task_id: link.root_task_id for task_id, link in owner.snapshot.plan_step_task_links.items()}
            )
        return links

    @staticmethod
    def request_of(held: dict[str, HeldTask], made_for: dict[str, str], task: HeldTask) -> HeldTask | None:
        """The request a task's work serves, or None when no agent holds it any more.

        Follows a held task's parent, and otherwise the link of a plan step or
        recovery task, also when that step itself has ended (a recovery task
        for an ended step still serves the request).
        """
        current_id = task.record.task_id
        seen = {current_id}
        while True:
            current = held.get(current_id)
            parent = current.record.task.parent_task_id if current is not None else None
            next_id = parent or made_for.get(current_id)
            if not next_id:
                return current
            if next_id in seen:
                logger.warning(
                    "A task's parents and plan links loop; it is not reported as part of a request. "
                    "event=stuck_task_request_links_loop task_id=%s",
                    task.record.task_id,
                )
                return None
            seen.add(next_id)
            current_id = next_id

    def owner_gone_since(self, owner: OwnerWork, now: datetime) -> datetime | None:
        """When an agent other than the lead stopped, or None while it may still run.

        Whether it is gone is the one rule of ``agent_liveness.owner_liveness``,
        the same as takeover. The person is told only once it has been gone for
        ``owner_gone_after_seconds``, which gives a replacement time to take the
        work over first.
        """
        if owner.owner_agent_id == self.agent.id:
            return None
        decision = owner_liveness(
            self.agent, owner.owner_agent_id, purpose=LivenessPurpose.STUCK_TASK_NOTICE, now=now
        )
        if not decision.gone:
            return None
        since = decision.gone_since(owner.updated_at) or now
        gone_after = timedelta(seconds=self.settings.owner_gone_after_seconds)
        return since if now - since >= gone_after else None

    # -- who and where ----------------------------------------------------------

    def identity_of(self, meta: Any) -> VerifiedTaskToken | None:
        """Read verified authority-token facts for notices, never to authorize work."""
        context = getattr(meta, "gateway_context", None)
        if context is None:
            return None
        verifier = context_verifier(self.agent)
        try:
            if context.task_context is not None:
                return verifier.verify_root_task(
                    context.task_context,
                    team_id=self.team_id,
                    check_expiry=False,
                    require_active_person=False,
                )
            if context.schedule_run is not None:
                return verifier.verify_schedule_permit(
                    context.schedule_run.permit,
                    team_id=self.team_id,
                    check_expiry=False,
                    require_active_person=False,
                )
        except (IdentityRejected, ValueError):
            return None
        return None

    def person_of(self, meta: Any) -> str | None:
        """The verified person a request works for, or None."""
        identity = self.identity_of(meta)
        return identity.person_id if identity is not None else None

    def chat_route(self, header: Any, meta: Any, person_id: str | None, agent_ids: set[str]) -> ChatRoute | None:
        return request_chat_route(self.agent, header, meta, person_id, agent_ids)

    def _when(self, meta: Any, value: Any) -> str:
        zone = getattr(meta, "request_timezone", None) or getattr(
            self.agent.stores.schedule_store, "default_cron_timezone", None
        )
        return format_user_timestamp(value, timezone_name=zone)

    @staticmethod
    def label(task: Any) -> str:
        text = " ".join(str(task.problem_statement or task.task_id).split())
        return text if len(text) <= _LABEL_LENGTH else text[: _LABEL_LENGTH - 1].rstrip() + "…"

    # -- findings ---------------------------------------------------------------

    def _finding(
        self,
        root_task: Any,
        header: Any,
        meta: Any,
        *,
        reason: str,
        since: datetime,
        agent_ids: set[str],
        agent_type: str | None,
        notice_after: timedelta | None = None,
        shown_since: datetime | None = None,
        log_detail: str = "",
        undetermined: bool = False,
        file_names: tuple[str, ...] = (),
    ) -> StuckFinding:
        """One finding for a request; ``shown_since`` is the time the texts name, when not ``since``."""
        identity = self.identity_of(meta)
        person = identity.person_id if identity is not None else None
        subject, description = _work_description(identity)
        label, when = self.label(root_task), self._when(meta, shown_since or since)
        text, admin_text, tell_admins = _texts(reason, when, agent_type, description, root_task.task_id, file_names)
        return StuckFinding(
            subject_kind=TASK_SUBJECT,
            subject_id=root_task.task_id,
            incident_key=reason,
            reason=reason,
            since=since,
            person_id=person,
            tell_administrators=tell_admins,
            message=StuckMessage(title=f'Your request "{label}" {_TITLES[reason]}', text=text),
            # Without a verified person only the request's own chat (``request_chat_route``).
            chat_route=self.chat_route(header, meta, person, agent_ids),
            administrator_message=StuckMessage(title=f"{subject} {_TITLES[reason]}", text=admin_text),
            notice_after=notice_after,
            log_detail=log_detail,
            undetermined=undetermined,
        )

    def findings(self, now: datetime) -> list[StuckFinding]:
        owners = self.owners()
        held = self.held_tasks(owners)
        agent_ids = {owner.owner_agent_id for owner in owners} | {str(self.agent.id)}
        found: dict[tuple[str, str], StuckFinding] = {}

        def add(task: HeldTask, reason: str, since: datetime, **extra: Any) -> None:
            root = self.root(held, task)
            key = (root.record.task_id, reason)
            known = found.get(key)
            # A decided finding for the request replaces an undetermined one.
            if known is None or (known.undetermined and not extra.get("undetermined", False)):
                found[key] = self._finding(
                    root.record.task, root.record.header, root.record.meta,
                    reason=reason, since=since, agent_ids=agent_ids,
                    agent_type=task.owner_named_agent_type, **extra,
                )

        live_owners = self._owners_gone(owners, held, now, add)
        self._handbacks(now, owners, held, agent_ids, found)
        waiting_requests = AccessRepository(self.agent.task_manager.storage_settings).list_requests(
            self.team_id, status=AccessRequestStatus.WAITING
        )
        self._waiting_for_access(now, held, add, waiting_requests)
        self._files_sent_before_upgrade(now, held, self.made_for(owners), agent_ids, found)
        outside = self._outside_records(waiting_requests)
        for owner in owners:
            if owner.owner_agent_id in live_owners:
                self._live_owner_waits(owner, held, now, add)
                self._waiting_on_nothing(owner, now, add, outside)
        self._found = frozenset(found)
        return list(found.values())

    def _owners_gone(self, owners: list[OwnerWork], held: dict[str, HeldTask], now: datetime, add: Any) -> set[str]:
        """Report the work of owners that are gone; return the live owners' ids."""
        live = set()
        # Forget decisions about owners whose saved work is gone (agent_liveness).
        retain_decisions(self.agent, LivenessPurpose.STUCK_TASK_NOTICE, [owner.owner_agent_id for owner in owners])
        for owner in owners:
            gone_since = self.owner_gone_since(owner, now)
            if gone_since is None:
                live.add(owner.owner_agent_id)
                continue
            for record in owner.snapshot.tasks:
                if not self._is_record_finished(owner.snapshot, record):
                    add(held[record.task_id], TASK_OWNER_GONE, gone_since)
        return live

    def _live_owner_waits(self, owner: OwnerWork, held: dict[str, HeldTask], now: datetime, add: Any) -> None:
        """Unanswered questions and work without progress on a live owner."""
        waiting = timedelta(seconds=self.settings.waiting_on_person_after_seconds)
        no_progress = timedelta(seconds=self.settings.no_progress_after_seconds)
        for pause in owner.snapshot.recoverable_pause_records.values():
            created = _utc(pause.created_at)
            if pause.status == PENDING_PAUSE and created and now - created >= waiting and pause.task_id in held:
                add(held[pause.task_id], TASK_WAITING_FOR_ANSWER, created)
        for record in owner.snapshot.tasks:
            if getattr(record, "awaiting_custody", False):
                since = _utc(getattr(record, "awaiting_custody_since", None)) or last_activity(record)
                if since and now - since >= no_progress and record.task_id in held:
                    add(held[record.task_id], TASK_NO_PROGRESS, since)
                continue
            last = last_activity(record)
            if record.state in EXECUTING_STATES and last and now - last >= no_progress:
                add(held[record.task_id], TASK_NO_PROGRESS, last)

    def _outside_records(self, waiting_requests: list[Any]) -> OutsideRecords:
        """The team stores that record waits outside saved work (``task_wait_reasons.OutsideRecords``)."""
        setup_runs = ToolSetupRunRepository(self.agent.task_manager.storage_settings)

        def _readable_setup_runs(task_id: str) -> list[Any]:
            try:
                return setup_runs.for_task(team_id=self.team_id, task_id=task_id)
            except UnreadableToolSetupRunError:
                return setup_runs.for_task_partitioned(team_id=self.team_id, task_id=task_id)[0]

        plans = self.agent.task_manager.plan_repository
        return OutsideRecords(
            waiting_access_task_ids=frozenset(request.task_id for request in waiting_requests if request.task_id),
            waiting_access_request_ids=frozenset(request.request_id for request in waiting_requests if request.request_id),
            # all_rows raises on a storage error: an unreadable store must not look empty.
            schedule_rows=self.agent.stores.schedule_store.all_rows,
            setup_runs_for_task=_readable_setup_runs,
            plan=lambda plan_id, scope: plans.get_plan(plan_id, owner_agent_id=scope),
        )

    def _waiting_on_nothing(self, owner: OwnerWork, now: datetime, add: Any, outside: OutsideRecords) -> None:
        """Idle tasks a live owner runs that nothing will continue (module docstring).

        ``since`` is now, so the incident's first sight starts the wait, which
        ``notice_after`` then requires to last. The finding names the request
        by the owner's own root walk (a plan step's plan root, a recovery
        task's original) and the agent type of the owner that runs the task.
        """
        threshold = timedelta(seconds=self.settings.no_progress_after_seconds)
        work = SavedWork.from_snapshot(owner.snapshot, owner_agent_id=owner.owner_agent_id, now=now)
        plan_scope = manager_durable_scope_id(
            team_id=self.team_id, named_agent_type=owner.owner_named_agent_type, fallback_agent_id=owner.owner_agent_id
        )
        for record in work.idle_tasks():
            stranded = self._stranded(owner, work, record, outside, plan_scope)
            if stranded is False:
                continue
            request = work.tasks.get(work.root_of(record.task_id), record)
            moved = last_moved(record)
            add(
                HeldTask(owner.owner_agent_id, owner.owner_named_agent_type, request),
                TASK_WAITING_ON_NOTHING,
                now,
                notice_after=threshold,
                shown_since=moved,
                log_detail=(
                    f"task_id={record.task_id} owner_agent_id={owner.owner_agent_id} "
                    f"owner_agent_type={owner.owner_named_agent_type or '-'} state={record.state.value} "
                    f"last_moved={moved.isoformat() if moved else '-'}"
                ),
                undetermined=stranded is None,
            )

    @staticmethod
    def _stranded(
        owner: OwnerWork, work: SavedWork, record: TaskSnapshotRecord, outside: OutsideRecords, plan_scope: str | None
    ) -> bool | None:
        """True when nothing explains the wait, False when something does, None when a record could not be read."""
        try:
            return wait_reason(work, record, outside, plan_scope=plan_scope) is None
        except UnreadableWaitRecord as unreadable:
            logger.warning(
                "Could not read whether a task waits on something; its stuck-task warning stays as it is "
                "for this pass. event=stuck_task_wait_reason_unreadable task_id=%s owner_agent_id=%s "
                "store=%s error_type=%s",
                record.task_id,
                owner.owner_agent_id,
                unreadable.store,
                type(unreadable.__cause__).__name__,
            )
            return None

    def _waiting_for_access(
        self, now: datetime, held: dict[str, HeldTask], add: Any, requests: list[Any]
    ) -> None:
        """Access requests still waiting (read once per pass and shared with ``task_waiting_on_nothing``)."""
        threshold = timedelta(seconds=self.settings.waiting_on_person_after_seconds)
        for request in requests:
            created = _utc(request.created_at_utc)
            if request.task_id in held and created and now - created >= threshold:
                add(held[request.task_id], TASK_WAITING_FOR_ACCESS, created)

    def _handbacks(
        self,
        now: datetime,
        owners: list[OwnerWork],
        held: dict[str, HeldTask],
        agent_ids: set[str],
        found: dict[tuple[str, str], StuckFinding],
    ) -> None:
        from storage.delegated_task_repository import (
            OPEN_DELEGATED_STATUSES,
            DelegatedTaskRepository,
        )

        threshold = timedelta(seconds=self.settings.handback_unclaimed_after_seconds)
        storage_settings = self.agent.task_manager.storage_settings
        repository = WorkerHandbackRepository(storage_settings)
        finished_in_saved_work = {
            record.task_id
            for owner in owners
            for record in owner.snapshot.tasks
            if self._is_record_finished(owner.snapshot, record)
        }
        delegated_repo: DelegatedTaskRepository | None = None
        for handback, updated in repository.list_redispatched(self.team_id, updated_before=now - threshold):
            task = handback.handed_back
            if task.task_id in held or task.task_id in finished_in_saved_work:
                continue  # an agent picked it up or it already finished
            if delegated_repo is None:
                delegated_repo = DelegatedTaskRepository(storage_settings)
            delegated_row = delegated_repo.get(self.team_id, task.task_id)
            if delegated_row is not None and delegated_row.status not in OPEN_DELEGATED_STATUSES:
                continue  # delegated task row is already closed
            key = (task.task_id, TASK_HANDBACK_UNCLAIMED)
            found.setdefault(
                key,
                self._finding(
                    task.task, task.header, task.meta,
                    reason=TASK_HANDBACK_UNCLAIMED, since=_utc(updated) or now,
                    agent_ids=agent_ids, agent_type=handback.worker_named_agent_type,
                ),
            )

    def _files_sent_before_upgrade(
        self,
        now: datetime,
        held: dict[str, HeldTask],
        made_for: dict[str, str],
        agent_ids: set[str],
        found: dict[tuple[str, str], StuckFinding],
    ) -> None:
        """One finding per request whose unfinished work holds files stored before the upgrade.

        The work of a request's plan steps and recovery tasks, and of their
        subtasks, counts as the request's, so the person gets one notice. A
        task's files are the ones sent with it and the ones the person sent
        while it ran, with guidance or with an answer, or that an escalation
        result brought: ``TaskAttachments.own`` reads them from the task's
        record as the file tools do, and ``_guidance_files`` adds the files of
        guidance accepted before 0.9.12. A file whose record points outside
        ``state/uploads`` (``UploadFolder``, the folder the file tools open)
        is one to send again.
        """
        files_by_request: dict[str, dict[str, str]] = {}  # request task id -> attachment id -> file name
        for task in held.values():
            try:
                sent = [*TaskAttachments.load(task.record, None).own, *_guidance_files(task.record.task)]
                old = [attachment for attachment in sent if not has_valid_blob_ref(attachment)]
            except Exception as exc:
                # The error's text may name a stored path, so only its type is logged.
                logger.warning(
                    "Could not check a task's files for files sent before the upgrade; skipped it. "
                    "event=stuck_task_upgrade_files_check_failed task_id=%s error_type=%s",
                    task.record.task_id,
                    type(exc).__name__,
                )
                continue
            if not old:
                continue
            request = self.request_of(held, made_for, task)
            if request is None:
                # No agent holds this task's request any more: the request
                # ended, and a stop may not have reached the task yet. The
                # person has nothing left to send files again for, so nothing
                # is reported (an open incident for the request closes silently).
                continue
            files = files_by_request.setdefault(request.record.task_id, {})
            for attachment in old:
                files.setdefault(attachment.attachment_id, attachment.filename)
        for request_id, files in files_by_request.items():
            request = held[request_id]
            found.setdefault(
                (request_id, TASK_FILES_SENT_BEFORE_UPGRADE),
                self._finding(
                    request.record.task, request.record.header, request.record.meta,
                    reason=TASK_FILES_SENT_BEFORE_UPGRADE, since=now, agent_ids=agent_ids,
                    agent_type=request.owner_named_agent_type, file_names=tuple(files.values()),
                ),
            )

    # -- recovery -----------------------------------------------------------------

    def recovery(self, incident: StuckWorkIncidentV1) -> Recovery | None:
        if incident.incident_key == TASK_FILES_SENT_BEFORE_UPGRADE:
            # Nothing is working again: the request ended or no longer holds such a file.
            return None
        owners = self.owners()
        held = self.held_tasks(owners)
        task = held.get(incident.subject_id)
        if incident.reason == TASK_WAITING_ON_NOTHING and (
            task is None or (incident.subject_id, TASK_OWNER_GONE) in self._found
        ):
            # Nothing moved, so nothing has cleared. Either the person stopped
            # it, as the notice told them to, and the stop already replied; or
            # the agent holding it stopped, so it is no longer checked here and
            # this pass's "stopped" notice speaks for the request.
            return None
        if task is None:
            # No saved owner remains. Do not infer a successful result from
            # disappearing custody; the task's history owns its final outcome.
            return Recovery(
                StuckMessage(
                    title="A task reported as stuck is no longer held",
                    text="No agent's saved work holds this task now. Check the task history for its final outcome.",
                ),
                None,
            )
        record = task.record
        agent_ids = {owner.owner_agent_id for owner in owners} | {str(self.agent.id)}
        subject, _ = _work_description(self.identity_of(record.meta))
        text = "The condition reported earlier has cleared. Check the task history for its latest progress."
        return Recovery(
            StuckMessage(
                title=f'The warning for your request "{self.label(record.task)}" has cleared',
                text=text,
            ),
            self.chat_route(record.header, record.meta, incident.person_id, agent_ids),
            StuckMessage(title=f"{subject} warning cleared", text=text),
        )


_TITLES = {
    TASK_OWNER_GONE: "stopped",
    TASK_HANDBACK_UNCLAIMED: "is waiting for an agent",
    TASK_WAITING_FOR_ACCESS: "is waiting for an access decision",
    TASK_WAITING_FOR_ANSWER: "is waiting for your answer",
    TASK_NO_PROGRESS: "has made no progress",
    TASK_FILES_SENT_BEFORE_UPGRADE: "needs files sent again",
    TASK_WAITING_ON_NOTHING: "will not continue on its own",
}


def _work_description(identity: VerifiedTaskToken | TaskContextV1 | None) -> tuple[str, str]:
    """Administrator labels follow verified identity, including work for no person."""
    if identity is None:
        return "A task", "a task"
    if identity.person_id is not None:
        return "A task", "a person's task"
    if identity.schedule_id is not None:
        return "System maintenance", "system maintenance"
    return "System work", "system work"


def _guidance_files(task: Any) -> list[UserTaskAttachment]:
    """The files on guidance this task accepted, from each acceptance's history entry.

    Before 0.9.12 a guidance's files were kept only in the whole
    ``TaskSteering`` its acceptance entry stores (``GUIDANCE_STEERING_KEY``);
    0.9.12 and later also write a files entry that ``TaskAttachments.own``
    reads, so a file can be found twice (the caller counts each id once).
    Only entries this task's runtime wrote count: copies of a worker's
    entries (``SUBTASK_EVENT``) keep details another process wrote.
    Unreadable records are logged with the task id and skipped.
    """

    found: list[UserTaskAttachment] = []
    for entry in list(getattr(task, "execution_history", None) or []):
        details = getattr(entry, "details", None) or {}
        if entry.entry_type != TaskHistoryType.TASK_EVENT or details.get("event") != GUIDANCE_ACCEPTED_EVENT:
            continue
        steering = details.get(GUIDANCE_STEERING_KEY)
        values = steering.get("attachments") if isinstance(steering, dict) else None
        for value in values or []:
            try:
                found.append(UserTaskAttachment.model_validate(value))
            except ValidationError:
                logger.warning(
                    "A file record on accepted guidance was unreadable and was skipped. "
                    "event=stuck_task_guidance_file_unreadable task_id=%s",
                    getattr(task, "task_id", None),
                )
    return found


def _shown_name(filename: str) -> str:
    """The file name as one line of bounded length (names are the person's text)."""

    single_line = " ".join(str(filename or "").split())
    if len(single_line) > _MAX_SHOWN_NAME_CHARS:
        return single_line[: _MAX_SHOWN_NAME_CHARS - 1] + "…"
    return single_line or "unnamed file"


def _shown_files(file_names: tuple[str, ...]) -> str:
    shown = ", ".join(_shown_name(name) for name in file_names[:_SHOWN_FILES])
    more = len(file_names) - _SHOWN_FILES
    return f"{shown} and {more} more" if more > 0 else shown


def _texts(
    reason: str, when: str, agent_type: str | None, work: str, task_id: str, file_names: tuple[str, ...] = ()
) -> tuple[str, str, bool]:
    """(person text, administrator text, whether administrators are told)."""
    kind = agent_type or "agent"
    if reason == TASK_FILES_SENT_BEFORE_UPGRADE:
        count = len(file_names)
        return (
            f"It uses files you sent before the team was upgraded ({_shown_files(file_names)}). "
            "The team can no longer open them with its tools. If the request still needs them, "
            "send them again in this chat.",
            f"Unfinished work ({work}) uses {count} file{'s' if count != 1 else ''} sent before the "
            "upgrade through a chat app the adapter host runs. The team can no longer open them "
            "with its tools; they need to be sent again.",
            False,
        )
    if reason == TASK_OWNER_GONE:
        return (
            f"The agent working on it stopped responding {when}. The team lead starts "
            "another agent to take the work over. If it does not continue, ask your "
            "assistant about it; an administrator can check the runtime log.",
            f"The {kind} working on {work} stopped responding {when} and no agent "
            "has taken the work over. Check the runtime log if the work does not resume.",
            True,
        )
    if reason == TASK_HANDBACK_UNCLAIMED:
        return (
            f"It was handed to another agent after its first one stopped, but no agent "
            f"has picked it up since {when}. An administrator has been told.",
            f"A task handed back by a stopped {kind} has not been picked up since {when}. "
            "Check that an agent of that type can start, and the runtime log.",
            True,
        )
    if reason == TASK_WAITING_FOR_ACCESS:
        return (
            f"It has been waiting since {when} for someone to decide an access request "
            "in the Inbox (Settings > Inbox). It continues as soon as it is decided.",
            f"A task has been waiting since {when} for an access decision in the Inbox.",
            True,
        )
    if reason == TASK_WAITING_ON_NOTHING:
        return (
            f"It has not moved since {when}, and it is not waiting for anything that could still "
            "continue it (an answer, an approval, a setup step or another agent's work). Stop it "
            f"with /stop task {task_id} or in Settings > Tasks, then send your request again.",
            f"A task held by {kind} has not moved since {when} and is not waiting for anything that "
            f"could continue it, so it will not continue on its own. Check the runtime log for task {task_id}.",
            False,
        )
    if reason == TASK_WAITING_FOR_ANSWER:
        return (
            f"It asked you a question {when} and is paused until you answer it in this "
            "chat.",
            f"A task has been waiting since {when} for its requester's answer.",
            False,
        )
    return (
        f"It has shown no progress since {when}; it may be stuck on a slow tool or "
        "service. You can stop it in Settings > Tasks, or ask your assistant about it.",
        f"A task has shown no progress since {when}.",
        False,
    )


async def report_stuck_tasks(agent: Any, *, now: datetime | None = None) -> None:
    """One pass: report stuck tasks and the ones that moved again."""
    if not getattr(agent, "is_team_lead", False) or not agent.team_id:
        return
    try:
        settings = stuck_task_settings(agent)
        if not settings.enabled:
            return
        # Keep open incidents untouched while the observer catches up. Treating
        # deferred checks as absent findings would falsely announce recovery.
        if heartbeat_checks_deferred(agent):
            return
        await report_stuck_work(
            agent,
            StuckTasks(agent, settings),
            notice_after=timedelta(0),  # each condition has its own threshold
            now=now or datetime.now(timezone.utc),
        )
    except Exception:
        agent.logger.exception(
            "Could not check for stuck tasks; retrying on the next pass. "
            "event=stuck_task_scan_failed team_id=%s",
            agent.team_id,
        )
