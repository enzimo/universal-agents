"""End a departed person's work and bring the team's records in line with their standing.

When an administrator disables or removes a person, the gateway changes its
own records, copies the person's standing to the access store
(``access_control.people_directory``) and asks ``team_services`` to settle their
work (``people.set_standing``, Step 8 A5). The runtime then acts on the standing
it reads from that copy (``settle_person_with_deps``), under a cross-process
per-person DB lease (``PersonDepartureRepository.person_departure_lock``), so a
late or repeated command never acts on an old standing, concurrent commands and
upkeep sweeps never race, and doing it twice changes nothing more:

- **Disabled** (reversible): their running and queued task trees are stopped
  first (persisting restart barriers, withdrawing queued work, and delivering
  signed ``task.stop`` to claimed holders); their open personal objectives are
  stopped under ``ObjectiveRepository.objective_lifecycle_lock`` (kept, paused,
  no further runs); their schedules are deleted, their own and their per-person
  system schedules (``scope`` ``PERSON`` in ``custom_messages.system_schedules``);
  their team data (blobs and dead-letter copies) are cleaned up. Their memory,
  conversations, files, grants, linked accounts and pending after-action reports
  are kept.
- **Removed**: all of the above, and their task records (after-action report
  reviews included), objectives (locked via ``objective_lifecycle_lock``) and
  memory-review jobs are deleted, their OpenShell sandbox is deleted (reporting
  missing OpenShell env or CLI loudly when OpenShell mode is active), their
  workspace folder moves atomically out of ``workspaces/`` without copying when
  not already moved by the gateway, and their personal memory, own knowledge
  pages and conversations move to the holding table
  (``storage.person_departure_repository``) until they are restored or the hold
  expires.
- **Active again** (enabled, added back, restored): when the gateway restored
  the person's held data, their held folder (if still held), memory and
  conversations move back.

The runtime's own team schedules (maintenance, the core-facts memory audit,
the heartbeat launcher and every other system schedule that is not someone's
own) never leave with a person: they move to another active administrator
(``access_control.people.team_work_owner``) under a trusted-runtime permit
(``custom_agents.schedule_management``), and administrators get an Inbox notice.

Single-owner safety net (Step 8 C05): ``team_services`` owns the mutating
startup and periodic ``settle_departed_people_with_deps`` /
``purge_expired_holds_with_deps`` sweep under its ``SingleInstanceLock`` and
records each sweep's summary in ``person_departure_sweeps``; the lead's startup
and stale-schedule maintenance read that stored summary read-only instead of
running a second concurrent sweep.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import shutil
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Optional

from access_control.held_person_folders import (
    hold_folder,
    purge_folder,
    purge_held_artifact_files,
    restore_folder,
)
from access_control.people import PERSON_ROLE_ADMIN, is_administrator, team_work_owner
from access_control.people_directory import PeopleDirectory, PersonNow
from access_control.safe_open import UnsafePath
from custom_agents.access_runtime import send_runtime_notice_once
from custom_agents.agent_requests import AgentUnreachable, process_host
from custom_agents.control_runtime import stop_task_execution
from custom_agents.heartbeat_store import HeartbeatStore, is_heartbeat_launcher
from custom_agents.manager_control_runtime import (
    CommandPerson,
    _apply_objective_control,
    _runtime_work_roots,
    _send_durable_response,
    verified_command_person,
)
from custom_agents.schedule_management import (
    ScheduleMutationAuthorityMode,
    ScheduleMutationOperation,
    build_schedule_mutation_permit,
    effective_system_schedule_kind,
    is_system_managed_schedule,
)
from custom_agents.schedule_store import ScheduleStore, owner_canonical_user_id_for_schedule
from custom_agents.task_context_runtime import people_directory
from custom_messages.contracts.access_v2 import AccessNoticeKind, PersonStanding
from custom_messages.contracts.control_v1 import (
    ManagerRuntimeWorkCommand,
    MovedTeamScheduleV1,
    PersonStandingCommandV1,
    PersonWorkOutcomeV1,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.enums import MessageMetaType, ObjectiveStatus
from custom_messages.system_schedules import is_person_system_schedule
from custom_tools.openshell_sandboxes import (
    ENV_SANDBOX_NAME,
    OpenShellSandboxError,
    delete_person_sandbox,
)
from id_generation import new_id
from runtime_settings.instance_layout import InstanceLayout
from storage.config import StorageSettings
from storage.objective_repository import ObjectiveRepository
from storage.person_departure_repository import (
    DepartureSweepRecord,
    PersonDepartureLockTimeout,
    PersonDepartureRepository,
)

logger = logging.getLogger(__name__)

# Objectives in these states still plan more work; departure stops them.
_RUNNING_OBJECTIVE_STATES = frozenset(
    {ObjectiveStatus.PROPOSED, ObjectiveStatus.ACTIVE, ObjectiveStatus.BLOCKED}
)
# The person and chat fields of a schedule's gateway context. A moved team
# schedule keeps none of the departed person's: the gateway's next refresh
# fills them in for the new owner (routing_v1.PERSON_GATEWAY_FIELDS).
_DEPARTED_ROUTE_FIELDS = ("task_context", "delivery_ref")
_STANDING_WORDS = {
    PersonStanding.DISABLED: "was disabled",
    PersonStanding.REMOVED: "was removed from the team",
}
TEAM_SCHEDULES_MOVED_NOTICE_PREFIX = "team_schedules_moved"
SECURITY_LAYER_MODE_ENV = "SECURITY_LAYER_MODE"
OPENSHELL_MODE = "openshell"
OPENSHELL_BIN_ENV = "OPENSHELL_BIN"


@lru_cache(maxsize=4)
def _departures(storage: StorageSettings) -> PersonDepartureRepository:
    return PersonDepartureRepository(storage)


def departure_store(agent: Any) -> PersonDepartureRepository:
    return _departures(agent.task_manager.storage_settings)


@dataclass(frozen=True)
class DepartureDependencies:
    """Explicit stores, layout, and runtime hooks for settling departed people cleanly."""

    team_id: str
    actor_principal_id: str
    people: PeopleDirectory
    departures: PersonDepartureRepository
    schedule_store: ScheduleStore
    heartbeat_store: HeartbeatStore
    layout: Optional[InstanceLayout]
    security_layer_mode: str
    stop_person_tasks: Callable[[str, str, str], Awaitable[tuple[int, list[str]]]]
    stop_person_objectives: Callable[[str, str, str], Awaitable[tuple[int, list[str]]]]
    delete_person_team_data: Callable[[str, Optional[str]], Awaitable[list[str]]]
    send_notice_once: Callable[..., Any]
    objective_repository: Optional[ObjectiveRepository] = None
    run_delete_records: Optional[Callable[[Callable[[str], dict[str, int]], str], dict[str, int]]] = None
    env: Optional[Mapping[str, str]] = None
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)


def _agent_dependencies(agent: Any, *, schedule_store: Any = None) -> DepartureDependencies:
    """Build ``DepartureDependencies`` backed by a legacy manager ``agent`` object."""

    from custom_tools.workspace_scope import current_instance_layout

    storage = agent.task_manager.storage_settings
    store = departure_store(agent)
    hb_store = HeartbeatStore(storage_settings=storage, logger_=logger)
    obj_repo = getattr(getattr(agent, "task_manager", None), "objective_repository", None)
    ops_runtime = getattr(getattr(agent, "task_manager", None), "operations_runtime", None)
    run_delete = (
        ops_runtime.run_sync
        if ops_runtime is not None and callable(getattr(ops_runtime, "run_sync", None))
        else None
    )
    resolved_schedule_store: Any = (
        schedule_store
        if schedule_store is not None
        else (
            agent._ensure_schedule_store()
            if callable(getattr(agent, "_ensure_schedule_store", None))
            else getattr(agent, "_schedule_store", None)
        )
    )

    async def _stop_tasks(person_id: str, reason: str, run_id: str) -> tuple[int, list[str]]:
        tmp = PersonWorkOutcomeV1()
        await _stop_task_trees(agent, person_id, tmp, reason=reason, command_id=run_id)
        return tmp.tasks_stopped, list(tmp.problems)

    async def _stop_objs(person_id: str, reason: str, run_id: str) -> tuple[int, list[str]]:
        tmp = PersonWorkOutcomeV1()
        await _stop_objectives(agent, person_id, tmp, reason=reason, command_id=run_id)
        return tmp.objectives_stopped, list(tmp.problems)

    async def _delete_team_data(person_id: str, command_id: Optional[str]) -> list[str]:
        tmp = PersonWorkOutcomeV1()
        await _delete_person_team_data(agent, person_id, tmp, command_id=command_id)
        return list(tmp.problems)

    def _notice(
        *,
        notice_id: str,
        kind: AccessNoticeKind,
        title: str,
        summary: str,
        person_id: Optional[str] = None,
        roles: tuple[str, ...] = (),
    ) -> Any:
        return send_runtime_notice_once(
            agent,
            notice_id=notice_id,
            kind=kind,
            title=title,
            summary=summary,
            person_id=person_id,
            roles=roles,
        )

    return DepartureDependencies(
        team_id=str(agent.team_id),
        actor_principal_id=str(getattr(agent, "id", "manager")),
        people=people_directory(agent),
        departures=store,
        schedule_store=resolved_schedule_store,
        heartbeat_store=hb_store,
        layout=current_instance_layout(agent),
        security_layer_mode=str(os.environ.get(SECURITY_LAYER_MODE_ENV) or "").strip().lower(),
        stop_person_tasks=_stop_tasks,
        stop_person_objectives=_stop_objs,
        delete_person_team_data=_delete_team_data,
        send_notice_once=_notice,
        objective_repository=obj_repo,
        run_delete_records=run_delete,
        env=None,
    )


# -- legacy manager command wrapper (removed with .operational in Step 8 CP6) --------


def _sender_refusal(agent: Any, command: PersonStandingCommandV1, msg_meta: MessageMeta) -> str | None:
    """Why this command is not from the gateway for an active administrator, or None."""

    if not getattr(agent, "is_team_lead", False):
        return "manager_required"
    person, refusal = verified_command_person(agent, msg_meta)
    if person is None:
        return refusal
    if not is_administrator(person.roles):
        return "administrator_required"
    return None


async def handle_person_standing_command(
    agent: Any,
    *,
    command: PersonStandingCommandV1,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
) -> None:
    """Handle the legacy manager command wrapper until gateway switches to ``people.set_standing``."""

    if command.command_type == MessageMetaType.RESPONSE:
        return
    response = command.model_copy(deep=True)
    response.command_type = MessageMetaType.RESPONSE
    refusal = _sender_refusal(agent, command, msg_meta)
    if refusal:
        logger.warning(
            "Refused a person standing command that is not from the gateway for an administrator. "
            "event=person_standing_command_refused command_id=%s person_id=%s reason=%s",
            command.command_id,
            command.person_id,
            refusal,
        )
        response.success = False
        response.message = refusal
    else:
        outcome = await settle_person(agent, command.person_id, command_id=command.command_id)
        if outcome.standing is not command.standing:
            logger.warning(
                "The gateway's people copy and its command disagree about a person; the manager acted on the "
                "copy. event=person_standing_mismatch command_id=%s person_id=%s command_standing=%s copy_standing=%s",
                command.command_id,
                command.person_id,
                command.standing.value,
                outcome.standing.value if outcome.standing else None,
            )
        response.success = not outcome.problems
        response.outcome = outcome
        response.message = "settled" if response.success else "settled_with_problems"
    await _send_durable_response(agent, content=response, incoming_header=msg_header, incoming_meta=msg_meta)


# -- one person (shared engine) --------------------------------------------------------


async def settle_person_with_deps(
    deps: DepartureDependencies,
    person_id: str,
    *,
    command_id: str | None = None,
) -> PersonWorkOutcomeV1:
    """Bring the team's records in line with the person's current standing under a per-person DB lease."""

    try:
        lease = await asyncio.to_thread(
            deps.departures.acquire_person_departure_lease,
            deps.team_id,
            person_id,
        )
    except PersonDepartureLockTimeout as exc:
        logger.warning(
            "Timed out waiting for per-person departure lease. "
            "event=person_departure_lease_timeout team=%s person_id=%s error=%s",
            deps.team_id,
            person_id,
            exc,
        )
        person_now = await asyncio.to_thread(deps.people.person, person_id)
        outcome = PersonWorkOutcomeV1(standing=person_now.standing)
        outcome.problems.append(
            f"Could not settle {person_id} because another departure cleanup is already in progress."
        )
        return outcome

    try:
        return await _settle_person_leased(deps, person_id, command_id=command_id)
    finally:
        await asyncio.to_thread(deps.departures.release_person_departure_lease, lease)


async def _settle_person_leased(
    deps: DepartureDependencies,
    person_id: str,
    *,
    command_id: str | None = None,
) -> PersonWorkOutcomeV1:
    person = await asyncio.to_thread(deps.people.person, person_id)
    outcome = PersonWorkOutcomeV1(standing=person.standing)
    if person.standing is PersonStanding.ACTIVE:
        await _restore_held_records_with_deps(deps, person_id, outcome)
        return outcome
    if person.standing not in _STANDING_WORDS:
        return outcome

    reason = f"The person this work was for {_STANDING_WORDS[person.standing]}."
    run_id = command_id or f"person_departure:{person_id}"

    # C01: Stop running and queued tasks BEFORE deleting team data / custody rows.
    stopped_tasks, task_problems = await deps.stop_person_tasks(person_id, reason, run_id)
    outcome.tasks_stopped += stopped_tasks
    outcome.problems.extend(task_problems)

    stopped_objectives, objective_problems = await deps.stop_person_objectives(person_id, reason, run_id)
    outcome.objectives_stopped += stopped_objectives
    outcome.problems.extend(objective_problems)

    await asyncio.to_thread(_clear_schedules_with_deps, deps, person_id, outcome)

    data_problems = await deps.delete_person_team_data(person_id, command_id)
    outcome.problems.extend(data_problems)

    if person.standing is PersonStanding.REMOVED:
        await asyncio.to_thread(_forget_records_with_deps, deps, person_id, outcome)

    logger.info(
        "Brought a departed person's work in line with their standing. event=person_departure_settled "
        "person_id=%s standing=%s tasks_stopped=%d objectives_stopped=%d schedules_deleted=%d "
        "team_schedules_moved=%d task_records_deleted=%d objectives_deleted=%d memory_review_jobs_deleted=%d "
        "held_records=%d problems=%d",
        person_id,
        person.standing.value,
        outcome.tasks_stopped,
        outcome.objectives_stopped,
        outcome.schedules_deleted,
        len(outcome.team_schedules_moved),
        outcome.task_records_deleted,
        outcome.objectives_deleted,
        outcome.memory_review_jobs_deleted,
        outcome.held_record_count,
        len(outcome.problems),
    )
    return outcome


async def settle_person(agent: Any, person_id: str, *, command_id: str | None = None) -> PersonWorkOutcomeV1:
    """Bring the manager's records in line with the person's current standing. Idempotent."""

    return await settle_person_with_deps(_agent_dependencies(agent), person_id, command_id=command_id)


async def _delete_person_team_data(
    agent: Any,
    person_id: str,
    outcome: PersonWorkOutcomeV1,
    *,
    command_id: str | None = None,
) -> None:
    """Ask team services to delete the departed person's blobs and dead-letter raw copies (``team.delete_person_data``)."""

    host = process_host()
    if host is None or not hasattr(host, "delete_person_data"):
        return
    host_team = getattr(host, "team", None)
    if host_team is not None and str(host_team) != str(agent.team_id):
        return
    person_ref = await asyncio.to_thread(people_directory(agent).person_ref, person_id)
    if not person_ref:
        return
    try:
        reply = await host.delete_person_data(person_ref)
    except AgentUnreachable as exc:
        logger.info(
            "Deferred departed-person team data deletion because the lead host is not ready yet; "
            "team services upkeep will retry. event=person_departure_team_data_deferred "
            "person_id=%s reason=%s",
            person_id,
            exc,
        )
        if command_id is not None or not exc.clears:
            outcome.problems.append(
                f"Their temporary blob storage and set-aside message copies could not be cleared yet ({exc})."
            )
        return
    except Exception as exc:  # noqa: BLE001 - reported; team_services upkeep retries
        logger.warning(
            "Could not ask team services to delete a departed person's team data. "
            "event=person_departure_team_data_failed person_id=%s error=%s",
            person_id,
            exc,
        )
        outcome.problems.append(
            "Their temporary blob storage and set-aside message copies could not be cleared yet."
        )
        return
    reply_outcome = reply.get("outcome") if isinstance(reply, dict) else None
    if reply_outcome == "retry_later":
        logger.info(
            "Departed-person dead-letter scan is continuing in the background on team services. "
            "event=person_departure_team_data_continuing person_id=%s owners_removed=%s blobs_deleted=%s "
            "blobs_kept=%s dlq_copies_deleted=%s dlq_copies_kept=%s",
            person_id,
            reply.get("owners_removed", 0),
            reply.get("blobs_deleted", 0),
            reply.get("blobs_kept", 0),
            reply.get("dlq_copies_deleted", 0),
            reply.get("dlq_copies_kept", 0),
        )
        return
    if reply_outcome != "ok":
        message = (
            str(reply.get("message") or reply_outcome or "unknown error")
            if isinstance(reply, dict)
            else "invalid reply"
        )
        logger.warning(
            "Team services refused or failed departed-person team data deletion. "
            "event=person_departure_team_data_refused person_id=%s message=%s",
            person_id,
            message,
        )
        outcome.problems.append(
            f"Their temporary blob storage and set-aside message copies could not be cleared ({message})."
        )


async def _stop_task_trees(
    agent: Any, person_id: str, outcome: PersonWorkOutcomeV1, *, reason: str, command_id: str
) -> None:
    for root in await _runtime_work_roots(agent, person_id):
        try:
            result = await stop_task_execution(
                agent,
                task_info=root,
                reason=reason,
                cascade_to_subtasks=True,
                canonical_user_id=person_id,
                command_id=command_id,
                send_response=False,
            )
        except Exception:  # noqa: BLE001 - reported; the other trees still stop
            logger.exception(
                "Could not stop a departed person's task. event=person_departure_task_stop_failed person_id=%s "
                "root_task_id=%s",
                person_id,
                root.task.task_id,
            )
            outcome.problems.append(f"Task {root.task.task_id} could not be stopped.")
            continue
        outcome.tasks_stopped += 1
        if not result.get("durable_cancellation_recorded"):
            outcome.problems.append(f"Task {root.task.task_id} stopped, but its restart barrier was not saved.")


async def _stop_objectives(
    agent: Any, person_id: str, outcome: PersonWorkOutcomeV1, *, reason: str, command_id: str
) -> None:
    """Stop the person's running objectives through the objective controls, for the owner."""

    objectives = await agent.task_manager.operations_runtime.run(
        agent.task_manager.list_user_owned_objectives,
        owner_canonical_user_id=person_id,
        team_id=agent.team_id,
        limit=1000,
        include_closed=False,
    )
    owner = CommandPerson(canonical_user_id=person_id, team_id=str(agent.team_id), roles=())
    for objective in objectives:
        if objective.status not in _RUNNING_OBJECTIVE_STATES:
            continue
        command = ManagerRuntimeWorkCommand(
            command_id=f"{command_id}:{objective.objective_id}"[:200],
            action="stop_objective",
            scope="objective",
            target_objective_id=objective.objective_id,
            reason=reason,
        )
        response = command.model_copy(deep=True)
        await _apply_objective_control(
            agent, command=command, response=response, summary_override=reason, person=owner
        )
        if response.success:
            outcome.objectives_stopped += 1
        else:
            outcome.problems.append(
                f"Objective {objective.objective_id} could not be fully stopped ({response.message})."
            )


# -- schedules ---------------------------------------------------------------------------


@dataclass
class _ScheduleMoves:
    new_owner: str | None
    moved: list[MovedTeamScheduleV1] = field(default_factory=list)


def _people_rows(people: dict[str, PersonNow]) -> Iterable[tuple[str, bool, tuple[str, ...]]]:
    return ((person_id, person.active, person.roles) for person_id, person in people.items())


def _clear_schedules_with_deps(
    deps: DepartureDependencies,
    person_id: str,
    outcome: PersonWorkOutcomeV1,
) -> None:
    """Delete the person's own schedules and move the team's to another administrator."""

    store = deps.schedule_store
    people = deps.people.people()
    moves = _ScheduleMoves(new_owner=team_work_owner(_people_rows(people), preferred=None))
    for row in store.all_rows():
        schedule = store.get_scheduled_message(str(row.get("schedule_id") or ""))
        if schedule is None or owner_canonical_user_id_for_schedule(schedule) != person_id:
            continue
        if _is_team_schedule(schedule):
            _move_team_schedule_with_deps(deps, schedule, person_id, moves, outcome)
        else:
            _delete_schedule_with_deps(deps, schedule, person_id, outcome)
    outcome.team_schedules_moved.extend(moves.moved)
    if moves.moved:
        _tell_administrators_about_moves_with_deps(deps, person_id, moves)


def _clear_schedules(agent: Any, person_id: str, outcome: PersonWorkOutcomeV1) -> None:
    """Legacy agent wrapper kept for direct unit tests until Step 8 CP6."""

    _clear_schedules_with_deps(_agent_dependencies(agent), person_id, outcome)


def _is_team_schedule(schedule: Any) -> bool:
    """A system schedule that is not one person's own work (module docstring)."""

    return is_system_managed_schedule(schedule) and not is_person_system_schedule(schedule)


def _delete_schedule_with_deps(
    deps: DepartureDependencies,
    schedule: Any,
    person_id: str,
    outcome: PersonWorkOutcomeV1,
) -> None:
    permit = build_schedule_mutation_permit(
        schedule=schedule,
        operation=ScheduleMutationOperation.DELETE,
        authority_mode=ScheduleMutationAuthorityMode.TRUSTED_RUNTIME,
        actor_principal_id=deps.actor_principal_id,
        owner_canonical_user_id=person_id,
        team_id=deps.team_id,
    )
    try:
        removed = deps.schedule_store.remove(schedule.schedule_id, system_mutation_permit=permit)
    except Exception:  # noqa: BLE001 - reported; the other schedules are still handled
        logger.exception(
            "Could not delete a departed person's schedule. event=person_departure_schedule_delete_failed "
            "person_id=%s schedule_id=%s",
            person_id,
            schedule.schedule_id,
        )
        removed = False
    if removed:
        outcome.schedules_deleted += 1
    else:
        outcome.problems.append(f"Schedule {schedule.schedule_id} could not be deleted.")


def _move_team_schedule_with_deps(
    deps: DepartureDependencies,
    schedule: Any,
    person_id: str,
    moves: _ScheduleMoves,
    outcome: PersonWorkOutcomeV1,
) -> None:
    if moves.new_owner is None:
        logger.error(
            "No active administrator can take over a team schedule, so it stays with its departed owner and "
            "does not run. event=team_schedule_owner_unavailable person_id=%s schedule_id=%s",
            person_id,
            schedule.schedule_id,
        )
        outcome.problems.append(
            f"Team schedule {schedule.schedule_id} has no active administrator to take it over; it does not run."
        )
        return
    if not _hand_over_heartbeat_items_with_deps(deps, schedule, person_id, outcome):
        return
    candidate = schedule.model_copy(deep=True)
    context = candidate.payload_meta.gateway_context
    context.canonical_user_id = moves.new_owner
    for name in _DEPARTED_ROUTE_FIELDS:
        setattr(context, name, None)
    candidate.payload_meta.conversation_id = new_id("conversation_id")
    candidate.payload_meta.followup_to_task_id = None
    permit = build_schedule_mutation_permit(
        schedule=schedule,
        operation=ScheduleMutationOperation.UPDATE,
        authority_mode=ScheduleMutationAuthorityMode.TRUSTED_RUNTIME,
        actor_principal_id=deps.actor_principal_id,
        owner_canonical_user_id=person_id,
        team_id=deps.team_id,
        candidate=candidate,
    )
    try:
        deps.schedule_store.update(candidate, base=schedule, system_mutation_permit=permit)
    except Exception:  # noqa: BLE001 - reported; it keeps its old owner and does not run
        logger.exception(
            "Could not move a team schedule to another administrator. event=team_schedule_move_failed "
            "person_id=%s schedule_id=%s new_owner=%s",
            person_id,
            schedule.schedule_id,
            moves.new_owner,
        )
        outcome.problems.append(f"Team schedule {schedule.schedule_id} could not be moved to another administrator.")
        return
    logger.info(
        "Moved a team schedule from a departed person to another administrator. event=team_schedule_moved "
        "schedule_id=%s kind=%s from_person=%s to_person=%s conversation_id=%s",
        schedule.schedule_id,
        effective_system_schedule_kind(schedule),
        person_id,
        moves.new_owner,
        candidate.payload_meta.conversation_id,
    )
    moves.moved.append(
        MovedTeamScheduleV1(
            schedule_id=schedule.schedule_id,
            schedule_name=str(schedule.schedule_name or ""),
            new_owner_person_id=moves.new_owner,
        )
    )


def _move_team_schedule(
    agent: Any,
    store: Any,
    schedule: Any,
    person_id: str,
    moves: _ScheduleMoves,
    outcome: PersonWorkOutcomeV1,
) -> None:
    """Legacy agent wrapper kept for direct unit tests until Step 8 CP6."""

    _move_team_schedule_with_deps(_agent_dependencies(agent, schedule_store=store), schedule, person_id, moves, outcome)


def _hand_over_heartbeat_items_with_deps(
    deps: DepartureDependencies,
    launcher: Any,
    person_id: str,
    outcome: PersonWorkOutcomeV1,
) -> bool:
    """Prepare fresh item conversations before changing the launcher owner; False stops the move."""

    if not is_heartbeat_launcher(launcher):
        return True
    source_id = launcher.payload_meta.gateway_context.heartbeat_source_id
    try:
        changed = deps.heartbeat_store.start_new_source_conversations(source_id)
    except Exception:  # noqa: BLE001 - reported; the launcher keeps its inactive owner for retry
        logger.exception(
            "Could not give a departing heartbeat launcher's items new conversations; its owner was not changed "
            "and its runs stay stopped until a retry succeeds. event=heartbeat_items_handover_failed "
            "person_id=%s schedule_id=%s source_id=%s",
            person_id,
            launcher.schedule_id,
            source_id,
        )
        outcome.problems.append(
            f"The heartbeat items of {launcher.schedule_id} could not get new conversations, so its owner was not changed."
        )
        return False
    logger.info(
        "Gave a departing heartbeat launcher's items new conversations before changing its owner. "
        "event=heartbeat_items_handed_over "
        "person_id=%s schedule_id=%s source_id=%s items=%d",
        person_id,
        launcher.schedule_id,
        source_id,
        changed,
    )
    return True


def _tell_administrators_about_moves_with_deps(
    deps: DepartureDependencies,
    person_id: str,
    moves: _ScheduleMoves,
) -> None:
    lines = "\n".join(f"- {item.schedule_name or item.schedule_id} ({item.schedule_id})" for item in moves.moved)
    content = f"{person_id}:{moves.new_owner}:" + ",".join(sorted(item.schedule_id for item in moves.moved))
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:32]
    deps.send_notice_once(
        notice_id=f"{TEAM_SCHEDULES_MOVED_NOTICE_PREFIX}:{digest}",
        kind=AccessNoticeKind.SCHEDULES_TO_REVIEW,
        roles=(PERSON_ROLE_ADMIN,),
        title=f"{len(moves.moved)} team schedule(s) now belong to {moves.new_owner}",
        summary=(
            f"{person_id} can no longer use the team, so the runtime's own schedules they owned now run for "
            f"{moves.new_owner}, an active administrator:\n{lines}\n\n"
            "Their findings and escalations now reach that person, and they continue in new conversations, so "
            f"the earlier conversation history stays with {person_id}. Nothing else changed."
        ),
    )


# -- records ------------------------------------------------------------------------------


def _forget_records_with_deps(
    deps: DepartureDependencies,
    person_id: str,
    outcome: PersonWorkOutcomeV1,
) -> None:
    """Removal: delete task records, objectives, memory-review jobs and sandbox; hold memory, conversations, and folder."""

    store = deps.departures
    objective_ids = store.list_objective_ids_for_person(person_id)
    with contextlib.ExitStack() as stack:
        lock_fn = (
            getattr(deps.objective_repository, "objective_lifecycle_lock", None)
            if deps.objective_repository is not None
            else None
        )
        if callable(lock_fn):
            for objective_id in sorted(objective_ids):
                stack.enter_context(lock_fn(deps.team_id, objective_id))
        if deps.run_delete_records is not None:
            deleted = deps.run_delete_records(store.delete_person_records, person_id)
        else:
            deleted = store.delete_person_records(person_id)

    outcome.task_records_deleted += deleted.get("completed_tasks", 0)
    outcome.objectives_deleted += deleted.get("objectives", 0)
    outcome.memory_review_jobs_deleted += store.delete_memory_review_jobs(person_id)
    _delete_sandbox_with_deps(
        person_id,
        outcome,
        security_layer_mode=deps.security_layer_mode,
        env=deps.env,
    )
    _hold_records_with_deps(deps, person_id, outcome)


def _hold_records_with_deps(
    deps: DepartureDependencies,
    person_id: str,
    outcome: PersonWorkOutcomeV1,
) -> None:
    """Hold the person's memory, conversations, and workspace folder under the gateway's hold record."""

    store = deps.departures
    team_id = deps.team_id
    hold = store.hold_of(team_id, person_id)
    if hold is None or hold.restored_at is not None:
        logger.warning(
            "A removed person has no hold record, so their memory and conversations stay in place until "
            "an administrator runs /user remove again. event=person_departure_hold_missing person_id=%s",
            person_id,
        )
        outcome.problems.append("Their memory and conversations were not held: the gateway's hold record is missing.")
        return
    if hold.purged_at is None and deps.layout is not None:
        # Move out of workspaces/ atomically without copying if not already moved by the gateway.
        try:
            hold_folder(deps.layout, person_id)
        except UnsafePath as exc:
            logger.error(
                "Could not move a removed person's folder to the holding area; it stays in place. "
                "event=person_folder_hold_failed person_id=%s reason=%s error=%s",
                person_id,
                exc.reason,
                exc,
            )
            outcome.problems.append(
                f"Their folder could not be moved to the holding area ({exc}); it stays in place."
            )
    held = store.hold_person_records(team_id, person_id, at=deps.clock())
    if hold.purged_at is not None:
        _delete_late_rows_with_deps(deps, person_id)
        return
    outcome.held_record_count += held


def _delete_late_rows_with_deps(deps: DepartureDependencies, person_id: str) -> None:
    """Delete rows held after the hold was purged, with the conversation artifact files they name."""

    if deps.layout is None:
        logger.warning(
            "Rows of a removed person held after their purge were kept because this runtime has no instance "
            "folder layout. event=person_hold_purge_skipped reason=no_instance_layout person_id=%s",
            person_id,
        )
        return
    purge_held_artifact_files(
        deps.layout,
        person_id,
        deps.departures.held_artifact_paths(deps.team_id, person_id),
    )
    deps.departures.delete_held_rows(deps.team_id, person_id)


def _delete_sandbox_with_deps(
    person_id: str,
    outcome: PersonWorkOutcomeV1,
    *,
    security_layer_mode: str = "",
    env: Optional[Mapping[str, str]] = None,
) -> None:
    """Delete a removed person's OpenShell sandbox; report missing env/CLI loudly in OpenShell mode (C05)."""

    active_env = os.environ if env is None else env
    configured_mode = str(security_layer_mode or "").strip().lower()
    env_mode = str(active_env.get(SECURITY_LAYER_MODE_ENV) or "").strip().lower()
    openshell_active = configured_mode == OPENSHELL_MODE or (
        not configured_mode and env_mode == OPENSHELL_MODE
    )
    if not openshell_active:
        return

    missing_env: list[str] = []
    if configured_mode == OPENSHELL_MODE and env_mode != OPENSHELL_MODE:
        missing_env.append(SECURITY_LAYER_MODE_ENV)
    if not str(active_env.get(ENV_SANDBOX_NAME) or "").strip():
        missing_env.append(ENV_SANDBOX_NAME)
    if missing_env:
        logger.error(
            "Could not delete a removed person's OpenShell sandbox because required OpenShell environment "
            "variables are missing. event=person_departure_sandbox_env_missing person_id=%s missing=%s",
            person_id,
            ",".join(missing_env),
        )
        outcome.problems.append(
            "Their OpenShell sandbox was not deleted: required OpenShell environment is missing "
            f"({', '.join(missing_env)})."
        )
        return

    configured_bin = str(active_env.get(OPENSHELL_BIN_ENV) or "").strip()
    if configured_bin:
        openshell = (
            configured_bin
            if (os.path.isfile(configured_bin) and os.access(configured_bin, os.X_OK))
            else shutil.which(configured_bin)
        )
    else:
        openshell = shutil.which("openshell")
    if not openshell:
        logger.error(
            "Could not delete a removed person's OpenShell sandbox because the openshell CLI is unavailable. "
            "event=person_departure_sandbox_cli_missing person_id=%s",
            person_id,
        )
        outcome.problems.append(
            "Their OpenShell sandbox was not deleted: the openshell command is not available."
        )
        return
    try:
        outcome.sandbox_deleted = delete_person_sandbox(openshell, person_id, active_env)
    except (OpenShellSandboxError, OSError) as exc:
        logger.error(
            "Could not delete a removed person's OpenShell sandbox. event=person_departure_sandbox_delete_failed "
            "person_id=%s error=%s",
            person_id,
            exc,
        )
        outcome.problems.append("Their OpenShell sandbox could not be deleted.")


async def _restore_held_records_with_deps(
    deps: DepartureDependencies,
    person_id: str,
    outcome: PersonWorkOutcomeV1,
) -> None:
    """Move held folder (if still held), memory and conversations back once restored."""

    store = deps.departures
    team_id = deps.team_id
    hold = await asyncio.to_thread(store.hold_of, team_id, person_id)
    if hold is None or hold.restored_at is None or hold.purged_at is not None:
        return
    if deps.layout is not None:
        try:
            await asyncio.to_thread(restore_folder, deps.layout, person_id)
        except UnsafePath as exc:
            logger.error(
                "Could not move a person's held folder back. event=person_folder_restore_failed "
                "person_id=%s reason=%s error=%s",
                person_id,
                exc.reason,
                exc,
            )
            outcome.problems.append(f"Their held folder could not be moved back ({exc}).")
    if not await asyncio.to_thread(store.held_row_count, team_id, person_id):
        return
    restored = await asyncio.to_thread(store.restore_person_records, team_id, person_id)
    outcome.restored_record_count += restored
    if restored:
        logger.info(
            "Restored a person's held memory and conversations. event=person_records_restored person_id=%s rows=%d",
            person_id,
            restored,
        )


# -- everyone: the safety net and the purge ----------------------------------------------------


@dataclass
class DepartureSweep:
    """What one pass over every departed person did (single-owner ``team_services`` sweep, C05)."""

    people: int = 0
    purged: int = 0
    problems: list[str] = field(default_factory=list)
    skipped_reason: str | None = None

    def instruction_sentence(self) -> str:
        """Counts only, for the maintenance run's instructions: no model sees anyone's records."""

        if self.skipped_reason:
            return f"Trusted code did not check departed people before this review: {self.skipped_reason}."
        return (
            f"Trusted code ended the work of {self.people} disabled or removed person(s) and deleted the held data "
            f"of {self.purged} person(s) whose retention time passed. People are handled there, so do not look "
            "for or report them."
        )


def _sweep_from_record(record: DepartureSweepRecord) -> DepartureSweep:
    return DepartureSweep(
        people=record.people_count,
        purged=record.purged_count,
        problems=list(record.problems),
        skipped_reason=record.skipped_reason,
    )


async def settle_departed_people_with_deps(
    deps: DepartureDependencies,
    *,
    now: datetime | None = None,
) -> DepartureSweep:
    """Run ``settle_person_with_deps`` for everyone departed, finish restores, purge expired holds, and record summary."""

    moment = now or deps.clock()
    if not await asyncio.to_thread(deps.people.synced):
        sweep = DepartureSweep(skipped_reason="the gateway has not recorded the team's people yet")
        await asyncio.to_thread(
            deps.departures.record_sweep,
            deps.team_id,
            at=moment,
            people_count=0,
            purged_count=0,
            problems=(),
            skipped_reason=sweep.skipped_reason,
        )
        return sweep

    sweep = DepartureSweep()
    people = await asyncio.to_thread(deps.people.people)
    for person_id, person in sorted(people.items()):
        if person.standing in _STANDING_WORDS:
            outcome = await settle_person_with_deps(deps, person_id)
            sweep.people += 1
            sweep.problems.extend(f"{person_id}: {problem}" for problem in outcome.problems)
        elif person.standing is PersonStanding.ACTIVE:
            hold = await asyncio.to_thread(deps.departures.hold_of, deps.team_id, person_id)
            if hold is not None and hold.restored_at is not None and hold.purged_at is None:
                try:
                    outcome = await settle_person_with_deps(deps, person_id)
                except Exception as exc:  # noqa: BLE001 - reported; retried on the next sweep
                    logger.exception(
                        "Could not restore held records for an active restored person during sweep. "
                        "event=person_restore_sweep_failed person_id=%s",
                        person_id,
                    )
                    outcome = PersonWorkOutcomeV1(
                        standing=PersonStanding.ACTIVE,
                        problems=[f"Held records could not be restored yet ({exc})."],
                    )
                sweep.problems.extend(f"{person_id}: {problem}" for problem in outcome.problems)

    sweep.purged = await asyncio.to_thread(purge_expired_holds_with_deps, deps, now=moment)
    await asyncio.to_thread(
        deps.departures.record_sweep,
        deps.team_id,
        at=moment,
        people_count=sweep.people,
        purged_count=sweep.purged,
        problems=sweep.problems,
        skipped_reason=sweep.skipped_reason,
    )
    return sweep


def purge_expired_holds_with_deps(
    deps: DepartureDependencies,
    *,
    now: datetime | None = None,
) -> int:
    """Delete held folders and records whose retention time passed under per-person leases; people purged."""

    moment = now or deps.clock()
    store = deps.departures
    layout = deps.layout
    purged = 0
    for hold in store.expired_holds(deps.team_id, moment):
        if layout is None:
            logger.warning(
                "Held data was not purged because this runtime has no instance folder layout. "
                "event=person_hold_purge_skipped reason=no_instance_layout person_id=%s",
                hold.person_id,
            )
            continue
        try:
            with store.person_departure_lock(deps.team_id, hold.person_id):
                current = store.hold_of(hold.team_id, hold.person_id)
                if (
                    current is None
                    or current.restored_at is not None
                    or current.purged_at is not None
                    or current.hold_until > moment
                ):
                    continue
                # The files first: their records name them, so a failure keeps the records for the next run.
                purge_held_artifact_files(
                    layout,
                    hold.person_id,
                    store.held_artifact_paths(hold.team_id, hold.person_id),
                )
                purge_folder(layout, hold.person_id)
                rows = store.delete_held_rows(hold.team_id, hold.person_id)
                store.mark_purged(hold.team_id, hold.person_id, at=moment)
        except Exception:  # noqa: BLE001 - kept; the next maintenance run tries again
            logger.exception(
                "Could not purge a removed person's held data. event=person_hold_purge_failed person_id=%s",
                hold.person_id,
            )
            continue
        purged += 1
        logger.info(
            "Deleted a removed person's held data after its retention time. event=person_hold_purged "
            "person_id=%s held_until=%s rows=%d",
            hold.person_id,
            hold.hold_until.isoformat(),
            rows,
        )
    return purged


async def settle_departed_people(agent: Any, *, now: datetime | None = None) -> DepartureSweep:
    """Legacy agent wrapper over ``settle_departed_people_with_deps``."""

    return await settle_departed_people_with_deps(_agent_dependencies(agent), now=now)


def purge_expired_holds(agent: Any, *, now: datetime | None = None) -> int:
    """Legacy agent wrapper over ``purge_expired_holds_with_deps``."""

    return purge_expired_holds_with_deps(_agent_dependencies(agent), now=now)


async def settle_departed_people_safely(agent: Any, *, when: str) -> str:
    """``settle_departed_people`` for direct tests/callers; failures are logged, never raised."""

    try:
        sweep = await settle_departed_people(agent)
    except Exception:  # noqa: BLE001 - the manager keeps starting; the next run tries again
        logger.exception(
            "Could not end the work of disabled or removed people. event=person_departure_sweep_failed when=%s",
            when,
        )
        return (
            "Ending the work of disabled or removed people failed before this review (manager log "
            "event=person_departure_sweep_failed); report it to TeamArchitect."
        )
    if sweep.problems:
        logger.warning(
            "Ended departed people's work with problems. event=person_departure_sweep_problems when=%s problems=%s",
            when,
            " | ".join(sweep.problems),
        )
    return sweep.instruction_sentence()


async def read_latest_departure_sweep_summary(agent: Any, *, when: str) -> str:
    """Read-only view of ``team_services``'s latest departure sweep for lead startup and maintenance (C05)."""

    team_id = str(getattr(agent, "team_id", "") or "")
    try:
        record = await asyncio.to_thread(departure_store(agent).latest_sweep, team_id)
    except Exception:  # noqa: BLE001 - read-only status check must not block lead startup/maintenance
        logger.exception(
            "Could not read team_services departure sweep status. "
            "event=person_departure_sweep_status_unreadable when=%s team_id=%s",
            when,
            team_id,
        )
        return (
            "Team services own departed-person clean-ups, and the latest sweep summary could not be read "
            "(manager log event=person_departure_sweep_status_unreadable)."
        )
    if record is None:
        try:
            synced = await asyncio.to_thread(people_directory(agent).synced)
        except Exception:
            synced = False
        if not synced:
            return DepartureSweep(
                skipped_reason="the gateway has not recorded the team's people yet"
            ).instruction_sentence()
        return (
            "Team services own departed-person clean-ups and have not recorded a sweep yet; "
            "do not look for or report departed people."
        )
    sweep = _sweep_from_record(record)
    if sweep.problems:
        logger.warning(
            "Latest team_services departure sweep reported problems. "
            "event=person_departure_sweep_problems when=%s problems=%s",
            when,
            " | ".join(sweep.problems),
        )
    return sweep.instruction_sentence()


__all__ = [
    "DepartureDependencies",
    "DepartureSweep",
    "OPENSHELL_BIN_ENV",
    "OPENSHELL_MODE",
    "SECURITY_LAYER_MODE_ENV",
    "TEAM_SCHEDULES_MOVED_NOTICE_PREFIX",
    "departure_store",
    "handle_person_standing_command",
    "purge_expired_holds",
    "purge_expired_holds_with_deps",
    "read_latest_departure_sweep_summary",
    "settle_departed_people",
    "settle_departed_people_safely",
    "settle_departed_people_with_deps",
    "settle_person",
    "settle_person_with_deps",
]
