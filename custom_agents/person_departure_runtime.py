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
import time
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
from ua_kernel.person_roles import PERSON_ROLE_ADMIN
from access_control.people import team_work_owner
from access_control.people_directory import PeopleDirectory, PersonNow
from ua_kernel.safe_open import UnsafePath
from ua_kernel.ports.team_services import (
    HeartbeatStoreDepartureHandle,
    ScheduleStoreLookupHandle,
)
from access_control.schedule_ownership import is_heartbeat_launcher
from storage.schedule_permits import (
    ScheduleMutationAuthorityMode,
    ScheduleMutationOperation,
    build_schedule_mutation_permit,
    effective_system_schedule_kind,
    is_system_managed_schedule,
)
from access_control.schedule_ownership import owner_canonical_user_id_for_schedule
from access_control._ports import PEOPLE_DIRECTORY_LOOKUP_PORT
from custom_messages.contracts.access_v2 import AccessNoticeKind, PersonStanding
from custom_messages.contracts.control_v1 import (
    MovedTeamScheduleV1,
    PersonWorkOutcomeV1,
)
from custom_messages.system_schedules import is_person_system_schedule
from custom_agents._ports import (
    SANDBOX_WORKSPACE_IO_PORT,
    SAVED_ASK_PAGE_DELETER_FACTORY_PORT,
)
from runtime_settings.openshell_naming import ENV_SANDBOX_NAME, OpenShellSandboxError
from env_secrets import PROCESS_OPENSHELL_CLI, environment_for
from id_generation import new_id
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.ports.knowledge import (
    SAVED_ASK_DELETE_REASON_PERSON_REMOVAL,
    SavedAskPageDeleterHandle,
)
from storage.config import StorageSettings
from storage.objective_repository import ObjectiveRepository
from storage.person_departure_repository import (
    DepartureSweepRecord,
    PersonDepartureLease,
    PersonDepartureLockTimeout,
    PersonDepartureRepository,
)

logger = logging.getLogger(__name__)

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
    schedule_store: ScheduleStoreLookupHandle
    heartbeat_store: HeartbeatStoreDepartureHandle
    layout: Optional[InstanceLayout]
    security_layer_mode: str
    stop_person_tasks: Callable[[str, str, str], Awaitable[tuple[int, list[str]]]]
    stop_person_objectives: Callable[[str, str, str], Awaitable[tuple[int, list[str]]]]
    delete_person_team_data: Callable[[str, Optional[str]], Awaitable[list[str]]]
    send_notice_once: Callable[..., Any]
    objective_repository: Optional[ObjectiveRepository] = None
    saved_ask_page_deleter: Optional[SavedAskPageDeleterHandle] = None
    env: Optional[Mapping[str, str]] = None
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)


# -- one person (shared engine) --------------------------------------------------------


async def settle_person_with_deps(
    deps: DepartureDependencies,
    person_id: str,
    *,
    command_id: str | None = None,
    raise_on_lock_timeout: bool = False,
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
        if raise_on_lock_timeout:
            raise
        person_now = await asyncio.to_thread(deps.people.person, person_id)
        outcome = PersonWorkOutcomeV1(standing=person_now.standing)
        outcome.problems.append(
            f"Could not settle {person_id} because another departure cleanup is already in progress."
        )
        return outcome

    renew_task: asyncio.Task[None] | None = None
    if not lease.is_advisory:
        remaining = max(3.0, float(lease.expires_at) - time.time()) if lease.expires_at != float("inf") else 60.0
        renew_interval = max(1.0, min(20.0, remaining / 3.0))

        async def _renew_lease_periodically() -> None:
            while True:
                await asyncio.sleep(renew_interval)
                try:
                    ok = await asyncio.to_thread(deps.departures.renew_person_departure_lease, lease)
                except Exception as exc:  # noqa: BLE001 - transient DB error must not abort renewal or settlement
                    logger.warning(
                        "Failed to renew per-person departure lease; will retry on next interval. "
                        "event=person_departure_lease_renew_error team=%s person_id=%s lock_key=%s error=%s",
                        deps.team_id,
                        person_id,
                        lease.lock_key,
                        exc,
                    )
                    continue
                if not ok:
                    logger.error(
                        "Lost per-person departure lease during settlement. "
                        "event=person_departure_lease_lost team=%s person_id=%s lock_key=%s",
                        deps.team_id,
                        person_id,
                        lease.lock_key,
                    )
                    return

        renew_task = asyncio.create_task(_renew_lease_periodically())

    try:
        return await _settle_person_leased(deps, person_id, command_id=command_id, lease=lease)
    finally:
        if renew_task is not None:
            renew_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await renew_task
        await asyncio.to_thread(deps.departures.release_person_departure_lease, lease)


async def _settle_person_leased(
    deps: DepartureDependencies,
    person_id: str,
    *,
    command_id: str | None = None,
    lease: PersonDepartureLease | None = None,
) -> PersonWorkOutcomeV1:
    person = await asyncio.to_thread(deps.people.person, person_id)
    outcome = PersonWorkOutcomeV1(standing=person.standing)
    if person.standing is PersonStanding.ACTIVE:
        await asyncio.to_thread(
            deps.departures.clear_departure_snapshot_mark,
            deps.team_id,
            person_id,
        )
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

    # Wipe the departed person's snapshots and working briefs, and clear team snapshots once per standing change.
    await asyncio.to_thread(
        deps.departures.clear_departed_person_snapshots_and_briefs,
        deps.team_id,
        person_id,
        standing=person.standing.value,
        at=deps.clock(),
    )

    if person.standing is PersonStanding.REMOVED:
        await asyncio.to_thread(_forget_records_with_deps, deps, person_id, outcome, person=person, lease=lease)

    logger.info(
        "Brought a departed person's work in line with their standing. event=person_departure_settled "
        "person_id=%s standing=%s tasks_stopped=%d objectives_stopped=%d schedules_deleted=%d "
        "team_schedules_moved=%d task_records_deleted=%d objectives_deleted=%d memory_review_jobs_deleted=%d "
        "saved_ask_pages_deleted=%d held_records=%d problems=%d",
        person_id,
        person.standing.value,
        outcome.tasks_stopped,
        outcome.objectives_stopped,
        outcome.schedules_deleted,
        len(outcome.team_schedules_moved),
        outcome.task_records_deleted,
        outcome.objectives_deleted,
        outcome.memory_review_jobs_deleted,
        outcome.saved_ask_pages_deleted,
        outcome.held_record_count,
        len(outcome.problems),
    )
    return outcome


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
    *,
    person: PersonNow | None = None,
    lease: PersonDepartureLease | None = None,
) -> None:
    """Removal: delete task records, objectives, memory-review jobs and sandbox; hold memory, conversations, and folder."""

    if lease is not None and not deps.departures.is_person_departure_lease_held(lease):
        logger.error(
            "Aborted removed-person record cleanup because the departure lease is no longer held. "
            "event=person_departure_lease_lost_before_forget team=%s person_id=%s",
            deps.team_id,
            person_id,
        )
        outcome.problems.append(
            f"Could not finish removing {person_id}'s data because the departure lock expired; retry shortly."
        )
        return

    store = deps.departures
    objective_ids = sorted(store.list_objective_ids_for_person(person_id))
    lock_fn = (
        getattr(deps.objective_repository, "objective_lifecycle_lock", None)
        if deps.objective_repository is not None
        else None
    )
    # C23: delete each Objective one at a time under a single objective_lifecycle_lock so
    # removal uses O(1) DB connections regardless of how many historical Objectives exist.
    objectives_deleted = 0
    for objective_id in objective_ids:
        lock_ctx = lock_fn(deps.team_id, objective_id) if callable(lock_fn) else contextlib.nullcontext()
        with lock_ctx:
            obj_deleted = store.delete_objective_records(objective_id, owner_canonical_user_id=person_id)
            objectives_deleted += obj_deleted.get("objectives", 0)

    deleted = store.delete_person_records(person_id, include_objectives=False)

    outcome.task_records_deleted += deleted.get("completed_tasks", 0)
    outcome.objectives_deleted += objectives_deleted + deleted.get("objectives", 0)
    outcome.memory_review_jobs_deleted += store.delete_memory_review_jobs(person_id)
    _delete_sandbox_with_deps(
        person_id,
        outcome,
        security_layer_mode=deps.security_layer_mode,
        env=deps.env,
    )
    if lease is not None and not deps.departures.is_person_departure_lease_held(lease):
        logger.error(
            "Aborted removed-person hold step because the departure lease is no longer held. "
            "event=person_departure_lease_lost_before_hold team=%s person_id=%s",
            deps.team_id,
            person_id,
        )
        outcome.problems.append(
            f"Could not hold {person_id}'s personal data because the departure lock expired; retry shortly."
        )
        return
    if not _delete_saved_ask_pages_with_deps(deps, person_id, outcome):
        return
    _hold_records_with_deps(deps, person_id, outcome, person=person)


def _resolve_saved_ask_page_deleter(deps: DepartureDependencies) -> SavedAskPageDeleterHandle | None:
    if deps.saved_ask_page_deleter is not None:
        return deps.saved_ask_page_deleter
    return SAVED_ASK_PAGE_DELETER_FACTORY_PORT.require().create_saved_ask_page_deleter(
        deps.departures.settings,
        clock=deps.clock,
    )


def _delete_saved_ask_pages_with_deps(
    deps: DepartureDependencies,
    person_id: str,
    outcome: PersonWorkOutcomeV1,
) -> bool:
    """Permanently delete a removed person's saved Ask conversation pages before holding remaining personal data.

    Returns False on failure so ``_hold_records_with_deps`` does not move saved Ask pages into
    ``person_held_rows`` before a retry permanently deletes them.
    """

    try:
        deleter = _resolve_saved_ask_page_deleter(deps)
        if deleter is None:
            return True
        deleted = deleter.permanently_delete_saved_ask_pages(
            team_id=deps.team_id,
            owner_person_id=person_id,
            reason=SAVED_ASK_DELETE_REASON_PERSON_REMOVAL,
        )
    except Exception as exc:  # noqa: BLE001 - reported; upkeep sweep retries before holding
        logger.exception(
            "Could not permanently delete a removed person's saved Ask conversation pages. "
            "event=person_departure_saved_ask_delete_failed team=%s person_id=%s error=%s",
            deps.team_id,
            person_id,
            exc,
        )
        outcome.problems.append(
            f"Could not permanently delete {person_id}'s saved Ask conversation pages; retry shortly."
        )
        return False
    outcome.saved_ask_pages_deleted += deleted.pages_deleted
    return True


def _utc_aware(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _hold_records_with_deps(
    deps: DepartureDependencies,
    person_id: str,
    outcome: PersonWorkOutcomeV1,
    *,
    person: PersonNow | None = None,
) -> None:
    """Hold the person's memory, conversations, and workspace folder under the gateway's hold record."""

    store = deps.departures
    team_id = deps.team_id
    hold = store.hold_of(team_id, person_id)
    stale_purged_hold = (
        hold is not None
        and hold.purged_at is not None
        and person is not None
        and person.changed_at_utc is not None
        and _utc_aware(person.changed_at_utc) > _utc_aware(hold.purged_at)
    )
    if hold is None or hold.restored_at is not None or stale_purged_hold:
        logger.warning(
            "A removed person has no current hold record, so their memory and conversations stay in place until "
            "an administrator runs /user remove again. event=person_departure_hold_missing person_id=%s stale_purged=%s",
            person_id,
            stale_purged_hold,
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
        # SEC-3: strip team_services secrets (NATS_*, POSTGRES_DSN, etc.) before invoking openshell CLI.
        cli_env = environment_for(PROCESS_OPENSHELL_CLI, active_env)
        outcome.sandbox_deleted = SANDBOX_WORKSPACE_IO_PORT.require().delete_person_sandbox(
            openshell, person_id, cli_env
        )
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
    remaining_held = await asyncio.to_thread(store.held_row_count, team_id, person_id)
    if remaining_held:
        outcome.problems.append(
            f"{remaining_held} held record(s) could not be put back and were kept for review."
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
            sweep.people += 1
            try:
                outcome = await settle_person_with_deps(deps, person_id)
            except Exception as exc:  # noqa: BLE001 - reported; retried on the next sweep (C25)
                logger.exception(
                    "Could not settle records for a departed person during sweep. "
                    "event=person_departure_sweep_person_failed person_id=%s",
                    person_id,
                )
                sweep.problems.append(f"{person_id}: Departed records could not be settled yet ({exc}).")
            else:
                sweep.problems.extend(f"{person_id}: {problem}" for problem in outcome.problems)
        elif person.standing is PersonStanding.ACTIVE:
            await asyncio.to_thread(
                deps.departures.clear_departure_snapshot_mark,
                deps.team_id,
                person_id,
            )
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
            synced = await asyncio.to_thread(PEOPLE_DIRECTORY_LOOKUP_PORT.require().people_directory(agent).synced)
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
    "purge_expired_holds_with_deps",
    "read_latest_departure_sweep_summary",
    "settle_departed_people_with_deps",
    "settle_person_with_deps",
]
