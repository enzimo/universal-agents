"""Person standing settlement and single-owner departure sweeps on ``svc.team`` (Step 8 A5, C01, C05).

Serves ``people.set_standing`` directly on ``team_services`` and owns the team's
startup and periodic departure sweeps and expired-hold purges under
``team_services``'s ``SingleInstanceLock``:

- **Authorization:** Requires a gateway-signed ``command`` token for an active
  administrator, checked solely through ``team_services.people.command_person``
  and ``access_control.people.is_administrator`` (never ad hoc role checks).
- **Idempotency:** Uses ``CommandOnce`` keyed by ``(team_id, "people.set_standing", request_id)``.
- **Stop-before-forget order independence (C01):** Stops every open task tree via
  ``TeamTaskStopper.stop_for_person`` BEFORE calling ``TeamPersonDepartureService.delete_person_data``,
  and works cleanly even when the gateway sent ``team.delete_person_data`` first
  (because ``depart_person_tasks`` preserves claimed holders with signed ``task.stop``).
- **Single-owner sweep & per-person DB lease (C05):** Registers ``run_departure_sweep``
  in both ``OperationFamily.prepare`` (startup, before serving ``svc.team``) and
  ``OperationFamily.upkeep`` (every ``MAINTENANCE_INTERVAL``), serialized per person
  with ``PersonDepartureRepository.person_departure_lock`` and recorded in
  ``person_departure_sweeps`` for read-only lead inspection.
- **Explicit layout & OpenShell mode (C05):** Receives ``InstanceLayout`` and
  ``security_layer_mode`` explicitly from ``GatewayInstanceConfig`` so held folder
  moves/purges always have the layout and missing OpenShell env/CLI in ``openshell``
  mode is reported loudly in ``problems`` and ``ERROR`` logs.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any, Optional

from ua_kernel.person_roles import is_administrator
from access_control.people_directory import PeopleDirectory
from ua_kernel.ports.team_services import (
    HeartbeatStoreDepartureHandle,
    PersonDepartureCleanupHandle,
    PersonStandingObjectivesHandle,
    PersonStandingStopperHandle,
    ScheduleStoreLookupHandle,
)
from custom_agents.person_departure_runtime import (
    DepartureDependencies,
    DepartureSweep,
    settle_departed_people_with_deps,
    settle_person_with_deps,
)
from custom_messages.contracts.access_v2 import AccessNoticeKind, AccessNoticeV1
from custom_messages.contracts.control_v1 import PersonWorkOutcomeV1
from custom_messages.wire.frame import VerifiedFrame, body_model
from custom_messages.wire.refusals import FrameRefused
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.ports.knowledge import SavedAskPageDeleterHandle
from storage.access_repository import AccessRepository
from storage.objective_repository import ObjectiveRepository
from storage.person_departure_repository import PersonDepartureLockTimeout, PersonDepartureRepository
from storage.team_custody_repository import TeamCustodyRepository
from storage.command_outcomes import CommandOnce
from team_services.people import command_person
from storage.protocol1_durable_types import OperationFamily
from custom_messages.wire_helpers import (
    RECORD_ID_RE as _RECORD_ID_RE,
    message_reply as _message_reply,
)
from custom_messages.wire_text import short_text as _short_text, utc as _utc

PEOPLE_SET_STANDING_KIND = "people.set_standing"
PEOPLE_KINDS = (PEOPLE_SET_STANDING_KIND,)
SIDE_BY_SIDE_KINDS = frozenset(PEOPLE_KINDS)

_LOGGER = logging.getLogger(__name__)
_MAX_SHORT_TEXT = 500
_MAX_PROBLEM_CHARS = 2000
_MAX_PROBLEMS = 50
_MAX_MOVED_SCHEDULES = 100
_VALID_STANDINGS = frozenset({"active", "disabled", "removed"})


class PersonStandingOperations:
    """Serves ``people.set_standing`` and owns startup/periodic departure sweeps on ``team_services``."""

    def __init__(
        self,
        *,
        team_id: str,
        people: PeopleDirectory,
        custody_repository: TeamCustodyRepository,
        stopper: PersonStandingStopperHandle,
        objectives: PersonStandingObjectivesHandle,
        objective_repository: ObjectiveRepository,
        departure_repository: PersonDepartureRepository,
        schedule_store: ScheduleStoreLookupHandle,
        heartbeat_store: HeartbeatStoreDepartureHandle,
        departure_service: Optional[PersonDepartureCleanupHandle],
        access_repository: AccessRepository,
        layout: Optional[InstanceLayout],
        saved_ask_page_deleter: Optional[SavedAskPageDeleterHandle] = None,
        security_layer_mode: str = "broker",
        env: Optional[Mapping[str, str]] = None,
        actor_principal_id: str = "team_services",
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._team_id = team_id
        self._skip_next_upkeep_sweep = False
        self._people = people
        self._custody_repository = custody_repository
        self._stopper = stopper
        self._objectives = objectives
        self._objective_repository = objective_repository
        self._departure_repository = departure_repository
        self._schedule_store = schedule_store
        self._heartbeat_store = heartbeat_store
        self._departure_service = departure_service
        self._access_repository = access_repository
        self._layout = layout
        self._saved_ask_page_deleter = saved_ask_page_deleter
        self._security_layer_mode = str(security_layer_mode or "").strip().lower()
        self._env = env
        self._actor_principal_id = actor_principal_id
        self._clock = clock
        self._logger = logger or _LOGGER

    def family(self) -> OperationFamily:
        return OperationFamily(
            handlers={PEOPLE_SET_STANDING_KIND: self.handle},
            side_by_side=SIDE_BY_SIDE_KINDS,
            prepare=self._prepare_departure_sweep,
            upkeep=self._upkeep_departure_sweep,
        )

    def _dependencies(self) -> DepartureDependencies:
        return DepartureDependencies(
            team_id=self._team_id,
            actor_principal_id=self._actor_principal_id,
            people=self._people,
            departures=self._departure_repository,
            schedule_store=self._schedule_store,
            heartbeat_store=self._heartbeat_store,
            layout=self._layout,
            security_layer_mode=self._security_layer_mode,
            stop_person_tasks=self._stop_person_tasks,
            stop_person_objectives=self._stop_person_objectives,
            delete_person_team_data=self._delete_person_team_data,
            send_notice_once=self._send_notice_once,
            objective_repository=self._objective_repository,
            saved_ask_page_deleter=self._saved_ask_page_deleter,
            env=self._env,
            clock=self._clock,
        )

    async def _stop_person_tasks(
        self,
        person_id: str,
        reason: str,
        run_id: str,
    ) -> tuple[int, list[str]]:
        receipts = await self._stopper.stop_for_person(
            person_id,
            command_id=run_id,
            reason=reason,
            scrub_authority=True,
        )
        problems: list[str] = []
        stopped = 0
        for receipt in receipts:
            state = str(receipt.get("state") or "")
            root_id = str(receipt.get("root_task_id") or "")
            if state == "failed":
                problems.append(f"Task {root_id} could not be stopped.")
                continue
            stopped += 1
            if state == "barrier_not_saved":
                problems.append(f"Task {root_id} stopped, but its restart barrier was not saved.")
        return stopped, problems

    async def _stop_person_objectives(
        self,
        person_id: str,
        reason: str,
        run_id: str,
    ) -> tuple[int, list[str]]:
        return await self._objectives.stop_person_objectives(
            person_id,
            reason=reason,
            command_id=run_id,
            actor_principal_id=self._actor_principal_id,
        )

    async def _delete_person_team_data(
        self,
        person_id: str,
        command_id: Optional[str],
    ) -> list[str]:
        _ = command_id
        if self._departure_service is None:
            return []
        person_ref = await asyncio.to_thread(self._people.person_ref, person_id)
        if not person_ref:
            return []
        try:
            reply = await self._departure_service.delete_person_data(person_ref)
        except Exception as exc:  # noqa: BLE001 - reported; upkeep retries
            self._logger.warning(
                "Could not delete departed person's team data in team_services. "
                "event=person_departure_team_data_failed team=%s person_id=%s error=%s",
                self._team_id,
                person_id,
                exc,
            )
            return [
                "Their temporary blob storage and set-aside message copies could not be cleared yet."
            ]
        if reply.outcome in ("ok", "retry_later"):
            if reply.outcome == "retry_later":
                self._logger.info(
                    "Departed-person dead-letter scan is continuing in the background on team services. "
                    "event=person_departure_team_data_continuing team=%s person_id=%s owners_removed=%s "
                    "blobs_deleted=%s blobs_kept=%s dlq_copies_deleted=%s dlq_copies_kept=%s",
                    self._team_id,
                    person_id,
                    reply.owners_removed,
                    reply.blobs_deleted,
                    reply.blobs_kept,
                    reply.dlq_copies_deleted,
                    reply.dlq_copies_kept,
                )
            return []
        message = str(reply.message or reply.outcome or "unknown error")
        self._logger.warning(
            "Team person data deletion refused or failed during people.set_standing. "
            "event=person_departure_team_data_refused team=%s person_id=%s outcome=%s message=%s",
            self._team_id,
            person_id,
            reply.outcome,
            message,
        )
        return [
            f"Their temporary blob storage and set-aside message copies could not be cleared ({message})."
        ]

    def _send_notice_once(
        self,
        *,
        notice_id: str,
        kind: AccessNoticeKind,
        title: str,
        summary: str,
        person_id: Optional[str] = None,
        roles: tuple[str, ...] = (),
    ) -> bool:
        try:
            stored = self._access_repository.create_notice_if_absent(
                AccessNoticeV1(
                    notice_id=notice_id[:120],
                    team_id=self._team_id,
                    kind=kind,
                    recipient_person_id=person_id,
                    recipient_roles=roles,
                    title=title[:400],
                    summary=summary[:4000],
                    created_at_utc=_utc(self._clock()),
                )
            )
        except Exception:  # noqa: BLE001 - best effort notice
            self._logger.exception(
                "Could not store a departure notice. event=person_departure_notice_failed "
                "team=%s kind=%s notice_id=%s",
                self._team_id,
                kind.value,
                notice_id,
            )
            return False
        return bool(stored)

    # -- single-owner startup and upkeep sweep (C05) ----------------------------------

    async def run_departure_sweep(self, *, now: Optional[datetime] = None) -> DepartureSweep:
        """Run one team-wide departure and expired-hold sweep and record its summary."""

        sweep = await settle_departed_people_with_deps(self._dependencies(), now=now)
        if sweep.problems:
            self._logger.warning(
                "Team services departure sweep finished with problems. "
                "event=team_services_departure_sweep_problems team=%s people=%d purged=%d problems=%s",
                self._team_id,
                sweep.people,
                sweep.purged,
                " | ".join(sweep.problems),
            )
        return sweep

    async def _prepare_departure_sweep(self) -> None:
        await self.run_departure_sweep()
        # C28: _maintain runs upkeep immediately on iteration 0 right after prepare; skip that back-to-back duplicate.
        self._skip_next_upkeep_sweep = True

    async def _upkeep_departure_sweep(self) -> None:
        if self._skip_next_upkeep_sweep:
            self._skip_next_upkeep_sweep = False
            return
        await self.run_departure_sweep()

    # -- people.set_standing command handler ------------------------------------------

    async def handle(self, verified: VerifiedFrame) -> dict[str, Any]:
        if verified.frame.kind != PEOPLE_SET_STANDING_KIND:
            raise FrameRefused(
                "unsupported_kind",
                f"unsupported people operation {verified.frame.kind!r}",
            )

        check = await asyncio.to_thread(command_person, verified, self._people, self._logger)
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
                    "The person standing reply could not be recorded. Try again shortly.",
                ),
                logger=self._logger,
            )
            stored = await asyncio.to_thread(once.stored_reply)
            if stored is not None:
                return stored

        if check.person is None or not is_administrator(check.person.roles):
            reason = (
                check.reason
                if check.person is None
                else "Only an active administrator may settle a person's standing."
            )
            self._logger.warning(
                "Refused people.set_standing from a caller who is not an active administrator. "
                "event=person_standing_command_refused team=%s actor=%s reason=%s",
                self._team_id,
                check.person_id,
                reason,
            )
            reply = _message_reply("administrator_required", reason)
            body_model("people.set_standing.reply")[0].validate_python(reply)
            return await asyncio.to_thread(once.final, reply) if once is not None else reply

        from custom_messages.wire.models import PeopleSetStandingBody

        body = verified.require_body(PeopleSetStandingBody)
        request_id = body.request_id
        target_ref = body.person
        expected_standing = body.expected_standing

        target = await asyncio.to_thread(self._people.person_by_ref, target_ref)
        if target is None:
            reply = _message_reply(
                "runtime_error",
                "The person named in people.set_standing is not known in this team's people copy yet.",
            )
            body_model("people.set_standing.reply")[0].validate_python(reply)
            return reply

        try:
            outcome = await settle_person_with_deps(
                self._dependencies(),
                target.person_id,
                command_id=request_id,
                raise_on_lock_timeout=True,
            )
        except PersonDepartureLockTimeout:
            # C24: return an unstored retryable runtime_error so CommandOnce never caches a no-op reply.
            reply = _message_reply(
                "runtime_error",
                f"Another departure cleanup for {target.person_id} is already in progress. Try again shortly.",
            )
            body_model("people.set_standing.reply")[0].validate_python(reply)
            return reply
        except Exception:
            self._logger.exception(
                "Settling a person's standing failed unexpectedly. "
                "event=person_standing_settle_failed team=%s request_id=%s person_id=%s",
                self._team_id,
                request_id,
                target.person_id,
            )
            reply = _message_reply(
                "runtime_error",
                f"Could not settle standing for {target.person_id}. Try again shortly.",
            )
            body_model("people.set_standing.reply")[0].validate_python(reply)
            return reply

        copy_standing = outcome.standing.value if outcome.standing is not None else None
        if copy_standing != expected_standing:
            self._logger.warning(
                "The gateway's people copy and its command disagree about a person; team_services acted on the "
                "copy. event=person_standing_mismatch team=%s request_id=%s person_id=%s "
                "expected_standing=%s copy_standing=%s",
                self._team_id,
                request_id,
                target.person_id,
                expected_standing,
                copy_standing,
            )

        reply = await asyncio.to_thread(self._build_reply, outcome)
        body_model("people.set_standing.reply")[0].validate_python(reply)
        if once is None:
            return reply
        return await asyncio.to_thread(
            once.store_applied,
            reply,
            log_event="person_standing_reply_not_stored",
        )

    def _build_reply(self, outcome: PersonWorkOutcomeV1) -> dict[str, Any]:
        moved_items: list[dict[str, Any]] = []
        for moved in outcome.team_schedules_moved[:_MAX_MOVED_SCHEDULES]:
            sched_id = str(moved.schedule_id or "").strip()
            new_owner_ref = self._people.person_ref(moved.new_owner_person_id)
            if not _RECORD_ID_RE.fullmatch(sched_id) or not new_owner_ref:
                self._logger.warning(
                    "Could not map a moved team schedule to a valid wire entry. "
                    "event=person_standing_moved_schedule_unmapped team=%s schedule_id=%s new_owner=%s",
                    self._team_id,
                    sched_id,
                    moved.new_owner_person_id,
                )
                continue
            entry: dict[str, Any] = {
                "schedule_id": sched_id,
                "new_owner": new_owner_ref,
            }
            if moved.schedule_name is not None:
                entry["schedule_name"] = str(moved.schedule_name)[:_MAX_SHORT_TEXT]
            moved_items.append(entry)

        problems = [
            _short_text(problem, max_len=_MAX_PROBLEM_CHARS)
            for problem in outcome.problems[:_MAX_PROBLEMS]
            if str(problem or "").strip()
        ]
        reply: dict[str, Any] = {
            "outcome": "ok",
            "state": "settled" if not problems else "settled_with_problems",
            "tasks_stopped": max(0, int(outcome.tasks_stopped)),
            "team_schedules_moved": moved_items,
            "problems": problems,
            "task_records_deleted": max(0, int(outcome.task_records_deleted)),
            "objectives_stopped": max(0, int(outcome.objectives_stopped)),
            "objectives_deleted": max(0, int(outcome.objectives_deleted)),
            "schedules_deleted": max(0, int(outcome.schedules_deleted)),
            "memory_review_jobs_deleted": max(0, int(outcome.memory_review_jobs_deleted)),
            "saved_ask_pages_deleted": max(0, int(outcome.saved_ask_pages_deleted)),
            "held_record_count": max(0, int(outcome.held_record_count)),
            "restored_record_count": max(0, int(outcome.restored_record_count)),
            "sandbox_deleted": bool(outcome.sandbox_deleted),
        }
        if outcome.standing is not None and outcome.standing.value in _VALID_STANDINGS:
            reply["standing"] = outcome.standing.value
        return reply


__all__ = [
    "PEOPLE_KINDS",
    "PEOPLE_SET_STANDING_KIND",
    "PersonStandingOperations",
    "SIDE_BY_SIDE_KINDS",
]
