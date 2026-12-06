"""What happens to a person's work and records when their standing in the team changes.

The identity service changes who the person is in the team (disabled,
removed, active again) and copies their standing to the access store
(``GatewayIdentityService``, ``access_control.people``). This service does
what follows, after that change is committed, and says plainly in the reply
what stopped, what was deleted and what is held until when:

- **Disable** (reversible): waiting access requests for their work or made by
  them are withdrawn here; team services cancel their running and queued
  work, stop their objectives and delete their schedules
  (``people.set_standing``, ``team_services.person_standing``,
  ``custom_agents.person_departure_runtime``).
  Their folder, memory, conversations, grants and linked accounts are kept.
- **Remove**: the same, and here the gateway records the hold of their data
  and moves their folder to the holding area
  (``access_control.held_person_folders``), deletes their chat sessions, Web
  Chat history, sign-ins and preferences, revokes the grants for their work
  and the grants they gave, revokes their personal account links, deletes
  their requests, notices and starter-profile choice, and asks the broker to
  delete their stored credentials, their GitHub, Google and X sign-ins and
  their private credentials folder (``secure_tool_broker.departed_person_credentials``).
  Team services delete their task records,
  objectives, memory-review jobs and sandbox, and hold their personal memory
  and conversations. The folder, memory, own knowledge pages and conversations are purged after
  ``gateway.users.removed_data_retention_days`` by a maintenance run.
- **Added** (new, or added back): the administrator's choices are stored and
  folders created (``GatewayPersonSetup``, ``assistant_gateway.application.
  person_setup``), and the reply ends with a report of how the person is set
  up: role, how they were added, timezone, folders, whether their work may use
  the team's model keys, and their own model.
- **Active again** (enabled, added, added back, restored): their per-person
  system schedules (memory review) are installed (``GatewayPersonSchedules``).
  A removed person who comes back while their data is still held gets it
  back: their folder here, and their memory, own knowledge pages and conversations
  in team services. Tasks, schedules, objectives, stored credentials and sign-ins
  never come back: they sign in again with ``/link``.

Repeating ``/user disable`` or ``/user remove`` for someone already in that
state runs the follow-up again, which is how an administrator retries a step
that failed. Everything here applies with authorization on and off: it is
about people, not access checks.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Protocol, runtime_checkable

from assistant_gateway.domain.identity import PendingDepartureRefsRecord

from assistant_gateway.application.identity_service import (
    GatewayIdentityService,
    PersonChange,
    ResolvedGatewayUser,
)
from assistant_gateway.application.request_context import (
    GatewayAuthorityTokenUnavailable,
    SIGNER_UNAVAILABLE_USER_MESSAGE,
)
from assistant_gateway.application.person_setup import (
    GatewayPersonSetup,
    PersonSetupChoices,
    settings_lines,
    settings_report,
)
from assistant_gateway.application.ports import (
    GatewayClock,
    GatewayPersonSchedules,
    GatewaySecureBroker,
)
from assistant_gateway.application.team_commands import DEFAULT_REFUSAL_ALERT_AFTER
from custom_messages.contracts.access_v2 import (
    CredentialsFolderOutcome,
    PersonCredentialDeletionResultV1,
    PersonCredentialDeletionV1,
    PersonStanding,
    SignInService,
)
from custom_messages.contracts.control_v1 import PersonWorkOutcomeV1

_DATE_FORMAT = "%Y-%m-%d %H:%M UTC"
_TEAM_SERVICES_NOT_CONFIRMED = (
    "Team services has not confirmed yet, so their work may still be running; it stops as soon as "
    "team services answers, and at the latest on its next startup or periodic upkeep sweep."
)
_TEAM_SERVICES_RESTORE_NOT_CONFIRMED = (
    "Team services has not confirmed yet, so their held personal memory, own knowledge pages and "
    "conversations are not back yet; they come back on team services' next startup or periodic upkeep sweep."
)
_SIGN_IN_AGAIN = (
    "Their stored credentials and GitHub, Google and X sign-ins were deleted when they were removed; "
    "they sign in again with /link."
)
_KEPT_ON_REMOVAL = (
    "Kept: audit records, what they put in the shared team/ and agents/ folders, and files they "
    "sent to other people."
)


@dataclass(frozen=True)
class HeldPersonData:
    """A removed person's held folder, memory, own knowledge pages and conversations (``PersonDepartureRepository``)."""

    hold_until: datetime
    restored: bool = False
    purged: bool = False
    folder_moved: bool = False  # this call moved or restored the folder
    already_restored: bool = False  # another concurrent request restored the hold first
    problem: str | None = None

    def restorable(self, now: datetime) -> bool:
        return not self.restored and not self.purged and now < self.hold_until


@dataclass(frozen=True)
class ForgottenRecords:
    """What the gateway deleted or revoked at once for a removed person."""

    sessions: int = 0
    transcript_messages: int = 0
    sign_ins: int = 0
    grants_revoked: int = 0
    links_revoked: int = 0
    requests_deleted: int = 0
    notices_deleted: int = 0
    credential_keys: tuple[str, ...] = ()
    delivery_refs: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()


@runtime_checkable
class GatewayPersonRecords(Protocol):
    """The gateway's side of a person's records (``assistant_gateway.person_departure``)."""

    def withdraw_requests(self, person_id: str) -> int:
        """Withdraw waiting access requests for the person's work, made by them or for them to decide."""

    def hold(self, person_id: str, *, until: datetime) -> HeldPersonData:
        """Record the hold (keeping an earlier one that is still running) and move the folder."""

    def forget(self, person_id: str, *, actor_id: str) -> ForgottenRecords:
        """Delete and revoke what the gateway holds for the person (module docstring); call after withdrawing."""

    def held(self, person_id: str) -> HeldPersonData | None:
        """The person's hold, or None when nothing was ever held."""

    def restore(
        self,
        person_id: str,
        *,
        on_folder_restored: Callable[[], None] | None = None,
    ) -> HeldPersonData:
        """Move the held folder back, run optional locked identity callback, and mark restored."""


class PersonTeamDataRetryDisposition(StrEnum):
    """How ``person_lifecycle`` retries an unfinished ``team.delete_person_data`` call."""

    RETRY = "retry"
    UNCONFIRMED_BACKOFF = "unconfirmed_backoff"
    REFUSED_BACKOFF = "refused_backoff"


@dataclass(frozen=True)
class PersonTeamDataDeletionResult:
    """Outcome of deleting a departed person's blobs and dead-letter raw copies (``team.delete_person_data``)."""

    owners_removed: int = 0
    blobs_deleted: int = 0
    blobs_kept: int = 0
    dlq_copies_deleted: int = 0
    dlq_copies_kept: int = 0
    continuing_in_background: bool = False
    problem: str | None = None
    retry_disposition: PersonTeamDataRetryDisposition = PersonTeamDataRetryDisposition.RETRY


@runtime_checkable
class GatewayPersonTeamData(Protocol):
    """Tell the team services to delete a departed person's blobs and dead-letter raw copies."""

    async def delete_person_data(
        self, person_id: str, *, actor_person_id: str, delivery_refs: Sequence[str] = ()
    ) -> PersonTeamDataDeletionResult:
        """Send ``team.delete_person_data`` for ``person_id``, authorized for ``actor_person_id``."""


@dataclass(frozen=True)
class PersonStandingResult:
    """Result of calling ``svc.team.people.set_standing``."""

    outcome: PersonWorkOutcomeV1 | None = None
    refused_reason: str | None = None


@runtime_checkable
class GatewayPersonWork(Protocol):
    """Tell the team services a person's standing changed (``people.set_standing``)."""

    async def set_standing(
        self,
        person_id: str,
        *,
        expected_standing: PersonStanding,
        actor_person_id: str,
    ) -> PersonStandingResult:
        """Send ``people.set_standing``, signed for the acting administrator, and wait for the answer."""


@dataclass(frozen=True)
class GatewayPersonLifecycleSettings:
    team_id: str
    removed_data_retention_days: int


@dataclass
class _Reply:
    lines: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = [line for line in self.lines if line]
        if self.problems:
            lines.append("Not done (see the gateway and manager logs): " + " ".join(self.problems))
        return "\n".join(lines)


class GatewayPersonLifecycle:
    """The follow-up of ``/user disable|enable|remove|restore`` and of adding people (module docstring)."""

    def __init__(
        self,
        *,
        settings: GatewayPersonLifecycleSettings,
        identity: GatewayIdentityService,
        records: GatewayPersonRecords,
        work: GatewayPersonWork,
        broker: GatewaySecureBroker | None,
        person_schedules: GatewayPersonSchedules | None,
        clock: GatewayClock,
        setup: GatewayPersonSetup | None = None,
        team_data: GatewayPersonTeamData | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._setup = setup
        self._team_data = team_data
        self._settings = settings
        self._identity = identity
        self._records = records
        self._work = work
        self._broker = broker
        self._person_schedules = person_schedules
        self._clock = clock
        self._logger = logger or logging.getLogger(__name__)
        # Per-person backoff (retry_after_monotonic, current_backoff_seconds) when team_services refuses
        # a departure retry or no active administrator exists (C10).
        self._departure_retry_backoff: dict[str, tuple[float, float]] = {}
        # Consecutive non-transient unsigned refusal counts per departed person; cleared on success,
        # signed refusal reply, or person restoration.
        self._departure_unconfirmed_counts: dict[str, int] = {}

    # -- the commands ------------------------------------------------------------------

    async def set_enabled(
        self,
        *,
        actor: ResolvedGatewayUser | None,
        target: str,
        enabled: bool,
        channel_name: str | None,
        chat_scope: str,
    ) -> str:
        change = self._identity.set_user_enabled_status(
            actor=actor, target=target, enabled=enabled, channel_name=channel_name, chat_scope=chat_scope
        )
        if change.person_id is None or actor is None:
            return change.text
        if enabled:
            return await self._activated(actor, change)
        return await self._disabled(actor, change)

    async def remove(
        self, *, actor: ResolvedGatewayUser | None, target: str, channel_name: str | None, chat_scope: str
    ) -> str:
        change = self._identity.remove_user(actor=actor, target=target, channel_name=channel_name, chat_scope=chat_scope)
        if change.person_id is None or actor is None:
            return change.text
        return await self._removed(actor, change)

    async def restore(
        self, *, actor: ResolvedGatewayUser | None, target: str, channel_name: str | None, chat_scope: str
    ) -> str:
        person = self._identity.restorable_person(
            actor=actor, target=target, channel_name=channel_name, chat_scope=chat_scope
        )
        if isinstance(person, str) or actor is None:
            return person if isinstance(person, str) else ""
        person_id = person.canonical_user_id
        held = self._records.held(person_id)
        if held is None or not held.restorable(self._clock.now_utc()):
            return _nothing_to_restore(person.display_name, person_id, held)
        # CON-9 / C37: Hold person_departure_lock across restore_folder, identity.restore_user,
        # and mark_restored so a failure in restore_user rolls the folder back and never marks restored_at.
        restored_change: list[PersonChange] = []

        def _restore_identity() -> None:
            restored_change.append(self._identity.restore_user(actor=actor, person=person))

        try:
            try:
                restored = self._records.restore(person_id, on_folder_restored=_restore_identity)
            except TypeError:
                restored = self._records.restore(person_id)
                if not restored.already_restored and not restored.problem:
                    _restore_identity()
        except Exception:  # noqa: BLE001 - reported; nothing changed
            self._logger.exception(
                "Could not restore a removed person's held folder or standing. "
                "event=person_folder_restore_failed person_id=%s",
                person_id,
            )
            restored = HeldPersonData(hold_until=held.hold_until, problem="Their held folder could not be moved back.")
        if restored.already_restored:
            return f"{person.display_name} ({person_id}) was already restored by another request."
        if restored.problem:
            return f"{restored.problem} Nothing was restored; {person.display_name} is still removed."
        change = restored_change[0] if restored_change else self._identity.restore_user(actor=actor, person=person)
        return await self._activated(actor, change, restored_folder=restored.folder_moved)

    async def after_added(
        self,
        actor: ResolvedGatewayUser | None,
        change: PersonChange,
        choices: PersonSetupChoices | None = None,
    ) -> str:
        """The follow-up of adding someone (``/user <id>``, ``/user invite``): new, or added back."""

        if actor is None or change.person_id is None or not change.became_active:
            return change.text
        # CON-1: Clear any stale purged_at hold row under person_departure_lock so a future
        # second removal never mistakes an earlier purge for the new removal.
        self._clear_purged_hold(change.person_id)
        text = await self._activated(actor, change)
        if self._setup is None:
            return text
        view = self._setup.set_up(
            change.person_id,
            choices or PersonSetupChoices(),
            actor_id=actor.user.canonical_user_id,
            new_person=change.previous is None,
        )
        report = settings_report(
            view,
            display_name=change.display_name,
            role="member",
            added_through=change.added_through,
            timezone=self._identity.timezone_for_user(change.person_id),
        )
        return "\n".join([text, "", *report])

    def set_team_keys(
        self,
        *,
        actor: ResolvedGatewayUser | None,
        target: str,
        allowed: bool,
        channel_name: str | None,
        chat_scope: str,
    ) -> str:
        """``/user team-keys <person> on|off``: may their work use the team's model keys (administrators decide)."""

        person, refusal = self._identity.team_keys_target(
            actor=actor, target=target, channel_name=channel_name, chat_scope=chat_scope
        )
        if refusal is not None or person is None or actor is None:
            return refusal or f"User not found: {target}"
        if self._setup is None:
            return "This gateway has no access store, so people's model settings cannot be changed here."
        view = self._setup.set_team_keys(person.canonical_user_id, allowed, actor_id=actor.user.canonical_user_id)
        effect = (
            "Their agents may use the team's model keys from their next request."
            if allowed
            else "From their next request, their agents use only their own model or keys; without one, their "
            "requests do not run and they are told to set it up with /auth model me."
        )
        return "\n".join([f"Updated {person.display_name} ({person.canonical_user_id}). {effect}", *settings_lines(view)])

    def settings_lines(self, person_id: str) -> list[str]:
        """How the person is set up, for ``/user status`` (empty without an access store)."""

        return settings_lines(self._setup.describe(person_id)) if self._setup is not None else []

    # -- what follows ------------------------------------------------------------------------

    @property
    def _retention_days(self) -> int:
        return max(0, int(self._settings.removed_data_retention_days))

    async def _disabled(self, actor: ResolvedGatewayUser, change: PersonChange) -> str:
        person_id = str(change.person_id)
        reply = _Reply([change.text])
        withdrawn = self._withdraw(person_id, reply)
        delivery_refs = self._record_departure_refs(person_id, actor_id=actor.user.canonical_user_id)
        # COR-8: call people.set_standing BEFORE team.delete_person_data so stop_for_person counts
        # withdrawn queued tasks accurately and writes restart barriers before remaining cleanup.
        outcome = await self._set_standing_on_team_services(actor, person_id, PersonStanding.DISABLED, reply)
        await self._delete_team_data(actor, person_id, reply, delivery_refs=delivery_refs)
        reply.lines += _work_lines(outcome, removed=False, withdrawn=withdrawn)
        reply.lines.append(
            "Kept: their folder, memory, conversations, access grants, linked accounts and sign-ins. Enabling "
            "them again reinstalls their memory-review schedules; the schedules deleted now do not come back."
        )
        return reply.text()

    async def _removed(self, actor: ResolvedGatewayUser, change: PersonChange) -> str:
        person_id = str(change.person_id)
        reply = _Reply([change.text])
        until = self._clock.now_utc() + timedelta(days=self._retention_days)
        held = self._hold(person_id, until, reply)
        withdrawn = self._withdraw(person_id, reply)
        pre_refs = self._record_departure_refs(person_id, actor_id=actor.user.canonical_user_id)
        forgotten = self._forget(actor, person_id, reply)
        delivery_refs = tuple(sorted(set(pre_refs) | set(forgotten.delivery_refs) | set(self._delivery_refs_for(person_id))))
        # CON-1 / COR-8: call people.set_standing BEFORE team.delete_person_data when the fresh
        # hold row is recorded; if _hold failed, skip people.set_standing(REMOVED) so a stale
        # purged_at row cannot destroy new data before the admin retries /user remove.
        outcome: PersonWorkOutcomeV1 | None = None
        if held is not None:
            outcome = await self._set_standing_on_team_services(actor, person_id, PersonStanding.REMOVED, reply)
        await self._delete_team_data(actor, person_id, reply, delivery_refs=delivery_refs)
        credentials = await self._delete_credentials(person_id, forgotten, reply)
        reply.lines += _work_lines(outcome, removed=True, withdrawn=withdrawn)
        reply.lines.append(_deleted_line(forgotten, credentials))
        reply.lines.append(_broker_line(credentials))
        if held is not None:
            reply.lines.append(
                f"Held until {held.hold_until.strftime(_DATE_FORMAT)}, then deleted: their folder, personal "
                f"memory, own knowledge pages and conversations. /user restore {person_id} brings them back until then."
            )
        reply.lines.append(_KEPT_ON_REMOVAL)
        return reply.text()

    async def _activated(
        self, actor: ResolvedGatewayUser, change: PersonChange, *, restored_folder: bool = False
    ) -> str:
        person_id = str(change.person_id)
        # Clear any unconfirmed departure delivery_refs so upkeep never deletes copies for a person who returned.
        self._confirm_delivery_refs_deleted(person_id)
        reply = _Reply([change.text])
        if restored_folder:
            reply.lines.append("Restored their folder.")
        elif change.previous is PersonStanding.REMOVED:
            self._restore_held(person_id, reply)
        if change.previous is PersonStanding.REMOVED:
            # Only a removed person has records team services holds.
            outcome = await self._set_standing_on_team_services(actor, person_id, PersonStanding.ACTIVE, reply)
            if outcome is not None and outcome.restored_record_count:
                reply.lines.append(
                    f"Restored {outcome.restored_record_count} record(s) of their personal memory, own knowledge pages and conversations."
                )
        if self._person_schedules is not None:
            await self._person_schedules.ensure_person_schedules(person_id)
            reply.lines.append("Their memory-review schedules are installed.")
        if change.previous in (PersonStanding.DISABLED, PersonStanding.REMOVED):
            reply.lines.append("Tasks, schedules and objectives stopped when they left do not come back.")
        if change.previous is PersonStanding.REMOVED:
            reply.lines.append(_SIGN_IN_AGAIN)
        return reply.text()

    # -- steps --------------------------------------------------------------------------------

    def _withdraw(self, person_id: str, reply: _Reply) -> int:
        try:
            return self._records.withdraw_requests(person_id)
        except Exception:  # noqa: BLE001 - reported in the reply
            self._logger.exception(
                "Could not withdraw a departing person's access requests. "
                "event=person_requests_withdraw_failed person_id=%s",
                person_id,
            )
            reply.problems.append("Their waiting access requests could not be withdrawn.")
            return 0

    def _clear_purged_hold(self, person_id: str) -> None:
        clear_fn = getattr(self._records, "clear_purged_hold", None)
        if clear_fn is None:
            return
        try:
            clear_fn(person_id)
        except Exception:  # noqa: BLE001 - logged; _hold_records_with_deps also guards stale purged_at
            self._logger.warning(
                "Could not clear a stale purged hold row while re-adding a person. "
                "event=person_purged_hold_clear_failed person_id=%s",
                person_id,
                exc_info=True,
            )

    def _hold(self, person_id: str, until: datetime, reply: _Reply) -> HeldPersonData | None:
        try:
            held = self._records.hold(person_id, until=until)
        except Exception:  # noqa: BLE001 - reported; the manager then keeps memory, own knowledge pages and conversations in place
            self._logger.exception(
                "Could not record the hold of a removed person's data. event=person_hold_failed person_id=%s",
                person_id,
            )
            reply.problems.append(
                f"Their data could not be put on hold, so their folder, memory, own knowledge pages and conversations stay in place; "
                f"run /user remove {person_id} again."
            )
            return None
        if held.problem:
            reply.problems.append(held.problem)
        return held

    def _forget(self, actor: ResolvedGatewayUser, person_id: str, reply: _Reply) -> ForgottenRecords:
        try:
            forgotten = self._records.forget(person_id, actor_id=actor.user.canonical_user_id)
        except Exception:  # noqa: BLE001 - reported in the reply
            self._logger.exception(
                "Could not delete a removed person's gateway records. event=person_records_forget_failed person_id=%s",
                person_id,
            )
            reply.problems.append(f"Their sessions, grants and links could not be deleted; run /user remove {person_id} again.")
            return ForgottenRecords()
        reply.problems.extend(forgotten.problems)
        return forgotten

    def _record_departure_refs(self, person_id: str, *, actor_id: str) -> tuple[str, ...]:
        recorder = getattr(self._records, "record_pending_delivery_refs", None)
        if recorder is None:
            return self._delivery_refs_for(person_id)
        try:
            return tuple(recorder(person_id, actor_id=actor_id))
        except Exception:  # noqa: BLE001 - logged; still attempt immediate send with live refs
            self._logger.exception(
                "Could not persist a departing person's delivery references before sending. "
                "event=person_delivery_refs_record_failed person_id=%s",
                person_id,
            )
            return self._delivery_refs_for(person_id)

    def _delivery_refs_for(self, person_id: str) -> tuple[str, ...]:
        getter = getattr(self._records, "delivery_refs_for", None)
        if getter is None:
            return ()
        try:
            return tuple(getter(person_id))
        except Exception:  # noqa: BLE001 - logged; team_services still deletes by person_ref/person_id
            self._logger.exception(
                "Could not read a departing person's delivery references. "
                "event=person_delivery_refs_read_failed person_id=%s",
                person_id,
            )
            return ()

    def _list_pending_delivery_refs(self) -> list[PendingDepartureRefsRecord]:
        lister = getattr(self._records, "list_pending_delivery_refs", None)
        if lister is None:
            return []
        try:
            return list(lister())
        except Exception:  # noqa: BLE001 - logged; next upkeep tick retries
            self._logger.exception(
                "Could not list pending departed-person delivery references for retry. "
                "event=person_delivery_refs_list_failed team=%s",
                self._settings.team_id,
            )
            return []

    def _clear_departure_refusal_state(self, person_id: str) -> None:
        self._departure_retry_backoff.pop(person_id, None)
        self._departure_unconfirmed_counts.pop(person_id, None)
        clear_fn = getattr(self._team_data, "clear_refusal_state", None)
        if callable(clear_fn):
            clear_fn(person_id)

    def _confirm_delivery_refs_deleted(
        self,
        person_id: str,
        *,
        deleted_refs: Sequence[str] | None = None,
    ) -> None:
        self._clear_departure_refusal_state(person_id)
        confirmer = getattr(self._records, "confirm_delivery_refs_deleted", None)
        if confirmer is None:
            return
        try:
            if deleted_refs is None:
                confirmer(person_id)
            else:
                try:
                    confirmer(person_id, deleted_refs=deleted_refs)
                except TypeError:
                    confirmer(person_id)
        except Exception:  # noqa: BLE001 - logged; harmless on next retry
            self._logger.exception(
                "Could not clear persisted departing-person delivery references after confirmation. "
                "event=person_delivery_refs_clear_failed person_id=%s",
                person_id,
            )

    def _record_departure_retry_backoff(
        self,
        person_id: str,
        *,
        now_m: float,
        base_seconds: float,
        max_seconds: float,
    ) -> float:
        previous = self._departure_retry_backoff.get(person_id)
        delay = base_seconds if previous is None else min(previous[1] * 2.0, max_seconds)
        self._departure_retry_backoff[person_id] = (now_m + delay, delay)
        return delay

    async def _retry_one_pending_departure_row(
        self,
        row: PendingDepartureRefsRecord,
        *,
        now_m: float,
        refused_backoff_seconds: float,
        max_refused_backoff_seconds: float,
        refusal_alert_after: int = DEFAULT_REFUSAL_ALERT_AFTER,
    ) -> bool:
        assert self._team_data is not None
        if self._identity.team_standing(row.person_id) is PersonStanding.ACTIVE:
            self._confirm_delivery_refs_deleted(row.person_id)
            return True
        backoff = self._departure_retry_backoff.get(row.person_id)
        if backoff is not None and backoff[0] > now_m:
            return False
        actor_id = self._identity.team_administrator(row.actor_person_id)
        if actor_id is None:
            delay = self._record_departure_retry_backoff(
                row.person_id,
                now_m=now_m,
                base_seconds=refused_backoff_seconds,
                max_seconds=max_refused_backoff_seconds,
            )
            self._logger.error(
                "No active administrator is available to retry deleting a departed person's delivery references; "
                "skipping send and backing off. event=person_delivery_refs_retry_no_administrator "
                "person_id=%s preferred_actor=%s team=%s backoff_seconds=%.0f",
                row.person_id,
                row.actor_person_id,
                self._settings.team_id,
                delay,
            )
            return False
        refs = tuple(sorted(set(row.delivery_refs) | set(self._delivery_refs_for(row.person_id))))
        result = await self._team_data.delete_person_data(
            row.person_id,
            actor_person_id=actor_id,
            delivery_refs=refs,
        )
        if result.problem is None:
            self._confirm_delivery_refs_deleted(row.person_id, deleted_refs=refs)
            self._logger.info(
                "Confirmed pending departed-person delivery references with team services on retry. "
                "event=person_delivery_refs_retry_confirmed person_id=%s actor_person_id=%s refs=%d",
                row.person_id,
                actor_id,
                len(refs),
            )
            return True
        if result.retry_disposition is PersonTeamDataRetryDisposition.REFUSED_BACKOFF:
            self._departure_unconfirmed_counts.pop(row.person_id, None)
            delay = self._record_departure_retry_backoff(
                row.person_id,
                now_m=now_m,
                base_seconds=refused_backoff_seconds,
                max_seconds=max_refused_backoff_seconds,
            )
            self._logger.error(
                "Team services refused retrying departed-person delivery references; backing off. "
                "event=person_delivery_refs_retry_refused person_id=%s actor_person_id=%s "
                "backoff_seconds=%.0f message=%s",
                row.person_id,
                actor_id,
                delay,
                result.problem,
            )
        elif result.retry_disposition is PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF:
            delay = self._record_departure_retry_backoff(
                row.person_id,
                now_m=now_m,
                base_seconds=refused_backoff_seconds,
                max_seconds=max_refused_backoff_seconds,
            )
            count = self._departure_unconfirmed_counts.get(row.person_id, 0) + 1
            self._departure_unconfirmed_counts[row.person_id] = count
            alert_after = max(1, int(refusal_alert_after))
            if count < alert_after:
                self._logger.warning(
                    "Retrying departed-person delivery references received an unsigned refusal header; backing off. "
                    "event=person_delivery_refs_retry_unconfirmed person_id=%s actor_person_id=%s "
                    "consecutive_refusals=%d backoff_seconds=%.0f message=%s",
                    row.person_id,
                    actor_id,
                    count,
                    delay,
                    result.problem,
                )
            else:
                self._logger.error(
                    "Retrying departed-person delivery references keeps receiving an unsigned refusal header; "
                    "continuing to back off. event=person_delivery_refs_retry_repeated_refusal "
                    "person_id=%s actor_person_id=%s consecutive_refusals=%d backoff_seconds=%.0f message=%s",
                    row.person_id,
                    actor_id,
                    count,
                    delay,
                    result.problem,
                )
        return False

    async def retry_pending_departure_refs(
        self,
        *,
        now_monotonic: float | None = None,
        refused_backoff_seconds: float = 300.0,
        max_refused_backoff_seconds: float = 3600.0,
        refusal_alert_after: int = DEFAULT_REFUSAL_ALERT_AFTER,
    ) -> int:
        """Resend any unconfirmed departed-person ``delivery_refs`` to team services (gateway startup/upkeep, C08/C10).

        Returns the number of pending person rows confirmed and cleared (or dropped because the person became active).
        """

        if self._team_data is None:
            return 0
        pending_rows = self._list_pending_delivery_refs()
        if not pending_rows:
            self._departure_retry_backoff.clear()
            self._departure_unconfirmed_counts.clear()
            return 0
        now_m = time.monotonic() if now_monotonic is None else now_monotonic
        cleared = 0
        for row in pending_rows:
            try:
                if await self._retry_one_pending_departure_row(
                    row,
                    now_m=now_m,
                    refused_backoff_seconds=refused_backoff_seconds,
                    max_refused_backoff_seconds=max_refused_backoff_seconds,
                    refusal_alert_after=refusal_alert_after,
                ):
                    cleared += 1
            except Exception:  # noqa: BLE001 - logged; remaining rows and next upkeep tick continue (C10)
                self._logger.exception(
                    "Could not process pending departed-person delivery references retry row. "
                    "event=person_delivery_refs_retry_failed person_id=%s",
                    row.person_id,
                )
        return cleared

    def _next_departure_retry_delay(
        self,
        pending_rows: Sequence[PendingDepartureRefsRecord],
        *,
        now_m: float,
        retry_interval_seconds: float,
        idle_interval_seconds: float,
    ) -> float:
        if not pending_rows:
            return idle_interval_seconds
        next_due: float | None = None
        for row in pending_rows:
            backoff = self._departure_retry_backoff.get(row.person_id)
            if backoff is None or backoff[0] <= now_m:
                return retry_interval_seconds
            wait = backoff[0] - now_m
            next_due = wait if next_due is None else min(next_due, wait)
        if next_due is None:
            return idle_interval_seconds
        return min(idle_interval_seconds, max(retry_interval_seconds, next_due))

    async def run_pending_departure_refs_loop(
        self,
        stop_event: asyncio.Event,
        *,
        retry_interval_seconds: float = 60.0,
        idle_interval_seconds: float = 300.0,
        refused_backoff_seconds: float = 300.0,
    ) -> None:
        """Retry pending departed-person delivery references at gateway start and during periodic upkeep (C08/C10)."""

        while not stop_event.is_set():
            delay = retry_interval_seconds
            try:
                await self.retry_pending_departure_refs(refused_backoff_seconds=refused_backoff_seconds)
                pending_rows = self._list_pending_delivery_refs()
                delay = self._next_departure_retry_delay(
                    pending_rows,
                    now_m=time.monotonic(),
                    retry_interval_seconds=retry_interval_seconds,
                    idle_interval_seconds=idle_interval_seconds,
                )
            except Exception:  # noqa: BLE001 - loop must survive transient errors until gateway stops (C10)
                self._logger.exception(
                    "Unexpected error in pending departed-person delivery references retry loop; continuing. "
                    "event=person_delivery_refs_loop_error team=%s",
                    self._settings.team_id,
                )
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=delay)
            except asyncio.TimeoutError:
                continue

    async def _delete_team_data(
        self,
        actor: ResolvedGatewayUser,
        person_id: str,
        reply: _Reply,
        *,
        delivery_refs: Sequence[str] = (),
    ) -> PersonTeamDataDeletionResult | None:
        if self._team_data is None:
            return None
        try:
            if delivery_refs:
                result = await self._team_data.delete_person_data(
                    person_id, actor_person_id=actor.user.canonical_user_id, delivery_refs=delivery_refs
                )
            else:
                result = await self._team_data.delete_person_data(
                    person_id, actor_person_id=actor.user.canonical_user_id
                )
        except Exception:  # noqa: BLE001 - reported in the reply; team_services upkeep retries
            self._logger.exception(
                "Could not ask the team services to delete a departed person's team data. "
                "event=person_team_data_delete_failed person_id=%s",
                person_id,
            )
            reply.problems.append(
                "Their temporary blob storage and set-aside message copies could not be cleared yet; "
                "the team services will retry automatically."
            )
            return None
        if result.problem:
            if result.retry_disposition is PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF:
                self._departure_unconfirmed_counts[person_id] = (
                    self._departure_unconfirmed_counts.get(person_id, 0) + 1
                )
            elif result.retry_disposition is PersonTeamDataRetryDisposition.REFUSED_BACKOFF:
                self._departure_unconfirmed_counts.pop(person_id, None)
            reply.problems.append(result.problem)
        else:
            self._confirm_delivery_refs_deleted(person_id, deleted_refs=delivery_refs)
        return result

    async def _delete_credentials(
        self, person_id: str, forgotten: ForgottenRecords, reply: _Reply
    ) -> PersonCredentialDeletionResultV1 | None:
        broker = self._broker
        if broker is None or not broker.available:
            if forgotten.credential_keys:
                reply.problems.append("The secure broker is not available, so their stored credentials were not deleted.")
            return None
        request = PersonCredentialDeletionV1(
            team_id=self._settings.team_id, person_id=person_id, credential_keys=forgotten.credential_keys
        )
        try:
            result = PersonCredentialDeletionResultV1.model_validate(await broker.delete_person_credentials(request))
        except Exception:  # noqa: BLE001 - reported in the reply
            self._logger.exception(
                "The broker could not delete a removed person's credentials. "
                "event=person_credentials_delete_failed person_id=%s",
                person_id,
            )
            reply.problems.append(f"Their stored credentials could not be deleted; run /user remove {person_id} again.")
            return None
        reply.problems.extend(_credential_problems(result, person_id))
        return result

    def _restore_held(self, person_id: str, reply: _Reply) -> None:
        held = self._records.held(person_id)
        if held is None or not held.restorable(self._clock.now_utc()):
            return
        try:
            restored = self._records.restore(person_id)
        except Exception:  # noqa: BLE001 - reported in the reply
            self._logger.exception(
                "Could not restore a person's held folder. event=person_folder_restore_failed person_id=%s",
                person_id,
            )
            reply.problems.append("Their held folder could not be moved back.")
            return
        if restored.problem:
            reply.problems.append(restored.problem)
        elif restored.folder_moved:
            reply.lines.append("Restored their folder.")

    async def _set_standing_on_team_services(
        self, actor: ResolvedGatewayUser, person_id: str, standing: PersonStanding, reply: _Reply
    ) -> PersonWorkOutcomeV1 | None:
        try:
            result = await self._work.set_standing(
                person_id,
                expected_standing=standing,
                actor_person_id=actor.user.canonical_user_id,
            )
        except GatewayAuthorityTokenUnavailable as exc:
            self._logger.warning(
                "Could not sign a person standing command yet; nothing was sent. "
                "event=person_standing_signer_unavailable person_id=%s standing=%s error=%s",
                person_id,
                standing.value,
                exc,
            )
            reply.problems.append(SIGNER_UNAVAILABLE_USER_MESSAGE)
            reply.lines.append(
                _TEAM_SERVICES_RESTORE_NOT_CONFIRMED
                if standing is PersonStanding.ACTIVE
                else _TEAM_SERVICES_NOT_CONFIRMED
            )
            return None
        except (RuntimeError, TimeoutError) as exc:
            self._logger.warning(
                "Team services did not confirm a person standing change yet. event=person_standing_unconfirmed "
                "person_id=%s standing=%s error=%s",
                person_id,
                standing.value,
                exc,
            )
            reply.lines.append(
                _TEAM_SERVICES_RESTORE_NOT_CONFIRMED
                if standing is PersonStanding.ACTIVE
                else _TEAM_SERVICES_NOT_CONFIRMED
            )
            return None
        if result.refused_reason is not None or result.outcome is None:
            reason = result.refused_reason or "refused"
            self._logger.warning(
                "Team services refused a person standing change. event=person_standing_refused "
                "person_id=%s standing=%s reason=%s",
                person_id,
                standing.value,
                reason,
            )
            reply.problems.append(f"The team services refused the change ({reason}).")
            return None
        outcome = result.outcome
        if outcome.problems:
            self._logger.warning(
                "Team services reported problems with a person standing change. event=person_standing_problems "
                "person_id=%s standing=%s problems=%s",
                person_id,
                standing.value,
                " | ".join(outcome.problems),
            )
        reply.problems.extend(outcome.problems)
        return outcome


# -- reply text ------------------------------------------------------------------------------


def _work_lines(outcome: PersonWorkOutcomeV1 | None, *, removed: bool, withdrawn: int) -> list[str]:
    lines: list[str] = []
    if outcome is not None:
        objectives = "stopped and deleted" if removed else "stopped; kept, paused"
        lines.append(
            f"Stopped: {outcome.tasks_stopped} running or queued task(s) and {outcome.objectives_stopped} "
            f"objective(s) ({objectives}). Deleted: {outcome.schedules_deleted} schedule(s)."
        )
        if removed:
            sandbox = " and their OpenShell sandbox" if outcome.sandbox_deleted else ""
            lines.append(
                f"Deleted by the manager: {outcome.task_records_deleted} task record(s), "
                f"{outcome.objectives_deleted} objective(s), {outcome.memory_review_jobs_deleted} memory-review "
                f"job(s){sandbox}; {outcome.held_record_count} record(s) of memory, own knowledge pages and conversations are held."
            )
        if outcome.team_schedules_moved:
            names = ", ".join(item.schedule_name or item.schedule_id for item in outcome.team_schedules_moved)
            owner = outcome.team_schedules_moved[0].new_owner_person_id
            lines.append(f"The team schedules they owned now run for {owner}: {names}.")
    if withdrawn:
        lines.append(f"Withdrawn: {withdrawn} waiting access request(s).")
    return lines


def _deleted_line(forgotten: ForgottenRecords, credentials: PersonCredentialDeletionResultV1 | None) -> str:
    deleted_credentials = len(credentials.deleted) if credentials is not None else 0
    return (
        f"Deleted now: {forgotten.sessions} chat session(s) and their Web Chat history and sign-ins, "
        f"{forgotten.grants_revoked} grant(s) for their work or given by them, {forgotten.links_revoked} personal "
        f"account link(s) and {deleted_credentials} stored credential(s), {forgotten.requests_deleted} request(s), "
        f"{forgotten.notices_deleted} notice(s) and their starter-profile choice."
    )


def _services(services: tuple[SignInService, ...]) -> str:
    labels = [service.label for service in services]
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def _broker_line(credentials: PersonCredentialDeletionResultV1 | None) -> str:
    """What the broker deleted besides stored credentials; empty when it deleted nothing more."""

    if credentials is None:
        return ""
    deleted: list[str] = []
    if credentials.sign_ins_deleted:
        deleted.append(f"their {_services(credentials.sign_ins_deleted)} sign-in(s)")
    if credentials.folder is CredentialsFolderOutcome.DELETED:
        deleted.append("their private credentials folder")
    return f"Deleted by the broker: {' and '.join(deleted)}." if deleted else ""


def _credential_problems(result: PersonCredentialDeletionResultV1, person_id: str) -> list[str]:
    problems: list[str] = []
    if result.failed:
        problems.append(f"{len(result.failed)} of their stored credentials could not be deleted.")
    if result.sign_ins_failed:
        problems.append(
            f"Their {_services(result.sign_ins_failed)} sign-in(s) could not be deleted, so their private "
            f"credentials folder is kept for now; run /user remove {person_id} again."
        )
    if result.folder is CredentialsFolderOutcome.FAILED:
        problems.append(f"Their private credentials folder could not be deleted; run /user remove {person_id} again.")
    return problems


def _nothing_to_restore(name: str, person_id: str, held: HeldPersonData | None) -> str:
    fresh = f'Adding them back (/user <external_user_id> "{name}" or /user invite {person_id}) starts fresh.'
    if held is None or held.restored:
        return f"No data is held for {name} ({person_id}), so there is nothing to restore. {fresh}"
    return (
        f"The folder, memory, own knowledge pages and conversations {name} ({person_id}) had when they were removed were held until "
        f"{held.hold_until.strftime(_DATE_FORMAT)}; they can no longer be restored, and the next maintenance run "
        f"deletes them if it has not already. {fresh}"
    )


__all__ = [
    "ForgottenRecords",
    "GatewayPersonLifecycle",
    "GatewayPersonLifecycleSettings",
    "GatewayPersonRecords",
    "GatewayPersonTeamData",
    "GatewayPersonWork",
    "HeldPersonData",
    "PersonStandingResult",
    "PersonTeamDataDeletionResult",
    "PersonTeamDataRetryDisposition",
]
