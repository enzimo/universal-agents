"""The gateway's side of a person's records when they are disabled, removed or restored.

Implements ``GatewayPersonRecords`` for ``person_lifecycle`` over the stores
the gateway already owns or opens:

- its own database (``GatewayStateStore.forget_person_records``): chat
  sessions, Web Chat history, sign-ins and preferences, the setup pages their
  tasks waited on with any results still kept for those tasks (without the
  chat a kept result could never be sent, and the person's tasks end with
  their removal; ``tool_setup.GatewayToolSetups``), and the chat upload
  files of the deleted attachment rows (deleted only inside the uploads
  folder, never through a link);
- the access store: waiting access requests are withdrawn through
  ``AccessRequests.withdraw`` (so pending hand-downs are refused and the Inbox
  card closes); on removal the grants for the person's work, grants to them
  and grants they gave (including shares of their folder) are revoked with
  their hand-downs, their personal account links are revoked, and their
  requests, notices and starter-profile choice are deleted. Revoked grants and
  links stay as inert rows beside the access event log, which is the audit
  record;
- the hold record (``storage.person_departure_repository``) and the person's
  folder (``access_control.held_person_folders``), moved to the holding area
  and back. A purge of an expired hold here deletes the held conversation
  artifact files with the held records, as the manager's purge does.

Every path comes from the instance layout.
"""

from __future__ import annotations

import asyncio
import logging
import stat
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from access_control.folders import FOLDER_ROOT_USERS
from access_control.held_person_folders import (
    hold_folder,
    purge_folder,
    purge_held_artifact_files,
    restore_folder,
)
from access_control.requests import AccessRequests
from ua_kernel.safe_open import UnsafePath
from assistant_gateway.application.identity_service import GatewayIdentityService
from assistant_gateway.application.person_lifecycle import (
    ForgottenRecords,
    GatewayPersonLifecycle,
    GatewayPersonLifecycleSettings,
    GatewayPersonTeamData,
    GatewayPersonWork,
    HeldPersonData,
    PersonStandingResult,
    PersonTeamDataDeletionResult,
    PersonTeamDataRetryDisposition,
)
from assistant_gateway.application.ports import GatewayClock, GatewayPersonSchedules, GatewaySecureBroker
from assistant_gateway.application.team_commands import (
    DEFAULT_REFUSAL_ALERT_AFTER,
    DEFAULT_TRANSIENT_REFUSAL_ALERT_AFTER,
    TRANSIENT_REFUSAL_CODES,
    GatewayPersonReferences,
    GatewayTeamCommandService,
    PersonCopyNotCurrent,
    TeamCommandRefused,
)
from ua_kernel.team_services_errors import TeamServicesUnavailable
from runtime_settings.instance_config import GatewayInstanceConfig
from ua_kernel.gateway_domain.identity import PendingDepartureRefsRecord
from assistant_gateway.personal_setup import GatewayPersonalSetup
from assistant_gateway.person_setup import GatewayPersonSetupStore
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.access_v2 import (
    AccessRequestStatus,
    AccessRequestV1,
    GrantKind,
    GrantStatus,
    GrantV1,
    LinkOwnerKind,
    PersonStanding,
    SubjectKind,
    SubjectRefV1,
)
from custom_messages.contracts.control_v1 import MovedTeamScheduleV1, PersonWorkOutcomeV1
from ua_kernel.instance_layout import InstanceLayout, person_folder_name
from storage.access_repository import AccessRepository
from storage.person_departure_repository import PersonDepartureRepository, PersonHold

if TYPE_CHECKING:
    from custom_transport.protocol1.delivery_refs import DeliveryRefs

logger = logging.getLogger(__name__)

WITHDRAWN_BECAUSE_DEPARTED = "The person this request concerns can no longer use the team."
_LIVE_GRANT_STATES = frozenset({GrantStatus.ACTIVE, GrantStatus.PENDING})


def request_concerns(request: AccessRequestV1, person_id: str) -> bool:
    """Whether a request is for the person's work, made by them, or waits for them to decide it."""

    owner = request.change.owner_person_id if request.change is not None else None
    return person_id in {request.person_id, request.requested_by_person_id, owner}


def grant_concerns(grant: GrantV1, person_id: str) -> bool:
    """Whether an access grant serves the person's work, is theirs, was given by them, or shares their folder.

    Blocks are never revoked here: a block an administrator placed keeps
    protecting the team after that administrator leaves.
    """

    if grant.kind is not GrantKind.ACCESS:
        return False
    person = SubjectRefV1(kind=SubjectKind.USER, id=person_id)
    home = f"{FOLDER_ROOT_USERS}/{person_folder_name(person_id)}"
    in_home = grant.target.id == home or grant.target.id.startswith(home + "/")
    return grant.for_person_id == person_id or grant.subject == person or grant.granted_by == person or in_home


class GatewayPersonDeparture:
    """``GatewayPersonRecords`` over the gateway's stores (module docstring)."""

    def __init__(
        self,
        *,
        state_store: GatewayStateStore,
        access: Callable[[], AccessRepository],
        requests: Callable[[], AccessRequests],
        departures: Callable[[], PersonDepartureRepository],
        layout: InstanceLayout,
        team_id: str,
        clock: GatewayClock,
        delivery_refs: DeliveryRefs | None = None,
    ) -> None:
        self._state_store = state_store
        self._access = access
        self._requests = requests
        self._departures = departures
        self._layout = layout
        self._team_id = team_id
        self._clock = clock
        self._delivery_refs = delivery_refs

    def _ensure_delivery_refs(self) -> DeliveryRefs | None:
        if self._delivery_refs is not None:
            return self._delivery_refs
        try:
            from custom_transport.protocol1.delivery_refs import DeliveryRefs as _DeliveryRefs

            self._delivery_refs = _DeliveryRefs.load(self._layout, self._team_id)
        except Exception as exc:  # noqa: BLE001 - caller decides whether missing key blocks deletion
            logger.debug("DeliveryRefs unavailable for team=%s: %s", self._team_id, exc)
            return None
        return self._delivery_refs

    def _compute_delivery_refs(self, session_keys: Iterable[str]) -> tuple[str, ...]:
        refs_key = self._ensure_delivery_refs()
        if refs_key is None:
            return ()
        return tuple(sorted({refs_key.ref(sk) for sk in session_keys if sk}))

    def record_pending_delivery_refs(self, person_id: str, *, actor_id: str) -> tuple[str, ...]:
        """Compute and persist unconfirmed delivery references in the gateway's own store (F9, C01, C08).

        Stored per ``(team_id, person_id)`` independently of any hold row, so both disable and
        remove (even when holding fails) keep the references until team services confirm.
        """

        live_refs = self._compute_delivery_refs(self._state_store.list_person_session_keys(person_id))
        return self._state_store.record_pending_departure_refs(
            self._team_id, person_id, live_refs, actor_person_id=actor_id
        )

    def delivery_refs_for(self, person_id: str) -> tuple[str, ...]:
        """Compute current delivery references from sessions and scheduled targets plus any pending in the gateway store."""

        live_refs = self._compute_delivery_refs(self._state_store.list_person_session_keys(person_id))
        pending = self._state_store.get_pending_departure_refs(self._team_id, person_id)
        return tuple(sorted(set(live_refs) | set(pending)))

    def list_pending_delivery_refs(self) -> list[PendingDepartureRefsRecord]:
        """Return all unconfirmed departing-person delivery references waiting for gateway retry (C08)."""

        return self._state_store.list_pending_departure_refs(self._team_id)

    def confirm_delivery_refs_deleted(
        self,
        person_id: str,
        *,
        deleted_refs: Sequence[str] | None = None,
    ) -> tuple[str, ...]:
        """Remove confirmed unconfirmed delivery references (or all when ``deleted_refs is None``, F18)."""

        return self._state_store.clear_pending_departure_refs(
            self._team_id, person_id, deleted_refs=deleted_refs
        )

    # -- requests ---------------------------------------------------------------------

    def withdraw_requests(self, person_id: str) -> int:
        requests = self._requests()
        waiting = [
            request
            for request in self._access().list_requests(self._team_id, status=AccessRequestStatus.WAITING)
            if request_concerns(request, person_id)
        ]
        for request in waiting:
            requests.withdraw(request.request_id, why=WITHDRAWN_BECAUSE_DEPARTED)
        if waiting:
            logger.info(
                "Withdrew a departing person's waiting access requests. event=person_requests_withdrawn "
                "person_id=%s requests=%d",
                person_id,
                len(waiting),
            )
        return len(waiting)

    # -- removal ----------------------------------------------------------------------

    def forget(self, person_id: str, *, actor_id: str) -> ForgottenRecords:
        # C01 / C08 / F19: Compute and persist delivery_refs in the gateway-owned store BEFORE
        # deleting sessions. If delivery-ref.key.json is unavailable while the person still has
        # session keys, refuse deletion so those session keys are never lost before their
        # dr_-only DLQ copies can be purged.
        session_keys = self._state_store.list_person_session_keys(person_id)
        if session_keys and self._ensure_delivery_refs() is None:
            raise RuntimeError(
                f"Cannot forget gateway records for {person_id}: delivery-ref.key.json is unavailable, "
                f"so {len(session_keys)} session key(s) cannot be converted to delivery references yet."
            )
        pre_refs = self._compute_delivery_refs(session_keys)
        persisted_refs = self._state_store.record_pending_departure_refs(
            self._team_id, person_id, pre_refs, actor_person_id=actor_id
        )
        deleted = self._state_store.forget_person_records(person_id)
        computed_refs = self._compute_delivery_refs(deleted.session_keys)
        if set(computed_refs) - set(persisted_refs):
            persisted_refs = self._state_store.record_pending_departure_refs(
                self._team_id, person_id, computed_refs, actor_person_id=actor_id
            )
        all_delivery_refs = tuple(sorted(set(pre_refs) | set(computed_refs) | set(persisted_refs)))
        problems = self._delete_uploads(deleted.attachment_paths)
        access = self._access()
        actor = SubjectRefV1(kind=SubjectKind.USER, id=actor_id)
        now = self._clock.now_utc()
        grants = self._revoke_grants(access, person_id, actor, now)
        links = [
            link
            for link in access.list_links(self._team_id, purpose=None)
            if link.owner_kind is LinkOwnerKind.PERSON and link.owner_id == person_id
        ]
        for link in links:
            access.revoke_link(link.link_id, actor=actor, at=now)
        request_ids = [
            request.request_id for request in access.list_requests(self._team_id) if request_concerns(request, person_id)
        ]
        requests, notices, _choice = access.forget_person_records(self._team_id, person_id, request_ids=request_ids)
        logger.info(
            "Deleted a removed person's gateway records. event=person_records_forgotten person_id=%s actor=%s "
            "sessions=%d transcript_messages=%d sign_ins=%d grants_revoked=%d links_revoked=%d requests=%d notices=%d delivery_refs=%d",
            person_id,
            actor_id,
            deleted.sessions,
            deleted.transcript_messages,
            deleted.sign_ins,
            grants,
            len(links),
            requests,
            notices,
            len(all_delivery_refs),
        )
        return ForgottenRecords(
            sessions=deleted.sessions,
            transcript_messages=deleted.transcript_messages,
            sign_ins=deleted.sign_ins,
            grants_revoked=grants,
            links_revoked=len(links),
            requests_deleted=requests,
            notices_deleted=notices,
            credential_keys=tuple(sorted({link.credential_key for link in links})),
            delivery_refs=all_delivery_refs,
            problems=tuple(problems),
        )

    def _revoke_grants(self, access: AccessRepository, person_id: str, actor: SubjectRefV1, now: datetime) -> int:
        revoked: set[str] = set()
        for grant in access.list_team(self._team_id):
            if grant.grant_id in revoked or grant.status not in _LIVE_GRANT_STATES or not grant_concerns(grant, person_id):
                continue
            revoked.update(access.revoke(grant.grant_id, actor=actor, at=now))
        return len(revoked)

    def _delete_uploads(self, paths: tuple[str, ...]) -> list[str]:
        """Delete chat upload files, only regular files inside the uploads folder (never through a link).

        A file that cannot be examined or deleted is counted and logged, never
        raised: ``forget`` revokes the person's grants and account links after
        this, and one unreadable path (a disk that stopped answering, a name
        the file system refuses) must not leave those in force.
        """

        base = self._layout.uploads_dir.resolve()
        failed = 0
        for raw in paths:
            path = Path(raw)
            try:
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or base not in path.resolve().parents:
                    continue
                path.unlink()
            except (FileNotFoundError, NotADirectoryError):
                continue  # already gone, or nothing can be left below a path that is not a folder
            except (OSError, ValueError):  # ValueError: a recorded path the system cannot name at all
                failed += 1
                logger.exception(
                    "Could not delete a removed person's chat upload. event=person_upload_delete_failed path=%s", raw
                )
        return [f"{failed} of their chat uploads could not be deleted."] if failed else []

    # -- holding ----------------------------------------------------------------------

    def hold(self, person_id: str, *, until: datetime) -> HeldPersonData:
        departures = self._departures()
        with departures.person_departure_lock(self._team_id, person_id):
            now = self._clock.now_utc()
            existing = departures.hold_of(self._team_id, person_id)
            if existing is None or not existing.restorable(now):
                if existing is not None and existing.restored_at is None and existing.purged_at is None:
                    self._purge(departures, existing)  # an expired hold not purged yet
                existing = departures.record_hold(self._team_id, person_id, at=now, hold_until=until)
            try:
                moved = hold_folder(self._layout, person_id)
            except UnsafePath as exc:
                logger.error(
                    "Could not move a removed person's folder to the holding area; it stays in place. "
                    "event=person_folder_hold_failed person_id=%s reason=%s error=%s",
                    person_id,
                    exc.reason,
                    exc,
                )
                return HeldPersonData(
                    hold_until=existing.hold_until,
                    problem=f"Their folder could not be moved to the holding area ({exc}); it stays in place.",
                )
            return HeldPersonData(hold_until=existing.hold_until, folder_moved=moved)

    def _purge(self, departures: PersonDepartureRepository, hold: PersonHold) -> None:
        # The files first: their records name them, so a failure keeps the records for the next purge.
        purge_held_artifact_files(
            self._layout, hold.person_id, departures.held_artifact_paths(hold.team_id, hold.person_id)
        )
        purge_folder(self._layout, hold.person_id)
        departures.delete_held_rows(hold.team_id, hold.person_id)
        departures.mark_purged(hold.team_id, hold.person_id, at=self._clock.now_utc())

    def clear_purged_hold(self, person_id: str) -> None:
        """Delete a stale ``purged_at`` hold row under ``person_departure_lock`` when re-adding a person (CON-1)."""

        departures = self._departures()
        with departures.person_departure_lock(self._team_id, person_id):
            departures.clear_purged_hold(self._team_id, person_id)

    def held(self, person_id: str) -> HeldPersonData | None:
        hold = self._departures().hold_of(self._team_id, person_id)
        if hold is None:
            return None
        return HeldPersonData(
            hold_until=hold.hold_until, restored=hold.restored_at is not None, purged=hold.purged_at is not None
        )

    def restore(
        self,
        person_id: str,
        *,
        on_folder_restored: Callable[[], None] | None = None,
    ) -> HeldPersonData:
        departures = self._departures()
        with departures.person_departure_lock(self._team_id, person_id):
            hold = departures.hold_of(self._team_id, person_id)
            if hold is None:
                raise KeyError(person_id)
            now = self._clock.now_utc()
            if hold.restored_at is not None:
                return HeldPersonData(
                    hold_until=hold.hold_until,
                    restored=True,
                    purged=hold.purged_at is not None,
                    already_restored=True,
                    problem="Their held data was already restored by another request.",
                )
            if hold.purged_at is not None or now >= hold.hold_until:
                return HeldPersonData(
                    hold_until=hold.hold_until,
                    restored=False,
                    purged=hold.purged_at is not None,
                    problem="Their held data expired and was already deleted.",
                )
            try:
                moved = restore_folder(self._layout, person_id)
            except UnsafePath as exc:
                logger.error(
                    "Could not move a person's held folder back. event=person_folder_restore_failed person_id=%s "
                    "reason=%s error=%s",
                    person_id,
                    exc.reason,
                    exc,
                )
                return HeldPersonData(
                    hold_until=hold.hold_until,
                    problem=f"Their held folder could not be moved back ({exc}).",
                )
            if on_folder_restored is not None:
                try:
                    on_folder_restored()
                except BaseException:
                    # CON-9 / C37: roll back the restored folder before releasing person_departure_lock
                    # and without marking restored_at so the person stays cleanly removed and restorable.
                    if moved:
                        try:
                            hold_folder(self._layout, person_id)
                        except Exception:
                            logger.exception(
                                "Could not roll back a restored person folder after identity restore failed. "
                                "event=person_folder_restore_rollback_failed person_id=%s",
                                person_id,
                            )
                    raise
            departures.mark_restored(self._team_id, person_id, at=now)
            return HeldPersonData(hold_until=hold.hold_until, restored=True, folder_moved=moved)




class GatewayTeamData:
    """``GatewayPersonTeamData`` over ``GatewayTeamCommandService`` (``team.delete_person_data``)."""

    def __init__(
        self,
        *,
        team_commands: GatewayTeamCommandService,
        references: GatewayPersonReferences,
        logger_: logging.Logger = logger,
        refusal_alert_after: int = DEFAULT_REFUSAL_ALERT_AFTER,
        transient_refusal_alert_after: int = DEFAULT_TRANSIENT_REFUSAL_ALERT_AFTER,
    ) -> None:
        self._team_commands = team_commands
        self._references = references
        self._logger = logger_
        self._refusal_alert_after = max(1, int(refusal_alert_after))
        self._transient_refusal_alert_after = max(1, int(transient_refusal_alert_after))
        # Consecutive unsigned UA-Refused counts per departed person; cleared on a
        # signed reply (success or signed refusal/error) or when the person returns.
        self._unsigned_refusal_counts: dict[str, int] = {}
        self._transient_refusal_counts: dict[str, int] = {}

    def clear_refusal_state(self, person_id: str | None = None) -> None:
        """Clear consecutive unsigned refusal counts for ``person_id``, or all people when ``person_id is None``."""

        if person_id is None:
            self._unsigned_refusal_counts.clear()
            self._transient_refusal_counts.clear()
            return
        self._unsigned_refusal_counts.pop(person_id, None)
        self._transient_refusal_counts.pop(person_id, None)

    async def _send_delete_batch(
        self,
        *,
        person_id: str,
        target_ref: str,
        actor_person_id: str,
        batch: list[str],
    ) -> tuple[dict[str, Any] | None, str | None, PersonTeamDataRetryDisposition]:
        """Send one ``team.delete_person_data`` batch; returns ``(reply, problem, retry_disposition)``."""

        payload: dict[str, Any] = {"person": target_ref}
        if batch:
            payload["delivery_refs"] = batch
        try:
            reply = await self._team_commands.request(
                "team.delete_person_data",
                payload,
                person_id=actor_person_id,
            )
        except TeamServicesUnavailable as exc:
            self._logger.warning(
                "Team services could not delete a departed person's team data right now; upkeep will retry. "
                "event=person_team_data_delete_unavailable person_id=%s error=%s",
                person_id,
                exc,
            )
            return (
                None,
                "Their temporary blob storage and set-aside message copies could not be cleared yet; "
                "the gateway and team services will retry automatically.",
                PersonTeamDataRetryDisposition.RETRY,
            )
        except TeamCommandRefused as exc:
            if exc.code in TRANSIENT_REFUSAL_CODES:
                count = self._transient_refusal_counts.get(person_id, 0) + 1
                self._transient_refusal_counts[person_id] = count
                if count % self._transient_refusal_alert_after == 0:
                    self._logger.error(
                        "Deleting a departed person's team data keeps receiving a transient unsigned refusal header; "
                        "upkeep will keep retrying on the plain cadence. "
                        "event=person_team_data_delete_repeated_transient_refusal person_id=%s code=%s "
                        "consecutive_refusals=%d error=%s",
                        person_id,
                        exc.code,
                        count,
                        exc,
                    )
                else:
                    self._logger.warning(
                        "Deleting a departed person's team data received a transient unsigned refusal header; "
                        "upkeep will retry. "
                        "event=person_team_data_delete_unavailable person_id=%s code=%s "
                        "consecutive_refusals=%d error=%s",
                        person_id,
                        exc.code,
                        count,
                        exc,
                    )
                return (
                    None,
                    f"Their temporary blob storage and set-aside message copies could not be cleared yet ({exc}).",
                    PersonTeamDataRetryDisposition.RETRY,
                )
            count = self._unsigned_refusal_counts.get(person_id, 0) + 1
            self._unsigned_refusal_counts[person_id] = count
            if count < self._refusal_alert_after:
                self._logger.warning(
                    "Deleting a departed person's team data received an unsigned refusal header; "
                    "not treating it as a decision and retrying with backoff. "
                    "event=person_team_data_delete_unconfirmed person_id=%s code=%s "
                    "consecutive_refusals=%d error=%s",
                    person_id,
                    exc.code,
                    count,
                    exc,
                )
            else:
                self._logger.error(
                    "Deleting a departed person's team data keeps receiving an unsigned refusal header; "
                    "not treating it as a decision and continuing to retry with backoff. "
                    "event=person_team_data_delete_repeated_refusal person_id=%s code=%s "
                    "consecutive_refusals=%d error=%s",
                    person_id,
                    exc.code,
                    count,
                    exc,
                )
            return (
                None,
                f"Their temporary blob storage and set-aside message copies could not be cleared yet ({exc}).",
                PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF,
            )
        outcome = reply.get("outcome")
        if outcome not in {"ok", "retry_later"}:
            self.clear_refusal_state(person_id)
            message = str(reply.get("message") or outcome or "unknown error")
            if outcome == "not_allowed":
                self._logger.error(
                    "Team services refused deleting a departed person's team data. "
                    "event=person_team_data_delete_refused person_id=%s outcome=%s message=%s",
                    person_id,
                    outcome,
                    message,
                )
                return (
                    None,
                    f"Their temporary blob storage and set-aside message copies could not be cleared ({message}).",
                    PersonTeamDataRetryDisposition.REFUSED_BACKOFF,
                )
            self._logger.warning(
                "Team services could not finish deleting a departed person's team data; upkeep will retry. "
                "event=person_team_data_delete_unavailable person_id=%s outcome=%s message=%s",
                person_id,
                outcome,
                message,
            )
            return (
                None,
                f"Their temporary blob storage and set-aside message copies could not be cleared ({message}).",
                PersonTeamDataRetryDisposition.RETRY,
            )
        return reply, None, PersonTeamDataRetryDisposition.RETRY

    async def delete_person_data(
        self, person_id: str, *, actor_person_id: str, delivery_refs: Sequence[str] = ()
    ) -> PersonTeamDataDeletionResult:
        try:
            target_ref = await asyncio.to_thread(self._references.person_ref, person_id)
        except PersonCopyNotCurrent as exc:
            self._logger.warning(
                "Could not refresh a departing person's copy before deleting their team data. "
                "event=person_team_data_target_copy_stale person_id=%s error=%s",
                person_id,
                exc,
            )
            return PersonTeamDataDeletionResult(
                problem="Their temporary blob storage and set-aside message copies could not be cleared yet "
                "because the team's people copy could not be updated."
            )
        if target_ref is None:
            return PersonTeamDataDeletionResult()
        batches = _delivery_ref_batches(delivery_refs)
        if len(batches) > 1:
            self._logger.info(
                "Sending departed-person delivery references in multiple batches. "
                "event=person_team_data_delete_batched person_id=%s total_refs=%d batches=%d",
                person_id,
                sum(len(batch) for batch in batches),
                len(batches),
            )
        owners_removed = 0
        blobs_deleted = 0
        blobs_kept = 0
        dlq_copies_deleted = 0
        dlq_copies_kept = 0
        continuing_in_background = False
        for batch in batches:
            reply, problem, retry_disposition = await self._send_delete_batch(
                person_id=person_id,
                target_ref=target_ref,
                actor_person_id=actor_person_id,
                batch=batch,
            )
            if problem is not None or reply is None:
                return PersonTeamDataDeletionResult(
                    owners_removed=owners_removed,
                    blobs_deleted=blobs_deleted,
                    blobs_kept=blobs_kept,
                    dlq_copies_deleted=dlq_copies_deleted,
                    dlq_copies_kept=dlq_copies_kept,
                    continuing_in_background=continuing_in_background,
                    problem=problem,
                    retry_disposition=retry_disposition,
                )
            owners_removed += int(reply.get("owners_removed", 0))
            blobs_deleted += int(reply.get("blobs_deleted", 0))
            blobs_kept = int(reply.get("blobs_kept", 0))
            dlq_copies_deleted += int(reply.get("dlq_copies_deleted", 0))
            dlq_copies_kept = int(reply.get("dlq_copies_kept", 0))
            continuing_in_background = continuing_in_background or (reply.get("outcome") == "retry_later")
        self.clear_refusal_state(person_id)
        result = PersonTeamDataDeletionResult(
            owners_removed=owners_removed,
            blobs_deleted=blobs_deleted,
            blobs_kept=blobs_kept,
            dlq_copies_deleted=dlq_copies_deleted,
            dlq_copies_kept=dlq_copies_kept,
            continuing_in_background=continuing_in_background,
        )
        if continuing_in_background:
            self._logger.info(
                "Departed-person dead-letter scan is continuing in the background on team services. "
                "event=person_team_data_delete_continuing person_id=%s owners_removed=%s blobs_deleted=%s "
                "blobs_kept=%s dlq_copies_deleted=%s dlq_copies_kept=%s",
                person_id,
                result.owners_removed,
                result.blobs_deleted,
                result.blobs_kept,
                result.dlq_copies_deleted,
                result.dlq_copies_kept,
            )
        return result


def _delivery_ref_batches(delivery_refs: Sequence[str]) -> list[list[str]]:
    cleaned = list(dict.fromkeys(str(ref) for ref in delivery_refs if isinstance(ref, str) and ref))
    if not cleaned:
        return [[]]
    from custom_transport.protocol1.delivery_refs import MAX_DELIVERY_REFS_PER_REQUEST

    return [
        cleaned[start : start + MAX_DELIVERY_REFS_PER_REQUEST]
        for start in range(0, len(cleaned), MAX_DELIVERY_REFS_PER_REQUEST)
    ]


def _load_delivery_refs(config: GatewayInstanceConfig, log: logging.Logger) -> DeliveryRefs | None:
    path = config.layout.trust_delivery_ref_key_path
    if not path.exists():
        log.error(
            "The delivery reference key file is missing; departure cleanup will not match dr_-only "
            "dead-letter copies until the key file is restored. "
            "event=person_departure_delivery_ref_key_missing path=%s",
            path,
        )
        return None
    try:
        from custom_transport.protocol1.delivery_refs import DeliveryRefs

        return DeliveryRefs.load(config.layout, config.gateway.team_id)
    except Exception:
        log.warning(
            "Could not load the delivery reference key for departure cleanup; "
            "dr_-only dead-letter copies will not be matched by this gateway until the key is readable. "
            "event=person_departure_delivery_ref_key_unreadable path=%s",
            path,
            exc_info=True,
        )
        return None


class GatewayTeamPersonWork:
    """``GatewayPersonWork`` over ``GatewayTeamCommandService`` (``people.set_standing``)."""

    def __init__(
        self,
        *,
        team_commands: GatewayTeamCommandService,
        references: GatewayPersonReferences,
        person_id_lookup: Callable[[str], str | None] | None = None,
        logger_: logging.Logger = logger,
    ) -> None:
        self._team_commands = team_commands
        self._references = references
        self._person_id_lookup = person_id_lookup
        self._logger = logger_

    async def set_standing(
        self,
        person_id: str,
        *,
        expected_standing: PersonStanding,
        actor_person_id: str,
    ) -> PersonStandingResult:
        target_ref = await asyncio.to_thread(self._references.person_ref, person_id)
        if not target_ref:
            raise TeamServicesUnavailable(
                f"Person {person_id} has no team reference recorded yet."
            )
        reply = await self._team_commands.request(
            "people.set_standing",
            {
                "person": target_ref,
                "expected_standing": expected_standing.value,
            },
            person_id=actor_person_id,
        )
        outcome_kind = str(reply.get("outcome") or "")
        if outcome_kind == "administrator_required":
            return PersonStandingResult(
                refused_reason=str(reply.get("message") or "administrator_required")
            )
        if outcome_kind != "ok":
            raise TeamServicesUnavailable(
                str(reply.get("message") or outcome_kind or "people.set_standing failed")
            )
        moved: list[MovedTeamScheduleV1] = []
        for item in reply.get("team_schedules_moved") or ():
            if not isinstance(item, dict):
                continue
            owner_ref = str(item.get("new_owner") or "")
            owner_id = (
                await asyncio.to_thread(self._person_id_lookup, owner_ref)
                if self._person_id_lookup is not None and owner_ref
                else None
            ) or owner_ref
            moved.append(
                MovedTeamScheduleV1(
                    schedule_id=str(item.get("schedule_id") or ""),
                    schedule_name=item.get("schedule_name"),
                    new_owner_person_id=owner_id,
                )
            )
        raw_standing = reply.get("standing")
        resolved_standing = (
            PersonStanding(str(raw_standing))
            if raw_standing in {s.value for s in PersonStanding}
            else expected_standing
        )
        return PersonStandingResult(
            outcome=PersonWorkOutcomeV1(
                standing=resolved_standing,
                tasks_stopped=int(reply.get("tasks_stopped") or 0),
                objectives_stopped=int(reply.get("objectives_stopped") or 0),
                schedules_deleted=int(reply.get("schedules_deleted") or 0),
                team_schedules_moved=moved,
                task_records_deleted=int(reply.get("task_records_deleted") or 0),
                objectives_deleted=int(reply.get("objectives_deleted") or 0),
                memory_review_jobs_deleted=int(reply.get("memory_review_jobs_deleted") or 0),
                saved_ask_pages_deleted=int(reply.get("saved_ask_pages_deleted") or 0),
                held_record_count=int(reply.get("held_record_count") or 0),
                restored_record_count=int(reply.get("restored_record_count") or 0),
                sandbox_deleted=bool(reply.get("sandbox_deleted", False)),
                problems=[str(p) for p in (reply.get("problems") or ()) if str(p or "").strip()],
            )
        )


def build_gateway_person_lifecycle(
    config: GatewayInstanceConfig,
    *,
    identity: GatewayIdentityService,
    state_store: GatewayStateStore,
    broker: GatewaySecureBroker,
    access_requests: Callable[[], AccessRequests],
    person_schedules: GatewayPersonSchedules,
    clock: GatewayClock,
    personal_setup: GatewayPersonalSetup,
    work: GatewayPersonWork | None = None,
    team_data: GatewayPersonTeamData | None = None,
    team_commands: GatewayTeamCommandService | None = None,
    references: GatewayPersonReferences | None = None,
    person_id_lookup: Callable[[str], str | None] | None = None,
    delivery_refs: DeliveryRefs | None = None,
    logger: logging.Logger | None = None,
) -> GatewayPersonLifecycle:
    """The person lifecycle for this gateway: its stores, team_services, broker, team data, and per-person schedules."""

    storage = config.manager_storage_settings
    active_logger = logger or globals()["logger"]
    resolved_team_data = team_data
    if resolved_team_data is None and team_commands is not None and references is not None:
        resolved_team_data = GatewayTeamData(
            team_commands=team_commands,
            references=references,
            logger_=active_logger,
        )
    resolved_work = work
    if resolved_work is None:
        if team_commands is None or references is None:
            raise ValueError(
                "build_gateway_person_lifecycle requires either work or (team_commands, references)."
            )
        resolved_work = GatewayTeamPersonWork(
            team_commands=team_commands,
            references=references,
            person_id_lookup=person_id_lookup,
            logger_=active_logger,
        )
    resolved_delivery_refs = (
        delivery_refs if delivery_refs is not None else _load_delivery_refs(config, active_logger)
    )
    records = GatewayPersonDeparture(
        state_store=state_store,
        access=lambda: AccessRepository(storage),
        requests=access_requests,
        departures=lambda: PersonDepartureRepository(storage),
        layout=config.layout,
        team_id=config.gateway.team_id,
        clock=clock,
        delivery_refs=resolved_delivery_refs,
    )
    return GatewayPersonLifecycle(
        settings=GatewayPersonLifecycleSettings(
            team_id=config.gateway.team_id,
            removed_data_retention_days=config.gateway.users.removed_data_retention_days,
        ),
        identity=identity,
        records=records,
        work=resolved_work,
        broker=broker,
        person_schedules=person_schedules,
        clock=clock,
        setup=GatewayPersonSetupStore(
            access=lambda: AccessRepository(storage),
            layout=config.layout,
            team_id=config.gateway.team_id,
            personal_setup=personal_setup,
        ),
        team_data=resolved_team_data,
        logger=logger,
    )


__all__ = [
    "GatewayPersonDeparture",
    "GatewayTeamData",
    "GatewayTeamPersonWork",
    "build_gateway_person_lifecycle",
    "grant_concerns",
    "request_concerns",
]
