"""Team-services handling of protocol 1 ``access.resolved`` -> ``access.decision`` (Step 9 A2).

When a person decides an access request or staged change in the gateway Inbox (or chat),
the gateway sends a signed protocol 1 durable ``access.resolved`` frame to ``work.team``
carrying a gateway-signed ``access_request`` authority token bound to ``/body/request_id``.

This service verifies the frame at ``team_services`` (defense-in-depth beyond
``verify_frame``):

- Only gateway host certificates without an agent session may send ``access.resolved``
  (else ``FrameRefused("wrong_sender")``).
- The ``access_request`` authority token must be signed by the exact sending gateway
  host (same installation and runtime), carry the ``gateway`` role, omit ``schedule_id``,
  bind to ``("access_request", request_id)``, and name a known person matching the
  recorded decider on ``AccessRequestV1`` (else ``FrameRefused("bad_authority")``).
  Disabled or removed people are still resolved via ``PeopleDirectory.person_by_ref`` so
  delayed retries after a decider's departure succeed.
- Missing, wrong-team, or still-``WAITING`` requests raise
  ``DeliveryRefused("task_unknown")``.

For an agent request whose task is still open, the service resolves the current live
holder (preferring ``team_services_task_custody`` when ``STATE_CLAIMED`` so custody
reassignments reach the active holder, falling back to ``request.requester_agent_id``),
maps the stored ``AccessRequestV1`` (and its ``GrantKind.ACCESS`` grants) into an
``access.decision`` body carrying the recorded outcome (Decision 37), and atomically
commits ``protocol1_replay_ledger`` + ``protocol1_durable_outbox`` in one database
transaction before publishing to ``work.control.<holder>``.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional

from pydantic import MISSING

from access_control.grant_entries import lasting_order
from access_control.people_directory import PeopleDirectory, PersonNow
from access_control.requests import refused_when_applied_text
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccessRequestV1,
    AccessReviewChoice,
    GrantKind,
    GrantLifetime,
    GrantV1,
    SubjectKind,
)
from custom_messages.wire.authority_bindings import ACCESS_REQUEST_BINDING
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import AUTHORITY_AT, VerifiedFrame
from custom_messages.wire.refusals import FrameRefused
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox, PublishAttemptResult
from custom_transport.protocol1.durable_receiver import DeferDelivery, DeliveryRefused, DurableDelivery
from custom_transport.protocol1.live import utc_now
from storage.access_repository import AccessRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
from storage.team_custody_repository import STATE_CLAIMED, TeamCustodyRepository
from team_services.people import GATEWAY_ROLE

_LOGGER = logging.getLogger(__name__)

ACCESS_RESOLVED_KIND = "access.resolved"
ACCESS_DECISION_KIND = "access.decision"

_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")
_NOTE_MAX_CHARS = 2000


def _is_present(value: Any) -> bool:
    return value is not MISSING and value is not None


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _valid_record_id(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned and _RECORD_ID_RE.fullmatch(cleaned) else None


def _valid_agent_id(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned and _AGENT_ID_RE.fullmatch(cleaned) else None


def _decider_matches(request: AccessRequestV1, person: PersonNow) -> bool:
    """Verify the authority token's person matches the recorded decider on ``request``."""

    if request.status is AccessRequestStatus.WITHDRAWN:
        if request.decided_by is not None and request.decided_by.kind is SubjectKind.USER:
            return person.person_id == request.decided_by.id
        return bool(request.person_id and person.person_id == request.person_id)
    return (
        request.decided_by is not None
        and request.decided_by.kind is SubjectKind.USER
        and person.person_id == request.decided_by.id
    )


def _lifetime_terms(lifetime: GrantLifetime, expires_at_utc: Optional[datetime]) -> tuple[str, Optional[str]]:
    """Return ``(lifetime, expires_at)`` enforcing ``expires_at`` iff ``lifetime == 'until'``."""

    if lifetime is GrantLifetime.UNTIL:
        if expires_at_utc is not None:
            return GrantLifetime.UNTIL.value, format_timestamp(_utc(expires_at_utc))
        return GrantLifetime.UNTIL_REVOKED.value, None
    return lifetime.value, None


def _effective_keep_hours(request: AccessRequestV1, resolved_body: Mapping[str, Any]) -> Optional[int]:
    if request.keep_hours is not None and request.keep_hours >= 1:
        return request.keep_hours
    raw_keep_hours = resolved_body.get("keep_hours")
    if isinstance(raw_keep_hours, int) and not isinstance(raw_keep_hours, bool) and raw_keep_hours >= 1:
        return raw_keep_hours
    return None


def _load_agent_access_grants(
    request: AccessRequestV1,
    access_repository: AccessRepository,
) -> list[GrantV1]:
    """Load non-``USER`` ``GrantKind.ACCESS`` grants referenced by ``request.grant_ids`` (C05)."""

    grants: list[GrantV1] = []
    for grant_id in request.grant_ids:
        grant = access_repository.get(grant_id)
        if grant is not None and grant.kind is GrantKind.ACCESS and grant.subject.kind is not SubjectKind.USER:
            grants.append(grant)
    return grants


def resolve_granted_decision_terms(
    request: AccessRequestV1,
    access_repository: AccessRepository,
    *,
    resolved_body: Mapping[str, Any],
) -> tuple[str, Optional[str]]:
    """Derive ``(lifetime, expires_at)`` for a ``GRANTED`` ``access.decision`` body (C05).

    Filters stored grants referenced by ``request.grant_ids`` to ``GrantKind.ACCESS`` so
    ``GrantKind.BLOCK`` entries created by approved proposals never mask the access
    lifetime, prefers non-``USER`` agent/schedule grants, and selects the lasting-most
    grant via ``lasting_order`` (capturing worker-kept-on-lead requests). Falls back to
    ``AccessRequests._chosen_lifetime`` semantics when no agent access grants exist.
    Guarantees ``expires_at`` is returned iff ``lifetime == "until"``.
    """

    agent_grants = _load_agent_access_grants(request, access_repository)
    if agent_grants:
        best = max(agent_grants, key=lasting_order)
        return _lifetime_terms(best.lifetime, best.expires_at_utc)

    if (request.decision is AccessReviewChoice.APPROVE_TASK or resolved_body.get("keep") is False) and request.work_id:
        return GrantLifetime.TASK.value, None

    keep_hours = _effective_keep_hours(request, resolved_body)
    if keep_hours is not None:
        base_time = request.decided_at_utc or request.created_at_utc
        return GrantLifetime.UNTIL.value, format_timestamp(_utc(base_time) + timedelta(hours=keep_hours))

    return _lifetime_terms(request.lifetime, request.expires_at_utc)


def _build_granted_status(
    request: AccessRequestV1,
    access_repository: AccessRepository,
    resolved_body: Mapping[str, Any],
) -> dict[str, Any]:
    level = (
        AccessLevel.READ.value
        if request.decision is AccessReviewChoice.APPROVE_READ
        else request.level.value
    )
    lifetime, expires_at = resolve_granted_decision_terms(
        request,
        access_repository,
        resolved_body=resolved_body,
    )
    status_obj: dict[str, Any] = {
        "state": "granted",
        "level": level,
        "lifetime": lifetime,
    }
    if lifetime == GrantLifetime.UNTIL.value:
        assert expires_at is not None
        status_obj["expires_at"] = expires_at
    return status_obj


def build_access_decision_body(
    request: AccessRequestV1,
    *,
    task_id: str,
    access_repository: AccessRepository,
    resolved_body: Mapping[str, Any],
) -> dict[str, Any]:
    """Map a decided ``AccessRequestV1`` to an ``access.decision.schema.json`` body (Decision 37)."""

    status_obj: dict[str, Any]
    if request.status is AccessRequestStatus.GRANTED:
        status_obj = _build_granted_status(request, access_repository, resolved_body)
    elif request.status is AccessRequestStatus.DENIED:
        status_obj = {"state": "denied"}
        note = request.decision_note.strip()[:_NOTE_MAX_CHARS]
        if note:
            status_obj["note"] = note
    elif request.status is AccessRequestStatus.REFUSED:
        message = refused_when_applied_text(request).strip()[:_NOTE_MAX_CHARS] or "Approved, but refused when applied."
        status_obj = {"state": "refused", "code": "invalid_target", "message": message}
    elif request.status is AccessRequestStatus.WITHDRAWN:
        by = "person_message" if str(resolved_body.get("choice") or "") == "withdrawn_by_message" else "task_ended"
        status_obj = {"state": "withdrawn", "by": by}
    else:
        raise ValueError(f"Cannot build access.decision for non-decided status {request.status!r}")

    return {
        "request_id": request.request_id,
        "task_id": task_id,
        "status": status_obj,
    }


class TeamAccessDecisionService:
    """Verify ``access.resolved`` on ``work.team`` and enqueue signed ``access.decision`` frames."""

    def __init__(
        self,
        *,
        team_id: str,
        access_repository: AccessRepository,
        people: PeopleDirectory,
        custody_repository: TeamCustodyRepository,
        outbox_fn: Callable[[], Optional[Protocol1DurableOutbox]],
        installation_fn: Callable[[], Optional[str]],
        replay_ledger: Protocol1ReplayLedger,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._access_repository = access_repository
        self._people = people
        self._custody_repository = custody_repository
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._replay_ledger = replay_ledger
        self._clock = clock
        self._logger = logger

    def _refuse_bad_authority(self, *, message_id: str, request_id: str, reason: str, detail: str) -> FrameRefused:
        self._logger.warning(
            "Refused access.resolved authority token. "
            "event=team_access_resolved_bad_authority team=%s message_id=%s request_id=%s reason=%s",
            self._team_id,
            message_id,
            request_id,
            reason,
        )
        return FrameRefused("bad_authority", detail, at=AUTHORITY_AT)

    def _verify_gateway_sender(self, verified: VerifiedFrame) -> None:
        frame = verified.frame
        frame_cert = verified.certificate
        if (
            frame_cert is None
            or GATEWAY_ROLE not in frame_cert.roles
            or _is_present(frame.issuer.agent)
            or _is_present(frame.issuer.session)
            or verified.session is not None
        ):
            self._logger.warning(
                "Refused access.resolved from non-gateway or agent-scoped sender. "
                "event=team_access_resolved_wrong_sender team=%s message_id=%s runtime=%s",
                self._team_id,
                frame.message_id,
                frame.issuer.runtime,
            )
            raise FrameRefused(
                "wrong_sender",
                "access.resolved must be sent by a gateway host without an agent session",
                at="/issuer",
            )

    def _verify_authority_token(self, verified: VerifiedFrame, *, request_id: str) -> str:
        """Verify the ``access_request`` token's signer, host match, binding, and person_ref (C03)."""

        message_id = verified.frame.message_id
        frame_cert = verified.certificate
        assert frame_cert is not None  # checked by _verify_gateway_sender
        authority = verified.authority
        if authority is None:
            raise self._refuse_bad_authority(
                message_id=message_id,
                request_id=request_id,
                reason="missing_authority",
                detail="access.resolved requires an authority token",
            )

        token = authority.token
        token_cert = authority.certificate
        if token_cert is None or GATEWAY_ROLE not in token_cert.roles:
            raise self._refuse_bad_authority(
                message_id=message_id,
                request_id=request_id,
                reason="non_gateway_signer",
                detail="access_request authority token must be signed by a gateway host",
            )
        if (token_cert.installation, token_cert.runtime) != (frame_cert.installation, frame_cert.runtime):
            raise self._refuse_bad_authority(
                message_id=message_id,
                request_id=request_id,
                reason="cross_host_token",
                detail="access_request authority token must be signed by the sending gateway host",
            )
        if _is_present(token.schedule_id):
            raise self._refuse_bad_authority(
                message_id=message_id,
                request_id=request_id,
                reason="schedule_id_present",
                detail="access_request authority token must not carry schedule_id",
            )
        if token.bound_to.type != ACCESS_REQUEST_BINDING or token.bound_to.id != request_id:
            raise self._refuse_bad_authority(
                message_id=message_id,
                request_id=request_id,
                reason="binding_mismatch",
                detail="access_request authority token binding must match /body/request_id",
            )
        if not isinstance(token.person, str) or not token.person:
            raise self._refuse_bad_authority(
                message_id=message_id,
                request_id=request_id,
                reason="missing_person",
                detail="access_request authority token must name a deciding person",
            )
        return token.person

    async def _verify_access_resolved(
        self,
        delivery: DurableDelivery,
    ) -> tuple[AccessRequestV1, Mapping[str, Any]]:
        """Defense-in-depth verification of ``access.resolved`` sender, authority token, and stored request (C03)."""

        verified = delivery.verified
        message_id = verified.frame.message_id
        raw_body = verified.raw.get("body")
        if not isinstance(raw_body, Mapping):
            raise FrameRefused("invalid_body", "access.resolved body must be an object", at="/body")
        request_id = raw_body.get("request_id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise FrameRefused("invalid_body", "access.resolved requires a non-empty request_id", at="/body/request_id")

        self._verify_gateway_sender(verified)
        person_ref = self._verify_authority_token(verified, request_id=request_id)

        # Intentionally accept any recorded standing (including DISABLED/REMOVED) so
        # delayed gateway retries after a decider's departure still deliver the decision.
        person = await asyncio.to_thread(self._people.person_by_ref, person_ref)
        if person is None:
            raise self._refuse_bad_authority(
                message_id=message_id,
                request_id=request_id,
                reason="unknown_person_ref",
                detail="access_request authority token names a person this team does not know",
            )

        request = await asyncio.to_thread(self._access_repository.get_request, request_id)
        if request is None or request.team_id != self._team_id:
            self._logger.warning(
                "Refused access.resolved for missing or wrong-team request. "
                "event=team_access_resolved_unknown_request team=%s message_id=%s request_id=%s",
                self._team_id,
                message_id,
                request_id,
            )
            raise DeliveryRefused(
                "task_unknown",
                detail=f"Access request {request_id!r} was not found in team {self._team_id!r}",
            )

        if request.status is AccessRequestStatus.WAITING:
            self._logger.warning(
                "Refused access.resolved for request that is still waiting. "
                "event=team_access_resolved_still_waiting team=%s message_id=%s request_id=%s task_id=%s",
                self._team_id,
                message_id,
                request_id,
                request.task_id or "-",
            )
            raise DeliveryRefused(
                "task_unknown",
                task_id=_valid_record_id(request.task_id),
                detail=f"Access request {request_id!r} is still waiting",
            )

        if not _decider_matches(request, person):
            raise self._refuse_bad_authority(
                message_id=message_id,
                request_id=request_id,
                reason="decider_mismatch",
                detail="access_request authority token person does not match the recorded decider",
            )

        return request, raw_body

    async def _resolve_waiting_holder(self, request: AccessRequestV1) -> Optional[tuple[str, str]]:
        """Return ``(task_id, holder_agent_id)`` for an open agent wait, or ``None`` when no decision is sent."""

        if request.requester_agent_id is None or not request.task_id:
            self._logger.info(
                "Recorded access.resolved for request with no waiting agent. "
                "event=team_access_resolved_no_waiting_agent team=%s request_id=%s status=%s",
                self._team_id,
                request.request_id,
                request.status.value,
            )
            return None

        task_id = _valid_record_id(request.task_id)
        if task_id is None:
            self._logger.warning(
                "Recorded access.resolved without enqueuing access.decision because task_id is not a valid record_id. "
                "event=team_access_resolved_invalid_task_id team=%s request_id=%s task_id=%s",
                self._team_id,
                request.request_id,
                request.task_id,
            )
            return None

        custody_row = await asyncio.to_thread(self._custody_repository.get, self._team_id, task_id)
        if custody_row is not None and custody_row.is_terminal:
            self._logger.info(
                "Task is already terminal; recording access.resolved replay without enqueuing access.decision. "
                "event=team_access_resolved_task_terminal team=%s request_id=%s task_id=%s custody_state=%s",
                self._team_id,
                request.request_id,
                task_id,
                custody_row.state,
            )
            return None

        raw_holder = (
            custody_row.holder_agent_id
            if custody_row is not None and custody_row.state == STATE_CLAIMED and custody_row.holder_agent_id
            else request.requester_agent_id
        )
        holder_agent_id = _valid_agent_id(raw_holder)
        if holder_agent_id is None:
            self._logger.warning(
                "Resolved holder id violates protocol 1 agent_id bounds; recording replay and letting agent recovery poll resume. "
                "event=team_access_resolved_invalid_holder_id team=%s request_id=%s task_id=%s holder=%s",
                self._team_id,
                request.request_id,
                task_id,
                raw_holder,
            )
            return None

        return task_id, holder_agent_id

    async def _enqueue_without_shared_storage(
        self,
        delivery: DurableDelivery,
        *,
        outbox: Protocol1DurableOutbox,
        decision_body: Mapping[str, Any],
        audience: Mapping[str, str],
        correlation: Mapping[str, str],
    ) -> tuple[ReplayStatus, Optional[PublishAttemptResult]]:
        existing_digest = await asyncio.to_thread(
            self._replay_ledger.lookup, delivery.admission.replay_key
        )
        enqueued = None
        if existing_digest is None:
            enqueued = await asyncio.to_thread(
                outbox._enqueue_entry,  # noqa: SLF001 - matches durable_receiver non-shared fallback
                kind=ACCESS_DECISION_KIND,
                team=self._team_id,
                body=decision_body,
                audience=audience,
                agent=None,
                authority=None,
                correlation=correlation,
                deduplicate_unsent=True,
                signal_wakeup=False,
            )
        status = await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        publish_result: Optional[PublishAttemptResult] = None
        if status is ReplayStatus.NEW and enqueued is not None:
            try:
                publish_result = await outbox.publish_entry(enqueued.message_id)
                if not publish_result.published and not publish_result.expired:
                    outbox.signal_wakeup()
            except BaseException:
                outbox.signal_wakeup()
                raise
        return status, publish_result

    async def _enqueue_access_decision(
        self,
        delivery: DurableDelivery,
        *,
        outbox: Protocol1DurableOutbox,
        installation: str,
        request: AccessRequestV1,
        task_id: str,
        holder_agent_id: str,
        decision_body: Mapping[str, Any],
    ) -> ReplayStatus:
        audience = {
            "installation": installation,
            "team": self._team_id,
            "target": "agent",
            "id": holder_agent_id,
        }
        correlation = {
            "request_id": request.request_id,
            "task_id": task_id,
            "holder_agent_id": holder_agent_id,
        }

        if outbox.shares_storage(self._replay_ledger.settings):
            status, publish_result = await outbox.enqueue_and_publish_with_replay(
                replay_admission=delivery.admission,
                kind=ACCESS_DECISION_KIND,
                team=self._team_id,
                body=decision_body,
                audience=audience,
                agent=None,
                authority=None,
                correlation=correlation,
            )
        else:
            status, publish_result = await self._enqueue_without_shared_storage(
                delivery,
                outbox=outbox,
                decision_body=decision_body,
                audience=audience,
                correlation=correlation,
            )

        if status is ReplayStatus.NEW:
            self._logger.info(
                "Enqueued protocol 1 access.decision for waiting task holder. "
                "event=team_access_decision_enqueued team=%s request_id=%s task_id=%s "
                "holder_agent_id=%s state=%s published=%s",
                self._team_id,
                request.request_id,
                task_id,
                holder_agent_id,
                decision_body["status"]["state"],
                bool(publish_result.published) if publish_result is not None else False,
            )
        return status

    async def handle_access_resolved(self, delivery: DurableDelivery) -> ReplayStatus:
        """Process one verified ``access.resolved`` delivery and enqueue ``access.decision``."""

        request, resolved_body = await self._verify_access_resolved(delivery)
        resolved = await self._resolve_waiting_holder(request)
        if resolved is None:
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

        task_id, holder_agent_id = resolved
        decision_body = await asyncio.to_thread(
            build_access_decision_body,
            request,
            task_id=task_id,
            access_repository=self._access_repository,
            resolved_body=resolved_body,
        )

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            self._logger.warning(
                "Deferring access.resolved because team_services outbox or installation is unavailable. "
                "event=team_access_resolved_outbox_unavailable team=%s request_id=%s task_id=%s",
                self._team_id,
                request.request_id,
                task_id,
            )
            raise DeferDelivery(delay_seconds=1.0, reason="team_services_outbox_unavailable")

        return await self._enqueue_access_decision(
            delivery,
            outbox=outbox,
            installation=installation,
            request=request,
            task_id=task_id,
            holder_agent_id=holder_agent_id,
            decision_body=decision_body,
        )


__all__ = [
    "ACCESS_DECISION_KIND",
    "ACCESS_RESOLVED_KIND",
    "TeamAccessDecisionService",
    "build_access_decision_body",
    "resolve_granted_decision_terms",
]
