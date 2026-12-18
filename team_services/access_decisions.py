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
  ``FrameRefused("bad_authority")`` (quarantined to ``UA1_DLQ_<team>`` without
  self-addressed ``delivery.refused``).

For an agent request whose task is still open, the service resolves the current live
holder (preferring ``team_services_task_custody`` when ``STATE_CLAIMED``, deferring when
custody is ``STATE_QUEUED`` or ``STATE_HANDED_BACK``, and falling back to
``request.requester_agent_id`` only when no custody row exists),
maps the stored ``AccessRequestV1`` (and its ``GrantKind.ACCESS`` grants) into an
``access.decision`` body carrying the recorded outcome (Decision 37), and commits
``protocol1_replay_ledger`` + ``protocol1_durable_outbox`` via
``Protocol1DurableOutbox.enqueue_and_publish_with_replay_ledger`` before publishing to
``work.control.<holder>``. When a former holder refuses ``access.decision`` with
``delivery.refused(reason="not_holder")``, ``handle_decision_refused`` verifies the
refusing agent against the outbox entry and re-enqueues to the new ``STATE_CLAIMED``
holder (scheduling past JetStream's 120 s duplicate window if both holders map to the
same partition stream).
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional, cast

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
    SubjectRefV1,
)
from custom_messages.wire.authority_bindings import ACCESS_REQUEST_BINDING
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import AUTHORITY_AT, VerifiedFrame
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
from custom_messages.wire.partitions import agent_partition
from custom_messages.wire.refusals import FrameRefused
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from protocol1_durable.durable_receiver import DeferDelivery, DurableDelivery
from storage.access_repository import AccessRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
from storage.team_custody_repository import (
    STATE_CLAIMED,
    STATE_HANDED_BACK,
    STATE_QUEUED,
    TeamCustodyRepository,
)
from team_services.ledger_facts import (
    TeamLedgerFactPublisher,
    access_decided_fact,
    normalize_fact_id,
)
from team_services.people import GATEWAY_ROLE
from team_services.wire_helpers import valid_agent_id, valid_record_id
from custom_messages.wire_text import utc

_LOGGER = logging.getLogger(__name__)

ACCESS_RESOLVED_KIND = "access.resolved"
ACCESS_DECISION_KIND = "access.decision"
LEAD_WITHDRAW_NOTE_PREFIX = "[lead_withdraw:"
# Margin past JetStream's 120s duplicate window when re-routing access.decision to a new
# holder on the same partition stream (same idempotency key / Nats-Msg-Id; F3 / CON-2).
ACCESS_DECISION_REROUTE_DUPLICATE_WINDOW_SECONDS = 125

_NOTE_MAX_CHARS = 2000


def lead_withdraw_note_tag(command_request_id: str) -> str:
    """Return the exact structured tag prefix recorded on lead-withdrawn access requests (C44)."""

    return f"{LEAD_WITHDRAW_NOTE_PREFIX}{str(command_request_id).strip()}]"


def format_lead_withdraw_note(
    command_request_id: str,
    reason: str = "",
    *,
    max_chars: int = 500,
) -> str:
    """Build the tagged ``decision_note`` persisted when a lead withdraws a request (C34, C44)."""

    tag = lead_withdraw_note_tag(command_request_id)
    cleaned = str(reason or "").strip()
    return (f"{tag} {cleaned}" if cleaned else tag)[:max_chars]


def parse_lead_withdraw_note(decision_note: Optional[str]) -> tuple[bool, str]:
    """Return ``(is_lead_withdraw, clean_note)`` from a stored withdrawal ``decision_note`` (C44).

    Never guesses from free-text keywords: only notes starting with
    :data:`LEAD_WITHDRAW_NOTE_PREFIX` classify as lead-initiated withdrawals, and
    the internal ``[lead_withdraw:<id>]`` tag is stripped from ``clean_note``.
    """

    raw = str(decision_note or "").strip()
    if raw.startswith(LEAD_WITHDRAW_NOTE_PREFIX):
        end_idx = raw.find("]")
        if end_idx > len(LEAD_WITHDRAW_NOTE_PREFIX):
            return True, raw[end_idx + 1 :].strip()
        return True, ""
    return False, raw


def _is_present(value: Any) -> bool:
    return value is not MISSING and value is not None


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
            return GrantLifetime.UNTIL.value, format_timestamp(utc(expires_at_utc))
        return GrantLifetime.UNTIL_REVOKED.value, None
    return lifetime.value, None


def _resolved_field(resolved_body: Any, name: str) -> Any:
    if isinstance(resolved_body, Mapping):
        return resolved_body.get(name)
    from pydantic import MISSING

    from custom_messages.wire.frame import wire_optional

    return wire_optional(getattr(resolved_body, name, MISSING))


def _effective_keep_hours(request: AccessRequestV1, resolved_body: Any) -> Optional[int]:
    if request.keep_hours is not None and request.keep_hours >= 1:
        return request.keep_hours
    raw_keep_hours = _resolved_field(resolved_body, "keep_hours")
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
    resolved_body: Any,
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

    if (
        request.decision is AccessReviewChoice.APPROVE_TASK
        or request.decision_keep is False
        or _resolved_field(resolved_body, "keep") is False
    ) and request.work_id:
        return GrantLifetime.TASK.value, None

    keep_hours = _effective_keep_hours(request, resolved_body)
    if keep_hours is not None:
        base_time = request.decided_at_utc or request.created_at_utc
        return GrantLifetime.UNTIL.value, format_timestamp(utc(base_time) + timedelta(hours=keep_hours))

    return _lifetime_terms(request.lifetime, request.expires_at_utc)


def _build_granted_status(
    request: AccessRequestV1,
    access_repository: AccessRepository,
    resolved_body: Any,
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
    resolved_body: Any,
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
        by = "person_message" if str(_resolved_field(resolved_body, "choice") or "") == "withdrawn_by_message" else "task_ended"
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
        change_reviews: Optional[Any] = None,
        access_list_builder: Optional[Any] = None,
        clock: Optional[Callable[[], datetime]] = None,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._access_repository = access_repository
        self._people = people
        self._custody_repository = custody_repository
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._replay_ledger = replay_ledger
        self._change_reviews = change_reviews
        self._access_list_builder = access_list_builder
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(timezone.utc))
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
    ) -> tuple[AccessRequestV1, Any]:
        """Defense-in-depth verification of ``access.resolved`` sender, authority token, and stored request (C03)."""

        from custom_messages.wire.models import AccessResolvedBody

        verified = delivery.verified
        message_id = verified.frame.message_id
        if not isinstance(verified.body, AccessResolvedBody):
            raise FrameRefused("invalid_body", "access.resolved body must be an AccessResolvedBody", at="/body")
        typed_body = verified.body
        request_id = typed_body.request_id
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
            raise self._refuse_bad_authority(
                message_id=message_id,
                request_id=request_id,
                reason="unknown_request",
                detail=f"Access request {request_id!r} was not found in team {self._team_id!r}",
            )

        if request.status is AccessRequestStatus.WAITING:
            raise self._refuse_bad_authority(
                message_id=message_id,
                request_id=request_id,
                reason="still_waiting",
                detail=f"Access request {request_id!r} is still waiting",
            )

        if not _decider_matches(request, person):
            raise self._refuse_bad_authority(
                message_id=message_id,
                request_id=request_id,
                reason="decider_mismatch",
                detail="access_request authority token person does not match the recorded decider",
            )

        return request, typed_body

    async def _resolve_waiting_holder(self, request: AccessRequestV1) -> Optional[tuple[str, str, Any]]:
        """Return ``(task_id, holder_agent_id, custody_row)`` for an open agent wait, or ``None`` when no decision is sent."""

        if request.requester_agent_id is None or not request.task_id:
            self._logger.info(
                "Recorded access.resolved for request with no waiting agent. "
                "event=team_access_resolved_no_waiting_agent team=%s request_id=%s status=%s",
                self._team_id,
                request.request_id,
                request.status.value,
            )
            return None

        task_id = valid_record_id(request.task_id)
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

        if custody_row is not None:
            if custody_row.state in (STATE_QUEUED, STATE_HANDED_BACK) or (
                custody_row.state != STATE_CLAIMED or not custody_row.holder_agent_id
            ):
                self._logger.warning(
                    "Deferring access.resolved while task custody has no claimed holder. "
                    "event=team_access_resolved_unclaimed_custody team=%s request_id=%s task_id=%s custody_state=%s",
                    self._team_id,
                    request.request_id,
                    task_id,
                    custody_row.state,
                )
                raise DeferDelivery(delay_seconds=1.0, reason="task_custody_unclaimed")
            raw_holder: Optional[str] = custody_row.holder_agent_id
        else:
            raw_holder = request.requester_agent_id

        holder_agent_id = valid_agent_id(raw_holder)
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

        return task_id, holder_agent_id, custody_row

    async def _enqueue_access_decision(
        self,
        delivery: DurableDelivery,
        *,
        outbox: Protocol1DurableOutbox,
        installation: str,
        request_id: str,
        task_id: str,
        holder_agent_id: str,
        decision_body: Mapping[str, Any],
        delay_publish_until_utc: Optional[datetime] = None,
        delegator_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        audience = {
            "installation": installation,
            "team": self._team_id,
            "target": "agent",
            "id": holder_agent_id,
        }
        correlation = {
            "request_id": request_id,
            "task_id": task_id,
            "holder_agent_id": holder_agent_id,
        }
        extra_entries: tuple[Any, ...] = ()
        if delegator_agent_id and delegator_agent_id != holder_agent_id:
            decision_state = str((decision_body.get("status") or {}).get("state") or "")
            if decision_state in ("handed_down", "granted", "denied", "withdrawn", "refused"):
                fact_pub = TeamLedgerFactPublisher(team_id=self._team_id, logger=self._logger)
                fact_entry = fact_pub.prepare_entry(
                    outbox,
                    installation=installation,
                    recipient_agent_id=delegator_agent_id,
                    fact_id=normalize_fact_id("access_decided", request_id, decision_state),
                    task_id=task_id,
                    fact=access_decided_fact(request_id=request_id, status=decision_state),
                )
                if fact_entry is not None:
                    extra_entries = (fact_entry,)

        status, publish_result = await outbox.enqueue_and_publish_with_replay_ledger(
            replay_ledger=self._replay_ledger,
            replay_admission=delivery.admission,
            kind=ACCESS_DECISION_KIND,
            team=self._team_id,
            body=decision_body,
            audience=audience,
            agent=None,
            authority=None,
            correlation=correlation,
            delay_publish_until_utc=delay_publish_until_utc,
            extra_entries=extra_entries,
        )

        if status is ReplayStatus.NEW:
            self._logger.info(
                "Enqueued protocol 1 access.decision for waiting task holder. "
                "event=team_access_decision_enqueued team=%s request_id=%s task_id=%s "
                "holder_agent_id=%s state=%s published=%s delayed=%s",
                self._team_id,
                request_id,
                task_id,
                holder_agent_id,
                decision_body["status"]["state"],
                bool(publish_result.published) if publish_result is not None else False,
                delay_publish_until_utc is not None,
            )
        return status

    def _extract_refused_decision_context(
        self,
        outbox: Protocol1DurableOutbox,
        *,
        refused_message_id: str,
        sender_agent_id: str,
    ) -> Optional[tuple[Any, str, str, str, Mapping[str, Any]]]:
        """Validate a refused ``access.decision`` outbox entry and extract its re-route context."""

        entry = outbox.get_entry(refused_message_id)
        if (
            entry is None
            or entry.owner_scope != outbox.owner_scope
            or entry.team_id != self._team_id
            or entry.kind != ACCESS_DECISION_KIND
        ):
            self._logger.warning(
                "Ignored delivery.refused for unknown or unrelated access.decision outbox entry. "
                "event=team_access_decision_refusal_unknown_entry team=%s refused_message_id=%s sender=%s",
                self._team_id,
                refused_message_id,
                sender_agent_id,
            )
            return None
        try:
            original_frame = json.loads(entry.primary_frame_text)
        except ValueError:
            self._logger.warning(
                "Ignored delivery.refused because stored access.decision frame could not be parsed. "
                "event=team_access_decision_refusal_unparseable team=%s refused_message_id=%s",
                self._team_id,
                refused_message_id,
            )
            return None
        old_holder = str(
            entry.correlation.get("holder_agent_id")
            or (original_frame.get("audience") or {}).get("id")
            or ""
        ).strip()
        if not old_holder or sender_agent_id != old_holder:
            self._logger.warning(
                "Ignored delivery.refused for access.decision from an agent other than its target holder. "
                "event=team_access_decision_refusal_wrong_sender team=%s refused_message_id=%s "
                "expected_holder=%s sender=%s",
                self._team_id,
                refused_message_id,
                old_holder or "-",
                sender_agent_id,
            )
            return None
        decision_body = original_frame.get("body")
        if not isinstance(decision_body, Mapping):
            return None
        request_id = str(entry.correlation.get("request_id") or decision_body.get("request_id") or "").strip()
        task_id = str(entry.correlation.get("task_id") or entry.task_id or decision_body.get("task_id") or "").strip()
        if not request_id or not task_id:
            return None
        return entry, old_holder, request_id, task_id, decision_body

    async def handle_decision_refused(
        self,
        delivery: DurableDelivery,
        *,
        refused_message_id: str,
        reason: str,
        sender_agent_id: Optional[str],
    ) -> ReplayStatus:
        """Re-route a refused ``access.decision`` (``not_holder``) to the new ``STATE_CLAIMED`` holder (F3 / CON-2)."""

        if reason != "not_holder" or not refused_message_id or not sender_agent_id:
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            raise DeferDelivery(delay_seconds=1.0, reason="team_services_outbox_unavailable")

        context = await asyncio.to_thread(
            self._extract_refused_decision_context,
            outbox,
            refused_message_id=refused_message_id,
            sender_agent_id=sender_agent_id,
        )
        if context is None:
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        entry, old_holder, request_id, task_id, decision_body = context

        custody_row = await asyncio.to_thread(self._custody_repository.get, self._team_id, task_id)
        if custody_row is None or custody_row.is_terminal:
            self._logger.info(
                "Task has no open custody after access.decision not_holder refusal; skipping re-route. "
                "event=team_access_decision_refusal_task_closed team=%s request_id=%s task_id=%s",
                self._team_id,
                request_id,
                task_id,
            )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

        if custody_row.state != STATE_CLAIMED or not custody_row.holder_agent_id:
            self._logger.warning(
                "Deferring access.decision not_holder re-route while task custody has no claimed holder. "
                "event=team_access_decision_refusal_unclaimed_custody team=%s request_id=%s task_id=%s state=%s",
                self._team_id,
                request_id,
                task_id,
                custody_row.state,
            )
            raise DeferDelivery(delay_seconds=1.0, reason="task_custody_unclaimed")

        new_holder = valid_agent_id(custody_row.holder_agent_id)
        if new_holder is None or new_holder == old_holder:
            self._logger.warning(
                "Skipped access.decision not_holder re-route because custody holder is invalid or unchanged. "
                "event=team_access_decision_refusal_not_rerouted team=%s request_id=%s task_id=%s "
                "old_holder=%s current_holder=%s",
                self._team_id,
                request_id,
                task_id,
                old_holder,
                custody_row.holder_agent_id,
            )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

        # F4: If a stale ONE_TIME granted decision is re-routed after custody moved,
        # fail closed instead of delivering granted to the new holder.
        reroute_req = await asyncio.to_thread(self._access_repository.get_request, request_id)
        if (
            reroute_req is not None
            and reroute_req.lifetime is GrantLifetime.ONE_TIME
            and reroute_req.custody_token is not None
            and custody_row.custody_token != reroute_req.custody_token
        ):
            self._logger.warning(
                "Refusing stale ONE_TIME access.decision re-route because custody_token advanced (F4). "
                "event=team_access_decision_reroute_stale_custody_token team=%s request_id=%s task_id=%s "
                "bound_custody_token=%s live_custody_token=%s new_holder=%s",
                self._team_id,
                request_id,
                task_id,
                reroute_req.custody_token,
                custody_row.custody_token,
                new_holder,
            )
            if reroute_req.status is AccessRequestStatus.GRANTED and reroute_req.grant_ids:
                await asyncio.to_thread(
                    self._access_repository.revoke_all,
                    self._team_id,
                    reroute_req.grant_ids,
                    actor=SubjectRefV1(kind=SubjectKind.TEAM, id=self._team_id),
                    at=self._clock(),
                )
            decision_body = {
                "request_id": request_id,
                "task_id": task_id,
                "status": {
                    "state": "refused",
                    "code": "not_allowed",
                    "message": (
                        "This one-time access request was bound to an earlier custody run "
                        "and is no longer valid for the current holder."
                    ),
                },
            }

        partition_count = outbox.partitions or DEFAULT_PARTITION_COUNT
        same_partition = (
            agent_partition(self._team_id, old_holder, partition_count)
            == agent_partition(self._team_id, new_holder, partition_count)
        )
        delay_until: Optional[datetime] = None
        if same_partition:
            published_at = entry.primary_published_at_utc or entry.created_at_utc
            delay_until = utc(published_at) + timedelta(seconds=ACCESS_DECISION_REROUTE_DUPLICATE_WINDOW_SECONDS)

        return await self._enqueue_access_decision(
            delivery,
            outbox=outbox,
            installation=installation,
            request_id=request_id,
            task_id=task_id,
            holder_agent_id=new_holder,
            decision_body=decision_body,
            delay_publish_until_utc=delay_until,
        )

    async def handle_access_resolved(self, delivery: DurableDelivery) -> ReplayStatus:
        """Process one verified ``access.resolved`` delivery and enqueue ``access.decision``."""

        if self._change_reviews is not None:
            from custom_messages.wire.frame import wire_dump
            from custom_messages.wire.models import AccessResolvedBody

            verified = delivery.verified
            if not isinstance(verified.body, AccessResolvedBody):
                raise FrameRefused("invalid_body", "access.resolved body must be an AccessResolvedBody", at="/body")
            typed_body = verified.body
            raw_req_id = typed_body.request_id
            if not isinstance(raw_req_id, str) or not raw_req_id.strip():
                raise FrameRefused(
                    "invalid_body", "access.resolved requires a non-empty request_id", at="/body/request_id"
                )
            self._verify_gateway_sender(verified)
            person_ref = self._verify_authority_token(verified, request_id=raw_req_id)
            person = await asyncio.to_thread(self._people.person_by_ref, person_ref)
            if person is None:
                raise self._refuse_bad_authority(
                    message_id=verified.frame.message_id,
                    request_id=raw_req_id,
                    reason="unknown_person_ref",
                    detail="access_request authority token names a person this team does not know",
                )
            case = await asyncio.to_thread(self._change_reviews.lookup_case_by_review_request, raw_req_id)
            if case is not None:
                return cast(
                    ReplayStatus,
                    await self._change_reviews.handle_change_review_resolved(
                        delivery,
                        case=case,
                        raw_body=wire_dump(typed_body),
                        decider_person=person,
                    ),
                )

        request, resolved_body = await self._verify_access_resolved(delivery)
        resolved = await self._resolve_waiting_holder(request)
        if resolved is None:
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

        task_id, holder_agent_id, custody_row = resolved
        if (
            request.lifetime is GrantLifetime.ONE_TIME
            and request.custody_token is not None
            and custody_row is not None
            and custody_row.custody_token != request.custody_token
        ):
            self._logger.warning(
                "Refusing stale ONE_TIME access.resolved because live custody_token advanced (F4). "
                "event=team_access_resolved_stale_custody_token team=%s request_id=%s task_id=%s "
                "bound_custody_token=%s live_custody_token=%s holder=%s",
                self._team_id,
                request.request_id,
                task_id,
                request.custody_token,
                custody_row.custody_token,
                holder_agent_id,
            )
            if request.status is AccessRequestStatus.GRANTED and request.grant_ids:
                await asyncio.to_thread(
                    self._access_repository.revoke_all,
                    self._team_id,
                    request.grant_ids,
                    actor=SubjectRefV1(kind=SubjectKind.TEAM, id=self._team_id),
                    at=self._clock(),
                )
            decision_body = {
                "request_id": request.request_id,
                "task_id": task_id,
                "status": {
                    "state": "refused",
                    "code": "not_allowed",
                    "message": (
                        "This one-time access request was bound to an earlier custody run "
                        "and is no longer valid for the current holder."
                    ),
                },
            }
        else:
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

        custody_row = await asyncio.to_thread(self._custody_repository.get, self._team_id, task_id)
        if (
            self._access_list_builder is not None
            and custody_row is not None
            and isinstance(decision_body.get("status"), dict)
            and decision_body["status"].get("state") in {"granted", "handed_down"}
            and self._access_list_builder.host_tools_for_runtime(custody_row.holder_runtime_id) is not None
        ):
            now = self._clock()
            next_seq = await asyncio.to_thread(
                self._custody_repository.next_access_list_sequence,
                self._team_id,
                task_id,
                now=now,
            )
            access_list = await asyncio.to_thread(
                self._access_list_builder.build_for_custody_row,
                custody_row,
                sequence=next_seq,
                now=now,
            )
            if access_list is not None:
                decision_body = dict(decision_body)
                status_copy = dict(decision_body["status"])
                status_copy["access_list"] = access_list
                decision_body["status"] = status_copy
        delegator_agent_id: Optional[str] = None
        if (
            custody_row is not None
            and custody_row.requester_target == "agent"
            and custody_row.requester_id
        ):
            delegator_agent_id = valid_agent_id(custody_row.requester_id)

        return await self._enqueue_access_decision(
            delivery,
            outbox=outbox,
            installation=installation,
            request_id=request.request_id,
            task_id=task_id,
            holder_agent_id=holder_agent_id,
            decision_body=decision_body,
            delegator_agent_id=delegator_agent_id,
        )

    async def deliver_lead_withdrawal(
        self,
        request: AccessRequestV1,
        *,
        lead_agent_id: str,
    ) -> int:
        """Enqueue signed ``access.decision(withdrawn, by='lead')`` and ``ledger.fact(access_decided)`` atomically (A4, C06, C07)."""

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            self._logger.error(
                "Cannot deliver access.decision/ledger.fact after lead withdrawal because outbox or installation is unavailable. "
                "event=team_access_withdraw_outbox_unavailable team=%s request_id=%s",
                self._team_id,
                request.request_id,
            )
            raise RuntimeError(
                f"Cannot deliver lead access withdrawal for {request.request_id!r}: outbox or installation is unavailable."
            )
        unclaimed_task_id: Optional[str] = None
        try:
            resolved = await self._resolve_waiting_holder(request)
        except DeferDelivery as exc:
            # C34: Do not drop access.decision when the task is QUEUED or HANDED_BACK; persist a
            # durable pending-withdrawal marker so TeamCustodyService.handle_task_claimed delivers
            # access.decision(withdrawn, by='lead') atomically the moment a holder claims the task.
            unclaimed_task_id = valid_record_id(request.task_id) if request.task_id else None
            self._logger.info(
                "Waiting task for withdrawn access request is currently unclaimed; persisting durable pending delivery until next claim. "
                "event=team_access_withdraw_holder_deferred team=%s request_id=%s task_id=%s reason=%s",
                self._team_id,
                request.request_id,
                unclaimed_task_id or "-",
                exc.reason,
            )
            resolved = None

        entries_to_commit: list[Any] = []
        task_id_for_fact = valid_record_id(request.task_id) if request.task_id else None
        if resolved is None and unclaimed_task_id is not None:
            raced_holder = await asyncio.to_thread(
                self._custody_repository.record_pending_access_withdrawal,
                team_id=self._team_id,
                access_request_id=request.request_id,
                task_id=unclaimed_task_id,
                lead_agent_id=lead_agent_id,
            )
            if raced_holder:
                valid_raced = valid_agent_id(raced_holder)
                if valid_raced is not None:
                    self._logger.info(
                        "Custody was claimed concurrently before pending withdrawal insert; delivering access.decision immediately. "
                        "event=team_access_withdraw_raced_claim_resolved team=%s request_id=%s task_id=%s holder=%s",
                        self._team_id,
                        request.request_id,
                        unclaimed_task_id,
                        valid_raced,
                    )
                    resolved = (unclaimed_task_id, valid_raced, None)
        if resolved is not None:
            task_id, holder_agent_id, _custody_row = resolved
            task_id_for_fact = task_id
            decision_body: dict[str, Any] = {
                "request_id": request.request_id,
                "task_id": task_id,
                "status": {"state": "withdrawn", "by": "lead"},
            }
            entries_to_commit.append(
                outbox.prepare_entry(
                    kind=ACCESS_DECISION_KIND,
                    team=self._team_id,
                    body=decision_body,
                    audience={
                        "installation": installation,
                        "team": self._team_id,
                        "target": "agent",
                        "id": holder_agent_id,
                    },
                    agent=None,
                    authority=None,
                    correlation={
                        "request_id": request.request_id,
                        "task_id": task_id,
                        "holder_agent_id": holder_agent_id,
                    },
                )
            )
        valid_lead = valid_agent_id(lead_agent_id)
        if valid_lead is not None:
            fact_pub = TeamLedgerFactPublisher(team_id=self._team_id, logger=self._logger)
            fact_entry = fact_pub.prepare_entry(
                outbox,
                installation=installation,
                recipient_agent_id=valid_lead,
                fact_id=normalize_fact_id("access_decided", request.request_id, "withdrawn"),
                task_id=task_id_for_fact,
                fact=access_decided_fact(request_id=request.request_id, status="withdrawn"),
            )
            if fact_entry is not None:
                entries_to_commit.append(fact_entry)

        # A4: Notify the gateway edge with access.review(closed, reason='withdrawn') so the Inbox card closes.
        edge_id: Optional[str] = None
        if task_id_for_fact:
            custody_row = await asyncio.to_thread(self._custody_repository.get, self._team_id, task_id_for_fact)
            if custody_row is not None:
                root_row = (
                    custody_row
                    if custody_row.task_id == custody_row.root_task_id
                    else await asyncio.to_thread(
                        self._custody_repository.get, self._team_id, custody_row.root_task_id
                    )
                )
                if root_row is not None and root_row.requester_target == "edge" and root_row.requester_id:
                    edge_id = str(root_row.requester_id).strip() or None
        if edge_id:
            entries_to_commit.append(
                outbox.prepare_entry(
                    kind="access.review",
                    team=self._team_id,
                    body={
                        "request_id": request.request_id,
                        "state": {"type": "closed", "reason": "withdrawn"},
                    },
                    audience={
                        "installation": installation,
                        "team": self._team_id,
                        "target": "edge",
                        "id": edge_id,
                    },
                    agent=None,
                    authority=None,
                    correlation={
                        "request_id": request.request_id,
                        "task_id": task_id_for_fact,
                    },
                )
            )

        if not entries_to_commit:
            return 0
        stored_entries = await asyncio.to_thread(
            outbox.repository.enqueue_many,
            entries_to_commit,
            deduplicate_unsent=True,
        )
        publish_entry = getattr(outbox, "publish_entry", None)
        if callable(publish_entry):
            for stored in stored_entries:
                try:
                    await publish_entry(stored.message_id)
                except Exception as exc:
                    self._logger.warning(
                        "Immediate publish failed after atomic access.withdraw outbox commit; drainer will retry. "
                        "event=team_access_withdraw_publish_deferred team=%s request_id=%s message_id=%s error=%s",
                        self._team_id,
                        request.request_id,
                        stored.message_id,
                        exc,
                    )
        else:
            outbox.signal_wakeup()
        return len(stored_entries)


__all__ = [
    "ACCESS_DECISION_KIND",
    "ACCESS_RESOLVED_KIND",
    "LEAD_WITHDRAW_NOTE_PREFIX",
    "TeamAccessDecisionService",
    "build_access_decision_body",
    "format_lead_withdraw_note",
    "lead_withdraw_note_tag",
    "parse_lead_withdraw_note",
    "resolve_granted_decision_terms",
]
