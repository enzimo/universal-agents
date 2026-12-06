"""Team-services handling of protocol 1 ``access.request`` -> ``access.review`` / ``access.decision`` (A4, C03).

Reuses ``AccessRequests.submit`` inside ``team_services`` (no duplicated hand-down, dual-check,
block, or folder logic) so agents can request access strictly over the wire:

1. Verifies the sender is a live agent with a verified session (refusing non-agent senders)
   and, when ``team_services_task_custody`` tracks ``task_id``, verifies the sender is the
   claimed holder (capturing the live ``custody_token`` for C02 one-time binding).
2. Calls ``AccessRequests.submit`` with the wire ``request_id``, ``action_digest``, and
   ``custody_token``.
3. Atomically commits ``protocol1_replay_ledger`` + outbox entries:
   - ``access.decision`` to the requesting agent (``already_held``, ``handed_down``,
     ``waiting``, or ``refused``);
   - ``access.review`` (``state.type="open"``) to the gateway edge when human/admin review
     is required and an edge route exists;
   - ``ledger.fact(access_requested)`` (and ``access_decided`` on immediate hand-down) to the
     team lead's ``WorkLedger``.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import logging
from typing import Any, Callable, Mapping, Optional, cast

from access_control.decisions import FolderTargetRefused, HandDownRefused
from access_control.entities import (
    AGENT_ROLE_TEAM_LEAD,
    AGENT_ROLE_WORKER,
    AgentPrincipal,
    PersonPrincipal,
)
from access_control.folders import FolderIdError
from access_control.people_directory import PeopleDirectory
from access_control.requests import AccessRequests, RequestOutcome
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccessRequestV1,
    GrantLifetime,
    TargetKind,
    TargetRefV1,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame, body_model
from custom_messages.wire.refusals import FrameRefused
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.durable_receiver import (
    DeferDelivery,
    DeliveryRefused,
    DurableDelivery,
)
from storage.protocol1_durable_repository import NewDurableOutboxEntry
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
from storage.team_custody_repository import (
    STATE_CLAIMED,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)
from team_services.ledger_facts import (
    TeamLedgerFactPublisher,
    access_decided_fact,
    access_requested_fact,
    normalize_fact_id,
)
from team_services.wire_helpers import valid_agent_id, valid_record_id

_LOGGER = logging.getLogger(__name__)

ACCESS_REQUEST_KIND = "access.request"
ACCESS_REVIEW_KIND = "access.review"
ACCESS_DECISION_KIND = "access.decision"
DEFAULT_REVIEW_EXPIRY_HOURS = 72
_NOTE_MAX_CHARS = 2000


def _review_choices_for(request: AccessRequestV1) -> list[str]:
    """Build schema-valid ``access.review`` choices for a waiting access request."""

    choices = ["approve"]
    if request.level is not AccessLevel.READ:
        choices.append("approve_read")
    if request.work_id and request.lifetime not in {GrantLifetime.ONE_TIME, GrantLifetime.TASK}:
        choices.append("approve_task")
    choices.append("deny")
    return choices


def _wire_access_ask_from_request(request: AccessRequestV1) -> dict[str, Any]:
    """Encode ``AccessRequestV1`` back into wire ``common.$defs.access_ask`` (``type='access'``)."""

    target_kind = request.target.kind.value
    if target_kind not in {"tool", "tool_set", "folder"}:
        target_kind = "tool"
    ask: dict[str, Any] = {
        "type": "access",
        "target": {"kind": target_kind, "id": request.target.id},
        "level": request.level.value,
        "lifetime": request.lifetime.value,
        "hand_on": bool(request.hand_on),
    }
    if request.lifetime is GrantLifetime.UNTIL and request.expires_at_utc is not None:
        delta = request.expires_at_utc - request.created_at_utc
        hours = max(1, min(2160, int(round(delta.total_seconds() / 3600.0)) or 1))
        ask["hours"] = hours
    if request.action_digest:
        ask["action_digest"] = request.action_digest
    return ask


def build_access_review_open_body(
    request: AccessRequestV1,
    *,
    task_id: str,
    requester_agent: str,
    delivery_ref: Optional[str],
    now: datetime,
) -> dict[str, Any]:
    """Build and schema-validate an ``access.review`` body with ``state.type='open'``."""

    if request.person_lacks_access or not delivery_ref:
        decider: dict[str, Any] = {"type": "administrators"}
    else:
        decider = {"type": "person", "delivery_ref": delivery_ref}
    expires_at = (
        request.expires_at_utc
        if request.expires_at_utc is not None
        else now.astimezone(timezone.utc) + timedelta(hours=DEFAULT_REVIEW_EXPIRY_HOURS)
    )
    state: dict[str, Any] = {
        "type": "open",
        "task_id": task_id,
        "decider": decider,
        "requester_agent": requester_agent,
        "what": _wire_access_ask_from_request(request),
        "choices": _review_choices_for(request),
        "expires_at": format_timestamp(expires_at.astimezone(timezone.utc)),
    }
    reason = (request.reason or "").strip()[:_NOTE_MAX_CHARS] or "Access requested by task."
    state["reason"] = reason
    body: dict[str, Any] = {"request_id": request.request_id, "state": state}
    adapter, _ = body_model(ACCESS_REVIEW_KIND)
    validated = adapter.validate_python(body)
    return cast(dict[str, Any], validated.model_dump(mode="json", exclude_none=True))


def _refusal_code_for(exc: Exception) -> str:
    msg = str(exc).lower()
    if "blocked" in msg:
        return "blocked"
    if isinstance(exc, (FolderTargetRefused, FolderIdError)):
        return "invalid_target"
    if "unknown" in msg or "folder" in msg or "target" in msg:
        return "invalid_target"
    return "not_allowed"


def _parse_access_target(raw_target: Mapping[str, Any]) -> TargetRefV1:
    kind_str = str(raw_target.get("kind") or "").strip()
    target_id = str(raw_target.get("id") or "").strip()
    if kind_str not in {"tool", "tool_set", "folder"} or not target_id:
        raise ValueError(f"Unsupported access target: {raw_target!r}")
    return TargetRefV1(kind=TargetKind(kind_str), id=target_id)


class TeamAccessRequestService:
    """Verify ``access.request`` on ``work.team``, invoke ``AccessRequests.submit``, and emit wire replies."""

    def __init__(
        self,
        *,
        team_id: str,
        requests_fn: Callable[[], Optional[AccessRequests]],
        people: PeopleDirectory,
        custody_repository: TeamCustodyRepository,
        outbox_fn: Callable[[], Optional[Protocol1DurableOutbox]],
        installation_fn: Callable[[], Optional[str]],
        replay_ledger: Protocol1ReplayLedger,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._requests_fn = requests_fn
        self._people = people
        self._custody_repository = custody_repository
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._replay_ledger = replay_ledger
        self._clock = clock
        self._logger = logger

    def _verify_agent_sender(self, verified: VerifiedFrame) -> tuple[str, str, str]:
        """Verify sender is a live agent with a verified session and return ``(agent_id, agent_type, role)``."""

        cert = verified.certificate
        session = verified.session
        raw_agent = getattr(verified.frame.issuer, "agent", None)
        agent_id = valid_agent_id(raw_agent) if isinstance(raw_agent, str) else None
        cert_roles = set(cert.roles) if cert is not None else set()
        if (
            cert is None
            or session is None
            or not agent_id
            or not ({"lead_host", "worker_host"} & cert_roles)
        ):
            raise FrameRefused(
                "wrong_sender",
                "access.request must be sent by a verified agent session on lead_host or worker_host",
                at="/issuer",
            )
        agent_type = str(getattr(session, "agent_type", "") or "").strip() or "Worker"
        session_role = str(getattr(session, "agent_role", "") or "").strip()
        access_role = AGENT_ROLE_TEAM_LEAD if session_role == "lead" else AGENT_ROLE_WORKER
        return agent_id, agent_type, access_role

    def _resolve_person(
        self,
        verified: VerifiedFrame,
        custody_row: Optional[TeamTaskCustodyRecord],
    ) -> Optional[PersonPrincipal]:
        person_ref: Optional[str] = None
        if verified.authority is not None:
            raw_person = getattr(verified.authority.token, "person", None)
            if isinstance(raw_person, str) and raw_person.strip():
                person_ref = raw_person.strip()
        if not person_ref and custody_row is not None and custody_row.person_ref:
            person_ref = custody_row.person_ref
        if not person_ref:
            return None
        now_person = self._people.person_by_ref(person_ref)
        if now_person is None or not now_person.active:
            return None
        return PersonPrincipal(
            person_id=now_person.person_id,
            team_id=self._team_id,
            roles=tuple(now_person.roles),
        )

    async def handle_access_request(self, delivery: DurableDelivery) -> ReplayStatus:
        """Process one verified durable ``access.request`` on ``work.team``."""

        verified = delivery.verified
        raw_body = verified.raw.get("body")
        if not isinstance(raw_body, Mapping):
            raise FrameRefused("invalid_body", "access.request body must be an object", at="/body")
        request_id = valid_record_id(raw_body.get("request_id"))
        task_id = valid_record_id(raw_body.get("task_id"))
        what = raw_body.get("what")
        if not request_id or not task_id or not isinstance(what, Mapping):
            raise FrameRefused("invalid_body", "access.request requires request_id, task_id, and what", at="/body")

        sender_agent_id, sender_agent_type, sender_role = self._verify_agent_sender(verified)

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        requests_svc = self._requests_fn()
        if outbox is None or not installation or requests_svc is None:
            raise DeferDelivery(delay_seconds=0.5, reason="team_services_access_requests_not_ready")

        custody_row = await asyncio.to_thread(self._custody_repository.get, self._team_id, task_id)
        if custody_row is not None:
            if custody_row.is_terminal:
                raise DeliveryRefused("task_closed", task_id=task_id)
            if custody_row.state != STATE_CLAIMED or custody_row.holder_agent_id != sender_agent_id:
                raise DeliveryRefused("not_holder", task_id=task_id)

        root_task_id = custody_row.root_task_id if custody_row is not None else task_id
        root_row = (
            custody_row
            if (custody_row is not None and custody_row.task_id == root_task_id)
            else await asyncio.to_thread(self._custody_repository.get, self._team_id, root_task_id)
        )
        live_custody_token = (
            int(custody_row.custody_token)
            if custody_row is not None and custody_row.custody_token > 0
            else None
        )
        work_id = (
            custody_row.request_id
            if custody_row is not None and custody_row.request_id
            else root_task_id
        )
        schedule_id = custody_row.schedule_id if custody_row is not None else None
        if schedule_id is None and verified.authority is not None:
            raw_sched = getattr(verified.authority.token, "schedule_id", None)
            if isinstance(raw_sched, str) and raw_sched.strip():
                schedule_id = raw_sched.strip()
        conversation_id = (
            (custody_row.conversation_id if custody_row is not None else None)
            or (root_row.conversation_id if root_row is not None else None)
        )

        # Idempotency check: if replay already recorded, do not re-submit.
        existing_req = await asyncio.to_thread(requests_svc.service.store.get_request, request_id)
        if existing_req is not None:
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

        what_type = str(what.get("type") or "").strip()
        if what_type != "access":
            decision_body: dict[str, Any] = {
                "request_id": request_id,
                "task_id": task_id,
                "status": {
                    "state": "refused",
                    "code": "not_allowed",
                    "message": f"Unsupported access.request ask type {what_type!r} on this handler.",
                },
            }
            return await self._commit_and_publish(
                delivery,
                outbox=outbox,
                installation=installation,
                request_id=request_id,
                task_id=task_id,
                sender_agent_id=sender_agent_id,
                decision_body=decision_body,
                extra_entries=(),
            )

        person = await asyncio.to_thread(self._resolve_person, verified, custody_row)
        principal = AgentPrincipal(
            agent_id=sender_agent_id,
            agent_type=sender_agent_type,
            role=sender_role,
            team_id=self._team_id,
            work_id=work_id,
            schedule_id=schedule_id,
        )
        reason = str(raw_body.get("reason") or "").strip() or "Access requested by task."

        try:
            raw_target = what.get("target")
            target = _parse_access_target(raw_target if isinstance(raw_target, Mapping) else {})
            level = AccessLevel(str(what.get("level") or "").strip().lower())
            lifetime = GrantLifetime(str(what.get("lifetime") or "until_revoked").strip().lower())
            raw_hours = what.get("hours")
            hours = int(raw_hours) if isinstance(raw_hours, int) and not isinstance(raw_hours, bool) else None
            hand_on = bool(what.get("hand_on", False))
            raw_digest = what.get("action_digest")
            action_digest = str(raw_digest).strip() if isinstance(raw_digest, str) and raw_digest.strip() else None

            outcome: RequestOutcome = await asyncio.to_thread(
                requests_svc.submit,
                requester=principal,
                person=person,
                target=target,
                level=level,
                reason=reason,
                lifetime=lifetime,
                hours=hours,
                task_id=task_id,
                conversation_id=conversation_id,
                hand_on=hand_on,
                request_id=request_id,
                action_digest=action_digest,
                custody_token=live_custody_token,
            )
        except (HandDownRefused, FolderTargetRefused, FolderIdError, ValueError) as exc:
            decision_body = {
                "request_id": request_id,
                "task_id": task_id,
                "status": {
                    "state": "refused",
                    "code": _refusal_code_for(exc),
                    "message": str(exc)[:_NOTE_MAX_CHARS] or "Access request refused.",
                },
            }
            return await self._commit_and_publish(
                delivery,
                outbox=outbox,
                installation=installation,
                request_id=request_id,
                task_id=task_id,
                sender_agent_id=sender_agent_id,
                decision_body=decision_body,
                extra_entries=(),
            )

        now = self._clock()
        extra_entries: list[NewDurableOutboxEntry] = []
        lead_agent_id = (
            root_row.holder_agent_id
            if root_row is not None and root_row.holder_agent_id
            else (
                custody_row.requester_id
                if custody_row is not None and custody_row.requester_target == "agent"
                else None
            )
        )
        fact_pub = TeamLedgerFactPublisher(team_id=self._team_id, logger=self._logger)

        if outcome.already_held or outcome.request is None:
            decision_body = {
                "request_id": request_id,
                "task_id": task_id,
                "status": {"state": "already_held"},
            }
        elif outcome.request.status is AccessRequestStatus.GRANTED:
            grant_level = outcome.grant.level.value if outcome.grant is not None else outcome.request.level.value
            grant_lifetime = (
                outcome.grant.lifetime.value if outcome.grant is not None else GrantLifetime.TASK.value
            )
            decision_body = {
                "request_id": request_id,
                "task_id": task_id,
                "status": {
                    "state": "handed_down",
                    "level": grant_level,
                    "lifetime": grant_lifetime,
                },
            }
            if lead_agent_id and lead_agent_id != sender_agent_id:
                f_req = fact_pub.prepare_entry(
                    outbox,
                    installation=installation,
                    recipient_agent_id=lead_agent_id,
                    fact_id=normalize_fact_id("access_requested", request_id),
                    task_id=task_id,
                    fact=access_requested_fact(
                        request_id=request_id,
                        by=sender_agent_id,
                        target_kind=outcome.request.target.kind.value,
                        target_id=outcome.request.target.id,
                        level=outcome.request.level.value,
                    ),
                )
                f_dec = fact_pub.prepare_entry(
                    outbox,
                    installation=installation,
                    recipient_agent_id=lead_agent_id,
                    fact_id=normalize_fact_id("access_decided", request_id, "handed_down"),
                    task_id=task_id,
                    fact=access_decided_fact(request_id=request_id, status="handed_down"),
                )
                if f_req is not None:
                    extra_entries.append(f_req)
                if f_dec is not None:
                    extra_entries.append(f_dec)
        else:
            stored_req = outcome.request
            decider_label = "administrator" if stored_req.person_lacks_access else "person"
            decision_body = {
                "request_id": request_id,
                "task_id": task_id,
                "status": {"state": "waiting", "decider": decider_label},
            }
            edge_id = (
                root_row.requester_id
                if root_row is not None and root_row.requester_target == "edge" and root_row.requester_id
                else None
            )
            delivery_ref = (
                (root_row.delivery_ref if root_row is not None else None)
                or (custody_row.delivery_ref if custody_row is not None else None)
            )
            if edge_id:
                review_body = build_access_review_open_body(
                    stored_req,
                    task_id=task_id,
                    requester_agent=sender_agent_id,
                    delivery_ref=delivery_ref,
                    now=now,
                )
                extra_entries.append(
                    outbox.prepare_entry(
                        kind=ACCESS_REVIEW_KIND,
                        team=self._team_id,
                        body=review_body,
                        audience={
                            "installation": installation,
                            "team": self._team_id,
                            "target": "edge",
                            "id": edge_id,
                        },
                        correlation={"request_id": request_id, "task_id": task_id},
                    )
                )
            if lead_agent_id:
                f_req = fact_pub.prepare_entry(
                    outbox,
                    installation=installation,
                    recipient_agent_id=lead_agent_id,
                    fact_id=normalize_fact_id("access_requested", request_id),
                    task_id=task_id,
                    fact=access_requested_fact(
                        request_id=request_id,
                        by=sender_agent_id,
                        target_kind=stored_req.target.kind.value,
                        target_id=stored_req.target.id,
                        level=stored_req.level.value,
                    ),
                )
                if f_req is not None:
                    extra_entries.append(f_req)

        return await self._commit_and_publish(
            delivery,
            outbox=outbox,
            installation=installation,
            request_id=request_id,
            task_id=task_id,
            sender_agent_id=sender_agent_id,
            decision_body=decision_body,
            extra_entries=tuple(extra_entries),
        )

    async def _commit_and_publish(
        self,
        delivery: DurableDelivery,
        *,
        outbox: Protocol1DurableOutbox,
        installation: str,
        request_id: str,
        task_id: str,
        sender_agent_id: str,
        decision_body: Mapping[str, Any],
        extra_entries: tuple[NewDurableOutboxEntry, ...],
    ) -> ReplayStatus:
        adapter, _ = body_model(ACCESS_DECISION_KIND)
        validated = cast(dict[str, Any], adapter.validate_python(dict(decision_body)).model_dump(mode="json", exclude_none=True))
        status, _pub = await outbox.enqueue_and_publish_with_replay_ledger(
            replay_ledger=self._replay_ledger,
            replay_admission=delivery.admission,
            kind=ACCESS_DECISION_KIND,
            team=self._team_id,
            body=validated,
            audience={
                "installation": installation,
                "team": self._team_id,
                "target": "agent",
                "id": sender_agent_id,
            },
            agent=None,
            authority=None,
            correlation={"request_id": request_id, "task_id": task_id, "holder_agent_id": sender_agent_id},
            extra_entries=extra_entries,
        )
        if status is ReplayStatus.NEW:
            self._logger.info(
                "Processed wire access.request and enqueued access.decision. "
                "event=team_access_request_processed team=%s request_id=%s task_id=%s "
                "sender=%s state=%s extra_frames=%d",
                self._team_id,
                request_id,
                task_id,
                sender_agent_id,
                validated["status"]["state"],
                len(extra_entries),
            )
        return status


__all__ = [
    "ACCESS_DECISION_KIND",
    "ACCESS_REQUEST_KIND",
    "ACCESS_REVIEW_KIND",
    "TeamAccessRequestService",
    "build_access_review_open_body",
]
