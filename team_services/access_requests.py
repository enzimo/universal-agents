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
from access_control.entities import AgentPrincipal, PersonPrincipal
from ua_kernel.agent_constants import AGENT_ROLE_TEAM_LEAD, AGENT_ROLE_WORKER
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
from storage.protocol1_durable_types import DurableOutboxHandle
from storage.protocol1_durable_types import DeferDelivery, DeliveryRefused, DurableDelivery
from storage.protocol1_durable_repository import NewDurableOutboxEntry
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
from storage.team_custody_fsm import STATE_CLAIMED
from storage.team_custody_repository import TeamCustodyRepository, TeamTaskCustodyRecord
from team_services.access_decisions import parse_lead_withdraw_note
from team_services.people import work_decision_roles
from storage.ledger_facts import (
    TeamLedgerFactPublisher,
    access_decided_fact,
    access_requested_fact,
    normalize_fact_id,
)
from custom_messages.wire_helpers import valid_agent_id, valid_record_id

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
        outbox_fn: Callable[[], Optional[DurableOutboxHandle]],
        installation_fn: Callable[[], Optional[str]],
        replay_ledger: Protocol1ReplayLedger,
        authorization_enabled_fn: Callable[[], bool] = lambda: True,
        change_reviews: Optional[Any] = None,
        access_list_builder: Optional[Any] = None,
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
        self._authorization_enabled_fn = authorization_enabled_fn
        self._change_reviews = change_reviews
        self._access_list_builder = access_list_builder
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

    def _extract_authority_claims(self, verified: VerifiedFrame) -> tuple[Optional[str], Optional[str]]:
        """Extract ``(bound_root_task_id, token_person_ref)`` from verified ``root_task`` authority (C30)."""

        if verified.authority is None:
            return None, None
        token = getattr(verified.authority, "token", None)
        if token is None:
            return None, None
        bound_to = getattr(token, "bound_to", None)
        raw_root = getattr(bound_to, "id", None) if bound_to is not None else None
        token_root_id = str(raw_root).strip() if isinstance(raw_root, str) and raw_root.strip() else None
        raw_person = getattr(token, "person", None)
        token_person_ref = str(raw_person).strip() if isinstance(raw_person, str) and raw_person.strip() else None
        return token_root_id, token_person_ref

    def _token_request_id(self, verified: VerifiedFrame) -> Optional[str]:
        """The ``request_id`` the verified ``root_task`` authority token is bound to, if any."""

        token = getattr(verified.authority, "token", None) if verified.authority is not None else None
        raw_request = getattr(getattr(token, "bound_to", None), "request_id", None)
        return str(raw_request).strip() if isinstance(raw_request, str) and raw_request.strip() else None

    def _resolve_person(
        self,
        *,
        custody_row: Optional[TeamTaskCustodyRecord],
        token_person_ref: Optional[str],
        token_root_id: Optional[str] = None,
        token_request_id: Optional[str] = None,
    ) -> Optional[PersonPrincipal]:
        """Resolve the person strictly from ``custody_row`` when present, else from verified authority (C30).

        Their roles are those their work is decided with (``work_decision_roles``): none for a run
        the scheduler signed with the "no roles" marker, read from the custody record's ids and from
        the token the frame carries. Agents ask for access only over the wire, so without this an
        unvouched run's request was decided with its owner's roles here while every tool call of the
        same run was decided without them.
        """

        person_ref: Optional[str] = None
        if custody_row is not None and custody_row.person_ref:
            person_ref = custody_row.person_ref
        elif custody_row is None and token_person_ref:
            person_ref = token_person_ref
        if not person_ref:
            return None
        now_person = self._people.person_by_ref(person_ref)
        if now_person is None or not now_person.active:
            return None
        roles = work_decision_roles(now_person.roles, root_task_id=token_root_id, request_id=token_request_id)
        if custody_row is not None:
            roles = work_decision_roles(
                roles, root_task_id=custody_row.root_task_id, request_id=custody_row.request_id
            )
        return PersonPrincipal(
            person_id=now_person.person_id,
            team_id=self._team_id,
            roles=roles,
        )

    def _build_replies_from_stored_request(
        self,
        stored_req: AccessRequestV1,
        *,
        outbox: DurableOutboxHandle,
        installation: str,
        task_id: str,
        sender_agent_id: str,
        custody_row: Optional[TeamTaskCustodyRecord],
        root_row: Optional[TeamTaskCustodyRecord],
        requests_svc: AccessRequests,
        now: datetime,
    ) -> tuple[dict[str, Any], list[NewDurableOutboxEntry]]:
        """Rebuild ``access.decision``, optional ``access.review``, and ``ledger.fact`` from a stored request (C31)."""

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

        if stored_req.status is AccessRequestStatus.GRANTED:
            first_grant = (
                requests_svc.service.store.get(stored_req.grant_ids[0])
                if stored_req.grant_ids
                else None
            )
            grant_level = first_grant.level.value if first_grant is not None else stored_req.level.value
            grant_lifetime = (
                first_grant.lifetime.value if first_grant is not None else GrantLifetime.TASK.value
            )
            handed_down = (
                stored_req.decided_by is not None
                and stored_req.decided_by.kind.value == "agent_type"
            )
            state_name = "handed_down" if handed_down else "granted"
            status_obj: dict[str, Any] = {
                "state": state_name,
                "level": grant_level,
                "lifetime": grant_lifetime,
            }
            if state_name == "granted" and grant_lifetime == GrantLifetime.UNTIL.value:
                exp = (
                    first_grant.expires_at_utc
                    if first_grant is not None and first_grant.expires_at_utc is not None
                    else stored_req.expires_at_utc
                )
                if exp is not None:
                    status_obj["expires_at"] = format_timestamp(exp.astimezone(timezone.utc))
            if (
                self._access_list_builder is not None
                and custody_row is not None
                and state_name in {"granted", "handed_down"}
                and self._access_list_builder.host_tools_for_runtime(custody_row.holder_runtime_id) is not None
            ):
                next_seq = self._custody_repository.next_access_list_sequence(
                    self._team_id,
                    task_id,
                    now=now,
                )
                access_list = self._access_list_builder.build_for_custody_row(
                    custody_row,
                    sequence=next_seq,
                    now=now,
                )
                if access_list is not None:
                    status_obj["access_list"] = access_list
            decision_body: dict[str, Any] = {
                "request_id": stored_req.request_id,
                "task_id": task_id,
                "status": status_obj,
            }
            if lead_agent_id and lead_agent_id != sender_agent_id:
                f_req = fact_pub.prepare_entry(
                    outbox,
                    installation=installation,
                    recipient_agent_id=lead_agent_id,
                    fact_id=normalize_fact_id("access_requested", stored_req.request_id),
                    task_id=task_id,
                    fact=access_requested_fact(
                        request_id=stored_req.request_id,
                        by=sender_agent_id,
                        target_kind=stored_req.target.kind.value,
                        target_id=stored_req.target.id,
                        level=stored_req.level.value,
                    ),
                )
                f_dec = fact_pub.prepare_entry(
                    outbox,
                    installation=installation,
                    recipient_agent_id=lead_agent_id,
                    fact_id=normalize_fact_id("access_decided", stored_req.request_id, state_name),
                    task_id=task_id,
                    fact=access_decided_fact(request_id=stored_req.request_id, status=state_name),
                )
                if f_req is not None:
                    extra_entries.append(f_req)
                if f_dec is not None:
                    extra_entries.append(f_dec)
            return decision_body, extra_entries

        if stored_req.status is AccessRequestStatus.DENIED:
            status_obj = {"state": "denied"}
            note = str(stored_req.decision_note or "").strip()[:_NOTE_MAX_CHARS]
            if note:
                status_obj["note"] = note
            return {"request_id": stored_req.request_id, "task_id": task_id, "status": status_obj}, extra_entries

        if stored_req.status is AccessRequestStatus.REFUSED:
            msg = str(stored_req.apply_error or stored_req.decision_note or "Access request refused.").strip()[:_NOTE_MAX_CHARS]
            return {
                "request_id": stored_req.request_id,
                "task_id": task_id,
                "status": {"state": "refused", "code": "not_allowed", "message": msg},
            }, extra_entries

        if stored_req.status is AccessRequestStatus.WITHDRAWN:
            is_lead_note, clean_note = parse_lead_withdraw_note(stored_req.decision_note)
            # C41 / C44: Classify strictly by the shared structured lead-withdrawal prefix
            # (never by scanning free-text reason words) and strip the internal tag from note.
            by_value = "lead" if is_lead_note else "task_ended"
            withdrawn_status: dict[str, Any] = {"state": "withdrawn", "by": by_value}
            if clean_note:
                withdrawn_status["note"] = clean_note[:_NOTE_MAX_CHARS]
            return {
                "request_id": stored_req.request_id,
                "task_id": task_id,
                "status": withdrawn_status,
            }, extra_entries

        # WAITING
        decider_label = "administrator" if stored_req.person_lacks_access else "person"
        decision_body = {
            "request_id": stored_req.request_id,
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
                    correlation={"request_id": stored_req.request_id, "task_id": task_id},
                )
            )
        if lead_agent_id:
            f_req = fact_pub.prepare_entry(
                outbox,
                installation=installation,
                recipient_agent_id=lead_agent_id,
                fact_id=normalize_fact_id("access_requested", stored_req.request_id),
                task_id=task_id,
                fact=access_requested_fact(
                    request_id=stored_req.request_id,
                    by=sender_agent_id,
                    target_kind=stored_req.target.kind.value,
                    target_id=stored_req.target.id,
                    level=stored_req.level.value,
                ),
            )
            if f_req is not None:
                extra_entries.append(f_req)
        return decision_body, extra_entries

    async def handle_access_request(self, delivery: DurableDelivery) -> ReplayStatus:
        """Process one verified durable ``access.request`` on ``work.team``."""

        from pydantic import MISSING

        from custom_messages.wire.frame import wire_dump, wire_optional
        from custom_messages.wire.models import AccessRequestBody

        verified = delivery.verified
        if not isinstance(verified.body, AccessRequestBody):
            raise FrameRefused("invalid_body", "access.request body must be an AccessRequestBody", at="/body")
        typed_body = verified.body
        request_id = valid_record_id(typed_body.request_id)
        task_id = valid_record_id(typed_body.task_id)
        what_model = typed_body.what
        if not request_id or not task_id:
            raise FrameRefused("invalid_body", "access.request requires request_id, task_id, and what", at="/body")

        sender_agent_id, sender_agent_type, sender_role = self._verify_agent_sender(verified)

        # Phase 4 Step 7 R2: Change reviews run BEFORE authorization_enabled_fn so they work
        # regardless of whether team authorization is enabled or disabled.
        if str(what_model.type or "").strip() == "change_review" and self._change_reviews is not None:
            return cast(
                ReplayStatus,
                await self._change_reviews.handle_change_review_request(
                    delivery,
                    request_id=request_id,
                    task_id=task_id,
                    what=wire_dump(what_model),
                    sender_agent_id=sender_agent_id,
                    sender_agent_type=sender_agent_type,
                ),
            )

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            raise DeferDelivery(delay_seconds=0.5, reason="team_services_access_requests_not_ready")

        # C33: If authorization is disabled on this team, refuse cleanly instead of deferring forever.
        if not self._authorization_enabled_fn():
            return await self._commit_and_publish(
                delivery,
                outbox=outbox,
                installation=installation,
                request_id=request_id,
                task_id=task_id,
                sender_agent_id=sender_agent_id,
                decision_body={
                    "request_id": request_id,
                    "task_id": task_id,
                    "status": {
                        "state": "refused",
                        "code": "not_allowed",
                        "message": "Authorization is disabled on this team.",
                    },
                },
                extra_entries=(),
            )

        requests_svc = self._requests_fn()
        if requests_svc is None:
            raise DeferDelivery(delay_seconds=0.5, reason="team_services_access_requests_not_ready")

        custody_row = await asyncio.to_thread(self._custody_repository.get, self._team_id, task_id)
        token_root_id, token_person_ref = self._extract_authority_claims(verified)

        # C30: Bind authority token to the task's custody row (root_task_id and person_ref);
        # refuse untracked task_ids unless the verified root_task authority token is bound to task_id.
        if custody_row is None:
            if token_root_id != task_id:
                return await self._commit_and_publish(
                    delivery,
                    outbox=outbox,
                    installation=installation,
                    request_id=request_id,
                    task_id=task_id,
                    sender_agent_id=sender_agent_id,
                    decision_body={
                        "request_id": request_id,
                        "task_id": task_id,
                        "status": {
                            "state": "refused",
                            "code": "not_allowed",
                            "message": "Task is not tracked in team custody and carries no matching root_task authority.",
                        },
                    },
                    extra_entries=(),
                )
        else:
            if custody_row.is_terminal:
                raise DeliveryRefused("task_closed", task_id=task_id)
            if custody_row.state != STATE_CLAIMED or custody_row.holder_agent_id != sender_agent_id:
                raise DeliveryRefused("not_holder", task_id=task_id)
            if token_root_id is not None and token_root_id != custody_row.root_task_id:
                return await self._commit_and_publish(
                    delivery,
                    outbox=outbox,
                    installation=installation,
                    request_id=request_id,
                    task_id=task_id,
                    sender_agent_id=sender_agent_id,
                    decision_body={
                        "request_id": request_id,
                        "task_id": task_id,
                        "status": {
                            "state": "refused",
                            "code": "not_allowed",
                            "message": "Authority token root_task does not match this task's root.",
                        },
                    },
                    extra_entries=(),
                )
            if token_person_ref is not None and custody_row.person_ref and token_person_ref != custody_row.person_ref:
                return await self._commit_and_publish(
                    delivery,
                    outbox=outbox,
                    installation=installation,
                    request_id=request_id,
                    task_id=task_id,
                    sender_agent_id=sender_agent_id,
                    decision_body={
                        "request_id": request_id,
                        "task_id": task_id,
                        "status": {
                            "state": "refused",
                            "code": "not_allowed",
                            "message": "Authority token person does not match this task's owner.",
                        },
                    },
                    extra_entries=(),
                )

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
        from ua_kernel.context_profile_constants import WORKER_CONVERSATION_PREFIX

        root_conv = root_row.conversation_id if root_row is not None else None
        custody_conv = custody_row.conversation_id if custody_row is not None else None
        if isinstance(custody_conv, str) and custody_conv.startswith(WORKER_CONVERSATION_PREFIX):
            custody_conv = None
        conversation_id = root_conv or custody_conv

        # C31: Crash-retry recovery. If replay was NOT yet recorded but submit() already persisted
        # AccessRequestV1 before an outbox commit failure, rebuild and enqueue the exact replies
        # through _commit_and_publish (replay ledger + outbox idempotency make repeats harmless).
        existing_req = await asyncio.to_thread(requests_svc.service.store.get_request, request_id)
        if existing_req is not None:
            # C41: Never replay another task's or agent's request_id to a different sender/task.
            if existing_req.task_id != task_id or existing_req.requester_agent_id != sender_agent_id:
                self._logger.warning(
                    "Refused access.request whose request_id belongs to a different task or requester. "
                    "event=team_access_request_id_owner_mismatch team=%s request_id=%s "
                    "frame_task_id=%s stored_task_id=%s frame_agent=%s stored_agent=%s",
                    self._team_id,
                    request_id,
                    task_id,
                    existing_req.task_id,
                    sender_agent_id,
                    existing_req.requester_agent_id,
                )
                return await self._commit_and_publish(
                    delivery,
                    outbox=outbox,
                    installation=installation,
                    request_id=request_id,
                    task_id=task_id,
                    sender_agent_id=sender_agent_id,
                    decision_body={
                        "request_id": request_id,
                        "task_id": task_id,
                        "status": {
                            "state": "refused",
                            "code": "not_allowed",
                            "message": "This access request id belongs to a different task or agent.",
                        },
                    },
                    extra_entries=(),
                )
            rebuilt_decision, rebuilt_extra = await asyncio.to_thread(
                self._build_replies_from_stored_request,
                existing_req,
                outbox=outbox,
                installation=installation,
                task_id=task_id,
                sender_agent_id=sender_agent_id,
                custody_row=custody_row,
                root_row=root_row,
                requests_svc=requests_svc,
                now=self._clock(),
            )
            return await self._commit_and_publish(
                delivery,
                outbox=outbox,
                installation=installation,
                request_id=request_id,
                task_id=task_id,
                sender_agent_id=sender_agent_id,
                decision_body=rebuilt_decision,
                extra_entries=tuple(rebuilt_extra),
            )

        what_type = str(what_model.type or "").strip()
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

        person = await asyncio.to_thread(
            self._resolve_person,
            custody_row=custody_row,
            token_person_ref=token_person_ref,
            token_root_id=token_root_id,
            token_request_id=self._token_request_id(verified),
        )
        principal = AgentPrincipal(
            agent_id=sender_agent_id,
            agent_type=sender_agent_type,
            role=sender_role,
            team_id=self._team_id,
            work_id=work_id,
            schedule_id=schedule_id,
        )
        reason = str(wire_optional(typed_body.reason, "")).strip() or "Access requested by task."

        try:
            raw_target = wire_optional(getattr(what_model, "target", MISSING))
            target = _parse_access_target(wire_dump(raw_target) if raw_target is not None else {})
            level = AccessLevel(str(wire_optional(getattr(what_model, "level", MISSING), "") or "").strip().lower())
            lifetime = GrantLifetime(
                str(wire_optional(getattr(what_model, "lifetime", MISSING), "until_revoked") or "until_revoked").strip().lower()
            )
            raw_hours = wire_optional(getattr(what_model, "hours", MISSING))
            hours = int(raw_hours) if isinstance(raw_hours, int) and not isinstance(raw_hours, bool) else None
            hand_on = bool(wire_optional(getattr(what_model, "hand_on", MISSING), False))
            raw_digest = wire_optional(getattr(what_model, "action_digest", MISSING))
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
        if outcome.already_held or outcome.request is None:
            decision_body = {
                "request_id": request_id,
                "task_id": task_id,
                "status": {"state": "already_held"},
            }
            extra_entries: list[NewDurableOutboxEntry] = []
        else:
            decision_body, extra_entries = await asyncio.to_thread(
                self._build_replies_from_stored_request,
                outcome.request,
                outbox=outbox,
                installation=installation,
                task_id=task_id,
                sender_agent_id=sender_agent_id,
                custody_row=custody_row,
                root_row=root_row,
                requests_svc=requests_svc,
                now=now,
            )
            # If crash-window reuse observed an already-terminal decision (e.g. a
            # concurrent approve/deny during the re-check window), address the
            # immediate reply to the caller's wire request_id so send_access_request
            # wakes by exact request_id match without pausing for a future decision.
            if outcome.reused and outcome.request.status is not AccessRequestStatus.WAITING:
                decision_body = dict(decision_body)
                decision_body["request_id"] = request_id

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
        outbox: DurableOutboxHandle,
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
