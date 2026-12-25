"""Team-services handling of protocol 1 R2 change reviews (Phase 4 Step 7 A3, C08, C24).

``team_services`` is the sole authoritative writer of change-review lifecycle
state in ``change_cases`` (``open -> asked -> kept | used | stopped | withdrawn | expired``):

- **``access.request`` (``what.type == "change_review"``):** runs BEFORE the
  team's ``authorization_enabled`` check so change reviews work in both
  authorization modes. Verifies agent sender, custody holder, authority binding,
  and case ownership (refusing foreign cases with ``not_own_case``), writes the
  redacted brief JSON to ``UA1_BLOBS``, transitions ``open -> asked`` with a
  2-day deadline (or shorter scheduled deadline when supplied), and atomically
  enqueues ``access.decision(waiting)`` to the holder plus
  ``access.review(open)`` (strictly ``decider.type == "person"``) to the edge.
- **``access.resolved`` for a change review:** enforces strict person-only
  decision authority (even administrators are refused with ``not_the_decider``),
  refuses non-offered choices with ``choice_not_offered``, atomically records
  the single winner, emits ``access.decision(change_decided | withdrawn)`` to
  the holder and ``access.review(decided | closed)`` to the gateway edge, and
  invokes ``TeamTaskStopper.stop_root_tree`` on ``stop_request``.
- **``access.withdraw`` for a change review (C24):** withdraws open reviews
  belonging to the lead's root task and emits ``access.review(closed)`` plus
  ``access.decision(withdrawn)``.
- **Expiry sweep:** closes overdue ``asked`` reviews as ``expired``, emitting
  ``access.decision(change_not_decided)`` and ``access.review(closed, expired)``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional, Sequence, cast

from access_control.people_directory import PeopleDirectory
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import FrameRefused, VerifiedFrame, body_model, expected_idempotency_key
from custom_messages.wire.kinds import KINDS
from custom_transport.protocol1.blobs import BlobOwner, sha256_unpadded
from storage.protocol1_durable_types import DurableOutboxHandle
from storage.protocol1_durable_types import IdempotentOutboxEntry
from storage.protocol1_durable_types import DeferDelivery, DeliveryRefused, DurableDelivery
from storage.change_cases import ChangeCaseRecord, ChangeCaseStore
from storage.change_ledger import CaseState
from storage.protocol1_durable_repository import NewDurableOutboxEntry
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
from storage.team_custody_fsm import STATE_CLAIMED
from storage.team_custody_repository import TeamCustodyRepository, TeamTaskCustodyRecord
from ua_kernel.ports.team_services import BlobServiceHandle
from custom_messages.wire_helpers import valid_record_id

_LOGGER = logging.getLogger(__name__)

ACCESS_DECISION_KIND = "access.decision"
ACCESS_REVIEW_KIND = "access.review"
PERSON_NOTIFY_KIND = "person.notify"
CHANGE_REVIEW_CHOICES: tuple[str, ...] = ("keep_current", "use_change", "stop_request")
CHANGE_REVIEW_DECISION_CHOICES: frozenset[str] = frozenset(CHANGE_REVIEW_CHOICES)
CHANGE_REVIEW_RESOLVED_CHOICES: frozenset[str] = CHANGE_REVIEW_DECISION_CHOICES | frozenset({"withdrawn_by_message"})
CHANGE_REVIEW_EXPIRY = timedelta(days=2)
STOP_RETRY_INTERVAL_SECONDS = 30.0
MAX_STOP_RETRY_ATTEMPTS = 5

_NOTE_MAX_CHARS = 2000
_DELIVERY_REF_RE = re.compile(r"^dr_[A-Za-z0-9_-]{16,124}$")
_RECORD_VERSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_TERMINAL_CASE_STATES = frozenset(
    {
        CaseState.KEPT,
        CaseState.USED,
        CaseState.STOPPED,
        CaseState.EXPIRED,
        CaseState.WITHDRAWN,
    }
)
_CASE_STATE_TO_CHOICE: dict[CaseState, str] = {
    CaseState.KEPT: "keep_current",
    CaseState.USED: "use_change",
    CaseState.STOPPED: "stop_request",
}
_CHOICE_TO_CASE_STATE: dict[str, CaseState] = {
    "keep_current": CaseState.KEPT,
    "use_change": CaseState.USED,
    "stop_request": CaseState.STOPPED,
    "withdrawn_by_message": CaseState.WITHDRAWN,
}


def build_change_review_brief_bytes(case: ChangeCaseRecord) -> bytes:
    """Serialize a case's redacted brief for ``UA1_BLOBS`` storage."""

    brief = case.brief_dict()
    payload: dict[str, Any] = {
        "case_id": case.case_id,
        "record_kind": case.record_kind.value,
        "record_key": case.record_key,
        "record": case.record_label or brief.get("record") or case.record_key,
        "planned_fields": list(case.planned_fields),
        "changes": brief.get("changes", []),
        "earlier_changes_not_listed": int(brief.get("earlier_changes_not_listed") or 0),
        "now": brief.get("now", {}),
        "you_planned": brief.get("you_planned", {}),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def build_change_review_open_body(
    *,
    review_request_id: str,
    task_id: str,
    requester_agent: str,
    delivery_ref: str,
    case_id: str,
    question: str,
    brief_ref: Mapping[str, Any],
    expires_at: datetime,
) -> dict[str, Any]:
    """Build and schema-validate an ``access.review`` body with ``state.type='open'`` for a change review."""

    body: dict[str, Any] = {
        "request_id": review_request_id,
        "state": {
            "type": "open",
            "task_id": task_id,
            "decider": {"type": "person", "delivery_ref": delivery_ref},
            "requester_agent": requester_agent,
            "what": {
                "type": "change_review",
                "case_id": case_id,
                "question": question[:_NOTE_MAX_CHARS],
            },
            "brief": dict(brief_ref),
            "choices": list(CHANGE_REVIEW_CHOICES),
            "expires_at": format_timestamp(expires_at.astimezone(timezone.utc)),
        },
    }
    adapter, _ = body_model(ACCESS_REVIEW_KIND)
    validated = adapter.validate_python(body)
    return cast(dict[str, Any], validated.model_dump(mode="json", exclude_none=True))


def build_change_review_decision_body(
    case: ChangeCaseRecord,
    *,
    request_id: str,
    task_id: str,
) -> dict[str, Any]:
    """Build and schema-validate an ``access.decision`` body from a terminal ``ChangeCaseRecord``."""

    status: dict[str, Any]
    if case.state in _CASE_STATE_TO_CHOICE:
        choice = str(case.decision or "").strip() or _CASE_STATE_TO_CHOICE[case.state]
        status = {"state": "change_decided", "choice": choice}
        if choice == "use_change" and case.version_shown and _RECORD_VERSION_RE.fullmatch(case.version_shown):
            status["seen_version"] = case.version_shown
        note = str(case.decision_note or "").strip()[:_NOTE_MAX_CHARS]
        if note:
            status["note"] = note
    elif case.state is CaseState.EXPIRED:
        status = {"state": "change_not_decided"}
    else:
        by_val = str(case.decided_by or "").strip()
        if by_val not in {"lead", "task_ended", "person_message"}:
            by_val = "person_message" if str(case.decision_note or "").strip() == "person_message" else "task_ended"
        status = {"state": "withdrawn", "by": by_val}
    body: dict[str, Any] = {
        "request_id": request_id,
        "task_id": task_id,
        "status": status,
    }
    adapter, _ = body_model(ACCESS_DECISION_KIND)
    validated = adapter.validate_python(body)
    return cast(dict[str, Any], validated.model_dump(mode="json", exclude_none=True))


def _valid_delivery_ref(value: Optional[str]) -> Optional[str]:
    text = str(value or "").strip()
    if text and _DELIVERY_REF_RE.fullmatch(text):
        return text
    return None


def _edge_id_from_rows(
    root_row: Optional[TeamTaskCustodyRecord],
    custody_row: Optional[TeamTaskCustodyRecord],
    edges_fn: Callable[[], Sequence[str]],
) -> Optional[str]:
    for row in (root_row, custody_row):
        if row is not None and row.requester_target == "edge" and row.requester_id:
            return str(row.requester_id)
    edges = list(edges_fn())
    return str(edges[0]) if edges else None


def schedule_aware_expiry(
    schedule_store: Any,
    *,
    logger: logging.Logger = _LOGGER,
) -> Callable[[ChangeCaseRecord, Optional[str], datetime], datetime]:
    """Build the R3 expiry callback capping scheduled change reviews at ``min(now + 2d, next_fire_at)`` (C31).

    Falls back to ``now + CHANGE_REVIEW_EXPIRY`` when the schedule is absent, has no
    future ``next_fire_at``, or cannot be read/parsed (logging structured fallback context).
    """

    def _resolve(_case: ChangeCaseRecord, schedule_id: Optional[str], now: datetime) -> datetime:
        default_deadline = now + CHANGE_REVIEW_EXPIRY
        if not schedule_id:
            return default_deadline
        try:
            row = schedule_store.get_row(schedule_id)
        except Exception as exc:  # noqa: BLE001 - fall back to 2-day deadline and log
            logger.warning(
                "Could not read schedule for change-review expiry; using default 2-day deadline. "
                "event=change_review_expiry_schedule_lookup_failed schedule_id=%s error_type=%s error=%s",
                schedule_id,
                type(exc).__name__,
                exc,
            )
            return default_deadline
        raw_fire = row.get("next_fire_at") if isinstance(row, Mapping) else None
        if not raw_fire:
            return default_deadline
        if isinstance(raw_fire, datetime):
            next_fire = raw_fire
        else:
            try:
                next_fire = datetime.fromisoformat(str(raw_fire))
            except ValueError as exc:
                logger.warning(
                    "Could not parse schedule next_fire_at for change-review expiry; using default 2-day deadline. "
                    "event=change_review_expiry_schedule_lookup_failed schedule_id=%s raw_next_fire_at=%r error=%s",
                    schedule_id,
                    raw_fire,
                    exc,
                )
                return default_deadline
        if next_fire.tzinfo is None:
            next_fire = next_fire.replace(tzinfo=timezone.utc)
        if now < next_fire < default_deadline:
            return next_fire
        return default_deadline

    return _resolve


class TeamChangeReviewService:
    """Authoritative ``team_services`` coordinator for R2 change reviews."""

    def __init__(
        self,
        *,
        team_id: str,
        cases: ChangeCaseStore,
        people: PeopleDirectory,
        custody_repository: TeamCustodyRepository,
        outbox_fn: Callable[[], Optional[DurableOutboxHandle]],
        installation_fn: Callable[[], Optional[str]],
        replay_ledger: Protocol1ReplayLedger,
        blobs: Optional[BlobServiceHandle] = None,
        stopper: Any = None,
        edges_fn: Callable[[], Sequence[str]] = lambda: (),
        expiry_for_case: Optional[Callable[[ChangeCaseRecord, Optional[str], datetime], datetime]] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
        stop_retry_interval_seconds: float = STOP_RETRY_INTERVAL_SECONDS,
        max_stop_retry_attempts: int = MAX_STOP_RETRY_ATTEMPTS,
    ) -> None:
        self._team_id = team_id
        self._cases = cases
        self._people = people
        self._custody_repository = custody_repository
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._replay_ledger = replay_ledger
        self._blobs = blobs
        self._stopper = stopper
        self._edges_fn = edges_fn
        self._expiry_for_case = expiry_for_case
        self._clock = clock
        self._logger = logger
        self._stop_retry_interval_seconds = max(0.0, float(stop_retry_interval_seconds))
        self._max_stop_retry_attempts = max(1, int(max_stop_retry_attempts))
        self._stop_retry_state: dict[str, tuple[int, datetime]] = {}

    def _extract_authority_claims(self, verified: VerifiedFrame) -> tuple[Optional[str], Optional[str]]:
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

    async def _store_brief_blob(
        self,
        case: ChangeCaseRecord,
        *,
        person_ref: str,
    ) -> dict[str, Any]:
        brief_bytes = build_change_review_brief_bytes(case)
        if self._blobs is not None:
            owner = BlobOwner(request_id=case.request_id, person_ref=person_ref)
            return await self._blobs.put_and_register(
                brief_bytes,
                owner,
                media_type="application/json",
                name="change-brief.json",
            )
        return {
            "sha256": sha256_unpadded(brief_bytes),
            "size": len(brief_bytes),
            "media_type": "application/json",
            "name": "change-brief.json",
        }

    def _prepare_review_entry(
        self,
        outbox: DurableOutboxHandle,
        *,
        installation: str,
        edge_id: str,
        review_body: Mapping[str, Any],
        request_id: str,
        task_id: str = "",
    ) -> NewDurableOutboxEntry:
        adapter, _ = body_model(ACCESS_REVIEW_KIND)
        validated = cast(
            dict[str, Any], adapter.validate_python(dict(review_body)).model_dump(mode="json", exclude_none=True)
        )
        correlation: dict[str, Any] = {"request_id": request_id}
        if task_id:
            correlation["task_id"] = task_id
        return outbox.prepare_entry(
            kind=ACCESS_REVIEW_KIND,
            team=self._team_id,
            body=validated,
            audience={
                "installation": installation,
                "team": self._team_id,
                "target": "edge",
                "id": edge_id,
            },
            correlation=correlation,
        )

    async def _commit_decision(
        self,
        delivery: DurableDelivery,
        *,
        outbox: DurableOutboxHandle,
        installation: str,
        request_id: str,
        task_id: str,
        recipient_agent_id: str,
        decision_body: Mapping[str, Any],
        extra_entries: Sequence[NewDurableOutboxEntry] = (),
    ) -> ReplayStatus:
        adapter, _ = body_model(ACCESS_DECISION_KIND)
        validated = cast(
            dict[str, Any], adapter.validate_python(dict(decision_body)).model_dump(mode="json", exclude_none=True)
        )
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
                "id": recipient_agent_id,
            },
            agent=None,
            authority=None,
            correlation={"request_id": request_id, "task_id": task_id, "holder_agent_id": recipient_agent_id},
            extra_entries=tuple(extra_entries),
        )
        return status

    async def _commit_review_only(
        self,
        delivery: DurableDelivery,
        *,
        outbox: DurableOutboxHandle,
        installation: str,
        edge_id: str,
        request_id: str,
        review_body: Mapping[str, Any],
    ) -> ReplayStatus:
        adapter, _ = body_model(ACCESS_REVIEW_KIND)
        validated = cast(
            dict[str, Any], adapter.validate_python(dict(review_body)).model_dump(mode="json", exclude_none=True)
        )
        status, _pub = await outbox.enqueue_and_publish_with_replay_ledger(
            replay_ledger=self._replay_ledger,
            replay_admission=delivery.admission,
            kind=ACCESS_REVIEW_KIND,
            team=self._team_id,
            body=validated,
            audience={
                "installation": installation,
                "team": self._team_id,
                "target": "edge",
                "id": edge_id,
            },
            agent=None,
            authority=None,
            correlation={"request_id": request_id},
        )
        return status

    async def handle_change_review_request(
        self,
        delivery: DurableDelivery,
        *,
        request_id: str,
        task_id: str,
        what: Mapping[str, Any],
        sender_agent_id: str,
        sender_agent_type: str,
    ) -> ReplayStatus:
        """Handle verified ``access.request`` with ``what.type == "change_review"``."""

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            raise DeferDelivery(delay_seconds=0.5, reason="team_services_change_reviews_not_ready")

        case_id = valid_record_id(what.get("case_id"))
        question = str(what.get("question") or "").strip()[:_NOTE_MAX_CHARS]
        if not case_id or not question:
            raise FrameRefused("invalid_body", "change_review requires non-empty case_id and question", at="/body/what")

        verified = delivery.verified
        custody_row = await asyncio.to_thread(self._custody_repository.get, self._team_id, task_id)
        token_root_id, token_person_ref = self._extract_authority_claims(verified)

        def _refuse(code: str, message: str) -> dict[str, Any]:
            return {
                "request_id": request_id,
                "task_id": task_id,
                "status": {"state": "refused", "code": code, "message": message[:_NOTE_MAX_CHARS]},
            }

        if custody_row is None:
            if token_root_id != task_id:
                return await self._commit_decision(
                    delivery,
                    outbox=outbox,
                    installation=installation,
                    request_id=request_id,
                    task_id=task_id,
                    recipient_agent_id=sender_agent_id,
                    decision_body=_refuse(
                        "not_allowed",
                        "Task is not tracked in team custody and carries no matching root_task authority.",
                    ),
                )
        else:
            if custody_row.is_terminal:
                raise DeliveryRefused("task_closed", task_id=task_id)
            if custody_row.state != STATE_CLAIMED or custody_row.holder_agent_id != sender_agent_id:
                raise DeliveryRefused("not_holder", task_id=task_id)
            if token_root_id is not None and token_root_id != custody_row.root_task_id:
                return await self._commit_decision(
                    delivery,
                    outbox=outbox,
                    installation=installation,
                    request_id=request_id,
                    task_id=task_id,
                    recipient_agent_id=sender_agent_id,
                    decision_body=_refuse("not_allowed", "Authority token root_task does not match this task's root."),
                )
            if token_person_ref is not None and custody_row.person_ref and token_person_ref != custody_row.person_ref:
                return await self._commit_decision(
                    delivery,
                    outbox=outbox,
                    installation=installation,
                    request_id=request_id,
                    task_id=task_id,
                    recipient_agent_id=sender_agent_id,
                    decision_body=_refuse("not_allowed", "Authority token person does not match this task's owner."),
                )

        root_task_id = custody_row.root_task_id if custody_row is not None else task_id
        root_row = (
            custody_row
            if (custody_row is not None and custody_row.task_id == root_task_id)
            else await asyncio.to_thread(self._custody_repository.get, self._team_id, root_task_id)
        )
        person_ref = (
            (custody_row.person_ref if custody_row is not None and custody_row.person_ref else None)
            or (root_row.person_ref if root_row is not None and root_row.person_ref else None)
            or token_person_ref
        )
        person = await asyncio.to_thread(self._people.person_by_ref, person_ref) if person_ref else None
        if person is None or not person.active or not person_ref:
            return await self._commit_decision(
                delivery,
                outbox=outbox,
                installation=installation,
                request_id=request_id,
                task_id=task_id,
                recipient_agent_id=sender_agent_id,
                decision_body=_refuse(
                    "not_allowed",
                    "Change reviews require an active person behind the request.",
                ),
            )

        work_id = (
            (custody_row.request_id if custody_row is not None and custody_row.request_id else None)
            or (root_row.request_id if root_row is not None and root_row.request_id else None)
            or root_task_id
        )
        admitted_request_id = await asyncio.to_thread(
            self._cases.find_request_id_for_root_task, self._team_id, root_task_id, person.person_id
        )
        allowed_request_ids = {rid for rid in (admitted_request_id, work_id, root_task_id) if rid}

        case = await asyncio.to_thread(self._cases.get_case, self._team_id, case_id)
        if case is None or case.person_id != person.person_id or case.request_id not in allowed_request_ids:
            self._logger.info(
                "Refused change_review access.request for case not owned by asking request. "
                "event=team_change_review_not_own_case team=%s request_id=%s task_id=%s case_id=%s "
                "person_id=%s case_request_id=%s",
                self._team_id,
                request_id,
                task_id,
                case_id,
                person.person_id,
                case.request_id if case is not None else "-",
            )
            return await self._commit_decision(
                delivery,
                outbox=outbox,
                installation=installation,
                request_id=request_id,
                task_id=task_id,
                recipient_agent_id=sender_agent_id,
                decision_body=_refuse(
                    "not_own_case",
                    "That change case belongs to another request or does not exist.",
                ),
            )

        if case.state in _TERMINAL_CASE_STATES:
            return await self._commit_decision(
                delivery,
                outbox=outbox,
                installation=installation,
                request_id=request_id,
                task_id=task_id,
                recipient_agent_id=sender_agent_id,
                decision_body=build_change_review_decision_body(case, request_id=request_id, task_id=task_id),
            )

        schedule_id = (
            (custody_row.schedule_id if custody_row is not None else None)
            or (root_row.schedule_id if root_row is not None else None)
            or ""
        )
        from ua_kernel.context_profile_constants import WORKER_CONVERSATION_PREFIX

        root_conv = root_row.conversation_id if root_row is not None else None
        custody_conv = custody_row.conversation_id if custody_row is not None else None
        if isinstance(custody_conv, str) and custody_conv.startswith(WORKER_CONVERSATION_PREFIX):
            custody_conv = None
        conversation_id = root_conv or custody_conv or ""
        delivery_ref = _valid_delivery_ref(
            (root_row.delivery_ref if root_row is not None else None)
            or (custody_row.delivery_ref if custody_row is not None else None)
        )
        now = self._clock()
        expires_at = (
            await asyncio.to_thread(self._expiry_for_case, case, schedule_id or None, now)
            if self._expiry_for_case is not None
            else now + CHANGE_REVIEW_EXPIRY
        )

        opened_case, _transitioned = await asyncio.to_thread(
            self._cases.open_review,
            team_id=self._team_id,
            case_id=case_id,
            review_request_id=request_id,
            question=question,
            expires_at=expires_at,
            task_id=task_id,
            requester_agent_id=sender_agent_id,
            requester_agent_type=sender_agent_type,
            schedule_id=schedule_id,
            conversation_id=conversation_id,
            delivery_ref=delivery_ref or "",
            now=now,
        )
        if opened_case is None:
            return await self._commit_decision(
                delivery,
                outbox=outbox,
                installation=installation,
                request_id=request_id,
                task_id=task_id,
                recipient_agent_id=sender_agent_id,
                decision_body=_refuse("not_own_case", "That change case no longer exists."),
            )
        if opened_case.state in _TERMINAL_CASE_STATES:
            return await self._commit_decision(
                delivery,
                outbox=outbox,
                installation=installation,
                request_id=request_id,
                task_id=task_id,
                recipient_agent_id=sender_agent_id,
                decision_body=build_change_review_decision_body(opened_case, request_id=request_id, task_id=task_id),
            )
        superseded_old_request_id: Optional[str] = None
        if opened_case.state is CaseState.ASKED and opened_case.review_request_id != request_id:
            if opened_case.task_id == task_id:
                old_request_id = opened_case.review_request_id
                superseded = await asyncio.to_thread(
                    self._cases.supersede_review,
                    team_id=self._team_id,
                    case_id=case_id,
                    old_review_request_id=old_request_id,
                    new_review_request_id=request_id,
                    task_id=task_id,
                    question=question,
                    expires_at=expires_at,
                    requester_agent_id=sender_agent_id,
                    requester_agent_type=sender_agent_type,
                    schedule_id=schedule_id,
                    conversation_id=conversation_id,
                    delivery_ref=delivery_ref or "",
                    now=now,
                )
                if superseded is not None:
                    superseded_old_request_id = old_request_id
                    opened_case = superseded
                    self._logger.info(
                        "Superseded open change review for the same task with a new review request. "
                        "event=team_change_review_superseded team=%s case_id=%s old_request_id=%s "
                        "new_request_id=%s task_id=%s",
                        self._team_id,
                        case_id,
                        old_request_id,
                        request_id,
                        task_id,
                    )
                else:
                    latest = await asyncio.to_thread(self._cases.get_case, self._team_id, case_id)
                    if latest is not None and latest.state in _TERMINAL_CASE_STATES:
                        return await self._commit_decision(
                            delivery,
                            outbox=outbox,
                            installation=installation,
                            request_id=request_id,
                            task_id=task_id,
                            recipient_agent_id=sender_agent_id,
                            decision_body=build_change_review_decision_body(
                                latest, request_id=request_id, task_id=task_id
                            ),
                        )
                    return await self._commit_decision(
                        delivery,
                        outbox=outbox,
                        installation=installation,
                        request_id=request_id,
                        task_id=task_id,
                        recipient_agent_id=sender_agent_id,
                        decision_body=_refuse(
                            "not_allowed",
                            f"Change review {old_request_id} is already open for case {case_id}.",
                        ),
                    )
            else:
                return await self._commit_decision(
                    delivery,
                    outbox=outbox,
                    installation=installation,
                    request_id=request_id,
                    task_id=task_id,
                    recipient_agent_id=sender_agent_id,
                    decision_body=_refuse(
                        "not_allowed",
                        f"Change review {opened_case.review_request_id} is already open for case {case_id}.",
                    ),
                )

        extra_entries: list[NewDurableOutboxEntry] = []
        edge_id = _edge_id_from_rows(root_row, custody_row, self._edges_fn)
        if superseded_old_request_id and edge_id:
            extra_entries.append(
                self._prepare_review_entry(
                    outbox,
                    installation=installation,
                    edge_id=edge_id,
                    review_body={
                        "request_id": superseded_old_request_id,
                        "state": {"type": "closed", "reason": "withdrawn"},
                    },
                    request_id=superseded_old_request_id,
                    task_id=task_id,
                )
            )
        if opened_case.review_request_id == request_id and edge_id and delivery_ref:
            brief_ref = await self._store_brief_blob(opened_case, person_ref=person_ref)
            open_expires = (
                datetime.fromisoformat(opened_case.expires_at_utc)
                if opened_case.expires_at_utc
                else expires_at
            )
            review_body = build_change_review_open_body(
                review_request_id=request_id,
                task_id=task_id,
                requester_agent=sender_agent_id,
                delivery_ref=delivery_ref,
                case_id=case_id,
                question=opened_case.question or question,
                brief_ref=brief_ref,
                expires_at=open_expires,
            )
            extra_entries.append(
                self._prepare_review_entry(
                    outbox,
                    installation=installation,
                    edge_id=edge_id,
                    review_body=review_body,
                    request_id=request_id,
                    task_id=task_id,
                )
            )

        waiting_decision = {
            "request_id": request_id,
            "task_id": task_id,
            "status": {"state": "waiting", "decider": "person"},
        }
        status = await self._commit_decision(
            delivery,
            outbox=outbox,
            installation=installation,
            request_id=request_id,
            task_id=task_id,
            recipient_agent_id=sender_agent_id,
            decision_body=waiting_decision,
            extra_entries=extra_entries,
        )
        if status is ReplayStatus.NEW:
            self._logger.info(
                "Opened change review and enqueued access.review + access.decision(waiting). "
                "event=team_change_review_opened team=%s request_id=%s case_id=%s task_id=%s "
                "person_id=%s edge_id=%s has_delivery_ref=%s",
                self._team_id,
                request_id,
                case_id,
                task_id,
                person.person_id,
                edge_id or "-",
                bool(delivery_ref),
            )
        return status

    def lookup_case_by_review_request(self, review_request_id: str) -> Optional[ChangeCaseRecord]:
        return self._cases.get_by_review_request_id(self._team_id, review_request_id)

    async def handle_change_review_resolved(
        self,
        delivery: DurableDelivery,
        *,
        case: ChangeCaseRecord,
        raw_body: Mapping[str, Any],
        decider_person: Any,
    ) -> ReplayStatus:
        """Handle verified gateway ``access.resolved`` targeting a change review."""

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            raise DeferDelivery(delay_seconds=0.5, reason="team_services_change_reviews_not_ready")

        request_id = case.review_request_id
        message_id = delivery.verified.frame.message_id
        choice = str(raw_body.get("choice") or "").strip()
        note = str(raw_body.get("note") or "").strip()[:_NOTE_MAX_CHARS]

        custody_row = (
            await asyncio.to_thread(self._custody_repository.get, self._team_id, case.task_id)
            if case.task_id
            else None
        )
        root_row = (
            await asyncio.to_thread(self._custody_repository.get, self._team_id, custody_row.root_task_id)
            if custody_row is not None and custody_row.root_task_id != custody_row.task_id
            else custody_row
        )
        edge_id = _edge_id_from_rows(root_row, custody_row, self._edges_fn) or str(
            delivery.verified.frame.issuer.runtime or ""
        )

        # 1. Strict person-only decider: NEVER administrators, NEVER team lead, NEVER another member.
        if decider_person.person_id != case.person_id:
            self._logger.warning(
                "Refused change-review access.resolved from non-owner decider. "
                "event=team_change_review_not_the_decider team=%s request_id=%s case_id=%s "
                "decider=%s owner=%s",
                self._team_id,
                request_id,
                case.case_id,
                decider_person.person_id,
                case.person_id,
            )
            refused_body = {
                "request_id": request_id,
                "state": {
                    "type": "refused",
                    "refused_message_id": message_id,
                    "code": "not_the_decider",
                    "message": "Only the person this request works for can decide this change review.",
                },
            }
            if edge_id:
                return await self._commit_review_only(
                    delivery,
                    outbox=outbox,
                    installation=installation,
                    edge_id=edge_id,
                    request_id=request_id,
                    review_body=refused_body,
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

        # 2. Choice validation: refuse access choices (approve, deny, etc.) with choice_not_offered.
        if choice not in CHANGE_REVIEW_RESOLVED_CHOICES:
            refused_body = {
                "request_id": request_id,
                "state": {
                    "type": "refused",
                    "refused_message_id": message_id,
                    "code": "choice_not_offered",
                    "message": f"Choice {choice!r} is not offered for a change review.",
                },
            }
            if edge_id:
                return await self._commit_review_only(
                    delivery,
                    outbox=outbox,
                    installation=installation,
                    edge_id=edge_id,
                    request_id=request_id,
                    review_body=refused_body,
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

        now = self._clock()
        decision_key = str(raw_body.get("decision_id") or "").strip() or message_id
        decided_by_value = "person_message" if choice == "withdrawn_by_message" else decider_person.person_id
        recorded_note = "" if choice == "withdrawn_by_message" else note
        updated_case, transitioned = await asyncio.to_thread(
            self._cases.record_decision,
            team_id=self._team_id,
            review_request_id=request_id,
            choice=choice,
            decided_by=decided_by_value,
            note=recorded_note,
            now=now,
            decision_id=decision_key,
        )
        expected_state = _CHOICE_TO_CASE_STATE[choice]
        # C25: Idempotent redelivery after a crash between record_decision and outbox/replay commit.
        # If the same decision_id already saved this exact terminal state, rebuild and commit the
        # notifications under this delivery's replay admission and carry out any pending stop.
        is_same_redelivery = (
            not transitioned
            and updated_case is not None
            and updated_case.state is expected_state
            and bool(decision_key)
            and updated_case.decision_id == decision_key
        )
        if updated_case is None or (not transitioned and not is_same_redelivery):
            refused_body = {
                "request_id": request_id,
                "state": {
                    "type": "refused",
                    "refused_message_id": message_id,
                    "code": "request_closed",
                    "message": "This change review was already decided or closed.",
                },
            }
            if edge_id:
                return await self._commit_review_only(
                    delivery,
                    outbox=outbox,
                    installation=installation,
                    edge_id=edge_id,
                    request_id=request_id,
                    review_body=refused_body,
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

        review_state: dict[str, Any] = (
            {"type": "closed", "reason": "withdrawn"}
            if choice == "withdrawn_by_message"
            else {"type": "decided", "choice": choice}
        )
        review_body = {"request_id": request_id, "state": review_state}

        target_task_id = updated_case.task_id
        holder_agent_id = (
            custody_row.holder_agent_id
            if (custody_row is not None and not custody_row.is_terminal and custody_row.holder_agent_id)
            else (updated_case.requester_agent_id if (custody_row is None or not custody_row.is_terminal) else None)
        )
        extra_entries: list[NewDurableOutboxEntry] = []
        if edge_id:
            extra_entries.append(
                self._prepare_review_entry(
                    outbox,
                    installation=installation,
                    edge_id=edge_id,
                    review_body=review_body,
                    request_id=request_id,
                    task_id=target_task_id,
                )
            )

        if holder_agent_id and target_task_id:
            decision_body = build_change_review_decision_body(
                updated_case,
                request_id=request_id,
                task_id=target_task_id,
            )
            status = await self._commit_decision(
                delivery,
                outbox=outbox,
                installation=installation,
                request_id=request_id,
                task_id=target_task_id,
                recipient_agent_id=holder_agent_id,
                decision_body=decision_body,
                extra_entries=extra_entries,
            )
        elif edge_id:
            status = await self._commit_review_only(
                delivery,
                outbox=outbox,
                installation=installation,
                edge_id=edge_id,
                request_id=request_id,
                review_body=review_body,
            )
        else:
            status = await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

        stop_succeeded = True
        if (status is ReplayStatus.NEW or is_same_redelivery) and choice == "stop_request":
            stop_succeeded = await self._stop_request_tree(
                case=updated_case,
                custody_row=custody_row,
                root_row=root_row,
                person=decider_person,
                note=note,
            )
            if not stop_succeeded:
                self._stop_retry_state[updated_case.case_id] = (1, now)
        if stop_succeeded:
            self._stop_retry_state.pop(updated_case.case_id, None)
            await asyncio.to_thread(self._cases.mark_review_notified, self._team_id, request_id, now=now)
        if status is ReplayStatus.NEW:
            self._logger.info(
                "Recorded change-review decision and enqueued notifications. "
                "event=team_change_review_resolved team=%s request_id=%s case_id=%s choice=%s "
                "decider=%s holder=%s redelivered=%s",
                self._team_id,
                request_id,
                updated_case.case_id,
                choice,
                decider_person.person_id,
                holder_agent_id or "-",
                is_same_redelivery,
            )
        return status

    async def _stop_request_tree(
        self,
        *,
        case: ChangeCaseRecord,
        custody_row: Optional[TeamTaskCustodyRecord],
        root_row: Optional[TeamTaskCustodyRecord],
        person: Any,
        note: str,
    ) -> bool:
        """Stop the request through ``TeamTaskStopper.stop_root_tree`` on ``stop_request``.

        Returns ``True`` when stopped or nothing remains open, ``False`` on transient failure
        so ``retry_unnotified_closed_reviews`` retries the stop (F11).
        """

        if self._stopper is None:
            return True
        root_task_id = (
            (root_row.task_id if root_row is not None else None)
            or (custody_row.root_task_id if custody_row is not None else None)
            or case.task_id
        )
        if not root_task_id:
            return True
        open_rows = await asyncio.to_thread(
            self._custody_repository.list_by_root_tasks,
            self._team_id,
            [root_task_id],
            open_only=True,
        )
        if not open_rows:
            return True
        stop_reason = (
            f"Stopped at your request during change review ({case.record_label or case.record_key}): {note}"
            if note
            else f"Stopped at your request during change review ({case.record_label or case.record_key})."
        )
        try:
            await self._stopper.stop_root_tree(
                root_task_id=root_task_id,
                open_rows=open_rows,
                canonical_user_id=person.person_id,
                command_id=f"cr_stop_{case.review_request_id or case.case_id}",
                reason=stop_reason,
            )
            return True
        except Exception:  # noqa: BLE001 - decision is already recorded; upkeep retries stop while unnotified
            self._logger.exception(
                "Could not stop request tree after stop_request change-review decision. "
                "event=team_change_review_stop_failed team=%s case_id=%s root_task_id=%s",
                self._team_id,
                case.case_id,
                root_task_id,
            )
            return False

    async def handle_change_review_withdraw(
        self,
        *,
        review_request_id: str,
        token_root_id: str,
        by: str = "lead",
    ) -> dict[str, Any]:
        """Withdraw an open change review via ``svc.team.access.withdraw`` (C24)."""

        case = await asyncio.to_thread(self._cases.get_by_review_request_id, self._team_id, review_request_id)
        if case is None:
            return {"outcome": "not_found", "message": f"Change review {review_request_id} was not found."}
        custody_row = (
            await asyncio.to_thread(self._custody_repository.get, self._team_id, case.task_id)
            if case.task_id
            else None
        )
        case_root_id = custody_row.root_task_id if custody_row is not None else case.task_id
        admitted_for_token = await asyncio.to_thread(
            self._cases.find_request_id_for_root_task, self._team_id, token_root_id, case.person_id
        )
        allowed_request_ids = {rid for rid in (token_root_id, admitted_for_token) if rid}
        if token_root_id != case_root_id and case.request_id not in allowed_request_ids:
            return {
                "outcome": "not_own_request",
                "message": "A lead may withdraw change reviews only for its own request.",
            }

        def _decided_label_for(state: CaseState) -> str:
            if state is CaseState.WITHDRAWN:
                return "withdrawn"
            if state is CaseState.EXPIRED:
                return "expired"
            return "decided"

        if case.state is not CaseState.ASKED:
            return {"outcome": "ok", "state": "already_decided", "decided_state": _decided_label_for(case.state)}

        now = self._clock()
        updated, transitioned = await asyncio.to_thread(
            self._cases.record_decision,
            team_id=self._team_id,
            review_request_id=review_request_id,
            choice="withdrawn",
            decided_by=by,
            note="",
            now=now,
        )
        if updated is None or not transitioned:
            label = _decided_label_for(updated.state) if updated is not None else "withdrawn"
            return {"outcome": "ok", "state": "already_decided", "decided_state": label}

        await self._emit_service_closed_notifications(updated, custody_row=custody_row, close_reason="withdrawn")
        return {"outcome": "ok", "state": "withdrawn"}

    async def _emit_service_closed_notifications(
        self,
        case: ChangeCaseRecord,
        *,
        custody_row: Optional[TeamTaskCustodyRecord],
        close_reason: str,
        mark_notified: bool = True,
    ) -> bool:
        """Idempotently enqueue ``access.review`` + ``access.decision`` and mark ``notified_at_utc`` (C25)."""

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            return False
        root_row = (
            await asyncio.to_thread(self._custody_repository.get, self._team_id, custody_row.root_task_id)
            if custody_row is not None and custody_row.root_task_id != custody_row.task_id
            else custody_row
        )
        edge_id = _edge_id_from_rows(root_row, custody_row, self._edges_fn)
        request_id = case.review_request_id
        task_id = case.task_id
        holder_agent_id = (
            custody_row.holder_agent_id
            if (custody_row is not None and not custody_row.is_terminal and custody_row.holder_agent_id)
            else (case.requester_agent_id if (custody_row is None or not custody_row.is_terminal) else None)
        )
        if edge_id and request_id:
            if case.state in _CASE_STATE_TO_CHOICE:
                review_state: dict[str, Any] = {
                    "type": "decided",
                    "choice": str(case.decision or "").strip() or _CASE_STATE_TO_CHOICE[case.state],
                }
            else:
                review_state = {"type": "closed", "reason": close_reason}
            review_body = {"request_id": request_id, "state": review_state}
            adapter, _ = body_model(ACCESS_REVIEW_KIND)
            validated_rev = cast(
                dict[str, Any], adapter.validate_python(review_body).model_dump(mode="json", exclude_none=True)
            )
            rev_audience = {
                "installation": installation,
                "team": self._team_id,
                "target": "edge",
                "id": edge_id,
            }
            rev_key = expected_idempotency_key(
                {"body": validated_rev, "audience": rev_audience}, KINDS[ACCESS_REVIEW_KIND], False, None
            )
            await outbox.publish_or_enqueue_idempotent(
                kind=ACCESS_REVIEW_KIND,
                idempotency_key=rev_key,
                build_entry=lambda: IdempotentOutboxEntry(
                    team=self._team_id,
                    body=validated_rev,
                    audience=rev_audience,
                    correlation={"request_id": request_id, "task_id": task_id},
                ),
            )
        if holder_agent_id and task_id and request_id:
            decision_body = build_change_review_decision_body(case, request_id=request_id, task_id=task_id)
            dec_audience = {
                "installation": installation,
                "team": self._team_id,
                "target": "agent",
                "id": holder_agent_id,
            }
            dec_key = expected_idempotency_key(
                {"body": decision_body, "audience": dec_audience}, KINDS[ACCESS_DECISION_KIND], False, None
            )
            await outbox.publish_or_enqueue_idempotent(
                kind=ACCESS_DECISION_KIND,
                idempotency_key=dec_key,
                build_entry=lambda: IdempotentOutboxEntry(
                    team=self._team_id,
                    body=decision_body,
                    audience=dec_audience,
                    correlation={"request_id": request_id, "task_id": task_id, "holder_agent_id": holder_agent_id},
                ),
            )
        if mark_notified and request_id:
            await asyncio.to_thread(self._cases.mark_review_notified, self._team_id, request_id, now=self._clock())
        return True

    async def withdraw_open_reviews_for_root_tree(
        self,
        *,
        root_task_id: str,
        person_id: str,
    ) -> int:
        """Withdraw open ``asked`` change reviews across ``root_task_id``'s tree before ``tasks.steer`` (C06, C26)."""

        if not root_task_id or not person_id:
            return 0
        rows = await asyncio.to_thread(
            self._custody_repository.list_by_root_tasks,
            self._team_id,
            [root_task_id],
            open_only=False,
        )
        by_task_id: dict[str, TeamTaskCustodyRecord] = {row.task_id: row for row in rows}
        task_ids = list(by_task_id.keys())
        if root_task_id not in by_task_id:
            task_ids.append(root_task_id)
        open_cases = await asyncio.to_thread(
            self._cases.list_open_reviews_for_tasks,
            self._team_id,
            task_ids,
            person_id=person_id,
        )
        now = self._clock()
        withdrawn = 0
        for item in open_cases:
            if not item.review_request_id:
                continue
            updated, transitioned = await asyncio.to_thread(
                self._cases.record_decision,
                team_id=self._team_id,
                review_request_id=item.review_request_id,
                choice="withdrawn_by_message",
                decided_by="person_message",
                note="",
                now=now,
                decision_id=f"steer_withdraw:{item.review_request_id}",
            )
            if updated is None or not transitioned:
                continue
            withdrawn += 1
            custody_row = by_task_id.get(updated.task_id)
            if custody_row is None and updated.task_id:
                custody_row = await asyncio.to_thread(self._custody_repository.get, self._team_id, updated.task_id)
            await self._emit_service_closed_notifications(
                updated,
                custody_row=custody_row,
                close_reason="withdrawn",
            )
            self._logger.info(
                "Withdrew open change review on tasks.steer before forwarding steering. "
                "event=team_change_review_withdrawn_by_steer team=%s root_task_id=%s request_id=%s case_id=%s",
                self._team_id,
                root_task_id,
                updated.review_request_id,
                updated.case_id,
            )
        return withdrawn

    async def sweep_expired_reviews(self) -> int:
        """Close overdue ``asked`` change reviews as ``expired`` and notify gateway + waiting holder."""

        if self._outbox_fn() is None or not self._installation_fn():
            return 0
        now = self._clock()
        expired_list = await asyncio.to_thread(self._cases.list_expired_reviews, self._team_id, now=now)
        closed = 0
        for item in expired_list:
            if not item.review_request_id:
                continue
            updated, transitioned = await asyncio.to_thread(
                self._cases.record_decision,
                team_id=self._team_id,
                review_request_id=item.review_request_id,
                choice="expired",
                decided_by="system",
                note="",
                now=now,
                decision_id=f"expire:{item.review_request_id}",
            )
            if updated is None or not transitioned:
                continue
            closed += 1
            custody_row = (
                await asyncio.to_thread(self._custody_repository.get, self._team_id, updated.task_id)
                if updated.task_id
                else None
            )
            await self._emit_service_closed_notifications(
                updated,
                custody_row=custody_row,
                close_reason="expired",
            )
            self._logger.info(
                "Expired an undecided change review and notified holder + gateway. "
                "event=team_change_review_expired team=%s request_id=%s case_id=%s task_id=%s",
                self._team_id,
                updated.review_request_id,
                updated.case_id,
                updated.task_id,
            )
        return closed

    async def sweep_terminal_task_reviews(self) -> int:
        """Close open ``asked`` change reviews whose holding task has ended in custody."""

        if self._outbox_fn() is None or not self._installation_fn():
            return 0
        now = self._clock()
        open_list = await asyncio.to_thread(self._cases.list_open_reviews, self._team_id)
        closed = 0
        for item in open_list:
            if not item.review_request_id or not item.task_id:
                continue
            custody_row = await asyncio.to_thread(self._custody_repository.get, self._team_id, item.task_id)
            if custody_row is None or not custody_row.is_terminal:
                continue
            updated, transitioned = await asyncio.to_thread(
                self._cases.record_decision,
                team_id=self._team_id,
                review_request_id=item.review_request_id,
                choice="withdrawn",
                decided_by="task_ended",
                note="",
                now=now,
                decision_id=f"task_ended:{item.review_request_id}",
            )
            if updated is None or not transitioned:
                continue
            closed += 1
            await self._emit_service_closed_notifications(
                updated,
                custody_row=custody_row,
                close_reason="task_ended",
            )
            self._logger.info(
                "Closed an open change review whose task ended and notified gateway. "
                "event=team_change_review_task_ended team=%s request_id=%s case_id=%s task_id=%s",
                self._team_id,
                updated.review_request_id,
                updated.case_id,
                updated.task_id,
            )
        return closed

    async def retry_unnotified_closed_reviews(self) -> int:
        """Re-send closed/decided notifications for any closed case whose ``notified_at_utc`` is still empty (C25).

        Covers crash recovery after DB close, outbox unavailability during withdrawal/expiry,
        and agent-side task-end withdrawals on single-machine installs so the gateway always
        receives ``access.review(closed|decided)`` and live holders receive ``access.decision``.
        """

        if self._outbox_fn() is None or not self._installation_fn():
            return 0
        pending = await asyncio.to_thread(self._cases.list_unnotified_closed_reviews, self._team_id)
        now = self._clock()
        sent = 0
        for case in pending:
            if not case.review_request_id:
                continue
            if case.state is CaseState.STOPPED:
                attempts, last_at = self._stop_retry_state.get(case.case_id, (0, None))
                if last_at is not None and (now - last_at).total_seconds() < self._stop_retry_interval_seconds:
                    continue
            custody_row = (
                await asyncio.to_thread(self._custody_repository.get, self._team_id, case.task_id)
                if case.task_id
                else None
            )
            if case.state is CaseState.EXPIRED:
                close_reason = "expired"
            elif case.state is CaseState.WITHDRAWN:
                close_reason = "task_ended" if case.decided_by == "task_ended" else "withdrawn"
            else:
                close_reason = "withdrawn"
            ok = await self._emit_service_closed_notifications(
                case,
                custody_row=custody_row,
                close_reason=close_reason,
                mark_notified=(case.state is not CaseState.STOPPED),
            )
            if ok:
                if case.state is CaseState.STOPPED:
                    root_row = (
                        await asyncio.to_thread(self._custody_repository.get, self._team_id, custody_row.root_task_id)
                        if custody_row is not None and custody_row.root_task_id != custody_row.task_id
                        else custody_row
                    )
                    root_task_id = (
                        (root_row.task_id if root_row is not None else None)
                        or (custody_row.root_task_id if custody_row is not None else None)
                        or case.task_id
                    )
                    stopped_ok = await self._stop_request_tree(
                        case=case,
                        custody_row=custody_row,
                        root_row=root_row,
                        person=type("_P", (), {"person_id": case.person_id})(),
                        note=case.decision_note,
                    )
                    if stopped_ok:
                        self._stop_retry_state.pop(case.case_id, None)
                        await asyncio.to_thread(
                            self._cases.mark_review_notified,
                            self._team_id,
                            case.review_request_id,
                            now=now,
                        )
                        sent += 1
                    else:
                        attempts = self._stop_retry_state.get(case.case_id, (0, now))[0] + 1
                        if attempts >= self._max_stop_retry_attempts:
                            self._stop_retry_state.pop(case.case_id, None)
                            self._logger.error(
                                "Giving up on stopping request tree after repeated failures for stop_request "
                                "change review. event=team_change_review_stop_gave_up team=%s case_id=%s "
                                "root_task_id=%s attempts=%d",
                                self._team_id,
                                case.case_id,
                                root_task_id or "-",
                                attempts,
                            )
                            await self._enqueue_stop_gave_up_notice(
                                case=case,
                                custody_row=custody_row,
                                root_row=root_row,
                                root_task_id=root_task_id,
                            )
                            await asyncio.to_thread(
                                self._cases.mark_review_notified,
                                self._team_id,
                                case.review_request_id,
                                now=now,
                            )
                        else:
                            self._stop_retry_state[case.case_id] = (attempts, now)
                else:
                    sent += 1
        return sent

    async def _enqueue_stop_gave_up_notice(
        self,
        *,
        case: ChangeCaseRecord,
        custody_row: Optional[TeamTaskCustodyRecord],
        root_row: Optional[TeamTaskCustodyRecord],
        root_task_id: str,
    ) -> None:
        """Inform the person via ``person.notify`` (``work_stuck``) when ``stop_request`` retries are exhausted (C37)."""

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        edge_id = _edge_id_from_rows(root_row, custody_row, self._edges_fn)
        delivery_ref = (case.delivery_ref or "").strip()
        if outbox is None or not installation or not edge_id or not delivery_ref:
            return
        body: dict[str, Any] = {
            "notice_id": f"cr_stop_failed_{case.review_request_id or case.case_id}",
            "recipient": {"type": "person", "delivery_ref": delivery_ref},
            "text": (
                f"Could not finish stopping the task for your change-review decision on "
                f"{case.record_label or case.record_key} after {self._max_stop_retry_attempts} attempts. "
                "Please check your running tasks or ask an administrator to stop it."
            ),
            "urgency": "urgent",
            "reason": {"source": "code", "code": "work_stuck"},
        }
        if root_task_id:
            body["task_id"] = root_task_id
        if case.conversation_id:
            body["conversation_id"] = case.conversation_id
        try:
            adapter, _ = body_model(PERSON_NOTIFY_KIND)
            validated = cast(
                dict[str, Any], adapter.validate_python(body).model_dump(mode="json", exclude_none=True)
            )
            audience = {
                "installation": installation,
                "team": self._team_id,
                "target": "edge",
                "id": edge_id,
            }
            idem_key = expected_idempotency_key(
                {"body": validated, "audience": audience}, KINDS[PERSON_NOTIFY_KIND], False, None
            )
            await outbox.publish_or_enqueue_idempotent(
                kind=PERSON_NOTIFY_KIND,
                idempotency_key=idem_key,
                build_entry=lambda: IdempotentOutboxEntry(
                    team=self._team_id,
                    body=validated,
                    audience=audience,
                    correlation={"request_id": case.review_request_id or case.case_id},
                ),
            )
        except Exception:  # noqa: BLE001 - error already logged with event=team_change_review_stop_gave_up
            self._logger.exception(
                "Could not enqueue stuck-work notice after stop_request retry exhaustion. "
                "event=team_change_review_stop_notice_failed team=%s case_id=%s",
                self._team_id,
                case.case_id,
            )

    async def _maintain(self) -> None:
        await self.retry_unnotified_closed_reviews()
        await self.sweep_expired_reviews()
        await self.sweep_terminal_task_reviews()


__all__ = [
    "CHANGE_REVIEW_CHOICES",
    "CHANGE_REVIEW_DECISION_CHOICES",
    "CHANGE_REVIEW_EXPIRY",
    "CHANGE_REVIEW_RESOLVED_CHOICES",
    "TeamChangeReviewService",
    "build_change_review_brief_bytes",
    "build_change_review_decision_body",
    "build_change_review_open_body",
    "schedule_aware_expiry",
]
