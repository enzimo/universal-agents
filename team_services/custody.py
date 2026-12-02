"""Team-services custody state machine for protocol 1 tasks on ``work.team``.

Processes durable frames on ``UA1_TEAM_WORK_<team>``:
- ``task.request`` copy -> records queued custody row (preserving Decision 43 authority token),
  mirrors ``not_started`` entry in ``UA1_TEAM_VIEW_<team>``, and registers root-task blobs.
- ``task.claimed`` -> enforces Claims rule 2 and resolves racing claims atomically with outbox
  persistence: first valid claimant receives ``custody.confirmed`` (with ``custody_window`` and
  the stored ``AuthorityToken`` when present); later claimants receive ``custody.moved``
  (``reason='claimed_elsewhere'``); claims for expired copies receive ``custody.moved``
  (``reason='withdrawn'``). Claims arriving before the ``task.request`` copy raise
  ``DeferDelivery`` so JetStream retries cleanly without ERROR noise.
- ``task.result`` / ``task.handback`` / ``task.progress`` / ``task.account`` copies -> enforce
  sender-holder and ``custody_token`` invariants (raising ``DeliveryRefused`` on mismatch),
  scrub stored ``authority_token_json`` on terminal transitions while keeping immutable
  provenance columns (C03), emit signed failed ``task.result`` to ``work.edge.<edge>`` on
  edge-bound confirmation-timeout ``not_started`` handbacks (C01), and update/clean up
  ``UA1_TEAM_VIEW_<team>``.
- Upkeep -> sweeps expired unsent copies (Step 1 open point), flushes dirty ``UA1_TEAM_VIEW_<team>``
  entries, and removes edge-terminal team-view entries whose 300 s fallback TTL elapsed.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.durable_receiver import (
    DeferDelivery,
    DeliveryRefused,
    DurableDelivery,
)
from storage.blob_index_repository import AllowedRequestHolderRole
from storage.protocol1_durable_repository import DurableOutboxEntry, NewDurableOutboxEntry
from storage.protocol1_replay_ledger import ReplayStatus
from storage.team_custody_repository import (
    NewTaskCustodyRequest,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)
from team_services.blobs import BlobService
from team_services.team_view import TeamViewTaskWriter

_LOGGER = logging.getLogger(__name__)

CONNECTED_CUSTODY_WINDOW_SECONDS = 300
INTERMITTENT_CUSTODY_WINDOW_DAYS = 5
CLOCK_SKEW_SECONDS = 30
EARLY_CLAIM_DEFER_SECONDS = 0.1
_TERMINAL_OUTCOME_STATES = frozenset({"completed", "partial", "failed", "cancelled", "rejected"})


def custody_window_for_host(connection_class: str, now: datetime) -> dict[str, Any]:
    """Build a schema-valid ``custody_window`` matching the holder's certificate ``connection_class``."""

    if connection_class == "intermittent":
        ends_at = now.astimezone(timezone.utc) + timedelta(days=INTERMITTENT_CUSTODY_WINDOW_DAYS)
        return {"renewed_by": "reconnection", "ends_at": format_timestamp(ends_at)}
    return {"renewed_by": "host_record", "seconds": CONNECTED_CUSTODY_WINDOW_SECONDS}


def _copy_expiry(verified: Any) -> Optional[datetime]:
    candidates: list[datetime] = []
    frame_exp = getattr(verified.frame, "expires_at", None)
    if isinstance(frame_exp, datetime):
        candidates.append(frame_exp.astimezone(timezone.utc))
    else:
        raw_exp = verified.raw.get("expires_at")
        if isinstance(raw_exp, str) and raw_exp:
            candidates.append(parse_timestamp(raw_exp))
    auth = verified.raw.get("authority")
    if isinstance(auth, Mapping):
        raw_auth_exp = auth.get("expires_at")
        if isinstance(raw_auth_exp, str) and raw_auth_exp:
            candidates.append(parse_timestamp(raw_auth_exp))
    return min(candidates) if candidates else None


def _allowed_holder_role_for_request_copy(verified: Any) -> Optional[AllowedRequestHolderRole]:
    cert_roles = set(verified.certificate.roles) if verified.certificate is not None else set()
    if "gateway" in cert_roles:
        return "lead"
    return None


def _task_result_sender_flags(verified: Any) -> tuple[bool, bool]:
    cert_roles = set(verified.certificate.roles) if verified.certificate is not None else set()
    session = verified.session
    raw_agent = verified.frame.issuer.agent
    has_agent = isinstance(raw_agent, str) and bool(raw_agent.strip())
    sender_is_team_services = "team_services" in cert_roles and not has_agent
    sender_is_lead = "lead_host" in cert_roles and session is not None and session.agent_role == "lead"
    return sender_is_lead, sender_is_team_services


def _extract_request_fields(team_id: str, delivery: DurableDelivery, now: datetime) -> NewTaskCustodyRequest:
    verified = delivery.verified
    body = verified.raw.get("body")
    if not isinstance(body, Mapping):
        raise DeliveryRefused("task_unknown")
    work = body.get("work")
    if not isinstance(work, Mapping):
        raise DeliveryRefused("task_unknown")

    task_id = str(body.get("task_id") or "")
    root_task_id = str(work.get("root_task_id") or task_id)
    parent_raw = work.get("parent_task_id")
    parent_task_id = str(parent_raw) if isinstance(parent_raw, str) and parent_raw else None
    origin = str(work.get("origin") or "delegation")
    reply_to = work.get("reply_to")
    requester_target = str(reply_to.get("target") or "agent") if isinstance(reply_to, Mapping) else "agent"
    requester_id = (
        str(reply_to.get("id") or "")
        if isinstance(reply_to, Mapping)
        else ""
    ) or str(verified.frame.issuer.agent or verified.frame.issuer.runtime)

    target = body.get("target")
    if isinstance(target, Mapping) and target.get("kind") and target.get("id"):
        target_kind = str(target["kind"])
        target_id = str(target["id"])
    else:
        # Backward-safe fallback when an existing Step 6a test omits optional body.target.
        target_kind = "agent"
        target_id = ""

    raw_auth = verified.raw.get("authority")
    auth_dict = dict(raw_auth) if isinstance(raw_auth, Mapping) else None
    request_id = task_id
    person_ref: Optional[str] = None
    schedule_id: Optional[str] = None
    if verified.authority is not None:
        token = verified.authority.token
        bound_req = getattr(token.bound_to, "request_id", None)
        if isinstance(bound_req, str) and bound_req:
            request_id = bound_req
        if isinstance(token.person, str) and token.person:
            person_ref = token.person
        if isinstance(token.schedule_id, str) and token.schedule_id:
            schedule_id = token.schedule_id

    objective_raw = work.get("objective_id")
    objective_id = str(objective_raw) if isinstance(objective_raw, str) and objective_raw else None
    delivery_ref_raw = work.get("delivery_ref")
    delivery_ref = str(delivery_ref_raw) if isinstance(delivery_ref_raw, str) and delivery_ref_raw else None
    conv_raw = work.get("conversation_id")
    conversation_id = str(conv_raw) if isinstance(conv_raw, str) and conv_raw else None

    return NewTaskCustodyRequest(
        team_id=team_id,
        task_id=task_id,
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        request_id=request_id,
        task_number=1,
        origin=origin,
        requester_id=requester_id,
        requester_target=requester_target,
        target_kind=target_kind,
        target_id=target_id,
        dispatch_message_id=verified.frame.message_id,
        authority_token=auth_dict,
        person_ref=person_ref,
        schedule_id=schedule_id,
        objective_id=objective_id,
        copy_expires_at=_copy_expiry(verified),
        now=now,
        delivery_ref=delivery_ref,
        conversation_id=conversation_id,
    )


class TeamCustodyService:
    """Authoritative custody and team-view coordinator inside ``team_services``."""

    def __init__(
        self,
        *,
        team_id: str,
        repository: TeamCustodyRepository,
        team_view: TeamViewTaskWriter,
        outbox_fn: Callable[[], Optional[Protocol1DurableOutbox]],
        installation_fn: Callable[[], Optional[str]],
        blobs: Optional[BlobService] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._repository = repository
        self._team_view = team_view
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._blobs = blobs
        self._clock = clock
        self._logger = logger

    @property
    def repository(self) -> TeamCustodyRepository:
        return self._repository

    @property
    def team_view(self) -> TeamViewTaskWriter:
        return self._team_view

    async def _publish_entry_best_effort(self, entry: Optional[DurableOutboxEntry]) -> None:
        if entry is None:
            return
        outbox = self._outbox_fn()
        if outbox is None:
            return
        try:
            await outbox.publish_entry(entry.message_id)
        except Exception:
            outbox.signal_wakeup()
            self._logger.warning(
                "Deferred immediate publish of custody outbox frame; drainer will retry. "
                "event=team_custody_outbox_deferred team=%s kind=%s message_id=%s task_id=%s",
                self._team_id,
                entry.kind,
                entry.message_id,
                entry.task_id or "-",
                exc_info=True,
            )

    async def _sync_view_best_effort(self, record: Optional[TeamTaskCustodyRecord], now: datetime) -> None:
        if record is None:
            return
        try:
            await self._team_view.sync_record(record, now=now)
        except Exception:
            self._logger.warning(
                "Could not mirror custody state to UA1_TEAM_VIEW; upkeep will retry dirty row. "
                "event=team_custody_view_sync_deferred team=%s task_id=%s sequence=%d",
                self._team_id,
                record.task_id,
                record.team_view_sequence,
                exc_info=True,
            )

    def _require_outbox_and_installation(self) -> tuple[Protocol1DurableOutbox, str]:
        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            raise DeferDelivery(delay_seconds=0.25, reason="team_services_outbox_not_ready")
        return outbox, installation

    # -- Frame handlers --------------------------------------------------------------

    async def handle_task_request_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        """Record queued custody, mirror ``not_started`` to team view, and track root blobs."""

        now = self._clock()
        req = _extract_request_fields(self._team_id, delivery, now)
        status, record, changed = await asyncio.to_thread(
            self._repository.record_task_request_copy,
            req,
            replay_admission=delivery.admission,
        )
        if status is ReplayStatus.NEW and self._blobs is not None:
            allowed_role = _allowed_holder_role_for_request_copy(delivery.verified)
            if (
                allowed_role is not None
                and req.task_id
                and req.task_id == req.root_task_id
                and req.request_id
                and delivery.verified.authority is not None
                and getattr(delivery.verified.authority.token.bound_to, "request_id", None)
            ):
                await self._blobs.record_request_task(
                    root_task_id=req.task_id,
                    request_id=req.request_id,
                    allowed_holder_role=allowed_role,
                    recorded_at=delivery.stored_at,
                )
        if changed and record is not None:
            await self._sync_view_best_effort(record, now)
        return status

    async def handle_task_claimed(self, delivery: DurableDelivery) -> ReplayStatus:
        """Resolve a ``task.claimed`` frame and atomically enqueue ``custody.confirmed`` or ``custody.moved``."""

        verified = delivery.verified
        body = verified.raw.get("body")
        if not isinstance(body, Mapping):
            raise DeliveryRefused("task_unknown")
        task_id = str(body.get("task_id") or "")
        claimant_agent_id = str(verified.frame.issuer.agent or "").strip()
        if not task_id or not claimant_agent_id:
            raise DeliveryRefused("not_holder")

        certificate = verified.certificate
        session = verified.session
        claimant_roles = frozenset(certificate.roles) if certificate is not None else frozenset()
        claimant_agent_types = frozenset(certificate.agent_types) if certificate is not None else frozenset()
        claimant_agent_type = str(session.agent_type) if session is not None and session.agent_type else None
        claimant_session_role = str(session.agent_role) if session is not None and session.agent_role else None
        connection_class = str(certificate.connection_class) if certificate is not None else "connected"
        now = self._clock()
        window = custody_window_for_host(connection_class, now)

        outbox, installation = self._require_outbox_and_installation()
        audience = {
            "installation": installation,
            "team": self._team_id,
            "target": "agent",
            "id": claimant_agent_id,
        }

        def _build_confirmed(rec: TeamTaskCustodyRecord) -> NewDurableOutboxEntry:
            confirm_body: dict[str, Any] = {
                "task_id": rec.task_id,
                "custody_token": int(rec.custody_token),
                "sequence": int(rec.custody_sequence),
                "reason": "claimed",
                "custody_window": window,
            }
            return outbox.prepare_entry(
                kind="custody.confirmed",
                team=self._team_id,
                body=confirm_body,
                audience=audience,
                authority=rec.authority_token,
                correlation={"task_id": rec.task_id, "holder": claimant_agent_id},
            )

        def _build_moved(rec: TeamTaskCustodyRecord, reason: str) -> NewDurableOutboxEntry:
            moved_body: dict[str, Any] = {
                "task_id": rec.task_id,
                "custody_token": max(1, int(rec.custody_token)),
                "sequence": int(rec.custody_sequence),
                "reason": reason,
            }
            return outbox.prepare_entry(
                kind="custody.moved",
                team=self._team_id,
                body=moved_body,
                audience=audience,
                correlation={"task_id": rec.task_id, "claimant": claimant_agent_id, "reason": reason},
            )

        outcome = await asyncio.to_thread(
            self._repository.process_claim,
            team_id=self._team_id,
            task_id=task_id,
            claimant_agent_id=claimant_agent_id,
            claimant_runtime_id=verified.frame.issuer.runtime,
            claimant_agent_type=claimant_agent_type,
            claimant_roles=claimant_roles,
            claimant_agent_types=claimant_agent_types,
            claimant_session_role=claimant_session_role,
            custody_window=window,
            now=now,
            clock_skew_seconds=CLOCK_SKEW_SECONDS,
            replay_admission=delivery.admission,
            build_confirmed_outbox=_build_confirmed,
            build_moved_outbox=_build_moved,
        )

        if outcome.decision == "missing":
            raise DeferDelivery(delay_seconds=EARLY_CLAIM_DEFER_SECONDS, reason=outcome.reason)
        if outcome.decision == "invalid_claimant":
            self._logger.warning(
                "Refused unauthorized task.claimed frame (Claims rule 2). "
                "event=team_custody_claim_refused team=%s task_id=%s claimant=%s reason=%s",
                self._team_id,
                task_id,
                claimant_agent_id,
                outcome.reason,
            )
            raise DeliveryRefused("not_holder")
        if outcome.decision in ("duplicate", "conflict"):
            return outcome.replay_status

        await self._publish_entry_best_effort(outcome.outbox_entry)
        if outcome.decision == "confirmed" and outcome.record is not None:
            self._logger.info(
                "Confirmed task custody. event=team_custody_confirmed team=%s task_id=%s "
                "holder=%s custody_token=%d sequence=%d",
                self._team_id,
                task_id,
                claimant_agent_id,
                outcome.record.custody_token,
                outcome.record.custody_sequence,
            )
            await self._sync_view_best_effort(outcome.record, now)
        elif outcome.decision == "withdrawn" and outcome.record is not None:
            self._logger.info(
                "Withdrew expired task copy on late claim. event=team_custody_claim_withdrawn "
                "team=%s task_id=%s claimant=%s",
                self._team_id,
                task_id,
                claimant_agent_id,
            )
            await self._sync_view_best_effort(outcome.record, now)
        elif outcome.decision == "claimed_elsewhere" and outcome.record is not None:
            self._logger.info(
                "Rejected racing claim for already-held task. event=team_custody_claimed_elsewhere "
                "team=%s task_id=%s claimant=%s holder=%s custody_token=%d",
                self._team_id,
                task_id,
                claimant_agent_id,
                outcome.record.holder_agent_id or "-",
                outcome.record.custody_token,
            )
        return outcome.replay_status

    async def handle_task_result_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        """Enforce holder + custody_token, scrub stored authority token, update team view, and end blobs."""

        verified = delivery.verified
        body = verified.raw.get("body")
        if not isinstance(body, Mapping):
            raise DeliveryRefused("task_unknown")
        task_id = str(body.get("task_id") or "")
        outcome = body.get("outcome")
        outcome_state = str(outcome.get("state") or "") if isinstance(outcome, Mapping) else ""
        raw_token = outcome.get("custody_token") if isinstance(outcome, Mapping) else None
        outcome_token = int(raw_token) if isinstance(raw_token, int) else None
        sender_agent = str(verified.frame.issuer.agent or "").strip() or None
        sender_is_lead, sender_is_team_services = _task_result_sender_flags(verified)
        now = self._clock()

        result = await asyncio.to_thread(
            self._repository.record_task_result_copy,
            team_id=self._team_id,
            task_id=task_id,
            sender_agent_id=sender_agent,
            sender_is_team_services=sender_is_team_services,
            outcome_state=outcome_state,
            outcome_custody_token=outcome_token,
            now=now,
            replay_admission=delivery.admission,
        )
        if result.refusal_code is not None:
            self._logger.warning(
                "Refused task.result copy on work.team due to holder/custody mismatch. "
                "event=team_custody_result_refused team=%s task_id=%s sender=%s code=%s reason=%s",
                self._team_id,
                task_id,
                sender_agent or "-",
                result.refusal_code,
                result.refusal_reason,
            )
            current_token = (
                int(result.record.custody_token)
                if result.record is not None and result.record.custody_token > 0
                else None
            )
            raise DeliveryRefused(
                result.refusal_code,
                task_id=task_id or None,
                current_custody_token=current_token,
            )

        if (
            result.replay_status is ReplayStatus.NEW
            and (result.applied or result.record is None)
            and self._blobs is not None
            and task_id
            and outcome_state in _TERMINAL_OUTCOME_STATES
        ):
            await self._blobs.mark_request_ended_for_task(
                task_id,
                ended_at=delivery.stored_at,
                sender_is_lead=sender_is_lead,
                sender_is_team_services=sender_is_team_services,
            )
        if result.applied and result.record is not None:
            await self._sync_view_best_effort(result.record, now)
        return result.replay_status

    async def handle_task_handback_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        """Enforce holder + C01 omitted-token guard on ``task.handback`` copies."""

        verified = delivery.verified
        body = verified.raw.get("body")
        if not isinstance(body, Mapping):
            raise DeliveryRefused("task_unknown")
        task_id = str(body.get("task_id") or "")
        disposition = str(body.get("disposition") or "")
        reason = str(body.get("reason") or "handback")
        raw_token = body.get("custody_token")
        handback_token = int(raw_token) if isinstance(raw_token, int) else None
        sender_agent = str(verified.frame.issuer.agent or "").strip() or None
        now = self._clock()

        outbox = self._outbox_fn()
        installation = self._installation_fn()

        def _build_edge_failure(rec: TeamTaskCustodyRecord) -> NewDurableOutboxEntry:
            if outbox is None or not installation:
                raise DeferDelivery(delay_seconds=0.25, reason="team_services_outbox_not_ready")
            result_body: dict[str, Any] = {
                "task_id": rec.task_id,
                "sequence": 1,
                "outcome": {
                    "state": "failed",
                    "custody_token": max(1, int(rec.custody_token)),
                    "failure": {
                        "category": "error",
                        "message": f"Task custody handback before start ({reason}).",
                    },
                },
            }
            if rec.delivery_ref:
                result_body["delivery_ref"] = rec.delivery_ref
            if rec.conversation_id:
                result_body["conversation_id"] = rec.conversation_id
            return outbox.prepare_entry(
                kind="task.result",
                team=self._team_id,
                body=result_body,
                audience={
                    "installation": installation,
                    "team": self._team_id,
                    "target": "edge",
                    "id": rec.requester_id,
                },
                correlation={"task_id": rec.task_id, "reason": reason},
            )

        result = await asyncio.to_thread(
            self._repository.record_task_handback_copy,
            team_id=self._team_id,
            task_id=task_id,
            sender_agent_id=sender_agent,
            disposition=disposition,
            handback_custody_token=handback_token,
            now=now,
            replay_admission=delivery.admission,
            build_edge_failure_outbox=_build_edge_failure,
        )
        if result.refusal_code is not None:
            self._logger.warning(
                "Refused task.handback copy on work.team. "
                "event=team_custody_handback_refused team=%s task_id=%s sender=%s code=%s reason=%s",
                self._team_id,
                task_id,
                sender_agent or "-",
                result.refusal_code,
                result.refusal_reason,
            )
            current_token = (
                int(result.record.custody_token)
                if result.record is not None and result.record.custody_token > 0
                else None
            )
            raise DeliveryRefused(
                result.refusal_code,
                task_id=task_id or None,
                current_custody_token=current_token,
            )

        await self._publish_entry_best_effort(result.outbox_entry)
        if result.applied and result.record is not None:
            self._logger.info(
                "Recorded task.handback custody transition. event=team_custody_handback "
                "team=%s task_id=%s disposition=%s state=%s",
                self._team_id,
                task_id,
                disposition,
                result.record.state,
            )
            if (
                result.record.is_terminal
                and self._blobs is not None
                and task_id
                and result.record.task_id == result.record.root_task_id
            ):
                await self._blobs.mark_request_ended_for_task(
                    task_id,
                    ended_at=delivery.stored_at,
                    sender_is_lead=False,
                    sender_is_team_services=True,
                )
            await self._sync_view_best_effort(result.record, now)
        return result.replay_status

    async def handle_task_progress_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        """Enforce holder + custody_token on ``task.progress`` copies and mirror state to team view."""

        verified = delivery.verified
        body = verified.raw.get("body")
        if not isinstance(body, Mapping):
            raise DeliveryRefused("task_unknown")
        task_id = str(body.get("task_id") or "")
        raw_token = body.get("custody_token")
        token = int(raw_token) if isinstance(raw_token, int) else None
        progress_state = str(body.get("state") or "")
        sender_agent = str(verified.frame.issuer.agent or "").strip() or None
        now = self._clock()

        result = await asyncio.to_thread(
            self._repository.record_task_progress_or_account_copy,
            team_id=self._team_id,
            task_id=task_id,
            sender_agent_id=sender_agent,
            custody_token=token,
            progress_state=progress_state,
            now=now,
            replay_admission=delivery.admission,
            require_custody_token=True,
        )
        if result.refusal_code is not None:
            current_token = (
                int(result.record.custody_token)
                if result.record is not None and result.record.custody_token > 0
                else None
            )
            raise DeliveryRefused(
                result.refusal_code,
                task_id=task_id or None,
                current_custody_token=current_token,
            )
        if result.applied and result.record is not None:
            await self._sync_view_best_effort(result.record, now)
        return result.replay_status

    async def handle_task_account_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        """Enforce holder on ``task.account`` copies and mirror paused state to team view."""

        verified = delivery.verified
        body = verified.raw.get("body")
        if not isinstance(body, Mapping):
            raise DeliveryRefused("task_unknown")
        task_id = str(body.get("task_id") or "")
        sender_agent = str(verified.frame.issuer.agent or "").strip() or None
        now = self._clock()

        result = await asyncio.to_thread(
            self._repository.record_task_progress_or_account_copy,
            team_id=self._team_id,
            task_id=task_id,
            sender_agent_id=sender_agent,
            custody_token=None,
            progress_state="paused",
            now=now,
            replay_admission=delivery.admission,
        )
        if result.refusal_code is not None:
            raise DeliveryRefused(result.refusal_code)
        if result.applied and result.record is not None:
            await self._sync_view_best_effort(result.record, now)
        return result.replay_status

    async def handle_delivery_receipt_cleanup(self, task_id: str, *, now: Optional[datetime] = None) -> None:
        """Delete an edge-bound task's terminal ``UA1_TEAM_VIEW_<team>`` entry once delivered."""

        if not task_id:
            return
        moment = now or self._clock()
        updated = await asyncio.to_thread(
            self._repository.mark_delivery_receipt,
            team_id=self._team_id,
            task_id=task_id,
            now=moment,
        )
        if updated is not None:
            await self._sync_view_best_effort(updated, moment)

    # -- Startup, upkeep, and person departure ---------------------------------------

    async def prepare(self) -> None:
        """Reconcile ``UA1_TEAM_VIEW_<team>`` task entries before serving requests."""

        await self._team_view.reconcile_startup(now=self._clock())

    async def expire_unsent_copies(self, *, now: Optional[datetime] = None) -> list[TeamTaskCustodyRecord]:
        """Sweep unclaimed expired ``task.request`` copies (Step 1 open point)."""

        moment = now or self._clock()
        expired = await asyncio.to_thread(
            self._repository.expire_unsent_copies,
            team_id=self._team_id,
            now=moment,
            clock_skew_seconds=CLOCK_SKEW_SECONDS,
        )
        for record in expired:
            self._logger.info(
                "Expired unclaimed task.request copy. event=team_custody_copy_expired_unsent "
                "team=%s task_id=%s root_task_id=%s requester=%s",
                self._team_id,
                record.task_id,
                record.root_task_id,
                record.requester_id,
            )
            if self._blobs is not None and record.task_id == record.root_task_id:
                try:
                    await self._blobs.mark_request_ended_for_task(
                        record.task_id,
                        ended_at=moment,
                        sender_is_lead=False,
                        sender_is_team_services=True,
                    )
                except Exception:
                    self._logger.warning(
                        "Could not end blob request for expired-unsent task copy. "
                        "event=team_custody_copy_expired_blob_failed team=%s task_id=%s",
                        self._team_id,
                        record.task_id,
                        exc_info=True,
                    )
            await self._sync_view_best_effort(record, moment)
        return expired

    async def maintain(self) -> None:
        """Upkeep pass: sweep expired unsent copies, flush dirty team-view entries, clean expired terminal views."""

        now = self._clock()
        await self.expire_unsent_copies(now=now)
        await self._team_view.flush_dirty_and_expired(now=now)

    async def depart_person(self, person_ref: str, *, now: Optional[datetime] = None) -> int:
        """Cancel open tasks and remove ``UA1_TEAM_VIEW_<team>`` entries for a departed person."""

        moment = now or self._clock()
        affected = await asyncio.to_thread(
            self._repository.depart_person_tasks,
            team_id=self._team_id,
            person_ref=person_ref,
            now=moment,
        )
        for record in affected:
            await self._sync_view_best_effort(record, moment)
        if affected:
            self._logger.info(
                "Cleaned up departed person's task custody and team view entries. "
                "event=team_custody_person_departed team=%s tasks=%d",
                self._team_id,
                len(affected),
            )
        return len(affected)


__all__ = [
    "CLOCK_SKEW_SECONDS",
    "CONNECTED_CUSTODY_WINDOW_SECONDS",
    "EARLY_CLAIM_DEFER_SECONDS",
    "INTERMITTENT_CUSTODY_WINDOW_DAYS",
    "TeamCustodyService",
    "custody_window_for_host",
]
