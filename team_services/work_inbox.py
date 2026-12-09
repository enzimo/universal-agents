"""Team-services protocol 1 durable work inbox (``team~<team>`` on ``UA1_TEAM_WORK_<team>``).

Owns the single lock-holding ``team_services`` receiver for ``work.team``:

- **``delivery.receipt`` (parity row 12):** atomically records the replay entry and updates
  ``conversation_task_links`` (``delivery_state='delivered'``, ``delivery_via='immediate'|'digest'``,
  ``delivered_at``) in one transaction on ``ConversationStore``'s connection (C03), so later
  prompts see delivered timer/scheduled turns and never duplicate receipts on retry.
- **``task.request`` copy:** records ``root_task_id -> request_id`` in ``BlobService`` when
  present so a subsequent terminal root ``task.result`` copy starts blob retention from
  request completion (A5), and records the replay entry.
- **``task.result`` copy:** when a terminal outcome arrives, calls
  ``BlobService.mark_request_ended_for_task`` so the request's blobs expire after
  ``ended_at + blob_retention_days`` (A5), and records the replay entry.
- **``access.resolved`` (Step 9 A2):** verifies the gateway-signed ``access_request``
  authority token and deciding person against the stored ``AccessRequestV1``, resolves
  the waiting task's current holder (via ``team_services_task_custody`` falling back to
  ``request.requester_agent_id``), and atomically records replay + enqueues a signed
  ``access.decision`` frame to ``work.control.<holder>``.
- **``delivery.refused``:** logs structured diagnostics with identifiers and records the
  replay entry; a refused person guidance (``task.steer`` that ``tasks.steer`` accepted)
  is turned into one notice for the person first (``team_services.person_steering``).
- **Shared outbox drainer:** drains ``team_services``'s persistent protocol 1 durable outbox
  (administrator ``person.notify`` alerts and ``delivery.refused`` replies) concurrently
  while holding the team lock.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime, timedelta
from typing import Any, Callable, Mapping, Optional, Sequence

from custom_agents.conversation_store import ConversationStore
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver
from custom_messages.wire.queues import QueueConsumer, team_consumers
from custom_transport.base import FetchPolicy
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from custom_transport.protocol1.durable_outbox import (
    ExpiredCallback,
    OUTBOX_BACKOFF_SECONDS,
    Protocol1DurableOutbox,
    jetstream_for_host,
)
from custom_transport.protocol1.durable_receiver import (
    DeliveryRefused,
    DurableConsumerSpec,
    DurableDelivery,
    Protocol1DurableReceiver,
)
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME
from custom_transport.protocol1.live import LiveHost, utc_now
from storage.blob_index_repository import AllowedRequestHolderRole
from storage.protocol1_durable_repository import DurableOutboxEntry, Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
from team_services.access_decisions import TeamAccessDecisionService
from team_services.access_requests import TeamAccessRequestService
from team_services.blobs import BlobService
from team_services.custody import TeamCustodyService
from team_services.person_steering import PersonSteeringService
from team_services.service import OperationFamily

_LOGGER = logging.getLogger(__name__)

_TERMINAL_OUTCOME_STATES = frozenset({"completed", "partial", "failed", "cancelled", "rejected"})
TEAM_VIEW_SYNC_INTERVAL_SECONDS = 2.0


def _allowed_holder_role_for_request_copy(
    verified: Any,
) -> Optional[AllowedRequestHolderRole]:
    """Return the holder role allowed to end a root request from this ``task.request`` copy (C37, C38).

    Only gateway-originated root requests record a ``lead`` holder mapping in step 6a.
    Scheduler copies record no mapping until scheduled runs move to protocol 1 with custody
    records (step 7), so blobs keep their upload-time expiry and nothing broader is trusted.
    """

    cert_roles = set(verified.certificate.roles) if verified.certificate is not None else set()
    if "gateway" in cert_roles:
        return "lead"
    return None


def _task_result_sender_flags(verified: Any) -> tuple[bool, bool]:
    """Derive ``(sender_is_lead, sender_is_team_services)`` from verified cert + session (C37, C38)."""

    cert_roles = set(verified.certificate.roles) if verified.certificate is not None else set()
    session = verified.session
    raw_agent = verified.frame.issuer.agent
    has_agent = isinstance(raw_agent, str) and bool(raw_agent.strip())
    sender_is_team_services = "team_services" in cert_roles and not has_agent
    sender_is_lead = "lead_host" in cert_roles and session is not None and session.agent_role == "lead"
    return sender_is_lead, sender_is_team_services


def team_work_consumer(team_id: str) -> QueueConsumer:
    """Return the contract-derived ``team~<team>`` consumer spec from ``transport.yaml``."""

    expected_name = f"team~{team_id}"
    for consumer in team_consumers(contract_transport(), team_id):
        if consumer.name == expected_name:
            return consumer
    raise ValueError(f"Contract transport defines no {expected_name!r} consumer for team {team_id!r}")


class TeamWorkInbox:
    """Pull and handle protocol 1 durable work arriving on ``work.team`` (``team~<team>``)."""

    def __init__(
        self,
        *,
        team_id: str,
        live_fn: Callable[[], Optional[LiveHost]],
        conversations: ConversationStore,
        outbox_repository: Protocol1DurableOutboxRepository,
        replay_ledger: Protocol1ReplayLedger,
        blobs: Optional[BlobService] = None,
        custody: Optional[TeamCustodyService] = None,
        person_steering: Optional[PersonSteeringService] = None,
        access_decisions: Optional[TeamAccessDecisionService] = None,
        access_requests: Optional[TeamAccessRequestService] = None,
        outbox: Optional[Protocol1DurableOutbox] = None,
        on_expired: Optional[ExpiredCallback] = None,
        refresh_trust_fn: Optional[Callable[[], Any]] = None,
        owner_scope: Optional[str] = None,
        bind_retry_seconds: Sequence[float] = OUTBOX_BACKOFF_SECONDS,
        team_view_sync_interval_seconds: float = TEAM_VIEW_SYNC_INTERVAL_SECONDS,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self.team_id = team_id
        self._live_fn = live_fn
        self._conversations = conversations
        self._outbox_repository = outbox_repository
        self._replay_ledger = replay_ledger
        self._blobs = blobs
        self._custody = custody
        self._person_steering = person_steering
        self._access_decisions = access_decisions
        self._access_requests = access_requests
        self._outbox = outbox
        self._on_expired = on_expired
        self._refresh_trust_fn = refresh_trust_fn
        self._owner_scope = owner_scope or f"team_services:{team_id}"
        self._bind_retry_seconds = tuple(bind_retry_seconds) or (1.0,)
        self._team_view_sync_interval_seconds = max(0.1, float(team_view_sync_interval_seconds))
        self._clock = clock
        self._logger = logger

    def family(self) -> OperationFamily:
        """Expose this durable work inbox as a background runner, startup prepare, and upkeep."""

        return OperationFamily(handlers={}, run=self.run, upkeep=self.maintain, prepare=self.prepare)

    async def prepare(self) -> None:
        """Reconcile ``UA1_TEAM_VIEW_<team>`` task entries under the team lock before serving."""

        if self._custody is not None:
            await self._custody.prepare()

    async def maintain(self, *, outbox_retention: timedelta = timedelta(days=1)) -> None:
        """Prune completed outbox entries, expire unsent task copies, and flush dirty team-view rows (C56)."""

        now = self._clock()
        if self._custody is not None:
            try:
                await self._custody.maintain()
            except Exception:
                self._logger.warning(
                    "Team custody upkeep failed inside work inbox maintain; continuing pruning. "
                    "event=team_work_inbox_maintain_step_failed team_id=%s step=custody_maintain",
                    self.team_id,
                    exc_info=True,
                )
        try:
            await asyncio.to_thread(
                self._outbox_repository.prune_completed,
                older_than_utc=now - outbox_retention,
            )
        except Exception:
            self._logger.warning(
                "Outbox pruning failed inside work inbox maintain; continuing replay-ledger pruning. "
                "event=team_work_inbox_maintain_step_failed team_id=%s step=outbox_prune",
                self.team_id,
                exc_info=True,
            )
        try:
            await asyncio.to_thread(self._replay_ledger.prune, now_utc=now)
        except Exception:
            self._logger.warning(
                "Replay-ledger pruning failed inside work inbox maintain. "
                "event=team_work_inbox_maintain_step_failed team_id=%s step=replay_ledger_prune",
                self.team_id,
                exc_info=True,
            )

    def _log_outbox_expired(self, entry: DurableOutboxEntry) -> None:
        self._logger.error(
            "Team services protocol 1 durable outbox entry expired unsent. "
            "event=team_services_protocol1_outbox_expired team=%s kind=%s message_id=%s "
            "task_id=%s notice_id=%s reason=%s",
            self.team_id,
            entry.kind,
            entry.message_id,
            entry.task_id or "-",
            entry.correlation.get("notice_id", "-"),
            entry.last_error or "expired",
        )

    async def handle_delivery(self, delivery: DurableDelivery) -> ReplayStatus:
        """Admit one verified protocol 1 durable frame from ``UA1_TEAM_WORK_<team>``."""

        kind = delivery.verified.frame.kind
        if kind == "delivery.receipt":
            return await self._handle_delivery_receipt(delivery)
        if kind == "task.request":
            if self._custody is not None:
                return await self._custody.handle_task_request_copy(delivery)
            return await self._handle_task_request_copy(delivery)
        if kind == "task.claimed":
            if self._custody is not None:
                return await self._custody.handle_task_claimed(delivery)
            raise DeliveryRefused("task_unknown")
        if kind == "task.result":
            if self._custody is not None:
                return await self._custody.handle_task_result_copy(delivery)
            return await self._handle_task_result_copy(delivery)
        if kind == "task.handback":
            if self._custody is not None:
                return await self._custody.handle_task_handback_copy(delivery)
            raise DeliveryRefused("task_unknown")
        if kind == "task.progress":
            if self._custody is not None:
                return await self._custody.handle_task_progress_copy(delivery)
            raise DeliveryRefused("task_unknown")
        if kind == "task.account":
            if self._custody is not None:
                return await self._custody.handle_task_account_copy(delivery)
            raise DeliveryRefused("task_unknown")
        if kind == "task.stop":
            if self._custody is not None:
                return await self._custody.handle_task_stop_copy(delivery)
            raise DeliveryRefused("task_unknown")
        if kind == "access.request":
            if self._access_requests is not None:
                return await self._access_requests.handle_access_request(delivery)
            raise DeliveryRefused("task_unknown")
        if kind == "access.resolved":
            if self._access_decisions is not None:
                return await self._access_decisions.handle_access_resolved(delivery)
            raise DeliveryRefused("task_unknown")
        if kind == "delivery.refused":
            return await self._handle_delivery_refused(delivery)
        self._logger.warning(
            "Team services work inbox refused unsupported protocol 1 kind on this step. "
            "event=team_work_unsupported_kind team=%s kind=%s message_id=%s",
            self.team_id,
            kind,
            delivery.verified.frame.message_id,
        )
        raise DeliveryRefused("task_unknown")

    async def _handle_delivery_receipt(self, delivery: DurableDelivery) -> ReplayStatus:
        verified = delivery.verified
        body = verified.raw.get("body")
        if not isinstance(body, Mapping):
            raise DeliveryRefused("task_unknown")
        receipt_id = str(body.get("receipt_id") or "")
        task_id = str(body.get("task_id") or "")
        conversation_id = str(body.get("conversation_id") or "")
        via = str(body.get("via") or "")
        delivered_at = str(verified.raw.get("issued_at") or format_timestamp(self._clock()))

        if self._conversations is None:
            status = await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
            if status is ReplayStatus.NEW and self._custody is not None and task_id:
                await self._custody.handle_delivery_receipt_cleanup(task_id)
            return status

        updated_turn, status = await asyncio.to_thread(
            self._conversations.apply_protocol1_delivery_receipt,
            task_id=task_id,
            conversation_id=conversation_id,
            delivery_state="delivered",
            delivery_via=via,
            delivered_at=delivered_at,
            replay_admission=delivery.admission,
        )
        if status is ReplayStatus.NEW:
            if self._custody is not None and task_id:
                await self._custody.handle_delivery_receipt_cleanup(task_id)
            if updated_turn is None:
                self._logger.warning(
                    "Protocol 1 delivery.receipt did not match a conversation turn. "
                    "event=team_work_delivery_receipt_unmatched team=%s receipt_id=%s "
                    "task_id=%s conversation_id=%s via=%s",
                    self.team_id,
                    receipt_id,
                    task_id,
                    conversation_id,
                    via,
                )
            else:
                self._logger.info(
                    "Applied protocol 1 delivery.receipt to conversation turn. "
                    "event=team_work_delivery_receipt_applied team=%s receipt_id=%s "
                    "task_id=%s conversation_id=%s via=%s",
                    self.team_id,
                    receipt_id,
                    updated_turn.get("task_id"),
                    updated_turn.get("conversation_id"),
                    via,
                )
        return status

    async def _handle_task_request_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        verified = delivery.verified
        body = verified.raw.get("body")
        if isinstance(body, Mapping) and self._blobs is not None and verified.authority is not None:
            task_id = str(body.get("task_id") or "")
            work = body.get("work")
            root_task_id = str(work.get("root_task_id") or "") if isinstance(work, Mapping) else ""
            bound_to = getattr(verified.authority.token, "bound_to", None)
            request_id = getattr(bound_to, "request_id", None)
            allowed_role = _allowed_holder_role_for_request_copy(verified) if isinstance(work, Mapping) else None
            if (
                allowed_role is not None
                and task_id
                and task_id == root_task_id
                and isinstance(request_id, str)
                and request_id
            ):
                if self._blobs.shares_storage(self._replay_ledger.settings):
                    return await self._blobs.record_request_task(
                        root_task_id=task_id,
                        request_id=request_id,
                        allowed_holder_role=allowed_role,
                        recorded_at=delivery.stored_at,
                        replay_admission=delivery.admission,
                    )
                await self._blobs.record_request_task(
                    root_task_id=task_id,
                    request_id=request_id,
                    allowed_holder_role=allowed_role,
                    recorded_at=delivery.stored_at,
                )
        return self._replay_ledger.record_standalone(delivery.admission)

    async def _handle_task_result_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        verified = delivery.verified
        body = verified.raw.get("body")
        if isinstance(body, Mapping) and self._blobs is not None:
            task_id = str(body.get("task_id") or "")
            outcome = body.get("outcome")
            state = str(outcome.get("state") or "") if isinstance(outcome, Mapping) else ""
            if task_id and state in _TERMINAL_OUTCOME_STATES:
                sender_is_lead, sender_is_team_services = _task_result_sender_flags(verified)
                if self._blobs.shares_storage(self._replay_ledger.settings):
                    result = await self._blobs.mark_request_ended_for_task(
                        task_id,
                        ended_at=delivery.stored_at,
                        sender_is_lead=sender_is_lead,
                        sender_is_team_services=sender_is_team_services,
                        replay_admission=delivery.admission,
                    )
                    return result.replay_status
                await self._blobs.mark_request_ended_for_task(
                    task_id,
                    ended_at=delivery.stored_at,
                    sender_is_lead=sender_is_lead,
                    sender_is_team_services=sender_is_team_services,
                )
        return self._replay_ledger.record_standalone(delivery.admission)

    async def _handle_delivery_refused(self, delivery: DurableDelivery) -> ReplayStatus:
        body = delivery.verified.raw.get("body")
        self._logger.warning(
            "Team services received delivery.refused on work.team. "
            "event=team_services_delivery_refused team=%s refused_message_id=%s "
            "refused_kind=%s reason=%s task_id=%s",
            self.team_id,
            body.get("refused_message_id") if isinstance(body, Mapping) else "-",
            body.get("refused_kind") if isinstance(body, Mapping) else "-",
            body.get("reason") if isinstance(body, Mapping) else "-",
            body.get("task_id") if isinstance(body, Mapping) else "-",
        )
        raw_sender = delivery.verified.frame.issuer.agent
        sender_agent_id = (
            raw_sender.strip()
            if isinstance(raw_sender, str) and raw_sender.strip()
            else None
        )
        if (
            self._person_steering is not None
            and isinstance(body, Mapping)
            and body.get("refused_kind") == "task.steer"
        ):
            # Step 8 C03 / SEC-4: a holder refused a person's accepted guidance; pass the
            # verified frame issuer agent so forged refusals from other hosts/agents are ignored.
            await self._person_steering.notify_refused(
                refused_message_id=str(body.get("refused_message_id") or ""),
                reason=str(body.get("reason") or ""),
                sender_agent_id=sender_agent_id,
            )
        if (
            self._access_decisions is not None
            and isinstance(body, Mapping)
            and body.get("refused_kind") == "access.decision"
            and body.get("reason") == "not_holder"
        ):
            # F3 / CON-2: a former holder refused access.decision after custody transferred;
            # verify the refusing agent against the outbox entry and re-route to the current holder.
            return await self._access_decisions.handle_decision_refused(
                delivery,
                refused_message_id=str(body.get("refused_message_id") or ""),
                reason=str(body.get("reason") or ""),
                sender_agent_id=sender_agent_id,
            )
        if (
            self._custody is not None
            and isinstance(body, Mapping)
            and body.get("refused_kind") == "task.request"
            and body.get("reason") == "edge_not_allowed"
            and str(body.get("task_id") or "").strip()
        ):
            status = await self._custody.handle_task_request_refused(
                delivery,
                refused_message_id=str(body.get("refused_message_id") or ""),
                reason=str(body.get("reason") or ""),
                task_id=str(body.get("task_id") or "").strip(),
            )
            if status is ReplayStatus.NEW and self._replay_ledger.lookup(delivery.admission.replay_key) is None:
                return self._replay_ledger.record_standalone(delivery.admission)
            return status
        return self._replay_ledger.record_standalone(delivery.admission)

    def build_receiver(
        self,
        *,
        live: LiveHost,
        js: Any,
        outbox: Protocol1DurableOutbox,
        dead_letter_setter: Optional[DeadLetterSetter] = None,
    ) -> Protocol1DurableReceiver:
        """Build the ``Protocol1DurableReceiver`` bound to ``team~<team>`` on ``UA1_TEAM_WORK_<team>``."""

        qc = team_work_consumer(self.team_id)
        spec = DurableConsumerSpec.from_queue_consumer(
            qc,
            name=f"p1:team_work:{self.team_id}",
            policy=FetchPolicy.CONTINUOUS,
            ready=None,
        )
        receiver = Receiver(
            live.identity.installation,
            self.team_id,
            "team_services",
            self.team_id,
            live.identity.runtime or TEAM_SERVICES_RUNTIME,
        )
        return Protocol1DurableReceiver(
            spec=spec,
            js=js,
            live=live,
            receiver=receiver,
            handler=self.handle_delivery,
            replay_ledger=self._replay_ledger,
            dead_letter_setter=dead_letter_setter or DeadLetterSetter(live),
            outbox=outbox,
            refresh_trust_fn=self._refresh_trust_fn,
            logger=self._logger,
        )

    async def _run_team_view_sync(self, stop: asyncio.Event) -> None:
        """Fast short-interval loop retrying failed startup reconcile and dirty team-view rows (F11)."""

        custody = self._custody
        if custody is None:
            return
        while not stop.is_set():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=self._team_view_sync_interval_seconds)
            if stop.is_set():
                return
            try:
                await custody.sync_pending_team_view()
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.warning(
                    "Fast team_view sync pass failed; retrying on next short interval. "
                    "event=team_work_inbox_team_view_sync_failed team=%s",
                    self.team_id,
                    exc_info=True,
                )

    async def run(self, stop: asyncio.Event) -> None:
        """Bind ``team~<team>`` (with bounded retry on transient bind failures, F15) and run the shared outbox drainer until ``stop``."""

        live = self._live_fn()
        if live is None:
            self._logger.warning(
                "Team services work inbox did not start because LiveHost is unavailable. "
                "event=team_work_inbox_no_live_host team=%s",
                self.team_id,
            )
            return
        js = jetstream_for_host(live)
        outbox = self._outbox
        if outbox is None:
            outbox = Protocol1DurableOutbox(
                self._outbox_repository,
                js,
                owner_scope=self._owner_scope,
                identity_provider=lambda: live.identity,
                on_expired=self._on_expired if self._on_expired is not None else self._log_outbox_expired,
                clock=self._clock,
                logger=self._logger,
            )
            self._outbox = outbox
        receiver = self.build_receiver(live=live, js=js, outbox=outbox)
        drain_task = asyncio.create_task(
            outbox.run_drainer(stop),
            name=f"team_services_p1_outbox_drain_{self.team_id}",
        )
        view_sync_task: Optional[asyncio.Task[None]] = (
            asyncio.create_task(
                self._run_team_view_sync(stop),
                name=f"team_services_p1_team_view_sync_{self.team_id}",
            )
            if self._custody is not None
            else None
        )
        started = False
        try:
            attempt = 0
            while not stop.is_set():
                try:
                    await receiver.start()
                    started = True
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    delay = self._bind_retry_seconds[min(attempt, len(self._bind_retry_seconds) - 1)]
                    attempt += 1
                    self._logger.warning(
                        "Team services work inbox consumer bind failed; retrying after backoff. "
                        "event=team_work_inbox_bind_failed team=%s attempt=%d retry_in_seconds=%.1f error=%s",
                        self.team_id,
                        attempt,
                        delay,
                        exc,
                    )
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(stop.wait(), timeout=delay)
            if not stop.is_set():
                await stop.wait()
        finally:
            if started:
                with contextlib.suppress(Exception):
                    await receiver.stop()
            await outbox.wait_in_flight(timeout=5.0)
            drain_task.cancel()
            if view_sync_task is not None:
                view_sync_task.cancel()
            await asyncio.gather(
                *(task for task in (drain_task, view_sync_task) if task is not None),
                return_exceptions=True,
            )


__all__ = [
    "TeamWorkInbox",
    "team_work_consumer",
]
