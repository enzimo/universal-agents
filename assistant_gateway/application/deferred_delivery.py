"""Deferred delivery release and receipt publication application."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.ports import GatewayClock, GatewayEventOutput
from ua_kernel.gateway_domain.protocol1_ports import GatewayProtocol1WorkPort
from assistant_gateway.delivery import summarize_delivery_batch
from assistant_gateway.delivery_receipts import (
    build_protocol1_delivery_receipt_dispatch,
    is_receiptable_delivery,
)
from ua_kernel.gateway_domain.delivery import DeliveryRecord
from ua_kernel.gateway_domain.sessions import SessionRecord
from ua_kernel.gateway_domain.repositories import SessionRepository
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from assistant_gateway.application.ports import GatewayMessageServerReconnecting


@dataclass(frozen=True)
class GatewayDeferredDeliverySettings:
    """Stable gateway identity and polling settings for deferred delivery."""

    instance_name: str
    response_route: str
    poll_interval_seconds: float = 1.0


class GatewayDeferredDeliveryApplication:
    """Own digest release, durable outcomes, receipts, and polling lifecycle."""

    def __init__(
        self,
        *,
        settings: GatewayDeferredDeliverySettings,
        delivery: GatewayDeliveryService,
        sessions: SessionRepository,
        manager: GatewayManagerClient,
        event_output: GatewayEventOutput,
        clock: GatewayClock,
        protocol1_work: GatewayProtocol1WorkPort | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._delivery = delivery
        self._sessions = sessions
        self._manager = manager
        self._event_output = event_output
        self._clock = clock
        self._protocol1_work = protocol1_work
        self._logger = logger or logging.getLogger(__name__)

    async def release_due(self) -> list[str]:
        """Release every due delivery, grouped into one digest per session.

        Storage calls run on a worker thread: this runs every poll interval on
        the gateway's event loop, which also keeps chat connections alive (the
        Discord heartbeat), and a database locked by another process would
        otherwise stop that loop for as long as the lock wait lasts.
        """

        due = await asyncio.to_thread(self._delivery.get_due_deliveries)
        grouped = self._group_due_deliveries(due)
        rendered_batches: list[str] = []
        for session_key, items in grouped.items():
            digest = summarize_delivery_batch([item.rendered_text for item in items])
            rendered_batches.append(digest)
            session = await asyncio.to_thread(self._sessions.get_session, session_key)
            await self._event_output.emit(self._delivery_event(session_key, digest, session))
            delivered_at = self._clock.now_utc().isoformat()
            # Mark every emitted item delivered before sending best-effort receipts so
            # shutdown during a receipt send never leaves later items unmarked and
            # re-emitted after restart.
            for item in items:
                await asyncio.to_thread(
                    self._delivery.mark_deferred_delivery_delivered,
                    delivery_id=item.delivery_id,
                    correlation_id=item.correlation_id,
                )
            for item in items:
                envelope = self._restore_envelope(item)
                if envelope is not None:
                    await self.send_receipt(
                        envelope=envelope,
                        delivery_state="delivered",
                        delivery_via="digest",
                        delivered_at=delivered_at,
                    )
        return rendered_batches

    async def send_receipt(
        self,
        *,
        envelope: MessageEnvelope,
        delivery_state: str,
        delivery_via: str,
        delivered_at: str,
    ) -> None:
        """Persist and publish a protocol 1 ``delivery.receipt`` to ``work.team`` (parity row 12, B2).

        Always hands the deterministic receipt dispatch to the durable protocol 1 work bridge even
        while NATS is temporarily disconnected so the signed frame is persisted in the gateway's
        durable outbox and delivered idempotently on reconnect. If a bridge without a durable
        outbox still raises ``GatewayMessageServerReconnecting``, log and return without stalling
        other sessions' deliveries or re-emitting a message the person already received.
        """

        del delivered_at
        if not is_receiptable_delivery(envelope):
            return
        dispatch = build_protocol1_delivery_receipt_dispatch(
            envelope=envelope,
            delivery_state=delivery_state,
            delivery_via=delivery_via,
        )
        if dispatch is None:
            return
        if self._protocol1_work is None:
            raise RuntimeError(
                f"Gateway protocol 1 work bridge is required to send delivery.receipt "
                f"(receipt_id={dispatch.receipt_id}, task_id={dispatch.task_id})."
            )
        try:
            result = await self._protocol1_work.send_delivery_receipt(dispatch)
        except GatewayMessageServerReconnecting:
            self._log_dropped_receipt(envelope, delivery_state=delivery_state, delivery_via=delivery_via)
            return
        if result is not None and getattr(result, "published", True) is False:
            self._logger.info(
                "A delivery receipt was queued in the durable outbox for retry after reconnect. "
                "event=gateway_delivery_receipt_queued_for_retry receipt_id=%s task_id=%s "
                "conversation_id=%s delivery_state=%s delivery_via=%s reason=%s",
                dispatch.receipt_id,
                dispatch.task_id,
                dispatch.conversation_id,
                delivery_state,
                delivery_via,
                getattr(result, "reason", None) or "-",
            )

    def _log_dropped_receipt(
        self,
        envelope: MessageEnvelope,
        *,
        delivery_state: str,
        delivery_via: str,
    ) -> None:
        meta = envelope.msg_meta
        self._logger.warning(
            "A delivery receipt was not sent because the message server is reconnecting; it is dropped. "
            "event=gateway_delivery_receipt_not_sent correlation_id=%s conversation_id=%s "
            "delivery_state=%s delivery_via=%s",
            getattr(meta, "msg_correlation_id", None) or "-",
            getattr(meta, "conversation_id", None) or "-",
            delivery_state,
            delivery_via,
        )

    async def run(self, stop_event: asyncio.Event) -> None:
        """Poll deferred state until the gateway lifecycle requests shutdown."""

        while not stop_event.is_set():
            try:
                await self.release_due()
                await asyncio.sleep(self._settings.poll_interval_seconds)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._logger.warning(
                    "Gateway deferred-delivery loop failed. "
                    "event=gateway_deferred_delivery_loop_failed error=%s",
                    exc,
                )
                await asyncio.sleep(self._settings.poll_interval_seconds)

    @staticmethod
    def _group_due_deliveries(
        due: list[DeliveryRecord],
    ) -> dict[str, list[DeliveryRecord]]:
        grouped: dict[str, list[DeliveryRecord]] = {}
        for item in due:
            grouped.setdefault(item.session_key, []).append(item)
        return grouped

    @staticmethod
    def _delivery_event(
        session_key: str,
        digest: str,
        session: SessionRecord | None,
    ) -> GatewayDeliveryEvent:
        return GatewayDeliveryEvent(
            text=f"[Deferred Delivery:{session_key}]\n{digest}",
            session_key=session_key,
            channel_name=session.channel_name if session else None,
            user_id=session.user_id if session else None,
            chat_id=session.chat_id if session else None,
            thread_id=session.thread_id if session else None,
            conversation_id=session.conversation_id if session else None,
            scheduled_job_id=None,
            correlation_id=None,
            original_message_id=None,
        )

    def _restore_envelope(self, item: DeliveryRecord) -> MessageEnvelope | None:
        try:
            return MessageEnvelope.model_validate_json(item.payload_json)
        except Exception as exc:
            self._logger.warning(
                "Gateway failed to parse deferred payload for delivery receipt. "
                "event=gateway_deferred_delivery_payload_invalid "
                "delivery_id=%s error=%s",
                item.delivery_id,
                exc,
            )
            return None
