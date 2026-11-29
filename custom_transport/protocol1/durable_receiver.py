"""Protocol 1 durable receiver kernel built on ``PullRunner`` and ``FetchPolicy`` (C04).

Every durable protocol 1 work consumer (``edge~<team>~<edge>``, ``agent~<agent>``,
``control~<agent>``, ``team~<team>``) is owned by ``InstallationAuthority``. Hosts
bind to existing consumers via ``PullRunner(..., bind_only=True)`` — never calling
``add_consumer`` — and apply pull gating:

- ``FetchPolicy.CONTINUOUS`` with ``ready=ready_fn`` for agent inboxes (``agent~<agent>``):
  stops asking and returns any buffered message when the agent's local admission is full.
- ``FetchPolicy.CONTINUOUS`` with ``ready=None`` (always ready) for control queues
  (``control~<agent>``), edge consumers (``edge~<team>~<edge>``), and team services
  (``team~<team>``).

On each delivered JetStream message:

1. Strips and validates any NATS partition arrival suffix via ``signed_subject_of``
   (README "Partitions").
2. Reads the server-set JetStream stored timestamp (``stored_at``) and verifies the
   frame via ``LiveHost.verify(..., stored_at=stored_at, replay=replay_lookup, headers=headers)``.
3. Handles ``FrameRefused`` through ``classify_durable_refusal``:
   - ``PAUSE_PULL`` (own installation ``revocations_not_current``): pauses this receiver's
     pull loop briefly and ``nak``s with delay without setting aside.
   - ``NAK_DELAY`` (peer installation ``revocations_not_current``): ``nak``s with
     ``PEER_REVOCATIONS_NAK_DELAY_SECONDS`` without setting aside.
   - ``SET_ASIDE`` (all permanent verification refusals): hands off to
     ``DeadLetterHoldTracker.hold(...)`` which stores raw + notice in ``UA1_DLQ_<team>``,
     holds with ``+WPI`` without taking an execution slot when DLQ is full, and acks once
     stored.
4. Fast-paths already-committed exact duplicates (matching digest in ``replay_lookup``)
   with an immediate ``ack``.
5. Runs the handler with a background ``+WPI`` (``message.in_progress()``) lease extender,
   passing a ``ReplayAdmission`` so the handler records the replay entry atomically inside
   its own store write transaction (C03).
6. Handles semantic/application ``DeliveryRefused`` by enqueueing ``delivery.refused``
   back to the sender via ``Protocol1DurableOutbox`` and acknowledging the message.
7. Contains unexpected handler exceptions via ``PullRunner``'s ``on_handler_error``:
   delayed ``nak`` until the final delivery, and ``DeadLetterHoldTracker.hold(..., reason="handler_failed")``
   on the last delivery so no message is lost when ``UA1_DLQ_<team>`` is full.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Final, Literal, Optional

from custom_messages.wire.frame import Receiver, ReplayLookup, VerifiedFrame
from custom_messages.wire.partitions import signed_subject_of
from custom_messages.wire.queues import QueueConsumer
from custom_messages.wire.refusals import FrameRefused
from custom_transport.base import FetchPolicy
from custom_transport.nats_pull import (
    ALREADY_SETTLED,
    ENDED,
    RETURNED,
    UNHANDLED_RETURN_DELAY_SECONDS,
    PullRunner,
    delivery_count,
)
from custom_transport.protocol1.dead_letters import (
    PEER_REVOCATIONS_NAK_DELAY_SECONDS,
    DeadLetterHoldTracker,
    DeadLetterSetter,
    DurableRefusalAction,
    classify_durable_refusal,
    message_stored_timestamp_ns,
)
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.live import LiveHost
from custom_transport.send_barrier import before_send
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)

_LOGGER = logging.getLogger(__name__)

DeliveryRefusalReason = Literal[
    "edge_not_allowed",
    "not_holder",
    "stale_custody",
    "task_unknown",
    "task_closed",
]

DEFAULT_REVOCATIONS_PAUSE_SECONDS: Final = 5.0
_MIN_WPI_HEARTBEAT_SECONDS: Final = 0.02

# Valid verification-refusal reasons accepted by dlq.notice.schema.json.
_DLQ_REFUSAL_REASONS: Final[frozenset[str]] = frozenset(
    {
        "too_large",
        "malformed",
        "unknown_key",
        "bad_signature",
        "bad_digest",
        "revoked",
        "epoch_too_old",
        "wrong_issuer",
        "wrong_sender",
        "wrong_team",
        "wrong_audience",
        "subject_mismatch",
        "expired",
        "not_yet_valid",
        "replayed",
        "unknown_kind",
        "invalid_body",
        "bad_authority",
        "access_denied",
    }
)


class DeliveryRefused(Exception):
    """Semantic/application delivery refusal raised by a handler to emit ``delivery.refused``."""

    def __init__(
        self,
        reason: DeliveryRefusalReason,
        *,
        task_id: Optional[str] = None,
        current_custody_token: Optional[int] = None,
        reply_edge: Optional[str] = None,
        detail: str = "",
    ) -> None:
        super().__init__(detail or reason)
        self.reason: DeliveryRefusalReason = reason
        self.task_id = task_id
        self.current_custody_token = current_custody_token
        self.reply_edge = reply_edge
        self.detail = detail


@dataclass(frozen=True)
class DurableConsumerSpec:
    """Authority-owned durable consumer bound by ``Protocol1DurableReceiver`` (C21).

    Construct via :meth:`from_queue_consumer` from ``custom_messages.wire.queues``
    (``edge_consumer``, ``agent_consumers``, ``team_consumers``) so stream name, consumer
    name, ``max_deliver``, and ``ack_wait_seconds`` stay aligned with ``transport.yaml``.
    """

    name: str
    stream: str
    consumer: str
    max_deliver: int
    ack_wait_seconds: float
    policy: FetchPolicy = FetchPolicy.CONTINUOUS
    ready: Optional[Callable[[], Any]] = None

    @classmethod
    def from_queue_consumer(
        cls,
        queue_consumer: QueueConsumer,
        *,
        name: Optional[str] = None,
        policy: FetchPolicy = FetchPolicy.CONTINUOUS,
        ready: Optional[Callable[[], Any]] = None,
    ) -> "DurableConsumerSpec":
        """Build a consumer spec from a contract-derived ``QueueConsumer``."""

        config = queue_consumer.config
        if "max_deliver" not in config or "ack_wait" not in config:
            raise ValueError(
                f"QueueConsumer {queue_consumer.name!r} is missing contract max_deliver or ack_wait"
            )
        return cls(
            name=name or queue_consumer.name,
            stream=queue_consumer.stream,
            consumer=queue_consumer.name,
            max_deliver=int(config["max_deliver"]),
            ack_wait_seconds=float(config["ack_wait"]),
            policy=policy,
            ready=ready,
        )

    @property
    def durable_name(self) -> str:
        """Duck-typed attribute expected by ``PullRunner``."""
        return self.consumer

    @property
    def inactive_threshold(self) -> None:
        """Protocol 1 authority-owned consumers have no process-owned inactivity threshold."""
        return None


@dataclass(frozen=True)
class DurableDelivery:
    """One verified durable frame handed to a domain handler along with its ``ReplayAdmission``."""

    verified: VerifiedFrame
    admission: ReplayAdmission
    message: Any
    stored_at: datetime
    arrived_on: str


DurableHandler = Callable[[DurableDelivery], Awaitable[ReplayStatus]]


def _stored_at_utc(message: Any, *, fallback: datetime) -> datetime:
    stored_ns = message_stored_timestamp_ns(message)
    if stored_ns > 0:
        return datetime.fromtimestamp(stored_ns / 1_000_000_000, tz=timezone.utc)
    if fallback.tzinfo is None:
        return fallback.replace(tzinfo=timezone.utc)
    return fallback.astimezone(timezone.utc)


def _dlq_reason_for_refusal(refused: FrameRefused) -> str:
    if refused.code in _DLQ_REFUSAL_REASONS:
        return refused.code
    if refused.code == "unsupported":
        return "unknown_kind"
    return "malformed"


def _delivery_refused_audience(
    verified: VerifiedFrame,
    *,
    receiver: Receiver,
    reply_edge: Optional[str],
) -> dict[str, str]:
    """Resolve the ``delivery.refused`` audience back to the refused frame's sender (README "Replies", C19, C23).

    - Agent sender (``verified.frame.issuer.agent``): back to that agent.
    - Outside agent adapter (sender certificate role ``edge_adapter``) with a handler-verified
      ``reply_edge`` (from the receiver's own record of that adapter's edge, never read from
      the untrusted frame body so an adapter cannot target a gateway route): back to that edge.
    - Any other host without an agent (gateway, scheduler, team services, or edge_adapter without
      a trusted ``reply_edge``): to ``team_services``, which records it and tells the person.
    """

    installation = verified.frame.issuer.installation
    team = receiver.team
    issuer_agent = verified.frame.issuer.agent
    if isinstance(issuer_agent, str) and issuer_agent:
        return {
            "installation": installation,
            "team": team,
            "target": "agent",
            "id": issuer_agent,
        }
    sender_roles = verified.certificate.roles if verified.certificate is not None else frozenset()
    if reply_edge and "edge_adapter" in sender_roles:
        return {
            "installation": installation,
            "team": team,
            "target": "edge",
            "id": reply_edge,
        }
    return {
        "installation": installation,
        "team": team,
        "target": "team_services",
        "id": team,
    }


def _delivery_refused_body(verified: VerifiedFrame, refused: DeliveryRefused) -> dict[str, Any]:
    body: dict[str, Any] = {
        "refused_message_id": verified.frame.message_id,
        "refused_kind": verified.frame.kind,
        "reason": refused.reason,
    }
    if refused.task_id:
        body["task_id"] = refused.task_id
    if refused.current_custody_token is not None:
        body["current_custody_token"] = int(refused.current_custody_token)
    return body


class Protocol1DurableReceiver:
    """Protocol 1 durable work receiver wrapping ``PullRunner(bind_only=True)``."""

    def __init__(
        self,
        *,
        spec: DurableConsumerSpec,
        js: Any,
        live: LiveHost,
        receiver: Receiver,
        handler: DurableHandler,
        replay_ledger: Protocol1ReplayLedger,
        dead_letter_setter: DeadLetterSetter,
        hold_tracker: Optional[DeadLetterHoldTracker] = None,
        outbox: Optional[Protocol1DurableOutbox] = None,
        signer_agent_id: Optional[str] = None,
        on_stopped: Optional[Callable[[str, Optional[BaseException]], None]] = None,
        is_closing: Callable[[], bool] = lambda: False,
        is_draining: Optional[Callable[[], bool]] = None,
        pause_on_revocations_seconds: float = DEFAULT_REVOCATIONS_PAUSE_SECONDS,
        wpi_interval_seconds: Optional[float] = None,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self.spec = spec
        self._js = js
        self._live = live
        self._receiver = receiver
        self._signer_agent_id = (
            signer_agent_id
            if signer_agent_id is not None
            else (receiver.id if receiver.target == "agent" else None)
        )
        self._replay_ledger = replay_ledger
        self._receiver_scope = replay_ledger.receiver_scope
        self._handler = handler
        self._replay_lookup: ReplayLookup = replay_ledger.lookup
        self._setter = dead_letter_setter
        self._hold_tracker = hold_tracker or DeadLetterHoldTracker(dead_letter_setter)
        self._outbox = outbox
        self._on_stopped = on_stopped
        self._is_closing = is_closing
        self._pause_on_revocations_seconds = max(0.1, float(pause_on_revocations_seconds))
        self._wpi_interval_seconds = (
            max(_MIN_WPI_HEARTBEAT_SECONDS, float(wpi_interval_seconds))
            if wpi_interval_seconds is not None
            else max(_MIN_WPI_HEARTBEAT_SECONDS, float(spec.ack_wait_seconds) / 2.0)
        )
        self._logger = logger
        self._pause_until: float = 0.0
        self._stop = asyncio.Event()
        self._runner = PullRunner(
            name=spec.name,
            jetstream=js,
            stream_name=spec.stream,
            consumer_config=spec,
            policy=spec.policy,
            ready=self._is_ready,
            callback=self._handle_message,
            is_closing=self._is_stopping_or_closing,
            logger=logger,
            on_stopped=on_stopped,
            bind_only=True,
            on_handler_error=self._on_handler_error,
            is_draining=is_draining,
        )

    @property
    def runner(self) -> PullRunner:
        return self._runner

    @property
    def hold_tracker(self) -> DeadLetterHoldTracker:
        return self._hold_tracker

    def _is_stopping_or_closing(self) -> bool:
        return self._stop.is_set() or bool(self._is_closing())

    async def _is_ready(self) -> bool:
        if time.monotonic() < self._pause_until:
            return False
        if self.spec.ready is None:
            return True
        result = self.spec.ready()
        if inspect.isawaitable(result):
            result = await result
        return bool(result)

    async def start(self) -> None:
        """Bind to the authority-owned consumer (never creates it) and start pulling."""

        self._stop.clear()
        await self._runner.start()

    async def stop(self, *, drain_holds: bool = True) -> None:
        """Stop pulling; optionally wait for in-flight DLQ holds to settle."""

        self._stop.set()
        await self._runner.unsubscribe()
        if drain_holds:
            await self._hold_tracker.drain()

    async def run_until_empty(
        self,
        stop: asyncio.Event,
        *,
        poll_interval: float = 0.25,
    ) -> None:
        """Run as an ordinary pull receiver until the consumer has nothing pending or unacked (C30).

        Delegates to ``PullRunner.run_until_empty`` so all JetStream bind/fetch/info calls stay
        inside ``custom_transport.nats_pull`` (ADR-019), and stays active while any DLQ hold is
        in flight.
        """

        self._stop.clear()
        try:
            await self._runner.run_until_empty(
                stop,
                poll_interval=poll_interval,
                extra_busy=lambda: self._hold_tracker.active_count > 0,
            )
        finally:
            self._stop.set()
            await self._hold_tracker.drain()

    async def _handle_message(self, message: Any) -> None:
        now = self._live.clock()
        stored_at = _stored_at_utc(message, fallback=now)
        raw_bytes = bytes(message.data)
        raw_subject = str(message.subject)
        headers = dict(message.headers or {})

        verified = await self._verify_message(
            message,
            raw_bytes=raw_bytes,
            raw_subject=raw_subject,
            headers=headers,
            now=now,
            stored_at=stored_at,
        )
        if verified is None:
            return

        # Fast-path: if the exact same frame digest is already committed in the replay ledger,
        # acknowledge without re-running the domain handler.
        existing_digest = self._replay_lookup(verified.replay_key)
        if existing_digest == verified.frame_digest:
            self._logger.debug(
                "Acknowledged duplicate protocol 1 durable frame already in replay ledger. "
                "event=protocol1_durable_receiver_duplicate consumer=%s kind=%s message_id=%s",
                self.spec.consumer,
                verified.frame.kind,
                verified.frame.message_id,
            )
            await message.ack()
            return

        admission = ReplayAdmission.from_verified(self._receiver_scope, verified, now=now)
        delivery = DurableDelivery(
            verified=verified,
            admission=admission,
            message=message,
            stored_at=stored_at,
            arrived_on=raw_subject,
        )
        await self._dispatch_with_wpi(delivery)

    async def _verify_message(
        self,
        message: Any,
        *,
        raw_bytes: bytes,
        raw_subject: str,
        headers: dict[str, str],
        now: datetime,
        stored_at: datetime,
    ) -> Optional[VerifiedFrame]:
        try:
            signed_subject = signed_subject_of(
                raw_subject, count=self._live.trust.store.partition_count
            )
            return await self._live.verify(
                raw_bytes,
                receiver=self._receiver,
                arrived_on=signed_subject,
                now=now,
                stored_at=stored_at,
                replay=self._replay_lookup,
                headers=headers,
            )
        except FrameRefused as refused:
            await self._handle_frame_refused(message, raw_bytes=raw_bytes, refused=refused)
            return None

    async def _handle_frame_refused(
        self,
        message: Any,
        *,
        raw_bytes: bytes,
        refused: FrameRefused,
    ) -> None:
        action = classify_durable_refusal(
            refused,
            own_installation=self._receiver.installation,
            raw_bytes=raw_bytes,
        )
        if action is DurableRefusalAction.PAUSE_PULL:
            self._pause_until = time.monotonic() + self._pause_on_revocations_seconds
            self._logger.warning(
                "Pausing durable receiver briefly because revocations are not current; returning message without set-aside. "
                "event=protocol1_durable_receiver_paused_revocations consumer=%s code=%s pause_seconds=%.1f",
                self.spec.consumer,
                refused.code,
                self._pause_on_revocations_seconds,
            )
            with contextlib.suppress(Exception):
                await message.nak(delay=self._pause_on_revocations_seconds)
            return
        if action is DurableRefusalAction.NAK_DELAY:
            self._logger.warning(
                "Peer installation revocations not current; returning message with delay without set-aside. "
                "event=protocol1_durable_receiver_peer_revocations_nak consumer=%s code=%s delay_seconds=%.1f",
                self.spec.consumer,
                refused.code,
                PEER_REVOCATIONS_NAK_DELAY_SECONDS,
            )
            with contextlib.suppress(Exception):
                await message.nak(delay=PEER_REVOCATIONS_NAK_DELAY_SECONDS)
            return

        reason = _dlq_reason_for_refusal(refused)
        self._logger.warning(
            "Durable protocol 1 frame refused permanently; setting aside in dead-letter stream. "
            "event=protocol1_durable_receiver_refused_set_aside consumer=%s code=%s reason=%s at=%s",
            self.spec.consumer,
            refused.code,
            reason,
            refused.known_at or "/",
        )
        self._hold_tracker.hold(
            message,
            reason=reason,
            team=self._receiver.team,
            refusal=refused,
            stop=self._stop,
            ack_wait_seconds=self.spec.ack_wait_seconds,
        )

    async def _dispatch_with_wpi(self, delivery: DurableDelivery) -> None:
        stop_wpi = asyncio.Event()
        wpi_task = asyncio.create_task(self._wpi_heartbeat(delivery.message, stop_wpi))
        try:
            try:
                status = await self._handler(delivery)
            except DeliveryRefused as refused:
                await self._handle_delivery_refused(delivery, refused)
                return
        finally:
            stop_wpi.set()
            wpi_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await wpi_task

        if not isinstance(status, ReplayStatus):
            self._logger.error(
                "Protocol 1 durable handler returned %s instead of ReplayStatus; treating as handler error. "
                "event=protocol1_durable_handler_invalid_status consumer=%s kind=%s message_id=%s",
                type(status).__name__,
                self.spec.consumer,
                delivery.verified.frame.kind,
                delivery.verified.frame.message_id,
            )
            raise TypeError(
                f"Protocol 1 durable handler for {delivery.verified.frame.kind} "
                f"(message_id={delivery.verified.frame.message_id}) must return ReplayStatus, "
                f"got {type(status).__name__}"
            )
        if status is ReplayStatus.CONFLICT:
            conflict = FrameRefused("replayed", "replay digest conflict on admission", at="/message_id")
            await self._handle_frame_refused(
                delivery.message,
                raw_bytes=bytes(delivery.message.data),
                refused=conflict,
            )
            return
        if status is ReplayStatus.DUPLICATE:
            self._logger.debug(
                "Acknowledged duplicate protocol 1 durable frame detected during transactional admission. "
                "event=protocol1_durable_receiver_duplicate consumer=%s kind=%s message_id=%s",
                self.spec.consumer,
                delivery.verified.frame.kind,
                delivery.verified.frame.message_id,
            )
            await delivery.message.ack()
            return
        await before_send()
        await delivery.message.ack()

    async def _wpi_heartbeat(self, message: Any, stop_wpi: asyncio.Event) -> None:
        while not stop_wpi.is_set() and not self._stop.is_set():
            try:
                await asyncio.wait_for(stop_wpi.wait(), timeout=self._wpi_interval_seconds)
                return
            except asyncio.TimeoutError:
                pass
            if stop_wpi.is_set() or self._stop.is_set():
                return
            with contextlib.suppress(Exception):
                await message.in_progress()

    async def _handle_delivery_refused(self, delivery: DurableDelivery, refused: DeliveryRefused) -> None:
        verified = delivery.verified
        self._logger.warning(
            "Handler semantically refused protocol 1 durable frame; emitting delivery.refused. "
            "event=protocol1_durable_delivery_refused consumer=%s kind=%s message_id=%s reason=%s task_id=%s",
            self.spec.consumer,
            verified.frame.kind,
            verified.frame.message_id,
            refused.reason,
            refused.task_id or "-",
        )
        if self._outbox is not None and self._outbox.shares_storage(self._replay_ledger.settings):
            audience = _delivery_refused_audience(
                verified,
                receiver=self._receiver,
                reply_edge=refused.reply_edge,
            )
            body = _delivery_refused_body(verified, refused)
            agent = self._signer_agent_id
            refusal_status, _ = await self._outbox.enqueue_and_publish_with_replay(
                replay_admission=delivery.admission,
                kind="delivery.refused",
                team=self._receiver.team,
                body=body,
                audience=audience,
                agent=agent,
            )
        else:
            refusal_status = self._replay_ledger.record_standalone(delivery.admission)
            if refusal_status is ReplayStatus.NEW and self._outbox is not None:
                audience = _delivery_refused_audience(
                    verified,
                    receiver=self._receiver,
                    reply_edge=refused.reply_edge,
                )
                body = _delivery_refused_body(verified, refused)
                agent = self._signer_agent_id
                await self._outbox.enqueue_and_publish(
                    kind="delivery.refused",
                    team=self._receiver.team,
                    body=body,
                    audience=audience,
                    agent=agent,
                )
        if refusal_status is ReplayStatus.CONFLICT:
            conflict = FrameRefused("replayed", "replay digest conflict on delivery refusal", at="/message_id")
            await self._handle_frame_refused(
                delivery.message,
                raw_bytes=bytes(delivery.message.data),
                refused=conflict,
            )
            return
        await before_send()
        await delivery.message.ack()

    async def _on_handler_error(self, message: Any, exc: Exception) -> str:
        """Protocol 1 handler-error containment for ``PullRunner`` (delayed nak, DLQ hold on last delivery)."""

        _ = exc
        if getattr(message, "is_acked", False):
            return ALREADY_SETTLED
        delivered = delivery_count(message)
        if self.spec.max_deliver > 0 and delivered is not None and delivered >= self.spec.max_deliver:
            self._hold_tracker.hold(
                message,
                reason="handler_failed",
                team=self._receiver.team,
                stop=self._stop,
                ack_wait_seconds=self.spec.ack_wait_seconds,
            )
            return ENDED
        with contextlib.suppress(Exception):
            await message.nak(delay=UNHANDLED_RETURN_DELAY_SECONDS)
        return RETURNED


__all__ = [
    "DEFAULT_REVOCATIONS_PAUSE_SECONDS",
    "DeliveryRefusalReason",
    "DeliveryRefused",
    "DurableConsumerSpec",
    "DurableDelivery",
    "DurableHandler",
    "Protocol1DurableReceiver",
]
