"""Protocol 1 durable receiver kernel built on ``PullRunner`` and ``FetchPolicy`` (C04).

Every durable protocol 1 work consumer (``edge~<team>~<edge>``, ``agent~<agent>``,
``control~<agent>``, ``team~<team>``) is owned by ``InstallationAuthority``. Hosts
bind to existing consumers via ``PullRunner`` — never calling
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
_MAX_VERIFIED_IN_FLIGHT: Final = 64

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
        notify_team_services: bool = False,
    ) -> None:
        super().__init__(detail or reason)
        self.reason: DeliveryRefusalReason = reason
        self.task_id = task_id
        self.current_custody_token = current_custody_token
        self.reply_edge = reply_edge
        self.detail = detail
        self.notify_team_services = bool(notify_team_services)


class DeferDelivery(Exception):
    """Typed short-delay NAK raised by a handler when a prerequisite has not yet committed."""

    def __init__(
        self,
        delay_seconds: float = 0.25,
        *,
        reason: str = "",
        progressive: bool = True,
        max_delay_seconds: float = 30.0,
    ) -> None:
        super().__init__(reason or f"defer delivery {delay_seconds}s")
        self.delay_seconds = max(0.01, float(delay_seconds))
        self.reason = reason
        self.progressive = bool(progressive)
        self.max_delay_seconds = max(self.delay_seconds, float(max_delay_seconds))

    def delay_for_delivery(self, delivered: Optional[int]) -> float:
        """Compute the NAK delay for attempt ``delivered`` (1-indexed), scaling exponentially when enabled (F12)."""

        if not self.progressive or delivered is None or delivered <= 1:
            return self.delay_seconds
        exponent = min(16, int(delivered) - 1)
        return min(self.max_delay_seconds, self.delay_seconds * (2.0**exponent))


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
    """Protocol 1 durable work receiver wrapping ``PullRunner``."""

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
        on_started: Optional[Callable[[str], None]] = None,
        is_closing: Callable[[], bool] = lambda: False,
        is_draining: Optional[Callable[[], bool]] = None,
        refresh_trust_fn: Optional[Callable[[], Any]] = None,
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
        self._on_started = on_started
        self._is_closing = is_closing
        self._refresh_trust_fn = refresh_trust_fn
        self._pause_on_revocations_seconds = max(0.1, float(pause_on_revocations_seconds))
        self._wpi_interval_seconds = (
            max(_MIN_WPI_HEARTBEAT_SECONDS, float(wpi_interval_seconds))
            if wpi_interval_seconds is not None
            else max(_MIN_WPI_HEARTBEAT_SECONDS, float(spec.ack_wait_seconds) / 2.0)
        )
        self._logger = logger
        self._pause_until: float = 0.0
        self._refresh_task: Optional[asyncio.Task[None]] = None
        self._last_refresh_trigger: float = 0.0
        self._verified_in_flight: dict[int, VerifiedFrame] = {}
        self._in_flight_count: int = 0
        self._last_completed_stream_seq: int = 0
        self._delivery_observers: list[Callable[[int, int], None]] = []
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
            is_connected=self._is_connection_connected,
            is_closed=self._is_connection_closed,
            logger=logger,
            on_stopped=on_stopped,
            on_handler_error=self._on_handler_error,
            is_draining=is_draining,
        )

    @property
    def runner(self) -> PullRunner:
        return self._runner

    @property
    def hold_tracker(self) -> DeadLetterHoldTracker:
        return self._hold_tracker

    @property
    def in_flight_count(self) -> int:
        """Number of pulled deliveries currently executing inside ``_handle_message`` (C02)."""

        return self._in_flight_count

    @property
    def last_completed_stream_seq(self) -> int:
        """Highest JetStream stream sequence whose handler finished on this receiver (C02)."""

        return self._last_completed_stream_seq

    def add_delivery_observer(self, observer: Callable[[int, int], None]) -> None:
        """Register a lightweight callback invoked with ``(in_flight_count, last_completed_stream_seq)``."""

        if observer not in self._delivery_observers:
            self._delivery_observers.append(observer)

    def remove_delivery_observer(self, observer: Callable[[int, int], None]) -> None:
        """Remove a previously registered delivery observer."""

        with contextlib.suppress(ValueError):
            self._delivery_observers.remove(observer)

    def _notify_delivery_observers(self) -> None:
        for observer in tuple(self._delivery_observers):
            with contextlib.suppress(Exception):
                observer(self._in_flight_count, self._last_completed_stream_seq)

    async def consumer_watermark(self) -> tuple[int, int, int]:
        """Query ``(num_pending, num_ack_pending, delivered_stream_seq)`` from JetStream without pulling (C02)."""

        info = await self._js.consumer_info(self.spec.stream, self.spec.consumer)
        num_pending = max(0, int(getattr(info, "num_pending", 0) or 0))
        num_ack_pending = max(0, int(getattr(info, "num_ack_pending", 0) or 0))
        delivered = getattr(info, "delivered", None)
        delivered_stream_seq = max(0, int(getattr(delivered, "stream_seq", 0) or 0))
        return num_pending, num_ack_pending, delivered_stream_seq

    async def last_subject_stream_seq(self) -> Optional[int]:
        """Return the highest JetStream stream sequence queued on this consumer's filter subject, or ``0`` if empty.

        Returns ``None`` when the JetStream client does not support ``get_last_msg`` or the consumer
        filters multiple subjects, letting callers fall back to ``consumer_watermark`` (C38).
        """

        get_last_msg = getattr(self._js, "get_last_msg", None)
        if not callable(get_last_msg):
            return None
        info = await self._js.consumer_info(self.spec.stream, self.spec.consumer)
        cfg = getattr(info, "config", None)
        filter_subject = getattr(cfg, "filter_subject", None) if cfg is not None else None
        if not isinstance(filter_subject, str) or not filter_subject.strip():
            filter_subjects = getattr(cfg, "filter_subjects", None) if cfg is not None else None
            if isinstance(filter_subjects, (list, tuple)) and len(filter_subjects) == 1:
                candidate = filter_subjects[0]
                if isinstance(candidate, str) and candidate.strip():
                    filter_subject = candidate.strip()
        if not isinstance(filter_subject, str) or not filter_subject.strip():
            return None
        try:
            raw_msg = await get_last_msg(self.spec.stream, subject=filter_subject.strip())
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", None)
            err_name = type(exc).__name__.lower()
            err_text = str(exc).lower()
            if code == 404 or "notfound" in err_name or "no message found" in err_text:
                return 0
            return None
        seq = getattr(raw_msg, "seq", None)
        if isinstance(seq, int) and seq >= 0:
            return seq
        return None

    def _is_stopping_or_closing(self) -> bool:
        return self._stop.is_set() or bool(self._is_closing())

    def _is_connection_closed(self) -> bool:
        nc = getattr(self._live, "nc", None)
        if nc is None:
            return False
        return bool(getattr(nc, "is_closed", False))

    def _is_connection_connected(self) -> bool:
        nc = getattr(self._live, "nc", None)
        if nc is None:
            return True
        if bool(getattr(nc, "is_closed", False)):
            return False
        return bool(getattr(nc, "is_connected", True))

    def _own_revocations_current(self) -> bool:
        """Whether this host holds a current revocations record for its own installation (F9 / FA-3)."""

        trust_store = getattr(getattr(self._live, "trust", None), "store", None)
        checker = getattr(trust_store, "revocations_current", None)
        if not callable(checker):
            return True
        return bool(checker(self._receiver.installation, self._live.clock()))

    def _schedule_trust_refresh(self) -> None:
        """Trigger at most one throttled background trust refresh when own revocations are stale (F9)."""

        refresh = self._refresh_trust_fn
        if refresh is None:
            return
        now_m = time.monotonic()
        if self._refresh_task is not None and not self._refresh_task.done():
            return
        if now_m - self._last_refresh_trigger < self._pause_on_revocations_seconds:
            return
        self._last_refresh_trigger = now_m
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _run_refresh() -> None:
            try:
                outcome = refresh()
                if inspect.isawaitable(outcome):
                    await outcome
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.debug(
                    "Background trust refresh triggered by durable receiver failed; upkeep will retry. "
                    "event=protocol1_durable_receiver_trust_refresh_failed consumer=%s",
                    self.spec.consumer,
                    exc_info=True,
                )

        self._refresh_task = loop.create_task(
            _run_refresh(),
            name=f"p1-trust-refresh:{self.spec.consumer}",
        )

    async def _is_ready(self) -> bool:
        if time.monotonic() < self._pause_until:
            return False
        if not self._own_revocations_current():
            self._schedule_trust_refresh()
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
        if self._on_started is not None:
            self._on_started(self.spec.name)

    def mark_stopping(self) -> None:
        """Mark the receiver and its pull runner as deliberately stopping before awaiting teardown."""

        self._stop.set()
        self._runner.mark_stopping()

    async def stop(self, *, drain_holds: bool = True, join_timeout_seconds: float = 3.0) -> None:
        """Stop pulling, join any in-flight handler, and optionally wait for DLQ holds to settle."""

        self.mark_stopping()
        if self._refresh_task is not None and not self._refresh_task.done():
            self._refresh_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._refresh_task
        self._refresh_task = None
        try:
            await self._runner.unsubscribe(join_timeout_seconds=join_timeout_seconds)
            if drain_holds:
                await self._hold_tracker.drain()
        finally:
            self._verified_in_flight.clear()

    async def run_until_empty(
        self,
        stop: asyncio.Event,
        *,
        poll_interval: float = 0.25,
        quiescence_seconds: float = 0.0,
    ) -> None:
        """Run as an ordinary pull receiver until the consumer has nothing pending or unacked (C30, F16).

        Delegates to ``PullRunner.run_until_empty`` so all JetStream bind/fetch/info calls stay
        inside ``custom_transport.nats_pull`` (ADR-019), and stays active while any DLQ hold is
        in flight or until ``quiescence_seconds`` of continuous emptiness passes.
        """

        self._stop.clear()
        try:
            await self._runner.run_until_empty(
                stop,
                poll_interval=poll_interval,
                extra_busy=lambda: self._hold_tracker.active_count > 0,
                quiescence_seconds=quiescence_seconds,
            )
        finally:
            self._stop.set()
            if self._refresh_task is not None and not self._refresh_task.done():
                self._refresh_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._refresh_task
            self._refresh_task = None
            await self._hold_tracker.drain()
            self._verified_in_flight.clear()

    async def _ack_committed_message(
        self,
        message: Any,
        *,
        kind: str,
        message_id: str,
        context: str,
        run_before_send: bool = True,
    ) -> None:
        """Acknowledge an already-committed message without escalating post-commit transport errors to DLQ (F26)."""

        try:
            if run_before_send:
                await before_send()
            await message.ack()
        except asyncio.CancelledError:
            raise
        except Exception:
            self._logger.warning(
                "Could not acknowledge already-committed protocol 1 durable frame; "
                "JetStream redelivery will acknowledge via the replay ledger without dead-lettering. "
                "event=protocol1_durable_receiver_post_commit_ack_failed consumer=%s kind=%s "
                "message_id=%s context=%s",
                self.spec.consumer,
                kind,
                message_id,
                context,
                exc_info=True,
            )

    async def _handle_message(self, message: Any) -> None:
        msg_key = id(message)
        self._verified_in_flight.pop(msg_key, None)
        self._in_flight_count += 1
        self._notify_delivery_observers()
        stream_seq = 0
        with contextlib.suppress(Exception):
            meta = getattr(message, "metadata", None)
            seq_obj = getattr(meta, "sequence", None)
            raw_seq = getattr(seq_obj, "stream", None)
            if isinstance(raw_seq, int) and raw_seq > 0:
                stream_seq = raw_seq
        pause_before = self._pause_until
        try:
            await self._handle_message_body(message, msg_key=msg_key)
        finally:
            self._in_flight_count = max(0, self._in_flight_count - 1)
            # C38: Advance last_completed_stream_seq after every completed handler attempt
            # (ack, duplicate, refusal, or DeferDelivery) except when paused for stale own revocations.
            paused_for_revocations = self._pause_until > pause_before and self._pause_until > time.monotonic()
            if not paused_for_revocations and stream_seq > self._last_completed_stream_seq:
                self._last_completed_stream_seq = stream_seq
            self._notify_delivery_observers()

    async def _handle_message_body(self, message: Any, *, msg_key: int) -> None:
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
            await self._ack_committed_message(
                message,
                kind=verified.frame.kind,
                message_id=verified.frame.message_id,
                context="duplicate_fast_path",
                run_before_send=False,
            )
            return

        admission = ReplayAdmission.from_verified(self._receiver_scope, verified, now=now)
        delivery = DurableDelivery(
            verified=verified,
            admission=admission,
            message=message,
            stored_at=stored_at,
            arrived_on=raw_subject,
        )
        if len(self._verified_in_flight) >= _MAX_VERIFIED_IN_FLIGHT:
            self._verified_in_flight.pop(next(iter(self._verified_in_flight)))
        self._verified_in_flight[msg_key] = verified
        try:
            await self._dispatch_with_wpi(delivery)
        except Exception:
            # Keep verified in _verified_in_flight until PullRunner._deliver invokes _on_handler_error,
            # which pops it and checks whether the replay ledger already committed (F26 / C75).
            raise
        except BaseException:
            # Non-Exception BaseExceptions (e.g. CancelledError) bypass PullRunner._on_handler_error.
            self._verified_in_flight.pop(msg_key, None)
            raise
        else:
            self._verified_in_flight.pop(msg_key, None)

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
            # Contract README ("Revocations"): stop pulling queued work until own-installation
            # revocations are current, leaving what was already pulled unacknowledged (no nak
            # loop burning max_deliveries; F9 / FA-3).
            self._pause_until = time.monotonic() + self._pause_on_revocations_seconds
            self._schedule_trust_refresh()
            self._logger.warning(
                "Pausing durable receiver until own-installation revocations are current; leaving pulled message unacknowledged without set-aside. "
                "event=protocol1_durable_receiver_paused_revocations consumer=%s code=%s pause_seconds=%.1f",
                self.spec.consumer,
                refused.code,
                self._pause_on_revocations_seconds,
            )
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
            except DeferDelivery as deferred:
                await self._handle_deferred_delivery(delivery, deferred)
                return
            except FrameRefused as refused:
                await self._handle_frame_refused(
                    delivery.message,
                    raw_bytes=bytes(delivery.message.data),
                    refused=refused,
                )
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
            await self._ack_committed_message(
                delivery.message,
                kind=delivery.verified.frame.kind,
                message_id=delivery.verified.frame.message_id,
                context="transactional_duplicate",
                run_before_send=False,
            )
            return
        await self._ack_committed_message(
            delivery.message,
            kind=delivery.verified.frame.kind,
            message_id=delivery.verified.frame.message_id,
            context="admitted",
            run_before_send=True,
        )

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
        if self._outbox is not None:
            audience = _delivery_refused_audience(
                verified,
                receiver=self._receiver,
                reply_edge=refused.reply_edge,
            )
            body = _delivery_refused_body(verified, refused)
            agent = self._signer_agent_id
            # For an agent-sent top-level task.request that passed decode and was refused
            # at admission with edge_not_allowed (notify_team_services=True, e.g. a
            # redispatch whose signed context failed after upgrade), also notify
            # team_services so open custody closes and an edge requester receives the
            # failed task.result. Pre-decode TaskRequestBindingError frames (crafted
            # agent-sent person_request frames) leave notify_team_services=False so they
            # are reported only back to their sender.
            raw_body = verified.raw.get("body")
            work = raw_body.get("work") if isinstance(raw_body, dict) else None
            is_top_level_task_request = (
                refused.notify_team_services
                and verified.frame.kind == "task.request"
                and refused.reason == "edge_not_allowed"
                and bool(refused.task_id)
                and audience.get("target") != "team_services"
                and isinstance(work, dict)
                and not work.get("parent_task_id")
            )
            if is_top_level_task_request and self._replay_lookup(delivery.admission.replay_key) is None:
                await self._outbox.enqueue_and_publish(
                    kind="delivery.refused",
                    team=self._receiver.team,
                    body=body,
                    audience={
                        "installation": verified.frame.issuer.installation,
                        "team": self._receiver.team,
                        "target": "team_services",
                        "id": self._receiver.team,
                    },
                    agent=agent,
                )
            refusal_status, _ = await self._outbox.enqueue_and_publish_with_replay_ledger(
                replay_ledger=self._replay_ledger,
                replay_admission=delivery.admission,
                kind="delivery.refused",
                team=self._receiver.team,
                body=body,
                audience=audience,
                agent=agent,
                replay_lookup=self._replay_lookup,
            )
        else:
            refusal_status = self._replay_ledger.record_standalone(delivery.admission)
        if refusal_status is ReplayStatus.CONFLICT:
            conflict = FrameRefused("replayed", "replay digest conflict on delivery refusal", at="/message_id")
            await self._handle_frame_refused(
                delivery.message,
                raw_bytes=bytes(delivery.message.data),
                refused=conflict,
            )
            return
        await self._ack_committed_message(
            delivery.message,
            kind=verified.frame.kind,
            message_id=verified.frame.message_id,
            context="delivery_refused",
            run_before_send=True,
        )

    async def _handle_deferred_delivery(
        self,
        delivery: DurableDelivery,
        deferred: DeferDelivery,
    ) -> None:
        """Short-delay NAK for expected ordering races without unhandled-exception noise (C06)."""

        delivered = delivery_count(delivery.message)
        if (
            self.spec.max_deliver > 0
            and delivered is not None
            and delivered >= self.spec.max_deliver
        ):
            self._logger.warning(
                "Deferred protocol 1 durable delivery reached max_deliver; setting aside as delivery_limit. "
                "event=protocol1_durable_receiver_defer_exhausted consumer=%s kind=%s message_id=%s "
                "delivered=%s max_deliver=%s reason=%s",
                self.spec.consumer,
                delivery.verified.frame.kind,
                delivery.verified.frame.message_id,
                delivered,
                self.spec.max_deliver,
                deferred.reason or "-",
            )
            self._hold_tracker.hold(
                delivery.message,
                reason="delivery_limit",
                team=self._receiver.team,
                stop=self._stop,
                ack_wait_seconds=self.spec.ack_wait_seconds,
            )
            return
        delay_seconds = deferred.delay_for_delivery(delivered)
        self._logger.info(
            "Deferred protocol 1 durable delivery for short retry. "
            "event=protocol1_durable_receiver_deferred consumer=%s kind=%s message_id=%s "
            "delivered=%s delay_seconds=%.3f reason=%s",
            self.spec.consumer,
            delivery.verified.frame.kind,
            delivery.verified.frame.message_id,
            delivered if delivered is not None else "-",
            delay_seconds,
            deferred.reason or "-",
        )
        if self._is_connection_connected() and not getattr(delivery.message, "is_acked", False):
            with contextlib.suppress(Exception):
                await delivery.message.nak(delay=delay_seconds)

    async def _on_handler_error(self, message: Any, exc: Exception) -> str:
        """Protocol 1 handler-error containment for ``PullRunner`` (delayed nak, DLQ hold on last delivery)."""

        _ = exc
        verified = self._verified_in_flight.pop(id(message), None)
        if getattr(message, "is_acked", False):
            return ALREADY_SETTLED
        # Defense-in-depth (F26 / FA-7 / C75): if the frame's digest is already committed in the
        # replay ledger, never dead-letter a succeeded message as handler_failed.
        if verified is not None:
            try:
                if self._replay_lookup(verified.replay_key) == verified.frame_digest:
                    self._logger.warning(
                        "Post-commit error occurred after replay ledger already recorded frame; "
                        "skipping dead-letter hold and attempting ack. "
                        "event=protocol1_durable_receiver_post_commit_error consumer=%s kind=%s message_id=%s",
                        self.spec.consumer,
                        verified.frame.kind,
                        verified.frame.message_id,
                    )
                    if self._is_connection_connected():
                        with contextlib.suppress(Exception):
                            await message.ack()
                    return ALREADY_SETTLED
            except Exception:  # noqa: BLE001 - fall through to standard handler-error containment
                pass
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
        if self._is_connection_connected():
            with contextlib.suppress(Exception):
                await message.nak(delay=UNHANDLED_RETURN_DELAY_SECONDS)
        return RETURNED


__all__ = [
    "DEFAULT_REVOCATIONS_PAUSE_SECONDS",
    "DeferDelivery",
    "DeliveryRefusalReason",
    "DeliveryRefused",
    "DurableConsumerSpec",
    "DurableDelivery",
    "DurableHandler",
    "Protocol1DurableReceiver",
]
