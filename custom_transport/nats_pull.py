"""Pull delivery for every durable JetStream consumer (ADR-019).

Why pull: with push delivery NATS chooses a receiver for each message whether or
not it can act on it. Shared worker queues used push consumers with a deliver
group, so a busy worker received tasks, stored them in its private inbox and
acknowledged them, while other workers sat idle (reproduced 2026-10-04). Here a
receiver asks for its next message only when it can act on it:

- ``FetchPolicy.CONTINUOUS`` (one owner's mailbox) keeps a request open while
  ``ready()`` allows it, so the owner stops asking, and the broker keeps the
  messages, while its local admission is full.
- ``FetchPolicy.WHEN_READY`` (a shared worker queue) asks for one message only
  while ``ready()`` says the worker can start it at once. A message that
  arrives after the worker became busy goes straight back to the queue
  (``nak``), so another worker takes it.

``ensure_pull_consumer`` creates or updates the durable consumer. A consumer left
by a release that used push delivery cannot be changed into a pull consumer in
place, and a work-queue stream refuses two consumers with the same filter, so it
is deleted first (logged). Stored messages stay in the stream and the new
consumer delivers them.

One message must never stop a receiver. The loop awaits each message's handling
before it asks for the next one, so an error that escaped the handling used to
end the loop: the receiver never asked again, and on a shared worker queue the
redelivered message stopped every worker in turn (a message of a type another
release added or removed is enough). ``PullRunner`` therefore contains every
handling error, and ``return_or_end`` gives the message back with a delay, so a
receiver that can handle it (another worker, another release) may take it, until
its last allowed delivery ends it. Before ending it, the receiver copies it to the
dead-letter stream (``set_aside``, kept three days, ``nats_topology``), and the
team lead tells administrators (``custom_agents.dead_letter_watch``).

A loop that ends anyway (it no longer can on one message; this would be a defect
in the loop itself) is reported, not restarted: ``on_stopped`` records it, the
agent shows it on administrators' Status page, and the log names it.
Restarting silently would hide the defect.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
from typing import Any, Awaitable, Callable, Optional

from custom_transport.base import FetchPolicy
from custom_transport.dead_letters import REASON_HANDLER_FAILED
from custom_transport.send_barrier import before_send

# The metadata schema of consumers this release creates.
CONSUMER_METADATA_SCHEMA = "consumer-lifecycle-v2"
# The schema of consumers the push-delivery releases created (until 2026-10-05):
# push consumers with the same ownership metadata, names and subjects.
PUSH_CONSUMER_METADATA_SCHEMA = "consumer-lifecycle-v1"

# Worker queues are acknowledged at admission, seconds after a worker takes a
# task, so a worker that dies before admitting it returns the task to the queue
# within a minute. Fixed: it follows from acknowledging at admission.
POOL_ACK_WAIT_SECONDS = 60.0
# A worker that became busy while its request was open returns the task it was
# handed (nak), and each return counts as a delivery, so worker queues allow
# more deliveries than mailboxes before a message is given up.
POOL_MAX_DELIVER = 20

# A mailbox keeps one request open this long; a request that expires is renewed.
MAILBOX_FETCH_SECONDS = 10.0
# A worker queue request is short, so a worker that became busy for another
# reason (a scheduled run, a resumed task) seldom receives a task it must return.
POOL_FETCH_SECONDS = 5.0
# How often a receiver that may not ask checks again.
NOT_READY_POLL_SECONDS = 0.25
_ERROR_BACKOFF_SECONDS = (1.0, 2.0, 5.0, 10.0)
# A message this receiver could not handle goes back to its queue after this
# delay, so it does not return at once to the receiver that just failed it and
# another receiver (another worker, or one of another release) may take it.
UNHANDLED_RETURN_DELAY_SECONDS = 10.0

# What ``return_or_end`` did with a message.
RETURNED = "returned"
ENDED = "ended"
ALREADY_SETTLED = "already_settled"


def _is_connection_closed(exc: BaseException) -> bool:
    """Whether ``exc`` indicates the NATS client closed for good."""

    if exc.__class__.__name__ in {"ConnectionClosedError", "TransportClosedBeforeSendError"}:
        return True
    try:
        from nats.errors import ConnectionClosedError
    except ImportError:  # pragma: no cover
        return False
    return isinstance(exc, ConnectionClosedError)


def delivery_count(message: Any) -> Optional[int]:
    """How many times JetStream has delivered this message, or None if unknown."""

    try:
        return int(message.metadata.num_delivered)
    except Exception:
        # Core NATS messages and test doubles carry no JetStream metadata.
        return None


async def return_or_end(
    message: Any,
    *,
    max_deliver: int,
    set_aside: Optional[Callable[[], Awaitable[bool]]] = None,
    is_disconnected: Optional[Callable[[], bool]] = None,
) -> str:
    """Give back a message that could not be handled, or end it on its last delivery.

    Returns ``RETURNED`` (back to the queue after ``UNHANDLED_RETURN_DELAY_SECONDS``),
    ``ENDED`` (its last allowed delivery: JetStream stops delivering it, after
    ``set_aside`` copied it to the dead-letter stream) or ``ALREADY_SETTLED``
    (the handler had acknowledged, returned or ended it). The caller logs what
    happened with the message's identity; ``set_aside`` logs the copy.
    """

    if getattr(message, "is_acked", False):
        return ALREADY_SETTLED
    delivered = delivery_count(message)
    if max_deliver > 0 and delivered is not None and delivered >= max_deliver:
        stored = True
        if set_aside is not None:
            # A failed copy is logged by set_aside; the message still ends when
            # connected, as JetStream would stop delivering it anyway. When
            # disconnected, skip buffering +TERM into nats-py's pending queue.
            try:
                stored = bool(await set_aside())
            except Exception:
                stored = False
        if not stored and is_disconnected is not None and is_disconnected():
            return RETURNED
        try:
            # What the failed handler recorded is on the disk before the message ends.
            await before_send()
        except Exception:
            # It is not: keep the message in its stream rather than end it
            # (JetStream delivers it no more after its last attempt either way).
            if is_disconnected is None or not is_disconnected():
                with contextlib.suppress(Exception):
                    await message.nak(delay=UNHANDLED_RETURN_DELAY_SECONDS)
            return RETURNED
        with contextlib.suppress(Exception):
            await message.term()
        return ENDED
    if is_disconnected is None or not is_disconnected():
        with contextlib.suppress(Exception):
            await message.nak(delay=UNHANDLED_RETURN_DELAY_SECONDS)
    return RETURNED


def is_push_consumer(consumer_config: Any) -> bool:
    """Whether a stored consumer is push-style (it has a deliver subject)."""

    return bool(getattr(consumer_config, "deliver_subject", None))


def consumer_needs_replacement(consumer_config: Any) -> str | None:
    """Why an existing consumer must be deleted before this release uses it, or None."""

    if is_push_consumer(consumer_config):
        return "push_consumer"
    metadata = dict(getattr(consumer_config, "metadata", None) or {})
    if metadata.get("ua.managed") == "true" and metadata.get("ua.schema") != CONSUMER_METADATA_SCHEMA:
        return "old_consumer_schema"
    return None


async def ensure_pull_consumer(
    jetstream: Any,
    *,
    stream_name: str,
    config: Any,
    logger: logging.Logger,
) -> None:
    """Create or update one durable pull consumer, replacing an old push consumer."""

    from nats.js.errors import NotFoundError

    durable = str(config.durable_name)
    try:
        info = await jetstream.consumer_info(stream_name, durable)
    except NotFoundError:
        info = None
    if info is not None:
        reason = consumer_needs_replacement(info.config)
        if reason is not None:
            logger.warning(
                "Replacing a NATS consumer left by an older release; its stored "
                "messages stay in the stream. event=nats_consumer_replaced "
                "stream_name=%s consumer_name=%s reason=%s num_pending=%s num_ack_pending=%s",
                stream_name,
                durable,
                reason,
                getattr(info, "num_pending", None),
                getattr(info, "num_ack_pending", None),
            )
            with contextlib.suppress(NotFoundError):
                await jetstream.delete_consumer(stream_name, durable)
    # Create, or update the editable fields (acknowledgement wait, delivery
    # limit, metadata) of an existing pull consumer in place.
    await jetstream.add_consumer(stream_name, config=config)


async def consumer_drain_state(
    jetstream: Any,
    *,
    stream_name: str,
    durable_name: str,
) -> str:
    """Inspect ``durable_name`` on ``stream_name``: ``'missing'``, ``'empty'``, or ``'busy'``."""

    from nats.js.errors import NotFoundError

    try:
        info = await jetstream.consumer_info(stream_name, durable_name)
    except NotFoundError:
        return "missing"
    pending = int(getattr(info, "num_pending", 0) or 0)
    ack_pending = int(getattr(info, "num_ack_pending", 0) or 0)
    return "empty" if (pending == 0 and ack_pending == 0) else "busy"


async def consumer_is_empty(
    jetstream: Any,
    *,
    stream_name: str,
    durable_name: str,
) -> bool:
    """Whether ``durable_name`` on ``stream_name`` has nothing pending and nothing awaiting ack.

    Returns ``True`` when the consumer no longer exists (``NotFoundError``).
    """

    return await consumer_drain_state(jetstream, stream_name=stream_name, durable_name=durable_name) != "busy"


class PullRunner:
    """One durable pull subscription and the loop that asks for its messages."""

    def __init__(
        self,
        *,
        name: str,
        jetstream: Any,
        stream_name: str,
        consumer_config: Any,
        policy: FetchPolicy,
        ready: Optional[Callable[[], Any]],
        callback: Callable[[Any], Awaitable[None]],
        is_closing: Callable[[], bool],
        logger: logging.Logger,
        is_connected: Optional[Callable[[], bool]] = None,
        is_closed: Optional[Callable[[], bool]] = None,
        set_aside: Optional[Callable[[Any, str, str], Awaitable[bool]]] = None,
        on_stopped: Optional[Callable[[str, Optional[BaseException]], None]] = None,
        bind_only: bool = False,
        on_handler_error: Optional[Callable[[Any, Exception], Awaitable[str]]] = None,
        is_draining: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.name = name
        self._js = jetstream
        self._stream_name = stream_name
        self._config = consumer_config
        self._policy = policy
        self._ready = ready
        self._callback = callback
        self._is_closing = is_closing
        self._is_draining = is_draining
        self._is_connected_fn = is_connected
        self._is_closed_fn = is_closed
        self._logger = logger
        self._subscription: Any = None
        self._task: Optional[asyncio.Task[Any]] = None
        self._stopping = False
        # True while a message is being handled; unsubscribe leaves that to finish.
        self._handling = False
        # Recorded when the loop stops on ConnectionClosedError so _loop_done
        # reports the stopped receiver without emitting a duplicate warning.
        self._connection_closed_error: Optional[BaseException] = None
        # Copies a message to the dead-letter stream before it is ended
        # (message, reason, error summary -> stored).
        self._set_aside = set_aside
        # Told when the loop ends without being asked to (subscription name, error).
        self._on_stopped = on_stopped
        # When True, binds an authority-owned consumer via pull_subscribe_bind without
        # ever calling ensure_pull_consumer / add_consumer (protocol 1 durable queues).
        self._bind_only = bool(bind_only)
        # Optional protocol-specific handler-error containment (replaces default return_or_end).
        self._on_handler_error = on_handler_error
        # When the last request ended (monotonic clock). How long the receiver
        # then asked for nothing tells whether NATS removed a process-owned
        # consumer for inactivity (_recover_from_fetch_error).
        self._last_request_ended_at: Optional[float] = None

    @property
    def durable_name(self) -> str:
        return str(self._config.durable_name)

    async def _drain_state(self) -> str:
        if self._handling:
            return "busy"
        try:
            return await consumer_drain_state(
                self._js,
                stream_name=self._stream_name,
                durable_name=self.durable_name,
            )
        except Exception:
            self._logger.warning(
                "Could not inspect consumer state while waiting for drain to empty; keeping receiver active. "
                "event=nats_pull_consumer_info_failed subscription=%s stream_name=%s consumer_name=%s",
                self.name,
                self._stream_name,
                self.durable_name,
                exc_info=True,
            )
            return "busy"

    async def is_empty(self) -> bool:
        """Whether this runner is idle and its JetStream consumer has zero pending/ack-pending messages."""

        return await self._drain_state() != "busy"

    async def run_until_empty(
        self,
        stop: asyncio.Event,
        *,
        poll_interval: float = NOT_READY_POLL_SECONDS,
        extra_busy: Optional[Callable[[], bool]] = None,
        quiescence_seconds: float = 0.0,
    ) -> None:
        """Run as an ordinary pull receiver until the consumer has nothing pending or unacked (C30, F16).

        Respects ``ready`` (capacity gate) and keeps running across retries, delayed ``nak``s,
        and late arrivals until either the consumer no longer exists (``NotFoundError``),
        ``stop`` is set, or ``consumer_info`` reports ``num_pending == 0`` and
        ``num_ack_pending == 0`` continuously for at least ``quiescence_seconds``.
        """

        from nats.js.errors import NotFoundError

        try:
            await self.start()
        except NotFoundError:
            return

        interval = max(0.01, float(poll_interval))
        grace = max(0.0, float(quiescence_seconds))
        empty_since: Optional[float] = None
        try:
            while not stop.is_set() and not self._is_closing():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=interval)
                    break
                except asyncio.TimeoutError:
                    pass
                if self._is_closing():
                    break
                if self._task is None or self._task.done():
                    break
                if extra_busy is not None and extra_busy():
                    empty_since = None
                    continue
                state = await self._drain_state()
                if state == "missing":
                    break
                if state != "empty":
                    empty_since = None
                    continue
                if grace <= 0.0:
                    break
                now_m = time.monotonic()
                if empty_since is None:
                    empty_since = now_m
                elif now_m - empty_since >= grace:
                    break
        finally:
            await self.unsubscribe()

    async def start(self) -> None:
        """Make sure the consumer exists (unless ``bind_only``), bind to it and start asking."""

        self._stopping = False
        self._connection_closed_error = None
        if not self._bind_only:
            await ensure_pull_consumer(
                self._js, stream_name=self._stream_name, config=self._config, logger=self._logger
            )
        self._subscription = await self._js.pull_subscribe_bind(
            durable=self.durable_name, stream=self._stream_name
        )
        if self._stopping:
            with contextlib.suppress(Exception):
                await self._subscription.unsubscribe()
            self._subscription = None
            return
        # NATS counts a new consumer as idle from its creation, so a receiver
        # that may not ask from the start (a full inbox) is quiet from now.
        self._last_request_ended_at = time.monotonic()
        self._task = asyncio.create_task(self._run(), name=f"nats-pull:{self.name}")
        self._task.add_done_callback(self._loop_done)

    def _loop_done(self, task: "asyncio.Task[Any]") -> None:
        """Report a loop that ended without being asked to stop."""

        if self._stopping or self._is_closing():
            return
        if self._connection_closed_error is not None:
            # Already logged once when the connection closed; record the stopped
            # receiver without emitting a duplicate loop-stopped warning.
            self._notify_stopped(self._connection_closed_error)
            return
        error: Optional[BaseException] = None if task.cancelled() else task.exception()
        if error is not None:
            self._logger.error(
                "A receiver stopped asking for messages; it is not restarted. "
                "event=nats_pull_loop_stopped subscription=%s consumer_name=%s error_type=%s",
                self.name,
                self.durable_name,
                type(error).__name__,
                exc_info=error,
            )
        else:
            self._logger.warning(
                "A receiver stopped asking for messages without being asked to; it is not restarted. "
                "event=nats_pull_loop_stopped subscription=%s consumer_name=%s cancelled=%s",
                self.name,
                self.durable_name,
                task.cancelled(),
            )
        self._notify_stopped(error)

    def _notify_stopped(self, error: Optional[BaseException]) -> None:
        if self._on_stopped is None:
            return
        try:
            self._on_stopped(self.name, error)
        except Exception:
            self._logger.exception(
                "Could not record a stopped receiver. event=nats_pull_stop_record_failed subscription=%s",
                self.name,
            )

    def _stop_on_connection_closed(self, exc: BaseException) -> None:
        if self._stopping or self._is_closing():
            return
        self._connection_closed_error = exc
        self._logger.error(
            "The NATS connection closed for good, so this receiver stopped asking for messages. "
            "event=nats_pull_connection_closed subscription=%s consumer_name=%s error=%s",
            self.name,
            self.durable_name,
            exc,
        )

    def _is_closed(self) -> bool:
        if self._is_closed_fn is None:
            return False
        try:
            return bool(self._is_closed_fn())
        except Exception:
            return False

    def _is_connected(self) -> bool:
        if self._is_connected_fn is None:
            return True
        try:
            return bool(self._is_connected_fn())
        except Exception:
            self._logger.exception(
                "Could not tell whether NATS is connected; pausing pulls. "
                "event=nats_pull_connected_check_failed subscription=%s",
                self.name,
            )
            return False

    async def _may_ask(self) -> bool:
        if self._ready is None:
            return True
        try:
            result = self._ready()
            if inspect.isawaitable(result):
                result = await result
            return bool(result)
        except Exception:
            self._logger.exception(
                "Could not tell whether a subscription may ask for work; not asking. "
                "event=nats_pull_ready_check_failed subscription=%s",
                self.name,
            )
            return False

    def _fetch_seconds(self) -> float:
        return POOL_FETCH_SECONDS if self._policy == FetchPolicy.WHEN_READY else MAILBOX_FETCH_SECONDS

    async def _run(self) -> None:
        failures = 0
        while not self._stopping and not self._is_closing():
            if self._is_closed():
                from nats.errors import ConnectionClosedError

                self._stop_on_connection_closed(ConnectionClosedError())
                return
            if not self._is_connected():
                # Avoid issuing pull requests while disconnected: nats-py would
                # buffer every request and burst them all at once on reconnect.
                await asyncio.sleep(NOT_READY_POLL_SECONDS)
                continue
            if not await self._may_ask():
                await self._return_buffered_messages()
                await asyncio.sleep(NOT_READY_POLL_SECONDS)
                continue
            quiet = self._seconds_since_last_request()
            try:
                messages = await self._subscription.fetch(1, timeout=self._fetch_seconds())
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                # nats.errors.TimeoutError subclasses TimeoutError: nothing arrived.
                failures = 0
                continue
            except Exception as exc:
                if _is_connection_closed(exc):
                    self._stop_on_connection_closed(exc)
                    return
                failures += 1
                if await self._recover_from_fetch_error(exc, failures, quiet):
                    return
                continue
            finally:
                self._last_request_ended_at = time.monotonic()
            failures = 0
            for message in messages:
                await self._deliver(message)
                if self._connection_closed_error is not None:
                    return

    async def _deliver(self, message: Any) -> None:
        """Hand one fetched message to the callback, or give it back to the queue."""

        if self._stopping or self._is_closing() or (self._is_draining is not None and self._is_draining()):
            await self._nak(message)
            return
        if self._policy == FetchPolicy.WHEN_READY and not await self._may_ask():
            # Another worker may take this task while this one is busy.
            self._logger.debug(
                "Returned a message to its queue because this worker is busy. "
                "event=nats_pull_returned_to_queue subscription=%s",
                self.name,
            )
            await self._nak(message)
            return
        self._handling = True
        try:
            await self._callback(message)
        except Exception as exc:
            if _is_connection_closed(exc):
                self._stop_on_connection_closed(exc)
                return
            # The handling failed outside its own error handling. Keep asking for
            # messages; give this one back (or end it on its last delivery).
            if self._on_handler_error is not None:
                outcome = await self._on_handler_error(message, exc)
            else:
                set_aside = self._set_aside
                error_type = type(exc).__name__
                outcome = await return_or_end(
                    message,
                    max_deliver=self._max_deliver,
                    set_aside=(
                        (lambda: set_aside(message, REASON_HANDLER_FAILED, error_type))
                        if set_aside is not None
                        else None
                    ),
                    is_disconnected=lambda: not self._is_connected(),
                )
            self._logger.error(
                "A received message could not be handled; this receiver keeps "
                "asking for messages. event=nats_delivery_handler_failed "
                "subscription=%s consumer_name=%s delivery=%s max_deliver=%s "
                "outcome=%s error_type=%s",
                self.name,
                self.durable_name,
                delivery_count(message),
                self._max_deliver,
                outcome,
                type(exc).__name__,
                exc_info=exc,
            )
        finally:
            self._handling = False

    @property
    def _max_deliver(self) -> int:
        return int(getattr(self._config, "max_deliver", 0) or 0)

    async def _return_buffered_messages(self) -> None:
        """Give back messages that arrived after a request expired on this side.

        The server may deliver a message just after the client stopped waiting;
        it then sits in the client buffer. A receiver that may not ask now must
        not hold it until the acknowledgement wait runs out.
        """

        subscription = self._subscription
        if subscription is None or not getattr(subscription, "pending_msgs", 0):
            return
        with contextlib.suppress(Exception):
            for message in await subscription.fetch(1, timeout=0.05):
                await self._nak(message)

    def _seconds_since_last_request(self) -> Optional[float]:
        if self._last_request_ended_at is None:
            return None
        return time.monotonic() - self._last_request_ended_at

    def _expired_while_quiet(self, consumer_gone: bool, quiet: Optional[float]) -> bool:
        """Whether NATS removed this process-owned consumer because it asked for nothing for its limit.

        A process-owned consumer carries ``inactive_threshold``
        (``transport.process_consumer_inactive_threshold_seconds``). NATS removes
        it once its receiver asks for nothing that long, for example a mailbox
        whose deferred inbox stays full; that is expected and loses nothing. A
        consumer that vanished while its receiver was asking, or a lasting one,
        was removed by something else (an operator, a script, lost NATS state).
        """

        threshold = getattr(self._config, "inactive_threshold", None)
        return bool(consumer_gone and threshold and quiet is not None and quiet >= float(threshold))

    async def _recover_from_fetch_error(
        self, exc: Exception, failures: int, quiet: Optional[float] = None
    ) -> bool:
        delay = _ERROR_BACKOFF_SECONDS[min(failures, len(_ERROR_BACKOFF_SECONDS)) - 1]
        if self._stopping or self._is_closing():
            return False
        if _is_connection_closed(exc):
            self._stop_on_connection_closed(exc)
            return True
        name = type(exc).__name__
        consumer_gone = name in {"NotFoundError", "ServiceUnavailableError", "NoRespondersError"}
        expected = self._expired_while_quiet(consumer_gone, quiet)
        (self._logger.info if expected else self._logger.warning)(
            "Asking NATS for the next message failed; retrying. event=nats_pull_fetch_failed "
            "subscription=%s consumer_name=%s error_type=%s retry_in_seconds=%s "
            "rebinding=%s expected=%s seconds_since_last_request=%s error=%s",
            self.name,
            self.durable_name,
            name,
            delay,
            consumer_gone,
            str(expected).lower(),
            None if quiet is None else round(quiet, 1),
            exc,
        )
        await asyncio.sleep(delay)
        if not consumer_gone or self._stopping or self._is_closing() or not self._is_connected():
            return False
        # Rebind (and recreate only when this process owns the consumer); stored messages remain.
        try:
            if not self._bind_only:
                await ensure_pull_consumer(
                    self._js, stream_name=self._stream_name, config=self._config, logger=self._logger
                )
            old = self._subscription
            self._subscription = await self._js.pull_subscribe_bind(
                durable=self.durable_name, stream=self._stream_name
            )
            if old is not None:
                with contextlib.suppress(Exception):
                    await old.unsubscribe()
            if self._bind_only:
                self._logger.info(
                    "Rebound to authority-owned NATS consumer after fetch error. "
                    "event=nats_pull_consumer_rebound subscription=%s consumer_name=%s",
                    self.name,
                    self.durable_name,
                )
            elif expected:
                self._logger.info(
                    "Recreated this process's NATS consumer, which NATS removed after it asked for nothing "
                    "for its inactivity limit; expected while a receiver is full or idle, and its messages "
                    "stayed in the stream. event=nats_pull_consumer_recreated subscription=%s consumer_name=%s "
                    "expected=true inactive_threshold_seconds=%s seconds_since_last_request=%s",
                    self.name,
                    self.durable_name,
                    getattr(self._config, "inactive_threshold", None),
                    None if quiet is None else round(quiet, 1),
                )
            else:
                self._logger.warning(
                    "Recreated a NATS consumer that was removed while this receiver was asking for messages, "
                    "or that is lasting; its messages stayed in the stream. event=nats_pull_consumer_recreated "
                    "subscription=%s consumer_name=%s expected=false seconds_since_last_request=%s",
                    self.name,
                    self.durable_name,
                    None if quiet is None else round(quiet, 1),
                )
        except Exception as recreate_exc:
            if _is_connection_closed(recreate_exc):
                self._stop_on_connection_closed(recreate_exc)
                return True
            self._logger.exception(
                "Could not recreate a NATS consumer; retrying. "
                "event=nats_pull_consumer_recreate_failed subscription=%s consumer_name=%s",
                self.name,
                self.durable_name,
            )
        return False

    async def _nak(self, message: Any) -> None:
        with contextlib.suppress(Exception):
            await message.nak()

    async def unsubscribe(self) -> None:
        """Stop asking for messages; a message being handled is left to finish.

        Adapter close cancels a running delivery callback separately, so this
        returns without waiting for one.
        """

        self._stopping = True
        task = self._task
        if task is not None and not task.done() and not self._handling:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        subscription = self._subscription
        if subscription is not None:
            with contextlib.suppress(Exception):
                await subscription.unsubscribe()

    @property
    def task(self) -> Optional[asyncio.Task[Any]]:
        return self._task
