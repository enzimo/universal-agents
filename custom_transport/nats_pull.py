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

Every durable pull consumer is owned by ``InstallationAuthority``; receivers
bind to existing consumers via ``pull_subscribe_bind`` and never create or
replace consumers themselves.

One message must never stop a receiver. The loop awaits each message's handling
before it asks for the next one, so an error that escaped the handling used to
end the loop. ``PullRunner`` therefore contains every handling error through
``on_handler_error`` (or ``return_or_end`` as a safe default), so the receiver
keeps asking for messages.

A loop that ends anyway (a defect in the loop itself or permanent connection
closure) is reported, not restarted: ``on_stopped`` records it, the agent or
gateway shows it on administrators' Status page, and the log names it.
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
from custom_transport.send_barrier import before_send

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

    if exc.__class__.__name__ == "ConnectionClosedError":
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
    except (AttributeError, TypeError, ValueError):
        # Core NATS messages and test doubles carry no JetStream metadata.
        return None


async def _nak_if_connected(
    message: Any, *, is_disconnected: Optional[Callable[[], bool]]
) -> None:
    if is_disconnected is None or not is_disconnected():
        with contextlib.suppress(Exception):
            await message.nak(delay=UNHANDLED_RETURN_DELAY_SECONDS)


async def return_or_end(
    message: Any,
    *,
    max_deliver: int,
    is_disconnected: Optional[Callable[[], bool]] = None,
) -> str:
    """Give back a message that could not be handled, or end it on its last delivery.

    Returns ``RETURNED`` (back to the queue after ``UNHANDLED_RETURN_DELAY_SECONDS``),
    ``ENDED`` (its last allowed delivery: JetStream stops delivering it) or
    ``ALREADY_SETTLED`` (the handler had acknowledged, returned or ended it).
    """

    if getattr(message, "is_acked", False):
        return ALREADY_SETTLED
    delivered = delivery_count(message)
    is_last = max_deliver > 0 and delivered is not None and delivered >= max_deliver
    if not is_last:
        await _nak_if_connected(message, is_disconnected=is_disconnected)
        return RETURNED
    if is_disconnected is not None and is_disconnected():
        # When disconnected, skip buffering +TERM into nats-py's pending queue.
        return RETURNED
    try:
        # What the failed handler recorded is on the disk before the message ends.
        await before_send()
    except Exception:
        # Keep the message in its stream rather than end it when disk flush failed.
        await _nak_if_connected(message, is_disconnected=is_disconnected)
        return RETURNED
    with contextlib.suppress(Exception):
        await message.term()
    return ENDED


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
        on_stopped: Optional[Callable[[str, Optional[BaseException]], None]] = None,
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
        # True while a message is being handled; unsubscribe joins the in-flight handler.
        self._handling = False
        # Recorded when the loop stops on ConnectionClosedError so _loop_done
        # reports the stopped receiver without emitting a duplicate warning.
        self._connection_closed_error: Optional[BaseException] = None
        # Told when the loop ends without being asked to (subscription name, error).
        self._on_stopped = on_stopped
        # Optional protocol-specific handler-error containment (replaces default return_or_end).
        self._on_handler_error = on_handler_error
        # When the last request ended (monotonic clock).
        self._last_request_ended_at: Optional[float] = None

    @property
    def durable_name(self) -> str:
        return str(self._config.durable_name)

    async def _drain_state(self, *, stop: Optional[asyncio.Event] = None) -> str:
        if self._stopping or self._is_closing() or (stop is not None and stop.is_set()):
            return "stopping"
        if self._handling:
            return "busy"
        try:
            return await consumer_drain_state(
                self._js,
                stream_name=self._stream_name,
                durable_name=self.durable_name,
            )
        except Exception:
            if self._stopping or self._is_closing() or (stop is not None and stop.is_set()):
                return "stopping"
            self._logger.warning(
                "Could not inspect consumer state while waiting for drain to empty; keeping receiver active. "
                "event=nats_pull_consumer_info_failed subscription=%s stream_name=%s consumer_name=%s",
                self.name,
                self._stream_name,
                self.durable_name,
                exc_info=True,
            )
            return "busy"

    async def _await_drain_state(self, stop: asyncio.Event) -> str:
        """Inspect consumer state while interrupting immediately if ``stop`` is set."""

        if stop.is_set() or self._stopping or self._is_closing():
            return "stopping"
        drain_task = asyncio.create_task(self._drain_state(stop=stop))
        stop_task = asyncio.create_task(stop.wait())
        try:
            done, pending = await asyncio.wait(
                {drain_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if stop.is_set() or self._stopping or self._is_closing() or drain_task not in done:
                return "stopping"
            return drain_task.result()
        finally:
            if not drain_task.done():
                drain_task.cancel()
            if not stop_task.done():
                stop_task.cancel()
            await asyncio.gather(drain_task, stop_task, return_exceptions=True)

    async def is_empty(self) -> bool:
        """Whether this runner is idle and its JetStream consumer has zero pending/ack-pending messages."""

        return await self._drain_state() in {"empty", "missing"}

    async def run_until_empty(
        self,
        stop: asyncio.Event,
        *,
        poll_interval: float = NOT_READY_POLL_SECONDS,
        extra_busy: Optional[Callable[[], bool]] = None,
        quiescence_seconds: float = 0.0,
    ) -> bool:
        """Run as an ordinary pull receiver until the consumer has nothing pending or unacked (C30, F16).

        Respects ``ready`` (capacity gate) and keeps running across retries, delayed ``nak``s,
        and late arrivals until either the consumer no longer exists (``NotFoundError``),
        ``stop`` is set, or ``consumer_info`` reports ``num_pending == 0`` and
        ``num_ack_pending == 0`` continuously for at least ``quiescence_seconds``.

        Returns ``True`` when the consumer genuinely drained to empty/missing, or ``False``
        when stopped/closed early before finishing.
        """

        from nats.js.errors import NotFoundError

        if stop.is_set() or self._is_closing():
            return False

        try:
            await self.start()
        except NotFoundError:
            return True

        interval = max(0.01, float(poll_interval))
        grace = max(0.0, float(quiescence_seconds))
        empty_since: Optional[float] = None
        drained = False
        try:
            while not stop.is_set() and not self._stopping and not self._is_closing():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=interval)
                    break
                except asyncio.TimeoutError:
                    pass
                if stop.is_set() or self._stopping or self._is_closing():
                    break
                if self._task is None or self._task.done():
                    break
                if extra_busy is not None and extra_busy():
                    empty_since = None
                    continue
                state = await self._await_drain_state(stop)
                if state == "stopping":
                    break
                if state == "missing":
                    drained = True
                    break
                if state != "empty":
                    empty_since = None
                    continue
                if grace <= 0.0:
                    drained = True
                    break
                now_m = time.monotonic()
                if empty_since is None:
                    empty_since = now_m
                elif now_m - empty_since >= grace:
                    drained = True
                    break
        finally:
            await self.unsubscribe()
        return drained

    async def start(self) -> None:
        """Bind to the authority-owned durable pull consumer and start asking."""

        self._stopping = False
        self._connection_closed_error = None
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
        except Exception as exc:
            logging.getLogger(__name__).debug("is_closed callback raised: %s", exc)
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

    def _is_draining_now(self) -> bool:
        if self._is_draining is None:
            return False
        try:
            return bool(self._is_draining())
        except Exception:
            self._logger.exception(
                "Could not tell whether receiver is draining; pausing pulls. "
                "event=nats_pull_draining_check_failed subscription=%s",
                self.name,
            )
            return True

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
            if self._is_draining_now() or not await self._may_ask():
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

        if self._stopping or self._is_closing() or self._is_draining_now():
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
                try:
                    outcome = await self._on_handler_error(message, exc)
                except Exception as handler_err:
                    if _is_connection_closed(handler_err):
                        self._stop_on_connection_closed(handler_err)
                        return
                    self._logger.error(
                        "Delivery error handler failed; falling back to default return_or_end. "
                        "event=nats_delivery_error_handler_failed subscription=%s "
                        "consumer_name=%s error_type=%s",
                        self.name,
                        self.durable_name,
                        type(handler_err).__name__,
                        exc_info=handler_err,
                    )
                    outcome = await return_or_end(
                        message,
                        max_deliver=self._max_deliver,
                        is_disconnected=lambda: not self._is_connected(),
                    )
            else:
                outcome = await return_or_end(
                    message,
                    max_deliver=self._max_deliver,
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
        if subscription is None:
            return
        pending = int(getattr(subscription, "pending_msgs", 0) or 0)
        if pending <= 0:
            return
        with contextlib.suppress(Exception):
            for _ in range(min(pending, 64)):
                before = int(getattr(subscription, "pending_msgs", 0) or 0)
                if before <= 0:
                    break
                fetched = await subscription.fetch(1, timeout=0.05)
                if not fetched:
                    break
                for message in fetched:
                    await self._nak(message)
                after = int(getattr(subscription, "pending_msgs", 0) or 0)
                if after >= before:
                    break

    def _seconds_since_last_request(self) -> Optional[float]:
        if self._last_request_ended_at is None:
            return None
        return time.monotonic() - self._last_request_ended_at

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
        self._logger.warning(
            "Asking NATS for the next message failed; retrying. event=nats_pull_fetch_failed "
            "subscription=%s consumer_name=%s error_type=%s retry_in_seconds=%s "
            "rebinding=%s seconds_since_last_request=%s error=%s",
            self.name,
            self.durable_name,
            name,
            delay,
            consumer_gone,
            None if quiet is None else round(quiet, 1),
            exc,
        )
        await asyncio.sleep(delay)
        if not consumer_gone or self._stopping or self._is_closing() or not self._is_connected():
            return False
        # Rebind to the authority-owned pull consumer; stored messages remain.
        try:
            old = self._subscription
            self._subscription = await self._js.pull_subscribe_bind(
                durable=self.durable_name, stream=self._stream_name
            )
            if old is not None:
                with contextlib.suppress(Exception):
                    await old.unsubscribe()
            self._logger.info(
                "Rebound to authority-owned NATS consumer after fetch error. "
                "event=nats_pull_consumer_rebound subscription=%s consumer_name=%s",
                self.name,
                self.durable_name,
            )
        except Exception as recreate_exc:
            if _is_connection_closed(recreate_exc):
                self._stop_on_connection_closed(recreate_exc)
                return True
            self._logger.exception(
                "Could not rebind NATS consumer; retrying. "
                "event=nats_pull_consumer_recreate_failed subscription=%s consumer_name=%s",
                self.name,
                self.durable_name,
            )
        return False

    async def _nak(self, message: Any) -> None:
        with contextlib.suppress(Exception):
            await message.nak()

    def mark_stopping(self) -> None:
        """Mark the runner as deliberately stopping so loop teardown never reports a stopped receiver."""

        self._stopping = True

    async def _cancel_task(
        self,
        task: asyncio.Task[Any],
        *,
        wait_timeout: Optional[float] = None,
    ) -> Optional[asyncio.CancelledError]:
        if task.done():
            return None
        current = asyncio.current_task()
        cancelling_before = current.cancelling() if current is not None else 0
        task.cancel()
        try:
            if wait_timeout is None:
                await task
            else:
                await asyncio.wait_for(asyncio.shield(task), timeout=wait_timeout)
        except asyncio.CancelledError as exc:
            if current is not None and current.cancelling() > cancelling_before:
                return exc
        except (asyncio.TimeoutError, Exception) as exc:
            self._logger.debug("Ignoring pull-loop cancellation error for subscription=%s: %s", self.name, exc)
        return None

    async def unsubscribe(self, *, join_timeout_seconds: float = 3.0) -> None:
        """Stop asking for messages and join any in-flight delivery callback before unsubscribing.

        Because ``Protocol1DurableReceiver.stop()`` owns joining in-flight handlers before
        clearing replay state or closing the NATS connection, when ``_handling`` is True this
        waits up to ``join_timeout_seconds`` for the current callback to finish committing and
        acknowledging before cancelling the task. Default ``3.0s`` stays inside
        ``detach_agent()``'s ``5.0s`` shutdown budget; if externally cancelled while waiting,
        the pull task is still cancelled and the subscription unsubscribed before re-raising.
        """

        self._stopping = True
        task = self._task
        cancelled_exc: Optional[asyncio.CancelledError] = None
        if task is not None and not task.done():
            if self._handling and join_timeout_seconds > 0:
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=join_timeout_seconds)
                except asyncio.CancelledError as exc:
                    cancelled_exc = exc
                    await self._cancel_task(task, wait_timeout=0.25)
                except (asyncio.TimeoutError, Exception):
                    cancelled_exc = await self._cancel_task(task)
            else:
                cancelled_exc = await self._cancel_task(task)
        subscription = self._subscription
        if subscription is not None:
            if self._is_connected() and not self._is_closed():
                await self._return_buffered_messages()
            with contextlib.suppress(Exception):
                await subscription.unsubscribe()
            self._subscription = None
        if cancelled_exc is not None:
            raise cancelled_exc

    @property
    def task(self) -> Optional[asyncio.Task[Any]]:
        return self._task
