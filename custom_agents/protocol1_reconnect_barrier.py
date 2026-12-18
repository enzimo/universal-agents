"""Reconnect control-queue ordering barrier for Protocol 1 agents (A4, C02, C08).

Guarantees that after a disconnect/reconnect (or startup recovery), an agent's
existing continuous ``control~<agent>`` ``Protocol1DurableReceiver`` finishes
processing every queued control message (``custody.moved``, ``task.stop``,
``task.steer``, ``access.decision``, ``ledger.fact``) through the reconnect
watermark AND drains all in-flight control handlers BEFORE:

1. ``BeforeModelCallEvent`` (order ``-175.0``, ahead of ``WorkerSteeringHoldPlugin``
   at ``-150.0``) lets a running turn make its next model call; and
2. ``Protocol1AgentWorkBridge._check_inbox_ready()`` / ``_check_pool_ready()``
   admits any new queued work from ``inbox~<agent>`` or ``pool~<team>~<type>``.

Design invariants (C02):
- Never opens a second pull consumer or second fetcher on ``control~<agent>``;
  observes the single existing continuous ``Protocol1DurableReceiver`` via its
  watermark (``consumer_watermark``) and ``in_flight_count`` /
  ``last_completed_stream_seq`` delivery observers.
- On timeout while control is still draining or unreachable, logs a structured
  warning (``event=protocol1_reconnect_control_barrier_timeout``) and KEEPS
  ``is_blocking_admissions == True`` so inbox/pool work is never admitted out of order.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import threading
import time
import weakref
from typing import Any, Awaitable, Callable, Optional

from strands.hooks import BeforeModelCallEvent, HookProvider, HookRegistry

_LOGGER = logging.getLogger(__name__)

# Runs immediately before WorkerSteeringHoldPlugin (-150.0) so steering/stop/custody.moved
# frames queued while cut off are already applied before steering holds evaluate.
RECONNECT_BARRIER_HOOK_ORDER = -175.0
DEFAULT_RECONNECT_BARRIER_TIMEOUT_SECONDS = 15.0
DEFAULT_RECONNECT_POLL_INTERVAL_SECONDS = 0.05


class ReconnectControlBarrier:
    """Per-agent watermark + in-flight barrier tracking the existing ``control~<agent>`` receiver (C02)."""

    def __init__(
        self,
        *,
        agent_id: str,
        timeout_seconds: float = DEFAULT_RECONNECT_BARRIER_TIMEOUT_SECONDS,
        poll_interval_seconds: float = DEFAULT_RECONNECT_POLL_INTERVAL_SECONDS,
        monotonic_fn: Callable[[], float] = time.monotonic,
        watermark_fn: Optional[Callable[[], Awaitable[tuple[int, int, int]]]] = None,
        run_on_js_loop: Optional[Callable[[Awaitable[Any]], Awaitable[Any]]] = None,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self.agent_id = str(agent_id or "").strip() or "agent"
        self._timeout_seconds = max(0.05, float(timeout_seconds))
        self._poll_interval_seconds = max(0.005, float(poll_interval_seconds))
        self._monotonic = monotonic_fn
        self._watermark_fn = watermark_fn
        self._run_on_js_loop = run_on_js_loop
        self._logger = logger

        self._lock = threading.Lock()
        self._control_rx: Any = None
        self._armed: bool = False
        self._arm_reason: str = ""
        self._armed_at: Optional[float] = None
        self._arm_generation: int = 0
        self._timed_out_generation: Optional[int] = None
        self._saw_disconnect: bool = False
        self._last_connected: Optional[bool] = None
        self._target_stream_seq: int = 0
        self._target_captured: bool = False
        self._waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self._drain_watcher_task: Optional[asyncio.Task[None]] = None

    def set_js_loop_runner(
        self,
        run_on_js_loop: Optional[Callable[[Awaitable[Any]], Awaitable[Any]]],
    ) -> None:
        """Bind the async marshaler onto the host JetStream event loop (for cross-loop agent turns)."""

        with self._lock:
            self._run_on_js_loop = run_on_js_loop

    @property
    def is_armed(self) -> bool:
        return self._armed

    @property
    def is_blocking_admissions(self) -> bool:
        """Synchronous gate for ``_check_inbox_ready`` and ``_check_pool_ready`` (C02)."""

        if not self._armed:
            return False
        return True

    @property
    def control_in_flight(self) -> int:
        if self._control_rx is None:
            return 0
        return max(0, int(getattr(self._control_rx, "in_flight_count", 0) or 0))

    @property
    def last_completed_stream_seq(self) -> int:
        if self._control_rx is None:
            return 0
        return max(0, int(getattr(self._control_rx, "last_completed_stream_seq", 0) or 0))

    def attach_control_receiver(self, control_rx: Any) -> None:
        """Observe the existing continuous ``control~<agent>`` receiver without creating a second fetcher."""

        if self._control_rx is control_rx:
            return
        if self._control_rx is not None and hasattr(self._control_rx, "remove_delivery_observer"):
            self._control_rx.remove_delivery_observer(self._on_control_delivery_progress)
        self._control_rx = control_rx
        if control_rx is not None and hasattr(control_rx, "add_delivery_observer"):
            control_rx.add_delivery_observer(self._on_control_delivery_progress)

    def _notify_waiters(self) -> None:
        """Wake every registered waiter on its own event loop safely across threads."""

        with self._lock:
            waiters = tuple(self._waiters)
        if not waiters:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        for loop, ev in waiters:
            if loop is running:
                ev.set()
            elif not loop.is_closed():
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(ev.set)

    def _on_control_delivery_progress(self, in_flight: int, completed_seq: int) -> None:
        # C38: If the captured arm-time target has now been handled at least once and no
        # control handler is in flight, release immediately so inbox admissions unblock
        # even when no model turn is actively waiting (or a deferred frame keeps ack_pending > 0).
        should_release = False
        with self._lock:
            if (
                self._armed
                and self._target_captured
                and in_flight == 0
                and (self._target_stream_seq == 0 or completed_seq >= self._target_stream_seq)
            ):
                should_release = True
        if should_release:
            self.release(reason="target_handled_once")
        self._notify_waiters()

    def note_disconnected(self) -> None:
        """Record that the host disconnected so the next reconnect arms the barrier."""

        with self._lock:
            self._saw_disconnect = True
            self._last_connected = False

    def observe_connection_state(self, is_connected: bool) -> bool:
        """Track connection transitions; returns True when a disconnect->reconnect armed the barrier."""

        connected = bool(is_connected)
        should_arm = False
        with self._lock:
            if not connected:
                self._saw_disconnect = True
                self._last_connected = False
                return False
            if self._saw_disconnect or self._last_connected is False:
                self._saw_disconnect = False
                self._last_connected = True
                should_arm = True
            else:
                self._last_connected = True
        if should_arm:
            self.arm_on_reconnect(reason="connection_restored")
            return True
        return False

    def arm_on_reconnect(self, *, reason: str = "reconnected", start_watcher: bool = True) -> None:
        """Arm the barrier so inbox/pool admissions and model calls wait for ``control~<agent>``."""

        with self._lock:
            self._arm_generation += 1
            generation = self._arm_generation
            self._armed = True
            self._arm_reason = str(reason or "reconnected").strip() or "reconnected"
            self._armed_at = self._monotonic()
            self._timed_out_generation = None
            self._saw_disconnect = False
            self._last_connected = True
            self._target_captured = False
            self._target_stream_seq = 0
            arm_reason = self._arm_reason
            has_source = self._control_rx is not None or self._watermark_fn is not None
        self._logger.info(
            "Armed reconnect control-queue barrier; holding inbox/pool admissions and model calls "
            "until control~<agent> catches up. event=protocol1_reconnect_control_barrier_armed "
            "agent_id=%s reason=%s generation=%d",
            self.agent_id,
            arm_reason,
            generation,
        )
        if start_watcher and has_source:
            self._ensure_drain_watcher(generation)

    def _ensure_drain_watcher(self, generation: int) -> None:
        """Start a lightweight background watcher so idle agents release the barrier once control drains."""

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        with self._lock:
            existing = self._drain_watcher_task
        if existing is not None and not existing.done():
            existing_loop = existing.get_loop()
            if existing_loop is loop:
                existing.cancel()
            elif not existing_loop.is_closed():
                with contextlib.suppress(RuntimeError):
                    existing_loop.call_soon_threadsafe(existing.cancel)

        async def _watch() -> None:
            try:
                caught_up = await self.wait_until_control_caught_up()
                soft_interval = min(0.5, max(0.05, self._poll_interval_seconds * 4.0))
                while not caught_up and self._armed and self._arm_generation == generation:
                    await asyncio.sleep(soft_interval)
                    with contextlib.suppress(Exception):
                        caught_up = await self.check_caught_up_once()
            except asyncio.CancelledError:
                return

        task = loop.create_task(
            _watch(),
            name=f"reconnect_barrier_{self.agent_id}_{generation}",
        )
        with self._lock:
            self._drain_watcher_task = task

    def release(self, *, reason: str = "caught_up") -> None:
        """Release the barrier once ``control~<agent>`` has caught up through its arm-time backlog."""

        with self._lock:
            if not self._armed:
                return
            self._armed = False
            self._timed_out_generation = None
            self._target_captured = False
            self._target_stream_seq = 0
        self._notify_waiters()
        self._logger.info(
            "Released reconnect control-queue barrier after control~<agent> caught up. "
            "event=protocol1_reconnect_control_barrier_released agent_id=%s reason=%s",
            self.agent_id,
            reason,
        )

    async def _query_watermark(self) -> Optional[tuple[int, int, int]]:
        with self._lock:
            watermark_fn = self._watermark_fn
            control_rx = self._control_rx
            run_on_js_loop = self._run_on_js_loop
        if watermark_fn is not None:
            res = watermark_fn()
            if inspect.isawaitable(res):
                if run_on_js_loop is not None:
                    return await run_on_js_loop(res)  # type: ignore[no-any-return]
                return await res
            return res
        if control_rx is not None and hasattr(control_rx, "consumer_watermark"):
            coro = control_rx.consumer_watermark()
            if run_on_js_loop is not None:
                return await run_on_js_loop(coro)  # type: ignore[no-any-return]
            return await coro  # type: ignore[no-any-return]
        return None

    async def check_caught_up_once(self) -> bool:
        """Evaluate once whether everything queued on ``control~<agent>`` at arm time has been handled once (C38, C40).

        Uses only ``CONSUMER.INFO`` (``consumer_watermark``) — never ``STREAM.MSG.GET`` which agent
        hosts do not hold on partition streams (C40): waits until ``num_pending == 0``, captures the
        delivered ``stream_seq`` as the target, then releases once ``in_flight_count == 0`` and the
        target has completed at least one handler attempt (including ``DeferDelivery``), so a deferred
        control frame leaving ``num_ack_pending > 0`` never deadlocks with the inbox gate.
        """

        with self._lock:
            if not self._armed:
                return True
            generation = self._arm_generation
            has_source = self._control_rx is not None or self._watermark_fn is not None
            target_captured = self._target_captured
            target_stream_seq = self._target_stream_seq
        if not has_source:
            # No control receiver is wired in this standalone runtime; release cleanly.
            self.release(reason="no_control_receiver")
            return True

        watermark: Optional[tuple[int, int, int]] = None
        if not target_captured:
            watermark = await self._query_watermark()
            if watermark is None:
                if self.control_in_flight == 0:
                    self.release(reason="in_flight_drained")
                    return True
                return False
            num_pending, _num_ack_pending, delivered_stream_seq = watermark
            if int(num_pending) > 0:
                # Backlog queued at arm time has not yet been delivered to the receiver.
                return False
            captured_seq = max(0, int(delivered_stream_seq))
            with self._lock:
                if not self._armed:
                    return True
                if self._arm_generation != generation:
                    return False
                if not self._target_captured:
                    self._target_stream_seq = captured_seq
                    self._target_captured = True
                target_stream_seq = self._target_stream_seq

        in_flight = self.control_in_flight
        if in_flight > 0:
            return False

        completed_seq = self.last_completed_stream_seq
        if target_stream_seq == 0 or completed_seq >= target_stream_seq:
            self.release(reason="target_handled_once")
            return True

        # Handle fresh-process restarts where the arm-time target was already acked before this
        # receiver instance started (last_completed_stream_seq == 0, nothing pending or ack-pending).
        if watermark is None:
            watermark = await self._query_watermark()
        if watermark is not None:
            num_pending, num_ack_pending, delivered_stream_seq = watermark
            if (
                int(num_pending) == 0
                and int(num_ack_pending) == 0
                and int(delivered_stream_seq) >= target_stream_seq
            ):
                self.release(reason="watermark_already_acked")
                return True
        return False

    async def wait_until_control_caught_up(
        self,
        *,
        timeout_seconds: Optional[float] = None,
    ) -> bool:
        """Wait for the continuous ``control~<agent>`` receiver to handle its arm-time backlog once.

        Returns True when caught up (barrier released). On timeout, logs a structured warning once
        for this arm generation, keeps ``is_blocking_admissions == True`` until control catches up,
        and lets later ``before_model_call`` checks return without waiting another full timeout (C38).
        """

        with self._lock:
            if not self._armed:
                return True
            generation = self._arm_generation
            already_timed_out = self._timed_out_generation == generation
        if already_timed_out:
            # C38: Already timed out once for this arming; do one fast non-blocking check so
            # model calls do not stall another 15 s while still releasing immediately if caught up.
            with contextlib.suppress(Exception):
                if await self.check_caught_up_once():
                    return True
            return False

        limit = self._timeout_seconds if timeout_seconds is None else max(0.01, float(timeout_seconds))
        deadline = self._monotonic() + limit
        waiter_loop = asyncio.get_running_loop()
        waiter_event = asyncio.Event()
        waiter_entry = (waiter_loop, waiter_event)
        with self._lock:
            self._waiters.add(waiter_entry)

        last_watermark: Optional[tuple[int, int, int]] = None
        last_error: Optional[str] = None
        try:
            while True:
                with self._lock:
                    if not self._armed or self._arm_generation != generation:
                        return not self._armed
                waiter_event.clear()
                try:
                    if await self.check_caught_up_once():
                        return True
                    last_error = None
                except Exception as exc:  # noqa: BLE001
                    last_error = str(exc)

                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    with self._lock:
                        should_log = self._timed_out_generation != generation
                        self._timed_out_generation = generation
                        arm_reason = self._arm_reason or "-"
                        target_seq = self._target_stream_seq
                    if should_log:
                        with contextlib.suppress(Exception):
                            last_watermark = await self._query_watermark()
                        self._logger.warning(
                            "Timed out waiting for control~<agent> reconnect barrier; keeping inbox/pool "
                            "admissions blocked until control catches up. "
                            "event=protocol1_reconnect_control_barrier_timeout agent_id=%s reason=%s "
                            "generation=%d timeout_seconds=%.2f target_seq=%d in_flight=%d completed_seq=%d "
                            "watermark=%s error=%s",
                            self.agent_id,
                            arm_reason,
                            generation,
                            limit,
                            target_seq,
                            self.control_in_flight,
                            self.last_completed_stream_seq,
                            last_watermark,
                            last_error or "-",
                        )
                    return False

                wait_slice = min(self._poll_interval_seconds, remaining)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(waiter_event.wait(), timeout=wait_slice)
        finally:
            with self._lock:
                self._waiters.discard(waiter_entry)


_BARRIERS: "weakref.WeakKeyDictionary[Any, ReconnectControlBarrier]" = weakref.WeakKeyDictionary()
_FALLBACK_BARRIERS: dict[int, ReconnectControlBarrier] = {}


def get_reconnect_barrier(agent: Any, *, create: bool = True) -> Optional[ReconnectControlBarrier]:
    """Return the per-agent ``ReconnectControlBarrier`` (creating lazily when ``create=True``)."""

    if agent is None:
        return None
    protocol1 = getattr(agent, "protocol1", None)
    direct = getattr(protocol1, "reconnect_barrier", None) if protocol1 is not None else None
    if isinstance(direct, ReconnectControlBarrier):
        return direct
    try:
        existing = _BARRIERS.get(agent)
    except TypeError:
        existing = _FALLBACK_BARRIERS.get(id(agent))
    if existing is not None or not create:
        return existing
    agent_id = str(getattr(agent, "id", None) or getattr(agent, "agent_id", None) or "agent")
    barrier = ReconnectControlBarrier(agent_id=agent_id)
    try:
        _BARRIERS[agent] = barrier
    except TypeError:
        _FALLBACK_BARRIERS[id(agent)] = barrier
    return barrier


def attach_reconnect_barrier(agent: Any, barrier: ReconnectControlBarrier) -> None:
    """Explicitly bind ``barrier`` to ``agent``."""

    try:
        _BARRIERS[agent] = barrier
    except TypeError:
        _FALLBACK_BARRIERS[id(agent)] = barrier
    protocol1 = getattr(agent, "protocol1", None)
    if protocol1 is not None:
        with contextlib.suppress(Exception):
            protocol1.reconnect_barrier = barrier


def _read_agent_host_connected(agent: Any) -> Optional[bool]:
    host = agent.protocol1.agent_host
    if host is None:
        return None
    raw = getattr(host, "is_connected", None)
    return raw if isinstance(raw, bool) else None


class ReconnectControlBarrierPlugin(HookProvider):
    """Strands hook blocking ``BeforeModelCallEvent`` until ``control~<agent>`` catches up after reconnect (C02)."""

    def __init__(self, agent: Any) -> None:
        self._agent = agent

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        _ = kwargs
        registry.add_callback(
            BeforeModelCallEvent,
            self.before_model_call,
            order=RECONNECT_BARRIER_HOOK_ORDER,
        )

    async def before_model_call(self, event: BeforeModelCallEvent) -> None:
        _ = event
        barrier = get_reconnect_barrier(self._agent, create=False)
        if barrier is None:
            return
        host_connected = _read_agent_host_connected(self._agent)
        if host_connected is not None:
            barrier.observe_connection_state(host_connected)
        if barrier.is_blocking_admissions:
            await barrier.wait_until_control_caught_up()


__all__ = [
    "DEFAULT_RECONNECT_BARRIER_TIMEOUT_SECONDS",
    "DEFAULT_RECONNECT_POLL_INTERVAL_SECONDS",
    "RECONNECT_BARRIER_HOOK_ORDER",
    "ReconnectControlBarrier",
    "ReconnectControlBarrierPlugin",
    "attach_reconnect_barrier",
    "get_reconnect_barrier",
]
