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
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self.agent_id = str(agent_id or "").strip() or "agent"
        self._timeout_seconds = max(0.05, float(timeout_seconds))
        self._poll_interval_seconds = max(0.005, float(poll_interval_seconds))
        self._monotonic = monotonic_fn
        self._watermark_fn = watermark_fn
        self._logger = logger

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
        self._progress_event: Optional[asyncio.Event] = None
        self._progress_loop: Optional[asyncio.AbstractEventLoop] = None
        self._drain_watcher_task: Optional[asyncio.Task[None]] = None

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

    def _on_control_delivery_progress(self, in_flight: int, completed_seq: int) -> None:
        # C38: If the captured arm-time target has now been handled at least once and no
        # control handler is in flight, release immediately so inbox admissions unblock
        # even when no model turn is actively waiting (or a deferred frame keeps ack_pending > 0).
        if (
            self._armed
            and self._target_captured
            and in_flight == 0
            and (self._target_stream_seq == 0 or completed_seq >= self._target_stream_seq)
        ):
            self.release(reason="target_handled_once")
        ev = self._progress_event
        loop = self._progress_loop
        if ev is None:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if loop is None or running is loop:
            ev.set()
        elif not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(ev.set)

    def note_disconnected(self) -> None:
        """Record that the host disconnected so the next reconnect arms the barrier."""

        self._saw_disconnect = True
        self._last_connected = False

    def observe_connection_state(self, is_connected: bool) -> bool:
        """Track connection transitions; returns True when a disconnect->reconnect armed the barrier."""

        connected = bool(is_connected)
        if not connected:
            self._saw_disconnect = True
            self._last_connected = False
            return False
        if self._saw_disconnect or self._last_connected is False:
            self._saw_disconnect = False
            self._last_connected = True
            self.arm_on_reconnect(reason="connection_restored")
            return True
        self._last_connected = True
        return False

    def arm_on_reconnect(self, *, reason: str = "reconnected", start_watcher: bool = True) -> None:
        """Arm the barrier so inbox/pool admissions and model calls wait for ``control~<agent>``."""

        self._arm_generation += 1
        self._armed = True
        self._arm_reason = str(reason or "reconnected").strip() or "reconnected"
        self._armed_at = self._monotonic()
        self._timed_out_generation = None
        self._target_captured = False
        self._target_stream_seq = 0
        self._logger.info(
            "Armed reconnect control-queue barrier; holding inbox/pool admissions and model calls "
            "until control~<agent> catches up. event=protocol1_reconnect_control_barrier_armed "
            "agent_id=%s reason=%s generation=%d",
            self.agent_id,
            self._arm_reason,
            self._arm_generation,
        )
        if start_watcher and (self._control_rx is not None or self._watermark_fn is not None):
            self._ensure_drain_watcher(self._arm_generation)

    def _ensure_drain_watcher(self, generation: int) -> None:
        """Start a lightweight background watcher so idle agents release the barrier once control drains."""

        existing = self._drain_watcher_task
        if existing is not None and not existing.done():
            existing.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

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

        self._drain_watcher_task = loop.create_task(
            _watch(),
            name=f"reconnect_barrier_{self.agent_id}_{generation}",
        )

    def release(self, *, reason: str = "caught_up") -> None:
        """Release the barrier once ``control~<agent>`` has caught up through its arm-time backlog."""

        if not self._armed:
            return
        self._armed = False
        self._timed_out_generation = None
        self._target_captured = False
        self._target_stream_seq = 0
        ev = self._progress_event
        if ev is not None:
            ev.set()
        self._logger.info(
            "Released reconnect control-queue barrier after control~<agent> caught up. "
            "event=protocol1_reconnect_control_barrier_released agent_id=%s reason=%s",
            self.agent_id,
            reason,
        )

    async def _query_subject_last_seq(self) -> Optional[int]:
        if self._watermark_fn is not None or self._control_rx is None:
            return None
        fn = getattr(self._control_rx, "last_subject_stream_seq", None)
        if not callable(fn):
            return None
        res = fn()
        val = await res if inspect.isawaitable(res) else res
        return int(val) if isinstance(val, int) and not isinstance(val, bool) else None

    async def _query_watermark(self) -> Optional[tuple[int, int, int]]:
        if self._watermark_fn is not None:
            res = self._watermark_fn()
            return await res if inspect.isawaitable(res) else res
        if self._control_rx is not None and hasattr(self._control_rx, "consumer_watermark"):
            return await self._control_rx.consumer_watermark()  # type: ignore[no-any-return]
        return None

    async def check_caught_up_once(self) -> bool:
        """Evaluate once whether everything queued on ``control~<agent>`` at arm time has been handled once (C38).

        Releases once the arm-time target sequence has completed at least one handler attempt
        (including ``DeferDelivery``) and ``in_flight_count == 0``, so a deferred control frame
        (which leaves ``num_ack_pending > 0``) never deadlocks with the inbox gate.
        """

        if not self._armed:
            return True
        if self._control_rx is None and self._watermark_fn is None:
            # No control receiver is wired in this standalone runtime; release cleanly.
            self.release(reason="no_control_receiver")
            return True

        watermark: Optional[tuple[int, int, int]] = None
        if not self._target_captured:
            subject_last_seq = await self._query_subject_last_seq()
            if subject_last_seq is not None:
                self._target_stream_seq = max(0, int(subject_last_seq))
                self._target_captured = True
            else:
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
                self._target_stream_seq = max(0, int(delivered_stream_seq))
                self._target_captured = True

        in_flight = self.control_in_flight
        if in_flight > 0:
            return False

        completed_seq = self.last_completed_stream_seq
        if self._target_stream_seq == 0 or completed_seq >= self._target_stream_seq:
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
                and int(delivered_stream_seq) >= self._target_stream_seq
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

        if not self._armed:
            return True
        generation = self._arm_generation
        if self._timed_out_generation == generation:
            # C38: Already timed out once for this arming; do one fast non-blocking check so
            # model calls do not stall another 15 s while still releasing immediately if caught up.
            with contextlib.suppress(Exception):
                if await self.check_caught_up_once():
                    return True
            return False

        limit = self._timeout_seconds if timeout_seconds is None else max(0.01, float(timeout_seconds))
        deadline = self._monotonic() + limit
        try:
            self._progress_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._progress_loop = None
        self._progress_event = asyncio.Event()

        last_watermark: Optional[tuple[int, int, int]] = None
        last_error: Optional[str] = None
        while self._armed and self._arm_generation == generation:
            self._progress_event.clear()
            try:
                if await self.check_caught_up_once():
                    return True
                last_error = None
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)

            remaining = deadline - self._monotonic()
            if remaining <= 0:
                self._timed_out_generation = generation
                with contextlib.suppress(Exception):
                    last_watermark = await self._query_watermark()
                self._logger.warning(
                    "Timed out waiting for control~<agent> reconnect barrier; keeping inbox/pool "
                    "admissions blocked until control catches up. "
                    "event=protocol1_reconnect_control_barrier_timeout agent_id=%s reason=%s "
                    "generation=%d timeout_seconds=%.2f target_seq=%d in_flight=%d completed_seq=%d "
                    "watermark=%s error=%s",
                    self.agent_id,
                    self._arm_reason or "-",
                    generation,
                    limit,
                    self._target_stream_seq,
                    self.control_in_flight,
                    self.last_completed_stream_seq,
                    last_watermark,
                    last_error or "-",
                )
                return False

            wait_slice = min(self._poll_interval_seconds, remaining)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._progress_event.wait(), timeout=wait_slice)
        return not self._armed


_BARRIERS: "weakref.WeakKeyDictionary[Any, ReconnectControlBarrier]" = weakref.WeakKeyDictionary()
_FALLBACK_BARRIERS: dict[int, ReconnectControlBarrier] = {}


def get_reconnect_barrier(agent: Any, *, create: bool = True) -> Optional[ReconnectControlBarrier]:
    """Return the per-agent ``ReconnectControlBarrier`` (creating lazily when ``create=True``)."""

    if agent is None:
        return None
    direct = getattr(agent, "_reconnect_barrier", None)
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
    with contextlib.suppress(Exception):
        setattr(agent, "_reconnect_barrier", barrier)


def _read_agent_host_connected(agent: Any) -> Optional[bool]:
    host = getattr(agent, "_agent_host", None)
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
