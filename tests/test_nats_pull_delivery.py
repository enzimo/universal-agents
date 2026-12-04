"""Pull delivery (ADR-019) and worker readiness, with fake NATS objects."""

from __future__ import annotations

import asyncio
import logging
import time
from types import SimpleNamespace

import pytest

from custom_agents.pool_intake import mailbox_has_room, may_take_pool_task
from custom_transport.base import FetchPolicy
from custom_transport.nats_pull import PullRunner


class _Message:
    def __init__(self, name):
        self.name = name
        self.naked = False

    async def nak(self, delay=None):
        self.naked = True


class _Subscription:
    def __init__(self, batches):
        self.batches = list(batches)
        self.fetches = 0
        self.pending_msgs = 0
        self.unsubscribed = False

    async def fetch(self, batch, timeout):
        self.fetches += 1
        if self.batches:
            return self.batches.pop(0)
        await asyncio.sleep(timeout)
        raise TimeoutError()

    async def unsubscribe(self):
        self.unsubscribed = True
        return None


class _BindJetStream:
    def __init__(self, subscription):
        self._subscription = subscription

    async def pull_subscribe_bind(self, *, durable, stream):
        del durable, stream
        return self._subscription


def _runner(subscription, *, ready, policy, handled):
    async def callback(message):
        handled.append(message.name)

    runner = PullRunner(
        name="test",
        jetstream=None,
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="d"),
        policy=policy,
        ready=ready,
        callback=callback,
        is_closing=lambda: False,
        logger=logging.getLogger("test"),
    )
    runner._subscription = subscription
    return runner


@pytest.mark.asyncio
async def test_a_worker_that_is_not_ready_does_not_ask():
    subscription = _Subscription([[_Message("a")]])
    handled: list[str] = []
    runner = _runner(subscription, ready=lambda: False, policy=FetchPolicy.WHEN_READY, handled=handled)
    task = asyncio.create_task(runner._run())
    await asyncio.sleep(0.6)
    runner._stopping = True
    await asyncio.wait_for(task, timeout=2)
    assert subscription.fetches == 0
    assert handled == []


@pytest.mark.asyncio
async def test_a_task_that_arrives_after_the_worker_became_busy_goes_back():
    message = _Message("late")
    calls = {"n": 0}

    def ready():
        calls["n"] += 1
        return calls["n"] == 1  # ready when asking, busy when the task arrives

    subscription = _Subscription([[message]])
    handled: list[str] = []
    runner = _runner(subscription, ready=ready, policy=FetchPolicy.WHEN_READY, handled=handled)
    task = asyncio.create_task(runner._run())
    await asyncio.sleep(0.3)
    runner._stopping = True
    await asyncio.wait_for(task, timeout=2)
    assert message.naked
    assert handled == []


@pytest.mark.asyncio
async def test_a_ready_worker_handles_one_task_at_a_time():
    subscription = _Subscription([[_Message("a")], [_Message("b")]])
    handled: list[str] = []
    runner = _runner(subscription, ready=lambda: True, policy=FetchPolicy.WHEN_READY, handled=handled)
    task = asyncio.create_task(runner._run())
    await asyncio.sleep(0.2)
    runner._stopping = True
    await runner.unsubscribe()
    await asyncio.gather(task, return_exceptions=True)
    assert handled == ["a", "b"]


class _Inbox:
    def __init__(self, size, capacity):
        self.size = size
        self.capacity = capacity

    def __len__(self):
        return self.size


def _agent(**overrides):
    state = SimpleNamespace(current_in_progress_task_id=None, task_queue=[])
    manager = SimpleNamespace(task_state=state, is_buffer_full=lambda: False)
    agent = SimpleNamespace(
        _worker_ready=True,
        paused=False,
        is_executing=False,
        _pool_draining=False,
        _provider_cooldown_until=None,
        _lease_loss_wind_down=None,
        _pending_interrupt_responses={},
        deferred_inbox=_Inbox(0, 100),
        task_manager=manager,
        get_exit_event=lambda: asyncio.Event(),
    )
    for name, value in overrides.items():
        setattr(agent, name, value)
    return agent


def test_a_free_worker_may_take_a_task():
    assert may_take_pool_task(_agent())


@pytest.mark.parametrize(
    "overrides",
    [
        {"_worker_ready": False},
        {"paused": True},
        {"is_executing": True},
        {"_pool_draining": True},
        {"_lease_loss_wind_down": object()},
        {"_provider_cooldown_until": lambda: time.monotonic() + 60},
        {"_pending_interrupt_responses": {"t": object()}},
        {"deferred_inbox": _Inbox(1, 100)},
    ],
)
def test_a_busy_or_leaving_worker_may_not_take_a_task(overrides):
    # Times are computed when the test runs, not when it is collected.
    values = {name: value() if callable(value) else value for name, value in overrides.items()}
    assert not may_take_pool_task(_agent(**values))


def test_queued_local_work_or_a_full_queue_stops_asking():
    busy = _agent()
    busy.task_manager.task_state.task_queue = ["t1"]
    assert not may_take_pool_task(busy)
    full = _agent()
    full.task_manager.is_buffer_full = lambda: True
    assert not may_take_pool_task(full)


def test_an_expired_cooldown_no_longer_blocks():
    assert may_take_pool_task(_agent(_provider_cooldown_until=time.monotonic() - 1))


def test_a_mailbox_stops_asking_when_its_inbox_is_full():
    assert mailbox_has_room(_agent(deferred_inbox=_Inbox(99, 100)))
    assert not mailbox_has_room(_agent(deferred_inbox=_Inbox(100, 100)))


# -- one message must never stop a receiver ---------------------------------------


class _JsMessage:
    """A received JetStream message: records how it was settled."""

    def __init__(self, name, *, data=b"", delivered=1, acked=False, subject="ua.v1.team.work"):
        self.name = name
        self.data = data
        self.subject = subject
        self.metadata = SimpleNamespace(num_delivered=delivered, sequence=SimpleNamespace(stream=7))
        self.is_acked = acked
        self.nak_delays: list = []
        self.terminated = False

    async def nak(self, delay=None):
        self.nak_delays.append(delay)

    async def term(self):
        self.terminated = True


def _failing_runner(subscription, *, fail_on, handled, max_deliver=5):
    async def callback(message):
        if message.name in fail_on:
            raise RuntimeError(f"handling {message.name} failed")
        handled.append(message.name)

    runner = PullRunner(
        name="mailbox",
        jetstream=None,
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="d", max_deliver=max_deliver),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: True,
        callback=callback,
        is_closing=lambda: False,
        logger=logging.getLogger("test.pull"),
    )
    runner._subscription = subscription
    return runner


async def _run_briefly(runner, seconds=0.3) -> bool:
    """Run the loop for a moment; return whether it was still asking at the end."""

    task = asyncio.create_task(runner._run())
    runner._task = task
    await asyncio.sleep(seconds)
    still_running = not task.done()
    await runner.unsubscribe()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=2)
    return still_running


@pytest.mark.asyncio
async def test_a_handling_error_returns_the_message_and_the_receiver_keeps_asking(caplog):
    from custom_transport.nats_pull import UNHANDLED_RETURN_DELAY_SECONDS

    bad, good = _JsMessage("bad", delivered=1), _JsMessage("good")
    handled: list[str] = []
    runner = _failing_runner(_Subscription([[bad], [good]]), fail_on={"bad"}, handled=handled)
    with caplog.at_level(logging.ERROR, logger="test.pull"):
        still_running = await _run_briefly(runner)

    assert still_running
    assert handled == ["good"]
    assert bad.nak_delays == [UNHANDLED_RETURN_DELAY_SECONDS] and not bad.terminated
    record = next(r for r in caplog.records if "event=nats_delivery_handler_failed" in r.getMessage())
    assert "outcome=returned" in record.getMessage() and "error_type=RuntimeError" in record.getMessage()
    assert record.exc_info is not None


@pytest.mark.asyncio
async def test_a_message_that_fails_on_its_last_delivery_is_ended(caplog):
    last = _JsMessage("bad", delivered=5)
    runner = _failing_runner(_Subscription([[last]]), fail_on={"bad"}, handled=[], max_deliver=5)
    with caplog.at_level(logging.ERROR, logger="test.pull"):
        await _run_briefly(runner)

    assert last.terminated and last.nak_delays == []
    assert any("outcome=ended" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_a_message_the_handler_already_settled_is_not_returned_again(caplog):
    settled = _JsMessage("bad", acked=True)
    runner = _failing_runner(_Subscription([[settled]]), fail_on={"bad"}, handled=[])
    with caplog.at_level(logging.ERROR, logger="test.pull"):
        await _run_briefly(runner)

    assert settled.nak_delays == [] and not settled.terminated
    assert any("outcome=already_settled" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_c34_continuous_mailbox_delivers_when_ready_turns_false_mid_fetch():
    """C34: A CONTINUOUS mailbox delivers a fetched message even if ready() turned false during
    the open fetch, without consuming a delivery via nak or running ready() a second time."""

    ready_calls = 0
    is_ready = True

    def ready() -> bool:
        nonlocal ready_calls
        ready_calls += 1
        return is_ready

    msg = _Message("m1")
    handled: list[str] = []

    class _FlippingSub(_Subscription):
        async def fetch(self, batch, timeout):
            nonlocal is_ready
            result = await super().fetch(batch, timeout)
            is_ready = False  # mailbox filled while fetch was open
            return result

    sub = _FlippingSub([[msg]])
    runner = _runner(sub, ready=ready, policy=FetchPolicy.CONTINUOUS, handled=handled)
    task = asyncio.create_task(runner._run())
    try:
        for _ in range(50):
            if handled:
                break
            await asyncio.sleep(0.01)
    finally:
        await runner.unsubscribe()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert handled == ["m1"]
    assert msg.naked is False
    # ready() ran before fetch (1) and on the next loop iteration (saw False), never inside _deliver.
    assert ready_calls >= 1


@pytest.mark.asyncio
async def test_c34_is_draining_returns_fetched_message_without_calling_ready_again():
    """C34: is_draining returns a fetched message via nak without invoking callback or ready()."""

    ready_calls = 0

    def ready() -> bool:
        nonlocal ready_calls
        ready_calls += 1
        return True

    msg = _Message("m_drain")
    handled: list[str] = []

    async def callback(message):
        handled.append(message.name)

    runner = PullRunner(
        name="p1:inbox",
        jetstream=None,
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="agent~a1"),
        policy=FetchPolicy.CONTINUOUS,
        ready=ready,
        callback=callback,
        is_closing=lambda: False,
        is_draining=lambda: True,
        logger=logging.getLogger("test"),
    )
    await runner._deliver(msg)
    assert msg.naked is True
    assert handled == []
    assert ready_calls == 0


@pytest.mark.asyncio
async def test_pull_runner_start_resets_connection_closed_error_on_restart():
    """Restarting PullRunner after ConnectionClosedError clears stale error state and keeps delivering."""

    from nats.errors import ConnectionClosedError

    class _FailOnceSub(_Subscription):
        async def fetch(self, batch, timeout):
            self.fetches += 1
            raise ConnectionClosedError()

    class _SwappingJetStream:
        def __init__(self, subs):
            self._subs = list(subs)
            self.bound = 0

        async def pull_subscribe_bind(self, *, durable, stream):
            self.bound += 1
            return self._subs.pop(0)

    handled: list[str] = []
    stopped: list[tuple[str, BaseException | None]] = []

    async def callback(message):
        handled.append(message.name)

    first_sub = _FailOnceSub([])
    second_sub = _Subscription([[_Message("m1")], [_Message("m2")]])
    js = _SwappingJetStream([first_sub, second_sub])

    runner = PullRunner(
        name="p1:restart",
        jetstream=js,
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="edge~team~web"),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: True,
        callback=callback,
        is_closing=lambda: False,
        logger=logging.getLogger("test.pull.restart"),
        on_stopped=lambda name, err: stopped.append((name, err)),
    )

    await runner.start()
    assert runner.task is not None
    await asyncio.wait_for(runner.task, timeout=2.0)
    assert isinstance(runner._connection_closed_error, ConnectionClosedError)
    assert len(stopped) == 1 and isinstance(stopped[0][1], ConnectionClosedError)

    # Restarting the runner must clear _connection_closed_error so the loop does not exit after
    # the first message or emit a stale on_stopped callback.
    await runner.start()
    assert runner._connection_closed_error is None
    try:
        for _ in range(100):
            if len(handled) >= 2:
                break
            await asyncio.sleep(0.01)
    finally:
        await runner.unsubscribe()

    assert handled == ["m1", "m2"]
    assert js.bound == 2
    assert len(stopped) == 1


@pytest.mark.asyncio
async def test_pull_runner_unsubscribe_cancels_pull_task_and_unsubscribes_when_externally_cancelled():
    """C15: Outer cancellation while joining an in-flight handler still cancels the pull task and unsubscribes."""

    in_handler = asyncio.Event()
    handler_cancelled = asyncio.Event()

    async def slow_callback(_message):
        in_handler.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            handler_cancelled.set()
            raise

    sub = _Subscription([[_Message("m1")]])
    js = _BindJetStream(sub)
    runner = PullRunner(
        name="p1:cancel-join",
        jetstream=js,
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="agent~worker"),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: True,
        callback=slow_callback,
        is_closing=lambda: False,
        logger=logging.getLogger("test.pull.cancel_join"),
    )

    await runner.start()
    await asyncio.wait_for(in_handler.wait(), timeout=2.0)
    assert runner._handling is True
    pull_task = runner.task
    assert pull_task is not None and not pull_task.done()

    # Cancel unsubscribe() externally (as detach_agent's outer wait_for timeout would).
    unsub_task = asyncio.create_task(runner.unsubscribe(join_timeout_seconds=10.0))
    await asyncio.sleep(0.05)
    assert not unsub_task.done()
    unsub_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await unsub_task

    assert pull_task.done()
    assert handler_cancelled.is_set()
    assert sub.unsubscribed is True


@pytest.mark.asyncio
async def test_pull_runner_unsubscribe_cancels_and_unsubscribes_after_join_timeout():
    """C15: When an in-flight handler exceeds join_timeout_seconds, unsubscribe cancels it and finishes cleanly."""

    in_handler = asyncio.Event()
    handler_cancelled = asyncio.Event()

    async def slow_callback(_message):
        in_handler.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            handler_cancelled.set()
            raise

    sub = _Subscription([[_Message("m1")]])
    js = _BindJetStream(sub)
    runner = PullRunner(
        name="p1:timeout-join",
        jetstream=js,
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="agent~worker"),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: True,
        callback=slow_callback,
        is_closing=lambda: False,
        logger=logging.getLogger("test.pull.timeout_join"),
    )

    await runner.start()
    await asyncio.wait_for(in_handler.wait(), timeout=2.0)
    pull_task = runner.task
    assert pull_task is not None and not pull_task.done()

    await asyncio.wait_for(runner.unsubscribe(join_timeout_seconds=0.05), timeout=2.0)
    assert pull_task.done()
    assert handler_cancelled.is_set()
    assert sub.unsubscribed is True


@pytest.mark.asyncio
async def test_pull_runner_unsubscribe_completes_cleanly_inside_cancelled_task_finally():
    """C16: Calling unsubscribe() from a cancelled task's finally block does not raise spurious CancelledError."""

    sub = _Subscription([])
    js = _BindJetStream(sub)
    runner = PullRunner(
        name="p1:finally-cleanup",
        jetstream=js,
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="agent~worker"),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: True,
        callback=lambda _msg: asyncio.sleep(0),
        is_closing=lambda: False,
        logger=logging.getLogger("test.pull.finally_cleanup"),
    )

    started = asyncio.Event()
    after_unsubscribe = False

    async def session() -> None:
        nonlocal after_unsubscribe
        await runner.start()
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            await runner.unsubscribe()
            after_unsubscribe = True

    session_task = asyncio.create_task(session())
    await asyncio.wait_for(started.wait(), timeout=2.0)
    session_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await session_task

    assert after_unsubscribe is True
    assert runner.task is not None and runner.task.done()
    assert sub.unsubscribed is True
