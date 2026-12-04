"""Unit tests for NATS reconnect resilience, live connected state, publish wait,
PullRunner closed/disconnected behavior, and unexpected-close handling.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from nats.errors import (
    AuthorizationError,
    ConnectionClosedError,
    Error as NatsError,
    NoServersError,
)
from nats.js.errors import ServiceUnavailableError

import custom_transport.nats_adapter as nats_adapter_module
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_transport.base import (
    FetchPolicy,
    TransportClosedBeforeSendError,
    TransportPublishOptions,
    TransportReconnectingError,
)
from custom_transport.nats_adapter import (
    PUBLISH_RECONNECT_WAIT_SECONDS,
    NatsTransportAdapter,
    NatsTransportConfig,
)
from custom_transport.nats_pull import PullRunner
from custom_transport.nats_topology import NatsTopologyMismatch
from custom_transport.subjects import NatsSubjectMapper
from custom_transport.unexpected_close import UnexpectedCloseSignal


def _sample_envelope(message_id: str = "msg-1") -> MessageEnvelope:
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    return MessageEnvelope(
        msg_header=MessageHeader(
            message_id=message_id,
            from_agent_id="agent_a",
            to_routing_path="agent_b",
        ),
        msg_meta=MessageMeta(),
        msg_content=ScheduledMessage(
            schedule_id=f"sched_{message_id}",
            payload=Task(task_id=f"task_{message_id}", task_type=MessageMetaType.REQUEST, problem_statement="ping"),
        ),
    )


class _FakeNatsClient:
    """Minimal fake matching the nats-py Client attributes used by NatsTransportAdapter."""

    def __init__(self, *, options: Optional[dict[str, Any]] = None) -> None:
        self.options: dict[str, Any] = dict(options or {"allow_reconnect": True, "max_reconnect_attempts": 60})
        self.is_connected = True
        self.is_reconnecting = False
        self.is_connecting = False
        self.is_closed = False
        self.connected_url = SimpleNamespace(
            scheme="nats",
            hostname="127.0.0.1",
            port=4222,
            username="secret-user",
            password="secret-password",
        )
        self.last_error: Optional[BaseException] = None
        self.stats: dict[str, int] = {"reconnects": 0}
        self.published: list[tuple[str, bytes, Any]] = []
        self.close_calls = 0
        self.drain_calls = 0
        self._callbacks: dict[str, Any] = {}
        self.connect_kwargs: dict[str, Any] = {}

    async def connect(self, **kwargs: Any) -> None:
        self.connect_kwargs = dict(kwargs)
        self.options = {
            "allow_reconnect": kwargs.get("allow_reconnect", True),
            "max_reconnect_attempts": kwargs.get("max_reconnect_attempts", 60),
        }
        self._callbacks = {
            "disconnected_cb": kwargs.get("disconnected_cb"),
            "reconnected_cb": kwargs.get("reconnected_cb"),
            "closed_cb": kwargs.get("closed_cb"),
            "error_cb": kwargs.get("error_cb"),
        }

    def jetstream(self) -> "_FakeJetStream":
        return _FakeJetStream()

    async def publish(self, subject: str, body: bytes, headers: Any = None) -> None:
        self.published.append((subject, body, headers))

    async def drain(self) -> None:
        self.drain_calls += 1
        await self.close()

    async def close(self) -> None:
        self.close_calls += 1
        if self.is_closed:
            return
        self.is_connected = False
        self.is_reconnecting = False
        self.is_closed = True
        disconnected_cb = self._callbacks.get("disconnected_cb")
        if disconnected_cb is not None:
            await disconnected_cb()
        closed_cb = self._callbacks.get("closed_cb")
        if closed_cb is not None:
            await closed_cb()


class _FakeJetStream:
    def __init__(self) -> None:
        self.published: list[tuple[str, bytes, Any]] = []

    async def publish(self, subject: str, body: bytes, headers: Any = None) -> SimpleNamespace:
        self.published.append((subject, body, headers))
        return SimpleNamespace(stream="TEAM_T_WORK", seq=len(self.published))


@pytest.mark.asyncio
async def test_connected_reflects_live_client_state() -> None:
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    assert adapter.connected is False

    nc = _FakeNatsClient()
    adapter._nc = nc
    assert adapter.connected is True

    nc.is_connected = False
    nc.is_reconnecting = True
    assert adapter.connected is False

    nc.is_connected = True
    nc.is_reconnecting = False
    assert adapter.connected is True

    nc.is_connected = False
    nc.is_closed = True
    assert adapter.connected is False


@pytest.mark.asyncio
async def test_connect_uses_bounded_initial_attempts_then_switches_to_unlimited(monkeypatch) -> None:
    fake_nc = _FakeNatsClient()

    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(
            name="agent-1",
            jetstream_enabled=False,
            initial_connect_max_reconnect_attempts=5,
            max_reconnect_attempts=-1,
            reconnect_time_wait_seconds=0.25,
        ),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    await adapter.connect()

    # Initial connect must stay bounded (C01).
    assert fake_nc.connect_kwargs["max_reconnect_attempts"] == 5
    assert fake_nc.connect_kwargs["reconnect_time_wait"] == 0.25
    assert callable(fake_nc.connect_kwargs["disconnected_cb"])
    assert callable(fake_nc.connect_kwargs["reconnected_cb"])
    assert callable(fake_nc.connect_kwargs["closed_cb"])
    assert callable(fake_nc.connect_kwargs["error_cb"])

    # Once connected, runtime reconnects switch to the configured unlimited value.
    assert fake_nc.options["max_reconnect_attempts"] == -1
    await adapter.close()


@pytest.mark.asyncio
async def test_structured_disconnect_reconnect_logs_strip_credentials_and_dedupe_disconnect(
    monkeypatch, caplog
) -> None:
    fake_nc = _FakeNatsClient()

    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)
    logger = logging.getLogger("tests.nats.reconnect.logs")
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(
            servers=["nats://secret-user:secret-password@127.0.0.1:4222"],
            name="lead-1",
            jetstream_enabled=False,
        ),
        mapper=NatsSubjectMapper(team_id="team_1"),
        logger=logger,
    )
    await adapter.connect()

    with caplog.at_level(logging.INFO, logger=logger.name):
        fake_nc.is_connected = False
        fake_nc.is_reconnecting = True
        fake_nc.last_error = ConnectionResetError("peer reset")
        await fake_nc._callbacks["disconnected_cb"]()
        # Second disconnected_cb before reconnect (as nats-py emits on close) must not spam WARNING.
        await fake_nc._callbacks["disconnected_cb"]()

        fake_nc.is_connected = True
        fake_nc.is_reconnecting = False
        fake_nc.stats["reconnects"] = 1
        await fake_nc._callbacks["reconnected_cb"]()

    assert "secret-password" not in caplog.text
    assert "secret-user" not in caplog.text
    disconnect_warnings = [
        r for r in caplog.records if r.levelno == logging.WARNING and "event=nats_disconnected" in r.getMessage()
    ]
    assert len(disconnect_warnings) == 1
    assert "nats://127.0.0.1:4222" in disconnect_warnings[0].getMessage()
    assert any(
        r.levelno == logging.INFO and "event=nats_reconnected" in r.getMessage()
        for r in caplog.records
    )
    await adapter.close()


@pytest.mark.asyncio
async def test_reconnect_errors_are_thinned_warning_without_traceback(monkeypatch, caplog) -> None:
    fake_nc = _FakeNatsClient()

    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)
    logger = logging.getLogger("tests.nats.reconnect.thinning")
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="worker-1", jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_1"),
        logger=logger,
    )
    await adapter.connect()

    fake_nc.is_connected = False
    fake_nc.is_reconnecting = True
    with caplog.at_level(logging.WARNING, logger=logger.name):
        for _ in range(60):
            await fake_nc._callbacks["error_cb"](ConnectionRefusedError("refused"))

    reconnect_logs = [r for r in caplog.records if "event=nats_reconnect_failed" in r.getMessage()]
    # First attempt (1) and every 30th after (31) -> 2 lines total, never 60.
    assert len(reconnect_logs) == 2
    assert all(r.levelno == logging.WARNING for r in reconnect_logs)
    assert all(r.exc_info is None for r in reconnect_logs)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    # Errors while connected still log ERROR with traceback.
    caplog.clear()
    fake_nc.is_connected = True
    fake_nc.is_reconnecting = False
    with caplog.at_level(logging.ERROR, logger=logger.name):
        await fake_nc._callbacks["error_cb"](RuntimeError("protocol error"))

    error_logs = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(error_logs) == 1
    assert "NATS client error" in error_logs[0].getMessage()
    assert error_logs[0].exc_info is not None
    await adapter.close()


@pytest.mark.asyncio
async def test_repeated_credential_refusal_during_reconnect_closes_and_notifies_once(monkeypatch) -> None:
    fake_nc = _FakeNatsClient()

    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)
    closed_events: list[Optional[BaseException]] = []

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="worker-auth", jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_1"),
        on_unexpected_close=lambda exc: closed_events.append(exc),
    )
    await adapter.connect()

    fake_nc.is_connected = False
    fake_nc.is_reconnecting = True

    # One refusal, then a successful reconnect: only a connection resets the count.
    await fake_nc._callbacks["error_cb"](NatsError("nats: 'Authorization Violation'"))
    await asyncio.sleep(0)
    assert fake_nc.is_closed is False
    fake_nc.is_connected = True
    fake_nc.is_reconnecting = False
    await fake_nc._callbacks["reconnected_cb"]()
    fake_nc.is_connected = False
    fake_nc.is_reconnecting = True
    await fake_nc._callbacks["disconnected_cb"]()

    await fake_nc._callbacks["error_cb"](NatsError("nats: 'Authorization Violation'"))
    await asyncio.sleep(0)
    assert fake_nc.is_closed is False
    assert closed_events == []

    # The server drops the socket after refusing; nats-py reports that drop as its own
    # error, and an outage in between refuses connections. Neither resets the count
    # (live probe: resetting on them delayed the stop to 14 attempts).
    await fake_nc._callbacks["error_cb"](ConnectionResetError(104, "Connection reset by peer"))
    await fake_nc._callbacks["error_cb"](ConnectionRefusedError("still booting"))
    await asyncio.sleep(0)
    assert fake_nc.is_closed is False

    # The second refusal without a connection in between aborts reconnect and closes unexpectedly.
    await fake_nc._callbacks["error_cb"](NatsError("nats: 'Authorization Violation'"))
    await asyncio.sleep(0.05)

    assert fake_nc.is_closed is True
    assert fake_nc.options["allow_reconnect"] is False
    assert len(closed_events) == 1
    assert closed_events[0] is not None
    assert "Authorization Violation" in str(closed_events[0])


@pytest.mark.asyncio
async def test_unexpected_close_calls_handler_once_and_clears_dlq_cache_while_deliberate_close_does_not(
    monkeypatch,
) -> None:
    fake_nc = _FakeNatsClient()

    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)
    seen: list[Optional[BaseException]] = []

    async def handler(exc: Optional[BaseException]) -> None:
        seen.append(exc)

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="lead-1", jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_1"),
        on_unexpected_close=handler,
    )
    await adapter.connect()
    adapter._dead_letter_subscriptions["dlq_durable"] = SimpleNamespace(unsubscribe=lambda: None)

    fake_nc.last_error = AuthorizationError()
    await fake_nc.close()
    # Second closed_cb invocation must be ignored.
    await fake_nc._callbacks["closed_cb"]()

    assert len(seen) == 1
    assert isinstance(seen[0], AuthorizationError)
    assert adapter._dead_letter_subscriptions == {}

    # Deliberate close on a fresh connection must NOT invoke the handler.
    deliberate_seen: list[Optional[BaseException]] = []
    fake_nc2 = _FakeNatsClient()

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc2)
    adapter2 = NatsTransportAdapter(
        config=NatsTransportConfig(name="lead-2", jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_1"),
        on_unexpected_close=lambda exc: deliberate_seen.append(exc),
    )
    await adapter2.connect()
    adapter2._dead_letter_subscriptions["dlq_durable"] = SimpleNamespace()
    await adapter2.close()

    assert deliberate_seen == []
    assert adapter2._dead_letter_subscriptions == {}


@pytest.mark.asyncio
async def test_publish_waits_for_short_reconnect_blip_and_publishes_once(monkeypatch) -> None:
    fake_nc = _FakeNatsClient()
    fake_js = _FakeJetStream()
    fake_nc.jetstream = lambda: fake_js  # type: ignore[method-assign]

    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)
    monkeypatch.setattr(nats_adapter_module, "PUBLISH_RECONNECT_WAIT_SECONDS", 1.0)

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="pub-1", jetstream_enabled=True),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    monkeypatch.setattr(adapter, "validate_streams", lambda: asyncio.sleep(0))
    await adapter.connect()

    # Simulate disconnect, start publish, then reconnect within the wait window.
    fake_nc.is_connected = False
    fake_nc.is_reconnecting = True
    await fake_nc._callbacks["disconnected_cb"]()

    publish_task = asyncio.create_task(
        adapter.publish_subject(
            subject="team_1.agent.b.work",
            envelope=_sample_envelope(),
            options=TransportPublishOptions(durable=True),
        )
    )
    await asyncio.sleep(0.05)
    assert fake_js.published == []

    fake_nc.is_connected = True
    fake_nc.is_reconnecting = False
    await fake_nc._callbacks["reconnected_cb"]()

    await publish_task
    assert len(fake_js.published) == 1
    await adapter.close()


@pytest.mark.asyncio
async def test_publish_during_long_outage_raises_typed_error_and_never_buffers(monkeypatch) -> None:
    assert PUBLISH_RECONNECT_WAIT_SECONDS == 10.0

    fake_nc = _FakeNatsClient()
    fake_js = _FakeJetStream()
    fake_nc.jetstream = lambda: fake_js  # type: ignore[method-assign]

    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)
    monkeypatch.setattr(nats_adapter_module, "PUBLISH_RECONNECT_WAIT_SECONDS", 0.08)

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="pub-2", jetstream_enabled=True),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    monkeypatch.setattr(adapter, "validate_streams", lambda: asyncio.sleep(0))
    await adapter.connect()

    fake_nc.is_connected = False
    fake_nc.is_reconnecting = True
    await fake_nc._callbacks["disconnected_cb"]()

    with pytest.raises(TransportReconnectingError) as exc_info:
        await adapter.publish_subject(
            subject="team_1.agent.b.work",
            envelope=_sample_envelope(),
            options=TransportPublishOptions(durable=True),
        )

    assert "reconnecting" in str(exc_info.value).lower()
    assert fake_js.published == []
    assert fake_nc.published == []
    await adapter.close()


@pytest.mark.asyncio
async def test_publish_wakes_immediately_with_closed_error_if_client_closes_during_wait(monkeypatch) -> None:
    fake_nc = _FakeNatsClient()

    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)
    monkeypatch.setattr(nats_adapter_module, "PUBLISH_RECONNECT_WAIT_SECONDS", 5.0)

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="pub-3", jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    await adapter.connect()

    fake_nc.is_connected = False
    fake_nc.is_reconnecting = True
    await fake_nc._callbacks["disconnected_cb"]()

    async def close_soon() -> None:
        await asyncio.sleep(0.05)
        await fake_nc.close()

    closer = asyncio.create_task(close_soon())
    with pytest.raises(TransportClosedBeforeSendError):
        await asyncio.wait_for(
            adapter.publish_subject(
                subject="team_1.ops",
                envelope=_sample_envelope(),
                options=TransportPublishOptions(durable=False),
            ),
            timeout=1.0,
        )
    await closer


@pytest.mark.asyncio
async def test_fetch_dead_letters_clears_and_unsubscribes_cached_subscription_on_fetch_error() -> None:
    unsubscribed = False

    class _BadDeadLetterSub:
        async def fetch(self, batch: int, timeout: float = 0.5) -> list[Any]:
            raise ConnectionClosedError

        async def unsubscribe(self) -> None:
            nonlocal unsubscribed
            unsubscribed = True

    class _FakeDeadLetterJS:
        async def consumer_info(self, stream: str, durable: str) -> SimpleNamespace:
            return SimpleNamespace(num_pending=1, num_ack_pending=0)

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(jetstream_enabled=True),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    adapter._js = _FakeDeadLetterJS()
    durable = adapter.mapper.durable_name("dead_letter_watch")
    adapter._dead_letter_subscriptions[durable] = _BadDeadLetterSub()

    with pytest.raises(ConnectionClosedError):
        await adapter.fetch_dead_letters(consumer_route="dead_letter_watch")

    assert durable not in adapter._dead_letter_subscriptions
    assert unsubscribed is True


@pytest.mark.asyncio
async def test_pull_runner_stops_on_connection_closed_and_skips_fetch_while_disconnected(
    caplog, monkeypatch
) -> None:
    import custom_transport.nats_pull as nats_pull_module

    monkeypatch.setattr(nats_pull_module, "NOT_READY_POLL_SECONDS", 0.02)

    # Part 1: PullRunner pauses fetching while disconnected and resumes on reconnect (C04).
    connected = False
    fetch_calls = 0
    delivered: list[str] = []

    class _Sub:
        pending_msgs = 0

        async def fetch(self, batch: int, timeout: float = 1.0) -> list[Any]:
            nonlocal fetch_calls
            fetch_calls += 1
            if fetch_calls == 1:
                return [SimpleNamespace(id="m1")]
            raise ConnectionClosedError

        async def unsubscribe(self) -> None:
            return None

    class _JS:
        async def consumer_info(self, stream: str, durable: str) -> Any:
            from nats.js.errors import NotFoundError

            raise NotFoundError

        async def add_consumer(self, stream: str, config: Any = None) -> None:
            return None

        async def pull_subscribe_bind(self, durable: str, stream: str) -> _Sub:
            return _Sub()

    stopped: list[tuple[str, Optional[BaseException]]] = []
    logger = logging.getLogger("tests.nats.pull.closed")
    runner = PullRunner(
        name="mailbox",
        jetstream=_JS(),
        stream_name="TEAM_1_WORK",
        consumer_config=SimpleNamespace(durable_name="d1", max_deliver=5),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: True,
        callback=lambda msg: _record_async(delivered, msg.id),
        is_closing=lambda: False,
        is_connected=lambda: connected,
        logger=logger,
        on_stopped=lambda name, err: stopped.append((name, err)),
    )

    with caplog.at_level(logging.WARNING, logger=logger.name):
        await runner.start()
        await asyncio.sleep(0.08)
        # No fetches while disconnected.
        assert fetch_calls == 0

        # Reconnect: first fetch delivers m1, second raises ConnectionClosedError and exits cleanly.
        connected = True
        assert runner.task is not None
        await asyncio.wait_for(runner.task, timeout=1.0)

    assert delivered == ["m1"]
    assert fetch_calls == 2
    assert len(stopped) == 1
    assert stopped[0][0] == "mailbox"
    assert isinstance(stopped[0][1], ConnectionClosedError)
    closed_logs = [r for r in caplog.records if "event=nats_pull_connection_closed" in r.getMessage()]
    assert len(closed_logs) == 1
    assert not [r for r in caplog.records if "event=nats_pull_loop_stopped" in r.getMessage()]


@pytest.mark.asyncio
async def test_pull_runner_exits_when_client_closes_while_paused_disconnected(monkeypatch) -> None:
    import custom_transport.nats_pull as nats_pull_module

    monkeypatch.setattr(nats_pull_module, "NOT_READY_POLL_SECONDS", 0.02)
    closed = False
    stopped: list[tuple[str, Optional[BaseException]]] = []

    class _Sub:
        pending_msgs = 0

        async def fetch(self, batch: int, timeout: float = 1.0) -> list[Any]:
            raise AssertionError("fetch must not be called while disconnected")

        async def unsubscribe(self) -> None:
            return None

    class _JS:
        async def consumer_info(self, stream: str, durable: str) -> Any:
            from nats.js.errors import NotFoundError

            raise NotFoundError

        async def add_consumer(self, stream: str, config: Any = None) -> None:
            return None

        async def pull_subscribe_bind(self, durable: str, stream: str) -> _Sub:
            return _Sub()

    runner = PullRunner(
        name="paused_mailbox",
        jetstream=_JS(),
        stream_name="TEAM_1_WORK",
        consumer_config=SimpleNamespace(durable_name="d2", max_deliver=5),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: True,
        callback=lambda msg: asyncio.sleep(0),
        is_closing=lambda: False,
        is_connected=lambda: False,
        is_closed=lambda: closed,
        logger=logging.getLogger("tests.nats.pull.paused_close"),
        on_stopped=lambda name, err: stopped.append((name, err)),
    )
    await runner.start()
    await asyncio.sleep(0.05)
    assert runner.task is not None and not runner.task.done()

    closed = True
    await asyncio.wait_for(runner.task, timeout=1.0)
    assert len(stopped) == 1
    assert isinstance(stopped[0][1], ConnectionClosedError)


async def _record_async(target: list[str], value: str) -> None:
    target.append(value)


@pytest.mark.asyncio
async def test_reconnect_validates_streams_retries_transient_errors_and_closes_on_mismatch(
    monkeypatch, caplog
) -> None:
    fake_nc = _FakeNatsClient()
    fake_js = _FakeJetStream()
    fake_nc.jetstream = lambda: fake_js  # type: ignore[method-assign]

    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)
    monkeypatch.setattr(nats_adapter_module, "_RECONNECT_VALIDATE_RETRY_DELAYS_SECONDS", (0.01, 0.01))
    logger = logging.getLogger("tests.nats.reconnect.validate")
    closed_events: list[Optional[BaseException]] = []
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="agent-topo", jetstream_enabled=True),
        mapper=NatsSubjectMapper(team_id="team_1"),
        logger=logger,
        on_unexpected_close=lambda exc: closed_events.append(exc),
    )

    outcomes: list[Optional[Exception]] = [
        None,  # initial connect()
        # First reconnect: all 3 attempts fail transiently -> warn once, stay open.
        ServiceUnavailableError(code=503, description="JetStream system temporarily unavailable"),
        ServiceUnavailableError(code=503, description="JetStream system temporarily unavailable"),
        ServiceUnavailableError(code=503, description="JetStream system temporarily unavailable"),
        # Second reconnect (C11): transient error on attempt 1, then NatsTopologyMismatch on attempt 2 -> close.
        ServiceUnavailableError(code=503, description="JetStream system temporarily unavailable"),
        NatsTopologyMismatch("Stream TEAM_1_WORK is missing; start the topology owner first."),
    ]

    async def validate_behavior() -> None:
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome

    monkeypatch.setattr(adapter, "validate_streams", validate_behavior)
    await adapter.connect()

    # Persistent transient errors exhaust retries, log one warning, and keep the connection open.
    with caplog.at_level(logging.WARNING, logger=logger.name):
        await fake_nc._callbacks["reconnected_cb"]()
        assert adapter._lifecycle.validate_task is not None
        await asyncio.wait_for(adapter._lifecycle.validate_task, timeout=2.0)
    assert fake_nc.is_closed is False
    assert closed_events == []
    warnings = [r for r in caplog.records if "event=nats_reconnect_topology_check_failed" in r.getMessage()]
    assert len(warnings) == 1

    # Transient failure followed by NatsTopologyMismatch on retry closes unexpectedly and notifies once.
    await fake_nc._callbacks["reconnected_cb"]()
    assert adapter._lifecycle.validate_task is not None
    await asyncio.wait_for(adapter._lifecycle.validate_task, timeout=2.0)
    await asyncio.sleep(0.05)
    assert fake_nc.is_closed is True
    assert len(closed_events) == 1
    assert isinstance(closed_events[0], NatsTopologyMismatch)


@pytest.mark.asyncio
async def test_initial_connect_thins_warnings_and_aborts_on_repeated_credential_refusal(
    monkeypatch, caplog
) -> None:
    """C12: initial connect uses thinned WARNING logs without tracebacks and stops on 2nd auth refusal."""

    import nats.aio.client as nats_client

    # Part 1: unreachable server retries log thinned WARNING without traceback.
    fake_nc_down = _FakeNatsClient()

    async def connect_unreachable(**kwargs: Any) -> None:
        fake_nc_down.options = {"allow_reconnect": True, "max_reconnect_attempts": kwargs["max_reconnect_attempts"]}
        error_cb = kwargs["error_cb"]
        for _ in range(35):
            await error_cb(ConnectionRefusedError("connection refused"))
        raise NoServersError

    fake_nc_down.connect = connect_unreachable  # type: ignore[method-assign]
    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc_down)
    logger = logging.getLogger("tests.nats.initial_connect")
    unexpected: list[Optional[BaseException]] = []
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="startup-1", jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_1"),
        logger=logger,
        on_unexpected_close=lambda exc: unexpected.append(exc),
    )

    with caplog.at_level(logging.WARNING, logger=logger.name):
        with pytest.raises(NoServersError):
            await adapter.connect()

    connect_logs = [r for r in caplog.records if "event=nats_connect_failed" in r.getMessage()]
    assert len(connect_logs) == 2
    assert all(r.levelno == logging.WARNING and r.exc_info is None for r in connect_logs)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert unexpected == []

    # Part 2: repeated credential refusal during initial connect sets allow_reconnect=False on 2nd refusal.
    caplog.clear()
    fake_nc_auth = _FakeNatsClient()
    attempts = 0

    async def connect_bad_auth(**kwargs: Any) -> None:
        nonlocal attempts
        fake_nc_auth.options = {"allow_reconnect": True, "max_reconnect_attempts": kwargs["max_reconnect_attempts"]}
        error_cb = kwargs["error_cb"]
        for _ in range(10):
            attempts += 1
            err = NatsError("nats: 'Authorization Violation'")
            await error_cb(err)
            if not fake_nc_auth.options["allow_reconnect"]:
                raise err
        raise NoServersError

    fake_nc_auth.connect = connect_bad_auth  # type: ignore[method-assign]
    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc_auth)

    with caplog.at_level(logging.WARNING, logger=logger.name):
        with pytest.raises(NatsError, match="Authorization Violation"):
            await adapter.connect()

    assert attempts == 2
    assert fake_nc_auth.options["allow_reconnect"] is False
    assert any("event=nats_connect_aborted" in r.getMessage() for r in caplog.records)
    assert not [r for r in caplog.records if r.exc_info is not None]
    assert unexpected == []


def test_unexpected_close_signal_watchdog_forces_exit_on_stuck_cleanup_and_cancels_on_normal_exit() -> None:
    logger = logging.getLogger("tests.nats.signal")
    forced: list[int] = []
    stopped: list[bool] = []
    signal = UnexpectedCloseSignal(
        force_exit_after_seconds=0.05,
        force_exit_fn=lambda code: forced.append(code),
    )
    handler = signal.make_handler(
        logger,
        event="test_process_nats_closed",
        stop=lambda: stopped.append(True),
    )

    handler(AuthorizationError())
    # Repeated invocation is idempotent.
    handler(AuthorizationError())
    assert signal.triggered is True
    assert isinstance(signal.error, AuthorizationError)
    assert stopped == [True]

    # Wait past the short grace period without cancelling -> watchdog triggers force_exit(1).
    import time

    deadline = time.monotonic() + 1.0
    while not forced and time.monotonic() < deadline:
        time.sleep(0.01)
    assert forced == [1]

    # When cancelled on normal exit, watchdog never fires.
    forced2: list[int] = []
    signal2 = UnexpectedCloseSignal(
        force_exit_after_seconds=0.08,
        force_exit_fn=lambda code: forced2.append(code),
    )
    handler2 = signal2.make_handler(
        logger,
        event="test_process_nats_closed",
        stop=lambda: None,
    )
    handler2(AuthorizationError())
    signal2.cancel_deadline()
    time.sleep(0.12)
    assert forced2 == []


@pytest.mark.asyncio
async def test_initial_connect_fails_within_bound_on_unreachable_port() -> None:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(
            servers=[f"nats://127.0.0.1:{unused_port}"],
            jetstream_enabled=False,
            initial_connect_max_reconnect_attempts=2,
            reconnect_time_wait_seconds=0.05,
        ),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    with pytest.raises(NoServersError):
        await asyncio.wait_for(adapter.connect(), timeout=5.0)


def test_team_comms_gives_the_unexpected_close_handler_to_its_adapter_before_and_after_creating_it() -> None:
    """Agents install the handler before connect() creates the adapter lazily (custom_tools.comms_tools)."""

    from custom_tools.comms_tools import TeamComms

    def handler(_exc: Optional[BaseException]) -> None:
        return None

    def other(_exc: Optional[BaseException]) -> None:
        return None

    comms = TeamComms(team_id="team_close")
    comms.set_unexpected_close_handler(handler)
    adapter = comms._ensure_nats_adapter()
    assert adapter._on_unexpected_close is handler
    comms.set_unexpected_close_handler(other)
    assert adapter._on_unexpected_close is other


@pytest.mark.asyncio
async def test_connect_cancellation_closes_client_deliberately_in_adapter_and_gateway_runtime(
    monkeypatch,
) -> None:
    """F4: CancelledError during connect()/validate_streams/subscribe_route closes with deliberate_close=True."""

    from assistant_gateway.nats_manager_runtime import (
        NatsGatewayManagerRuntime,
        NatsGatewayManagerRuntimeSettings,
    )

    fake_nc = _FakeNatsClient()
    unexpected: list[Optional[BaseException]] = []

    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="cancel-1", jetstream_enabled=True),
        mapper=NatsSubjectMapper(team_id="team_1"),
        on_unexpected_close=lambda exc: unexpected.append(exc),
    )

    async def _cancel_validate() -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(adapter, "validate_streams", _cancel_validate)

    with pytest.raises(asyncio.CancelledError):
        await adapter.connect()

    assert fake_nc.is_closed is True
    assert adapter._lifecycle.deliberate_close is True
    assert unexpected == []

    # Gateway runtime connect() cancellation during subscribe_route also closes adapter deliberately.
    fake_nc2 = _FakeNatsClient()
    unexpected2: list[Optional[BaseException]] = []
    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc2)
    runtime = NatsGatewayManagerRuntime(
        settings=NatsGatewayManagerRuntimeSettings(
            instance_name="gw_cancel",
            response_route="user_response_queue",
            team_id="team_1",
            servers=("nats://127.0.0.1:4222",),
            name="gw_cancel-gateway",
            subject_prefix="ua",
            jetstream_enabled=True,
            storage="file",
            replicas=1,
            ack_wait_seconds=3600.0,
            max_deliver=5,
            duplicate_window_seconds=600.0,
            work_max_age_seconds=604800.0,
            process_consumer_inactive_threshold_seconds=300.0,
            user=None,
            password=None,
            credentials_file=None,
        ),
        on_unexpected_close=lambda exc: unexpected2.append(exc),
    )
    monkeypatch.setattr(runtime._adapter, "reconcile_streams", lambda: asyncio.sleep(0))

    async def _cancel_subscribe(**_kwargs: Any) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(runtime._adapter, "subscribe_route", _cancel_subscribe)

    with pytest.raises(asyncio.CancelledError):
        await runtime.connect(on_response=lambda _e: asyncio.sleep(0))

    assert fake_nc2.is_closed is True
    assert runtime._adapter._lifecycle.deliberate_close is True
    assert unexpected2 == []


@pytest.mark.asyncio
async def test_dead_letter_publish_waits_for_connection_and_pull_runner_deliver_handles_closed_and_disconnected(
    monkeypatch,
) -> None:
    """F5: _publish_dead_letter uses _wait_until_connected_for_publish; PullRunner._deliver stops on
    ConnectionClosedError and skips term() when set_aside fails while disconnected."""

    fake_nc = _FakeNatsClient()
    fake_js = _FakeJetStream()
    fake_nc.jetstream = lambda: fake_js  # type: ignore[method-assign]
    fake_nc.max_payload = 1024 * 1024

    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)
    monkeypatch.setattr(nats_adapter_module, "PUBLISH_RECONNECT_WAIT_SECONDS", 0.05)

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="dlq-wait", jetstream_enabled=True),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    monkeypatch.setattr(adapter, "validate_streams", lambda: asyncio.sleep(0))
    await adapter.connect()

    # While disconnected for longer than the wait, _publish_dead_letter refuses without buffering raw record.
    fake_nc.is_connected = False
    fake_nc.is_reconnecting = True
    await fake_nc._callbacks["disconnected_cb"]()
    raw_msg = SimpleNamespace(
        data=b"bad-bytes",
        subject="team_1.agent.a.work",
        headers={},
        metadata=SimpleNamespace(num_delivered=5, sequence=SimpleNamespace(stream=9), stream="WORK"),
        is_acked=False,
    )
    stored = await adapter._set_aside(raw_msg, reason="handler_failed", error="boom", subscription_name="sub")
    assert stored is False
    assert fake_js.published == []
    await adapter.close()

    # PullRunner._deliver: ConnectionClosedError stops runner cleanly without term/nak.
    stopped: list[tuple[str, Optional[BaseException]]] = []
    termed: list[bool] = []
    naked: list[bool] = []

    class _Msg:
        def __init__(self, num_delivered: int) -> None:
            self.is_acked = False
            self.metadata = SimpleNamespace(num_delivered=num_delivered)

        async def term(self) -> None:
            termed.append(True)

        async def nak(self, delay: Optional[float] = None) -> None:
            del delay
            naked.append(True)

    async def _raise_closed(_msg: Any) -> None:
        raise ConnectionClosedError

    runner = PullRunner(
        name="deliver-closed",
        jetstream=None,
        stream_name="WORK",
        consumer_config=SimpleNamespace(durable_name="d_deliver", max_deliver=3),
        policy=FetchPolicy.CONTINUOUS,
        ready=None,
        callback=_raise_closed,
        is_closing=lambda: False,
        logger=logging.getLogger("tests.nats.deliver_closed"),
        is_connected=lambda: True,
        on_stopped=lambda name, exc: stopped.append((name, exc)),
    )
    await runner._deliver(_Msg(num_delivered=3))
    assert isinstance(runner._connection_closed_error, ConnectionClosedError)
    assert termed == [] and naked == []

    # Final delivery whose set_aside fails while disconnected skips message.term().
    async def _raise_reconnecting(_msg: Any) -> None:
        raise TransportReconnectingError()

    async def _failed_set_aside(_msg: Any, _reason: str, _error: str) -> bool:
        return False

    runner2 = PullRunner(
        name="deliver-disconnected",
        jetstream=None,
        stream_name="WORK",
        consumer_config=SimpleNamespace(durable_name="d_deliver2", max_deliver=3),
        policy=FetchPolicy.CONTINUOUS,
        ready=None,
        callback=_raise_reconnecting,
        is_closing=lambda: False,
        logger=logging.getLogger("tests.nats.deliver_disconnected"),
        is_connected=lambda: False,
        set_aside=_failed_set_aside,
    )
    await runner2._deliver(_Msg(num_delivered=3))
    assert termed == [] and naked == []


@pytest.mark.asyncio
async def test_close_awaits_force_close_task_handles_self_close_and_aborting_blocks_reconnect_and_publish(
    monkeypatch,
) -> None:
    """F6 & F7: close() awaits in-flight force_close_task (does not cancel mid-_close()), excludes
    current_task when an async unexpected-close handler calls close(), aborting blocks reconnect/publish,
    and concurrent close during before_send() raises TransportClosedBeforeSendError (not AttributeError)."""

    from custom_transport import send_barrier

    close_started = asyncio.Event()
    release_close = asyncio.Event()
    close_completed = False

    class _SlowCloseClient(_FakeNatsClient):
        async def close(self) -> None:
            nonlocal close_completed
            close_started.set()
            await release_close.wait()
            close_completed = True
            await super().close()

    fake_nc = _SlowCloseClient()
    import nats.aio.client as nats_client

    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc)

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="abort-close", jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    await adapter.connect()

    # Trigger unexpected abort close and verify aborting state is treated as disconnected and ignores reconnect.
    adapter._close_unexpectedly(adapter._lifecycle, fake_nc, AuthorizationError())
    assert adapter.connected is False
    await adapter._handle_nats_reconnected(adapter._lifecycle)
    assert adapter.connected is False

    await asyncio.wait_for(close_started.wait(), timeout=2.0)
    close_task = asyncio.create_task(adapter.close())
    await asyncio.sleep(0.02)
    assert not close_task.done()
    release_close.set()
    await asyncio.wait_for(close_task, timeout=2.0)
    assert close_completed is True

    # Async unexpected-close handler calling await adapter.close() from inside force_close_task must not self-cancel.
    fake_nc2 = _FakeNatsClient()
    monkeypatch.setattr(nats_client, "Client", lambda: fake_nc2)
    handler_finished = asyncio.Event()
    adapter2: Optional[NatsTransportAdapter] = None

    async def _async_close_handler(_exc: Optional[BaseException]) -> None:
        assert adapter2 is not None
        await adapter2.close()
        handler_finished.set()

    adapter2 = NatsTransportAdapter(
        config=NatsTransportConfig(name="self-close", jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_1"),
        on_unexpected_close=_async_close_handler,
    )
    await adapter2.connect()
    adapter2._close_unexpectedly(adapter2._lifecycle, fake_nc2, AuthorizationError())
    await asyncio.wait_for(handler_finished.wait(), timeout=2.0)

    # F7 / C18: close() finishing while publish_subject is suspended inside before_send()
    # must raise TransportClosedBeforeSendError and never resurrect a closed adapter.
    created_clients: list[_FakeNatsClient] = []

    def _new_fake_client() -> _FakeNatsClient:
        client = _FakeNatsClient()
        created_clients.append(client)
        return client

    monkeypatch.setattr(nats_client, "Client", _new_fake_client)
    adapter3 = NatsTransportAdapter(
        config=NatsTransportConfig(name="before-send-race", jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    await adapter3.connect()
    assert len(created_clients) == 1

    async def _close_during_barrier() -> None:
        await adapter3.close()

    monkeypatch.setattr(send_barrier, "_BEFORE_SEND", _close_during_barrier)
    with pytest.raises(TransportClosedBeforeSendError):
        await adapter3.publish_subject(
            subject="team_1.ops",
            envelope=_sample_envelope(),
            options=TransportPublishOptions(durable=False),
        )
    assert len(created_clients) == 1
    assert adapter3._nc is None
    assert adapter3.connected is False
    assert sum(len(client.published) for client in created_clients) == 0

    # Subsequent publish() on the deliberately closed adapter must also refuse to resurrect it.
    monkeypatch.setattr(send_barrier, "_BEFORE_SEND", None)
    with pytest.raises(TransportClosedBeforeSendError):
        await adapter3.publish(
            envelope=_sample_envelope(),
            routing_key="ops",
            options=TransportPublishOptions(durable=False),
        )
    assert len(created_clients) == 1
    assert adapter3._nc is None

    # Explicit connect() starts a new lifecycle after close(), and while close() is awaiting
    # validate_task (deliberate_close=True, _closing still False), connected is False and
    # _wait_until_connected_for_publish() fails closed immediately.
    await adapter3.connect()
    assert len(created_clients) == 2
    assert adapter3.connected is True
    validate_started = asyncio.Event()
    release_validate = asyncio.Event()

    async def _slow_validate() -> None:
        validate_started.set()
        try:
            await release_validate.wait()
        except asyncio.CancelledError:
            await release_validate.wait()

    adapter3._lifecycle.validate_task = asyncio.create_task(_slow_validate())
    await asyncio.wait_for(validate_started.wait(), timeout=2.0)
    pending_close = asyncio.create_task(adapter3.close())
    await asyncio.sleep(0)
    assert adapter3._lifecycle.deliberate_close is True
    assert adapter3._closing is False
    assert adapter3.connected is False
    with pytest.raises(TransportClosedBeforeSendError):
        await adapter3._wait_until_connected_for_publish()
    release_validate.set()
    await asyncio.wait_for(pending_close, timeout=2.0)
    assert len(created_clients) == 2
    assert sum(len(client.published) for client in created_clients) == 0

    # A never-connected adapter (deliberate_close=False) still lazily connects on first publish.
    adapter4 = NatsTransportAdapter(
        config=NatsTransportConfig(name="lazy-connect", jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    await adapter4.publish(
        envelope=_sample_envelope(),
        routing_key="ops",
        options=TransportPublishOptions(durable=False),
    )
    assert len(created_clients) == 3
    assert len(created_clients[-1].published) == 1
    await adapter4.close()


def test_universal_agent_wires_unexpected_close_handler_and_evaluates_callable_extra_fields(caplog) -> None:
    """F11 & F14: UniversalAgent.set_transport_closed_handler reaches TeamComms -> NatsTransportAdapter,
    and UnexpectedCloseSignal.make_handler evaluates callable extra_fields at close time."""

    from custom_agents.strands_agent import UniversalAgent
    from custom_tools.comms_tools import TeamComms

    agent = UniversalAgent.model_construct(
        id="temp_auto_id",
        team_comms=TeamComms(team_id="team_wire"),
    )

    signal = UnexpectedCloseSignal(force_exit_after_seconds=0.0)
    handler = signal.make_handler(
        logging.getLogger("tests.nats.f14"),
        event="agent_nats_close",
        stop=lambda: None,
        extra_fields={"agent_id": lambda: agent.id},
    )
    agent.set_transport_closed_handler(handler)
    adapter = agent.team_comms._ensure_nats_adapter()
    assert adapter._on_unexpected_close is handler

    # Simulate assign_partition_agent_id updating agent.id after handler registration.
    agent.id = "partitioned_worker_42"
    with caplog.at_level(logging.ERROR):
        handler(AuthorizationError())
    assert "agent_id=partitioned_worker_42" in caplog.text
    assert "temp_auto_id" not in caplog.text


@pytest.mark.asyncio
async def test_gateway_manager_client_close_clears_lifecycle_connected_even_if_runtime_close_raises() -> None:
    """F16: GatewayManagerClient.close() clears _lifecycle_connected even when _runtime.close() raises."""

    from assistant_gateway.application.manager_client import (
        GatewayManagerClient,
        GatewayManagerClientSettings,
    )

    class _FailingCloseRuntime:
        def __init__(self) -> None:
            self.connected = False
            self.publish_calls = 0

        async def connect(self, **_kwargs: Any) -> None:
            self.connected = True

        async def close(self) -> None:
            self.connected = False
            raise RuntimeError("message_host close failed")

        async def publish_durable(self, envelope: MessageEnvelope, *, routing_key: str) -> None:
            del envelope, routing_key
            self.publish_calls += 1

    runtime = _FailingCloseRuntime()
    client = GatewayManagerClient(
        settings=GatewayManagerClientSettings(
            instance_name="inst_f16",
            team_id="team_f16",
            user_display_name="User",
            manager_named_agent_type="TeamArchitect",
            response_route="user_response_queue",
            initial_manager_id="manager_1",
        ),
        id_generator=SimpleNamespace(new_correlation_id=lambda: "corr_1"),  # type: ignore[arg-type]
        logger=logging.getLogger("tests.nats.f16"),
    )
    client.set_runtime(runtime, use_for_outbound=True)  # type: ignore[arg-type]
    await client.connect()
    assert client._lifecycle_connected is True

    with pytest.raises(RuntimeError, match="message_host close failed"):
        await client.close()

    assert client._lifecycle_connected is False
    with pytest.raises(RuntimeError, match="Gateway is not connected"):
        await client.publish_durable(_sample_envelope(), routing_key="manager_1")
    assert runtime.publish_calls == 0


@pytest.mark.asyncio
async def test_f18_polish_pull_runner_recover_closed_consumer_info_unsubscribe_and_all_auth_markers() -> None:
    """F18: _recover_from_fetch_error stops on ConnectionClosedError, fetch_dead_letters unsubscribes on
    consumer_info error, and all three credential refusal markers are recognized."""

    from custom_transport.nats_adapter import _CREDENTIAL_REFUSAL_MARKERS, _is_credential_refusal

    # 1. All 3 credential refusal markers trigger _is_credential_refusal.
    assert len(_CREDENTIAL_REFUSAL_MARKERS) == 3
    for marker in _CREDENTIAL_REFUSAL_MARKERS:
        assert _is_credential_refusal(NatsError(f"nats: '{marker}'")) is True
    assert _is_credential_refusal(AuthorizationError()) is True
    assert _is_credential_refusal(NatsError("temporary network reset")) is False

    # 2. PullRunner._recover_from_fetch_error stops cleanly on ConnectionClosedError (directly and during recreate).
    from nats.js.errors import NotFoundError
    import custom_transport.nats_pull as nats_pull_module

    class _ClosedRecreateJS:
        async def consumer_info(self, *_args: Any, **_kwargs: Any) -> Any:
            raise ConnectionClosedError

    runner = PullRunner(
        name="recover-closed",
        jetstream=_ClosedRecreateJS(),
        stream_name="WORK",
        consumer_config=SimpleNamespace(durable_name="d_recover", max_deliver=5),
        policy=FetchPolicy.CONTINUOUS,
        ready=None,
        callback=lambda _m: asyncio.sleep(0),
        is_closing=lambda: False,
        logger=logging.getLogger("tests.nats.recover_closed"),
    )
    assert await runner._recover_from_fetch_error(ConnectionClosedError(), failures=1, quiet=None) is True
    assert isinstance(runner._connection_closed_error, ConnectionClosedError)

    runner2 = PullRunner(
        name="recover-recreate-closed",
        jetstream=_ClosedRecreateJS(),
        stream_name="WORK",
        consumer_config=SimpleNamespace(durable_name="d_recover2", max_deliver=5),
        policy=FetchPolicy.CONTINUOUS,
        ready=None,
        callback=lambda _m: asyncio.sleep(0),
        is_closing=lambda: False,
        logger=logging.getLogger("tests.nats.recover_recreate_closed"),
    )
    orig_backoff = nats_pull_module._ERROR_BACKOFF_SECONDS
    nats_pull_module._ERROR_BACKOFF_SECONDS = (0.0,)
    try:
        assert await runner2._recover_from_fetch_error(NotFoundError(), failures=1, quiet=None) is True
    finally:
        nats_pull_module._ERROR_BACKOFF_SECONDS = orig_backoff
    assert isinstance(runner2._connection_closed_error, ConnectionClosedError)

    # 3. fetch_dead_letters drops and unsubscribes cached subscription when consumer_info raises.
    unsubscribed = False

    class _CachedSub:
        async def unsubscribe(self) -> None:
            nonlocal unsubscribed
            unsubscribed = True

    class _FailingInfoJS:
        async def consumer_info(self, stream: str, durable: str) -> Any:
            del stream, durable
            raise ConnectionClosedError

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(jetstream_enabled=True),
        mapper=NatsSubjectMapper(team_id="team_1"),
    )
    adapter._js = _FailingInfoJS()
    durable = adapter.mapper.durable_name("dead_letter_watch")
    adapter._dead_letter_subscriptions[durable] = _CachedSub()

    with pytest.raises(ConnectionClosedError):
        await adapter.fetch_dead_letters(consumer_route="dead_letter_watch")

    assert durable not in adapter._dead_letter_subscriptions
    assert unsubscribed is True
