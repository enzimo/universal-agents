"""Live NATS tests for unlimited reconnect, accurate connected state, publish wait,
and unexpected-close handling against a real nats-server.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Optional

import pytest
from nats.errors import AuthorizationError

import custom_transport.nats_adapter as nats_adapter_module
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_transport.base import (
    ConsumerScope,
    FetchPolicy,
    InboundDelivery,
    SubscriptionDelivery,
    TransportPublishOptions,
    TransportReconnectingError,
)
from custom_transport.nats_adapter import (
    NatsTransportAdapter,
    NatsTransportConfig,
)
from custom_transport.subjects import NatsSubjectMapper
from tests.owned_processes import stop_owned_process

pytestmark = [
    pytest.mark.live,
    pytest.mark.integration,
    pytest.mark.nats,
    pytest.mark.asyncio,
    pytest.mark.skipif(shutil.which("nats-server") is None, reason="nats-server binary is not installed"),
]

_LISTENING = re.compile(r"Listening for client connections on 127\.0\.0\.1:(\d+)")
_READY = "Server is ready"


class _RestartableNatsServer:
    """Own nats-server process that can be stopped, reconfigured, reloaded, and restarted on the same port."""

    def __init__(self, folder: Path, *, user: Optional[str] = None, password: Optional[str] = None) -> None:
        executable = shutil.which("nats-server")
        assert executable is not None
        self.executable = executable
        self.folder = folder
        self.store_dir = folder / "store"
        self.config_path = folder / "nats.conf"
        self.port: Optional[int] = None
        self.process: Optional[subprocess.Popen[bytes]] = None
        self._start_index = 0
        self.write_config(user=user, password=password)

    def write_config(self, *, user: Optional[str] = None, password: Optional[str] = None) -> None:
        lines = [
            f'jetstream {{ store_dir: "{self.store_dir}" }}',
        ]
        if user is not None and password is not None:
            lines.append(f'authorization {{ user: "{user}", password: "{password}" }}')
        self.config_path.write_text("\n".join(lines) + "\n")

    @property
    def url(self) -> str:
        assert self.port is not None
        return f"nats://127.0.0.1:{self.port}"

    def start(self) -> str:
        self._start_index += 1
        log_path = self.folder / f"nats-{self._start_index}.log"
        port_arg = str(self.port) if self.port is not None else "-1"
        with log_path.open("w") as log:
            self.process = subprocess.Popen(
                [
                    self.executable,
                    "-js",
                    "-a",
                    "127.0.0.1",
                    "-p",
                    port_arg,
                    "-c",
                    str(self.config_path),
                ],
                stdout=log,
                stderr=log,
            )
        deadline = time.monotonic() + 8.0
        while True:
            text = log_path.read_text()
            listening = _LISTENING.search(text)
            if listening is not None and _READY in text:
                self.port = int(listening.group(1))
                return self.url
            if self.process.poll() is not None:
                pytest.fail(f"nats-server exited during start: {text}")
            if time.monotonic() >= deadline:
                self.stop()
                pytest.fail(f"nats-server did not become ready within 8s: {text}")
            time.sleep(0.02)

    def reload(self) -> None:
        assert self.process is not None
        self.process.send_signal(signal.SIGHUP)

    def stop(self) -> None:
        if self.process is not None:
            stop_owned_process(self.process, name=f"nats-server in {self.folder}")
            self.process = None


def _envelope(message_id: str) -> MessageEnvelope:
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    return MessageEnvelope(
        msg_header=MessageHeader(
            message_id=message_id,
            from_agent_id="lead_1",
            to_routing_path="worker_1",
        ),
        msg_meta=MessageMeta(),
        msg_content=ScheduledMessage(
            schedule_id=f"sched_{message_id}",
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement=f"ping {message_id}"),
        ),
    )


async def _wait_until(predicate, *, timeout: float = 10.0, interval: float = 0.05) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    assert predicate()


async def test_live_adapter_reconnects_after_outage_longer_than_old_window_and_receives(
    tmp_path: Path,
) -> None:
    """I1 + C04: adapter survives an outage exceeding the old 60-attempt window,
    reports connected=False during the outage, then publishes and receives via PullRunner."""
    server = _RestartableNatsServer(tmp_path)
    unexpected_closes: list[Optional[BaseException]] = []
    adapter: Optional[NatsTransportAdapter] = None
    try:
        url = server.start()
        mapper = NatsSubjectMapper(team_id="team_i1")
        adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-i1",
                reconnect_time_wait_seconds=0.05,
                max_reconnect_attempts=-1,
            ),
            mapper=mapper,
            on_unexpected_close=lambda exc: unexpected_closes.append(exc),
        )
        await adapter.connect(reconcile_topology=True)
        assert adapter.connected is True

        received: list[str] = []
        received_event = asyncio.Event()

        async def on_message(delivery: InboundDelivery) -> None:
            received.append(delivery.envelope.msg_header.message_id)
            await delivery.ack()
            received_event.set()

        subject = mapper.route_subject("worker_1", envelope=_envelope("probe"))
        await adapter.subscribe_subject(
            name="worker_mailbox",
            subject=subject,
            handler=on_message,
            delivery=SubscriptionDelivery.JETSTREAM_DURABLE,
            durable_name="worker_i1_mailbox",
            consumer_scope=ConsumerScope.ROUTE,
            consumer_role="worker_mailbox",
            fetch_policy=FetchPolicy.CONTINUOUS,
        )

        # Stop nats-server and wait until reconnect attempts strictly exceed the
        # old 60-attempt cap (61 failed attempts evicted the server under the old
        # setting) regardless of machine load.
        min_attempts = nats_adapter_module.DEFAULT_INITIAL_CONNECT_MAX_RECONNECT_ATTEMPTS + 5
        server.stop()
        await _wait_until(lambda: not adapter.connected, timeout=5.0)
        assert adapter.connected is False

        await _wait_until(
            lambda: adapter._lifecycle.reconnect_attempts > min_attempts,
            timeout=20.0,
        )
        assert adapter._lifecycle.reconnect_attempts > min_attempts
        assert adapter.connected is False
        assert adapter._nc is not None and not adapter._nc.is_closed
        assert unexpected_closes == []

        # Restart on the same port and store; adapter reconnects, publishes, and PullRunner receives.
        server.start()
        await _wait_until(lambda: adapter.connected, timeout=10.0)
        assert adapter.connected is True

        await adapter.publish_subject(
            subject=subject,
            envelope=_envelope("after-outage"),
            options=TransportPublishOptions(durable=True),
        )
        await asyncio.wait_for(received_event.wait(), timeout=10.0)
        assert received == ["after-outage"]
        assert unexpected_closes == []

        # Deliberate close must not fire the unexpected-close handler.
        await adapter.close()
        adapter = None
        assert unexpected_closes == []
    finally:
        if adapter is not None:
            await adapter.close()
        server.stop()


async def test_live_unexpected_close_on_auth_reload_calls_handler_once_and_deliberate_close_does_not(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """I2 + C07: live SIGHUP credential rotation closes the client once, invokes the handler once,
    stops PullRunner, and clears cached dead-letter subscriptions; deliberate close does not."""
    caplog.set_level(logging.INFO)
    server = _RestartableNatsServer(tmp_path, user="agent", password="secret-1")
    unexpected_closes: list[Optional[BaseException]] = []
    deliberate_closes: list[Optional[BaseException]] = []
    adapter: Optional[NatsTransportAdapter] = None
    adapter2: Optional[NatsTransportAdapter] = None
    try:
        url = server.start()
        mapper = NatsSubjectMapper(team_id="team_i2")
        adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-i2",
                user="agent",
                password="secret-1",
                reconnect_time_wait_seconds=0.05,
            ),
            mapper=mapper,
            on_unexpected_close=lambda exc: unexpected_closes.append(exc),
        )
        await adapter.connect(reconcile_topology=True)
        assert adapter.connected is True

        subject = mapper.route_subject("worker_2", envelope=_envelope("probe"))
        handle = await adapter.subscribe_subject(
            name="worker_i2_mailbox",
            subject=subject,
            handler=lambda delivery: delivery.ack(),
            delivery=SubscriptionDelivery.JETSTREAM_DURABLE,
            durable_name="worker_i2_mailbox",
            consumer_scope=ConsumerScope.ROUTE,
            consumer_role="worker_mailbox",
            fetch_policy=FetchPolicy.CONTINUOUS,
        )
        # Populate the dead-letter subscription cache on the real server.
        assert await adapter.fetch_dead_letters(consumer_route="dead_letter_watch", timeout_seconds=0.1) == []
        assert len(adapter._dead_letter_subscriptions) == 1

        # Rotate credentials on the live server via SIGHUP.
        server.write_config(user="agent", password="secret-2")
        server.reload()

        await _wait_until(lambda: len(unexpected_closes) == 1, timeout=8.0)
        await asyncio.sleep(0.2)
        assert len(unexpected_closes) == 1
        assert unexpected_closes[0] is not None
        assert isinstance(unexpected_closes[0], AuthorizationError) or (
            "authorization violation" in str(unexpected_closes[0]).lower()
        )
        assert adapter.connected is False
        assert adapter._dead_letter_subscriptions == {}
        runner_task = handle.raw_subscription.task
        assert runner_task is not None
        await asyncio.wait_for(runner_task, timeout=5.0)
        assert "event=nats_pull_connection_closed" in caplog.text

        # Deliberate close on a healthy client must never invoke the handler.
        adapter2 = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-i2-deliberate",
                user="agent",
                password="secret-2",
                reconnect_time_wait_seconds=0.05,
            ),
            mapper=mapper,
            on_unexpected_close=lambda exc: deliberate_closes.append(exc),
        )
        await adapter2.connect(reconcile_topology=False)
        await adapter2.close()
        adapter2 = None
        assert deliberate_closes == []
    finally:
        if adapter is not None:
            await adapter.close()
        if adapter2 is not None:
            await adapter2.close()
        server.stop()


async def test_live_repeated_auth_refusal_during_reconnect_closes_and_calls_handler_once(
    tmp_path: Path,
) -> None:
    """C02: when nats-server restarts after an outage with rotated credentials,
    repeated credential refusals during reconnect close the client and invoke the handler once."""
    server = _RestartableNatsServer(tmp_path, user="agent", password="secret-1")
    unexpected_closes: list[Optional[BaseException]] = []
    adapter: Optional[NatsTransportAdapter] = None
    try:
        url = server.start()
        adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-c02",
                user="agent",
                password="secret-1",
                jetstream_enabled=False,
                reconnect_time_wait_seconds=0.05,
            ),
            mapper=NatsSubjectMapper(team_id="team_c02"),
            on_unexpected_close=lambda exc: unexpected_closes.append(exc),
        )
        await adapter.connect()
        assert adapter.connected is True

        # Outage first, then server returns with a different password.
        server.stop()
        await _wait_until(lambda: not adapter.connected, timeout=5.0)
        server.write_config(user="agent", password="secret-2")
        server.start()

        await _wait_until(lambda: len(unexpected_closes) == 1, timeout=8.0)
        await asyncio.sleep(0.2)
        assert len(unexpected_closes) == 1
        assert adapter.connected is False
        assert adapter._nc is not None and adapter._nc.is_closed
        assert "authorization" in str(unexpected_closes[0]).lower()
    finally:
        if adapter is not None:
            await adapter.close()
        server.stop()


async def test_live_publish_blip_publishes_once_and_long_outage_raises_with_no_late_delivery(
    tmp_path: Path, monkeypatch
) -> None:
    """C05: a send during a short blip waits and publishes once; a send during a longer outage
    raises TransportReconnectingError and delivers nothing after NATS returns."""
    server = _RestartableNatsServer(tmp_path)
    adapter: Optional[NatsTransportAdapter] = None
    try:
        url = server.start()
        mapper = NatsSubjectMapper(team_id="team_c05")
        adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-c05",
                reconnect_time_wait_seconds=0.05,
            ),
            mapper=mapper,
        )
        await adapter.connect(reconcile_topology=True)
        subject = mapper.route_subject("worker_5", envelope=_envelope("probe"))
        work_stream = mapper.work_stream_name()

        # Case 1: blip shorter than the publish reconnect wait publishes once.
        monkeypatch.setattr(nats_adapter_module, "PUBLISH_RECONNECT_WAIT_SECONDS", 5.0)
        server.stop()
        await _wait_until(lambda: not adapter.connected, timeout=5.0)

        publish_task = asyncio.create_task(
            adapter.publish_subject(
                subject=subject,
                envelope=_envelope("blip-msg"),
                options=TransportPublishOptions(durable=True),
            )
        )
        await asyncio.sleep(0.25)
        server.start()
        await asyncio.wait_for(publish_task, timeout=8.0)
        assert adapter.connected is True
        info = await adapter._js.stream_info(work_stream)
        assert info.state.messages == 1

        # Case 2: outage longer than the wait raises TransportReconnectingError and delivers nothing later.
        monkeypatch.setattr(nats_adapter_module, "PUBLISH_RECONNECT_WAIT_SECONDS", 0.35)
        server.stop()
        await _wait_until(lambda: not adapter.connected, timeout=5.0)

        with pytest.raises(TransportReconnectingError):
            await adapter.publish_subject(
                subject=subject,
                envelope=_envelope("outage-msg"),
                options=TransportPublishOptions(durable=True),
            )

        server.start()
        await _wait_until(lambda: adapter.connected, timeout=8.0)
        await adapter._nc.flush(timeout=5.0)
        await asyncio.sleep(0.2)
        info_after = await adapter._js.stream_info(work_stream)
        # Still only the 1 message from Case 1 — the failed Case 2 send was never buffered or delivered.
        assert info_after.state.messages == 1
    finally:
        if adapter is not None:
            await adapter.close()
        server.stop()


async def test_live_initial_connect_aborts_after_two_credential_refusals(
    tmp_path: Path,
) -> None:
    """C12: wrong credentials at initial connect fail fast after 2 refusals instead of retrying 60 times."""
    from nats.errors import Error as NatsError

    server = _RestartableNatsServer(tmp_path, user="agent", password="correct-password")
    unexpected_closes: list[Optional[BaseException]] = []
    adapter: Optional[NatsTransportAdapter] = None
    try:
        url = server.start()
        adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-c12-bad-auth",
                user="agent",
                password="wrong-password",
                jetstream_enabled=False,
                initial_connect_max_reconnect_attempts=60,
                reconnect_time_wait_seconds=0.05,
            ),
            mapper=NatsSubjectMapper(team_id="team_c12"),
            on_unexpected_close=lambda exc: unexpected_closes.append(exc),
        )
        with pytest.raises((AuthorizationError, NatsError)):
            await asyncio.wait_for(adapter.connect(reconcile_topology=False), timeout=5.0)
        assert adapter._lifecycle.auth_refusals_since_connected == 2
        # The second refusal stops it; the socket drop nats-py reports after a refusal
        # may add one counted error in between, never another attempt.
        assert adapter._lifecycle.reconnect_attempts in (2, 3)
        assert adapter.connected is False
        assert unexpected_closes == []
    finally:
        if adapter is not None:
            await adapter.close()
        server.stop()
