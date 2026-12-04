"""Live NATS tests for unlimited reconnect, accurate connected state, publish wait,
and unexpected-close handling against a real nats-server.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Optional

import pytest
from nats.errors import AuthorizationError

from custom_transport.nats_adapter import (
    NatsTransportAdapter,
    NatsTransportConfig,
)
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


async def _wait_until(predicate, *, timeout: float = 10.0, interval: float = 0.05) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    assert predicate()


async def test_live_adapter_reconnects_after_outage_longer_than_old_window(
    tmp_path: Path,
) -> None:
    """I1 + C04 + TST-4: adapter survives an outage exceeding the old 60-attempt window,
    reports connected=False during the outage, reconnects cleanly when NATS returns,
    and PullRunner resumes JetStream delivery and acknowledgment."""
    import logging
    from types import SimpleNamespace

    from nats.js.api import AckPolicy, ConsumerConfig, DeliverPolicy, StorageType, StreamConfig

    from custom_transport.base import FetchPolicy
    from custom_transport.nats_adapter import DEFAULT_INITIAL_CONNECT_MAX_RECONNECT_ATTEMPTS
    from custom_transport.nats_pull import PullRunner

    server = _RestartableNatsServer(tmp_path)
    unexpected_closes: list[Optional[BaseException]] = []
    adapter: Optional[NatsTransportAdapter] = None
    runner: Optional[PullRunner] = None
    try:
        url = server.start()
        adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-i1",
                jetstream_enabled=True,
                reconnect_time_wait_seconds=0.05,
                max_reconnect_attempts=-1,
            ),
            team_id="team_i1",
            on_unexpected_close=lambda exc: unexpected_closes.append(exc),
        )
        await adapter.connect()
        assert adapter.connected is True
        js = adapter._js
        assert js is not None

        stream_name = "TEST_I1_OUTAGE"
        consumer_name = "test_i1_pull"
        subject = "test.i1.work"
        await js.add_stream(
            StreamConfig(name=stream_name, subjects=[subject], storage=StorageType.FILE)
        )
        await js.add_consumer(
            stream_name,
            ConsumerConfig(
                durable_name=consumer_name,
                filter_subject=subject,
                ack_policy=AckPolicy.EXPLICIT,
                deliver_policy=DeliverPolicy.ALL,
            ),
        )

        received: list[bytes] = []
        delivered_event = asyncio.Event()

        async def _on_msg(msg) -> None:
            received.append(bytes(msg.data))
            await msg.ack()
            delivered_event.set()

        runner = PullRunner(
            name="test:i1:pull",
            jetstream=js,
            stream_name=stream_name,
            consumer_config=SimpleNamespace(durable_name=consumer_name, max_deliver=5),
            policy=FetchPolicy.CONTINUOUS,
            ready=None,
            callback=_on_msg,
            is_closing=lambda: adapter.is_closing if adapter is not None else True,
            is_connected=lambda: adapter.connected if adapter is not None else False,
            is_closed=lambda: bool(adapter._nc is None or adapter._nc.is_closed) if adapter is not None else True,
            logger=logging.getLogger("test.live_i1"),
        )
        await runner.start()

        min_attempts = DEFAULT_INITIAL_CONNECT_MAX_RECONNECT_ATTEMPTS + 5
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

        server.start()
        await _wait_until(lambda: adapter.connected, timeout=10.0)
        assert adapter.connected is True
        assert unexpected_closes == []

        await js.publish(subject, b"recovered-after-outage")
        await asyncio.wait_for(delivered_event.wait(), timeout=15.0)
        assert received == [b"recovered-after-outage"]
        assert unexpected_closes == []

        await runner.unsubscribe()
        runner = None
        await adapter.close()
        adapter = None
        assert unexpected_closes == []
    finally:
        if runner is not None:
            await runner.unsubscribe()
        if adapter is not None:
            await adapter.close()
        server.stop()


async def test_live_unexpected_close_on_auth_reload_calls_handler_once_and_deliberate_close_does_not(
    tmp_path: Path,
) -> None:
    """I2 + C07: live SIGHUP credential rotation closes the client once and invokes the handler once;
    deliberate close does not."""
    server = _RestartableNatsServer(tmp_path, user="agent", password="secret-1")
    unexpected_closes: list[Optional[BaseException]] = []
    deliberate_closes: list[Optional[BaseException]] = []
    adapter: Optional[NatsTransportAdapter] = None
    adapter2: Optional[NatsTransportAdapter] = None
    try:
        url = server.start()
        adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-i2",
                user="agent",
                password="secret-1",
                jetstream_enabled=False,
                reconnect_time_wait_seconds=0.05,
            ),
            team_id="team_i2",
            on_unexpected_close=lambda exc: unexpected_closes.append(exc),
        )
        await adapter.connect()
        assert adapter.connected is True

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

        # Deliberate close on a healthy client must never invoke the handler.
        adapter2 = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-i2-deliberate",
                user="agent",
                password="secret-2",
                jetstream_enabled=False,
                reconnect_time_wait_seconds=0.05,
            ),
            team_id="team_i2",
            on_unexpected_close=lambda exc: deliberate_closes.append(exc),
        )
        await adapter2.connect()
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
            team_id="team_c02",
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
            team_id="team_c12",
            on_unexpected_close=lambda exc: unexpected_closes.append(exc),
        )
        with pytest.raises((AuthorizationError, NatsError)):
            await asyncio.wait_for(adapter.connect(), timeout=5.0)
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
