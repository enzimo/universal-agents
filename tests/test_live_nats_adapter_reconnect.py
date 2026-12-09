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

from custom_messages.wire.partitions import account_mappings
from custom_transport.nats_adapter import (
    NatsJwtCredentialSource,
    NatsTransportAdapter,
    NatsTransportConfig,
)
from custom_transport.protocol1.nats_jwt import NatsSigningKey, encode_user_jwt
from custom_transport.protocol1.nats_operator import (
    AUTHORITY_SYS_RUNTIME,
    BundledNatsOperatorKeys,
    NatsAccountSigningKeys,
    ensure_bundled_nats_operator_keys,
    sign_system_user_jwt,
)
from docker.nats_service import write_local_nats_server_config
from installation_authority.revocation import AccountBaseClaims, OperatorModeRevoker
from runtime_settings.instance_layout import InstanceLayout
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

    def __init__(self, folder: Path, *, operator_mode: bool = False) -> None:
        executable = shutil.which("nats-server")
        assert executable is not None
        self.executable = executable
        self.folder = folder
        self.store_dir = folder / "store"
        self.config_path = folder / "nats.conf"
        self.port: Optional[int] = None
        self.process: Optional[subprocess.Popen[bytes]] = None
        self._start_index = 0
        self.operator_mode = operator_mode
        self.operator_keys: Optional[BundledNatsOperatorKeys] = None
        self.signing_keys: Optional[NatsAccountSigningKeys] = None
        if operator_mode:
            self._write_operator_config(fresh_keys=True)
        else:
            self.write_config()

    def write_config(self) -> None:
        lines = [
            f'jetstream {{ store_dir: "{self.store_dir}" }}',
        ]
        self.config_path.write_text("\n".join(lines) + "\n")

    def _write_operator_config(self, *, fresh_keys: bool = False) -> None:
        if fresh_keys or self.operator_keys is None or self.signing_keys is None:
            inst_dir = self.folder / f"instance-{self._start_index}"
            op_keys, sign_keys, _ = ensure_bundled_nats_operator_keys(InstanceLayout.at(inst_dir))
            self.operator_keys = op_keys
            self.signing_keys = sign_keys
        service_root = self.folder / f"nats-op-{self._start_index}"
        self.config_path = write_local_nats_server_config(
            service_root,
            operator_keys=self.operator_keys,
            account_signing_keys=self.signing_keys,
            partitions=8,
        )

    def rotate_operator_keys(self) -> None:
        """Replace operator/account keys before restart so previously issued JWTs fail auth."""
        assert self.operator_mode
        self._write_operator_config(fresh_keys=True)

    def issue_user(self, name: str) -> tuple[NatsSigningKey, NatsJwtCredentialSource]:
        assert self.signing_keys is not None
        user_key = NatsSigningKey.generate("user")
        token = encode_user_jwt(
            self.signing_keys.signing_key,
            self.signing_keys.account_public_key,
            user_key.public_key,
            name,
            {"publish": [">"], "subscribe": [">"]},
            issued_at=int(time.time()),
            expires_at=int(time.time()) + 300,
        )
        return user_key, NatsJwtCredentialSource(token, user_key)

    async def revoke_user(self, user_public_key: str) -> None:
        assert self.operator_keys is not None and self.signing_keys is not None
        sys_jwt, _ = sign_system_user_jwt(self.operator_keys, lifetime_seconds=120)
        sys_source = NatsJwtCredentialSource(sys_jwt, self.operator_keys.system_user_key)
        sys_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[self.url],
                name="live-test-sys",
                jetstream_enabled=False,
                credential_source=sys_source,
                reply_inbox_runtime=AUTHORITY_SYS_RUNTIME,
            )
        )
        await sys_adapter.connect()
        try:
            assert sys_adapter.nats_connection is not None
            revoker = OperatorModeRevoker(
                self.operator_keys.operator_signing_key,
                AccountBaseClaims(
                    account_public_key=self.signing_keys.account_public_key,
                    signing_keys=(self.signing_keys.signing_public_key,),
                    mappings=account_mappings(8),
                ),
                sys_adapter.nats_connection,
            )
            outcome = await revoker.revoke(user_public_key, revoke_until=int(time.time()) + 300)
            assert outcome.revoked is True
        finally:
            await sys_adapter.close()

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
    """I2 + C07: live operator-mode revocation closes the client once and invokes the handler once;
    deliberate close does not."""
    server = _RestartableNatsServer(tmp_path, operator_mode=True)
    unexpected_closes: list[Optional[BaseException]] = []
    deliberate_closes: list[Optional[BaseException]] = []
    adapter: Optional[NatsTransportAdapter] = None
    adapter2: Optional[NatsTransportAdapter] = None
    try:
        url = server.start()
        user_key_1, source_1 = server.issue_user("live-i2-1")
        _user_key_2, source_2 = server.issue_user("live-i2-2")
        adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-i2",
                credential_source=source_1,
                jetstream_enabled=False,
                reconnect_time_wait_seconds=0.05,
            ),
            team_id="team_i2",
            on_unexpected_close=lambda exc: unexpected_closes.append(exc),
        )
        await adapter.connect()
        assert adapter.connected is True

        # Revoke user_key_1 on the live operator-mode server via $SYS.REQ.CLAIMS.UPDATE.
        await server.revoke_user(user_key_1.public_key)

        await _wait_until(lambda: len(unexpected_closes) == 1, timeout=8.0)
        await asyncio.sleep(0.2)
        assert len(unexpected_closes) == 1
        assert unexpected_closes[0] is not None
        assert isinstance(unexpected_closes[0], AuthorizationError) or (
            "authorization" in str(unexpected_closes[0]).lower()
            or "revoked" in str(unexpected_closes[0]).lower()
        )
        assert adapter.connected is False

        # Deliberate close on a healthy client must never invoke the handler.
        adapter2 = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-i2-deliberate",
                credential_source=source_2,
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
    """C02: when nats-server restarts after an outage with rotated operator keys,
    repeated credential refusals during reconnect close the client and invoke the handler once."""
    server = _RestartableNatsServer(tmp_path, operator_mode=True)
    unexpected_closes: list[Optional[BaseException]] = []
    adapter: Optional[NatsTransportAdapter] = None
    try:
        url = server.start()
        _user_key, source_1 = server.issue_user("live-c02")
        adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-c02",
                credential_source=source_1,
                jetstream_enabled=False,
                reconnect_time_wait_seconds=0.05,
            ),
            team_id="team_c02",
            on_unexpected_close=lambda exc: unexpected_closes.append(exc),
        )
        await adapter.connect()
        assert adapter.connected is True

        # Outage first, then server returns with a different operator/account keypair.
        server.stop()
        await _wait_until(lambda: not adapter.connected, timeout=5.0)
        server.rotate_operator_keys()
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

    server = _RestartableNatsServer(tmp_path, operator_mode=True)
    unexpected_closes: list[Optional[BaseException]] = []
    adapter: Optional[NatsTransportAdapter] = None
    try:
        url = server.start()
        rogue_account = NatsSigningKey.generate("account")
        rogue_user = NatsSigningKey.generate("user")
        rogue_jwt = encode_user_jwt(
            rogue_account,
            rogue_account.public_key,
            rogue_user.public_key,
            "live-c12-bad-auth",
            {"publish": [">"], "subscribe": [">"]},
            issued_at=int(time.time()),
            expires_at=int(time.time()) + 300,
        )
        adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[url],
                name="live-c12-bad-auth",
                credential_source=NatsJwtCredentialSource(rogue_jwt, rogue_user),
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
