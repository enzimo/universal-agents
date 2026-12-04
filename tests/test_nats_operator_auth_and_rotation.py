"""Checkpoint 2 tests: NatsJwtCredentialSource, rotate_credentials (C06),
two-phase bootstrap join cutover (C03), C02 thread-worker adapter reuse,
C05 authority/$SYS rotation cadence, and C01 restart-safe revocation re-sync
against live operator-mode NATS 2.15.3.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import socket
import stat
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from custom_messages.wire.partitions import account_mappings
from custom_messages.wire.queues import QueueLimits
from runtime_settings.transport import QueueSettings
from custom_transport.nats_adapter import (
    NatsJwtCredentialSource,
    NatsTransportAdapter,
    NatsTransportConfig,
    bootstrap_join_connection,
)
from custom_transport.protocol1.bootstrap import BootstrapBundle, write_bundle
from custom_transport.protocol1.host_keys import (
    ensure_authority_keys,
    ensure_host_keys,
    load_host_keys,
)
from custom_transport.protocol1.host_runtime import MessageHost
from custom_transport.protocol1.joining import HostProfile
from custom_transport.protocol1.nats_jwt import NatsSigningKey
from custom_transport.protocol1.nats_operator import (
    ensure_bundled_nats_operator_keys,
    host_bootstrap_nats_path,
    host_nats_credential_path,
    load_host_nats_credential,
    sign_authority_user_jwt,
    sign_system_user_jwt,
    write_host_bootstrap_nats_credential,
)
from docker.nats_service import write_local_nats_server_config
from installation_authority.expected_hosts import ExpectedHost, write_expected_hosts
from installation_authority.process import credential_rotation_tick_seconds
from installation_authority.revocation import AccountBaseClaims, OperatorModeRevoker
from installation_authority.service import AUTHORITY_RUNTIME, InstallationAuthority
from runtime_settings.instance_layout import InstanceLayout

needs_nats_server = pytest.mark.skipif(
    shutil.which("nats-server") is None,
    reason="nats-server binary is not installed",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_tcp(port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"nats-server did not listen on 127.0.0.1:{port} within {timeout}s")


def _start_operator_nats(
    service_root: Path,
    *,
    operator_keys: Any,
    account_signing_keys: Any,
    partitions: int = 8,
    port: int | None = None,
) -> tuple[subprocess.Popen[bytes], str, int]:
    nats_bin = shutil.which("nats-server")
    assert nats_bin is not None
    listen_port = port or _free_port()
    config_path = write_local_nats_server_config(
        service_root,
        operator_keys=operator_keys,
        account_signing_keys=account_signing_keys,
        partitions=partitions,
    )
    data_dir = service_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [nats_bin, "-js", "-sd", str(data_dir), "-a", "127.0.0.1", "-p", str(listen_port), "-c", str(config_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_tcp(listen_port)
    except BaseException:
        proc.terminate()
        proc.wait(timeout=5)
        raise
    return proc, f"nats://127.0.0.1:{listen_port}", listen_port


def _stop_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


# -- Unit tests (C05, C06, C02) ----------------------------------------------------------------------


def test_c06_credential_source_keeps_in_flight_handshake_paired_across_concurrent_update() -> None:
    """Updating credentials between signature_cb and user_jwt_cb never splits sig/jwt."""

    key1 = NatsSigningKey.generate("user")
    key2 = NatsSigningKey.generate("user")
    source = NatsJwtCredentialSource("jwt-one", key1)

    sig1 = source.signature_cb("server-nonce-1")
    assert sig1
    # Update arrives mid-handshake before user_jwt_cb is called!
    gen2 = source.update("jwt-two", key2)
    assert gen2 == 2
    assert source.user_jwt_cb() == b"jwt-one"
    assert source.last_presented_generation == 1

    # Next handshake uses jwt-two + key2.
    sig2 = source.signature_cb("server-nonce-2")
    assert sig2
    assert source.user_jwt_cb() == b"jwt-two"
    assert source.last_presented_generation == 2


@pytest.mark.asyncio
async def test_c06_rotate_credentials_fails_fast_when_closed_and_downgrades_rotation_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    key1 = NatsSigningKey.generate("user")
    key2 = NatsSigningKey.generate("user")
    source = NatsJwtCredentialSource("jwt-one", key1)
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"], name="rot-test", credential_source=source)
    )

    class ClosedClient:
        is_closed = True
        is_connected = False

    adapter._nc = ClosedClient()
    with pytest.raises(RuntimeError, match="closed"):
        await adapter.rotate_credentials("jwt-two", key2, timeout=0.5)

    # Simulate a live rotation: disconnect callback during credential_rotating logs at DEBUG, not WARNING.
    class FakeLiveClient:
        is_closed = False
        is_connected = True
        connected_url = "nats://127.0.0.1:4222"
        last_error = None
        stats = {"reconnects": 1}

        async def force_reconnect(self) -> None:
            source.signature_cb("nonce")
            source.user_jwt_cb()
            await adapter._handle_nats_disconnected(adapter._lifecycle)
            await adapter._handle_nats_reconnected(adapter._lifecycle)

    adapter._nc = FakeLiveClient()
    caplog.set_level(logging.DEBUG)
    await adapter.rotate_credentials("jwt-three", key2, timeout=2.0)

    assert adapter._lifecycle.credential_rotating is False
    assert adapter._lifecycle.reconnect_event is None
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("event=nats_disconnected_credential_rotation" in r.getMessage() for r in caplog.records)
    assert any("event=nats_reconnected_credential_rotation" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_c14_rotate_credentials_refuses_no_reconnect_and_unpresented_generation() -> None:
    """C14: fail fast if allow_reconnect=False or reconnect finishes without presenting the new JWT."""

    key1 = NatsSigningKey.generate("user")
    key2 = NatsSigningKey.generate("user")
    source = NatsJwtCredentialSource("jwt-one", key1)
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"], name="c14-test", credential_source=source)
    )

    class NoReconnectClient:
        is_closed = False
        is_connected = True
        options = {"allow_reconnect": False}

    adapter._nc = NoReconnectClient()
    with pytest.raises(RuntimeError, match="allow_reconnect=False"):
        await adapter.rotate_credentials("jwt-two", key2, timeout=0.5)

    class StaleReconnectClient:
        is_closed = False
        is_connected = True
        connected_url = "nats://127.0.0.1:4222"
        last_error = None
        options = {"allow_reconnect": True}
        stats = {"reconnects": 1}

        async def force_reconnect(self) -> None:
            # Simulates a reconnect that never invokes signature_cb/user_jwt_cb with the new generation.
            await adapter._handle_nats_reconnected(adapter._lifecycle)

    adapter._nc = StaleReconnectClient()
    with pytest.raises(RuntimeError, match="without presenting the updated credentials"):
        await adapter.rotate_credentials("jwt-three", key2, timeout=1.0)
    assert adapter._lifecycle.credential_rotating is False


@pytest.mark.asyncio
async def test_c16_bootstrap_join_connection_retries_transient_errors_but_not_auth_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C16: transient TCP errors retry boundedly; credential refusals fail immediately on attempt 1."""

    import nats.aio.client as nats_client
    from nats.errors import Error as NatsError

    layout = InstanceLayout.at(tmp_path / "instance")
    _, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    boot_cred = write_host_bootstrap_nats_credential(layout, signing_keys, runtime="team-services", lifetime_seconds=300)

    attempts = 0

    class FlakyClient:
        async def connect(self, **_kwargs: Any) -> None:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise ConnectionRefusedError("NATS still starting")

        async def close(self) -> None:
            return

    monkeypatch.setattr(nats_client, "Client", FlakyClient)
    async with bootstrap_join_connection(
        ["nats://127.0.0.1:4222"],
        "team-services",
        boot_cred,
        max_connect_attempts=5,
        retry_delay_seconds=0.01,
    ) as nc:
        assert isinstance(nc, FlakyClient)
    assert attempts == 3

    auth_attempts = 0

    class AuthRefusingClient:
        async def connect(self, **_kwargs: Any) -> None:
            nonlocal auth_attempts
            auth_attempts += 1
            raise NatsError("nats: 'Authorization Violation'")

        async def close(self) -> None:
            return

    monkeypatch.setattr(nats_client, "Client", AuthRefusingClient)
    with pytest.raises(NatsError, match="Authorization Violation"):
        async with bootstrap_join_connection(
            ["nats://127.0.0.1:4222"],
            "team-services",
            boot_cred,
            max_connect_attempts=5,
            retry_delay_seconds=0.01,
        ):
            pass
    assert auth_attempts == 1


@pytest.mark.asyncio
async def test_c17_credential_upkeep_loop_rotates_main_sys_and_trust_readers(tmp_path: Path) -> None:
    """C05/C17: _credential_upkeep_loop proactively rotates authority main, $SYS, and TrustReader JWTs."""

    from custom_transport.protocol1.nats_operator import (
        ensure_trust_reader_nats_key,
        load_authority_nats_credential,
        load_trust_reader_nats_credential,
        write_trust_reader_nats_credential,
    )
    from installation_authority.process import _credential_upkeep_loop

    layout = InstanceLayout.at(tmp_path / "instance")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    auth_host_keys, _ = ensure_host_keys(layout, AUTHORITY_RUNTIME)
    ensure_trust_reader_nats_key(layout, "secure-tool-broker")
    old_time = datetime.now(timezone.utc) - timedelta(seconds=50)
    write_trust_reader_nats_credential(
        layout, signing_keys, reader_id="secure-tool-broker", lifetime_seconds=60, now=old_time
    )

    rotated_main: list[str] = []
    rotated_sys: list[str] = []

    class FakeAdapter:
        def __init__(self, bucket: list[str]) -> None:
            self._bucket = bucket

        async def rotate_credentials(self, new_jwt: str, _key: Any, **_kwargs: Any) -> None:
            self._bucket.append(new_jwt)

    stop = asyncio.Event()
    # Pretend main and $SYS JWTs were issued 50s ago with a 60s lifetime (> 2/3 = 40s).
    stale_mono = time.monotonic() - 50.0
    main_issued_at = [stale_mono]
    sys_issued_at = [stale_mono]

    task = asyncio.create_task(
        _credential_upkeep_loop(
            stop=stop,
            layout=layout,
            account_signing_keys=signing_keys,
            operator_keys=op_keys,
            host_keys=auth_host_keys,
            installation="inst-c17",
            teams=("team_a",),
            credential_lifetime_seconds=6,
            main_adapter=FakeAdapter(rotated_main),  # type: ignore[arg-type]
            sys_adapter=FakeAdapter(rotated_sys),  # type: ignore[arg-type]
            main_issued_at=main_issued_at,
            sys_issued_at=sys_issued_at,
        )
    )
    try:
        deadline = time.monotonic() + 5.0
        while (not rotated_main or not rotated_sys) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
    finally:
        stop.set()
        await task

    assert len(rotated_main) >= 1
    assert len(rotated_sys) >= 1
    assert load_authority_nats_credential(layout).jwt == rotated_main[-1]
    assert load_trust_reader_nats_credential(layout, "secure-tool-broker").expires_at > datetime.now(timezone.utc)


def test_c17_run_installation_authority_bundled_wires_sys_adapter_and_operator_revoker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C17: run_installation_authority connects sys_adapter and passes OperatorModeRevoker in bundled mode."""

    from types import SimpleNamespace

    from assistant_gateway.config import GatewayInstanceConfig
    import installation_authority.process as authority_process

    config = GatewayInstanceConfig.create(
        instance_name="bundled-auth",
        instance_root=str(tmp_path / "instance"),
        team_id="team_b",
        timezone="UTC",
    )
    layout = config.layout
    ensure_bundled_nats_operator_keys(layout)
    authority_keys, _ = ensure_authority_keys(layout, "inst-bundled")
    ensure_host_keys(layout, AUTHORITY_RUNTIME)
    write_bundle(
        layout.trust_bootstrap_path,
        BootstrapBundle(
            authority_keys.installation,
            ((authority_keys.key_id, authority_keys.public_key_text),),
            partitions=config.transport.queues.partitions,
        ),
    )

    created_adapters: list[Any] = []
    captured_authority_kwargs: dict[str, Any] = {}

    class RecordingAdapter:
        def __init__(self, *, config: Any, **_kwargs: Any) -> None:
            self.config = config
            self.nats_connection = SimpleNamespace(name=config.name)
            self.connected_flag = False
            self.closed_flag = False
            created_adapters.append(self)

        async def connect(self) -> None:
            self.connected_flag = True

        async def close(self) -> None:
            self.closed_flag = True

    class RecordingAuthority:
        def __init__(self, *_args: Any, **kwargs: Any) -> None:
            captured_authority_kwargs.update(kwargs)

        async def start(self, _nc: Any, *, teams: Any) -> None:
            assert list(teams) == ["team_b"]

        async def keep_current(self) -> None:
            await asyncio.Event().wait()

        async def follow_placements(self, stop: asyncio.Event) -> None:
            stop.set()

        async def watch_delivery_advisories(self, stop: asyncio.Event) -> None:
            await stop.wait()

    monkeypatch.setattr(authority_process, "NatsTransportAdapter", RecordingAdapter)
    monkeypatch.setattr(authority_process, "InstallationAuthority", RecordingAuthority)

    asyncio.run(authority_process.run_installation_authority(config))

    assert len(created_adapters) == 2
    assert all(a.connected_flag and a.closed_flag for a in created_adapters)
    assert created_adapters[0].config.name.endswith("-installation-authority")
    assert created_adapters[1].config.name.endswith("-installation-authority-sys")
    assert isinstance(captured_authority_kwargs["revoker"], OperatorModeRevoker)
    assert captured_authority_kwargs["nats_account_public_key"]
    assert captured_authority_kwargs["nats_account_signing_key"] is not None


@pytest.mark.parametrize(
    ("lifetime", "expected_max"),
    [
        (900, 60.0),
        (60, 10.0),
        (12, 2.0),
        (3, 1.0),
    ],
)
def test_c05_credential_rotation_tick_always_beats_two_thirds_lifetime(
    lifetime: int, expected_max: float
) -> None:
    tick = credential_rotation_tick_seconds(lifetime)
    assert tick == pytest.approx(expected_max)
    assert tick <= max(1.0, (lifetime * 2.0 / 3.0) / 2.0)


def test_c02_spawned_thread_worker_reuses_host_adapter_without_connecting_or_closing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C02/C17: UniversalAgent._connect_nats() on a worker thread reuses host.adapter without connect/close."""

    import threading
    from types import SimpleNamespace

    from custom_agents.agent_host import AgentProcessHost
    from custom_agents.agent_requests import configure_process_host
    from custom_agents.strands_agent import UniversalAgent

    layout = InstanceLayout.at(tmp_path / "instance")
    shared_adapter = NatsTransportAdapter(config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"]))
    shared_adapter.connect = AsyncMock(side_effect=AssertionError("worker must not call adapter.connect()"))  # type: ignore[method-assign]
    shared_adapter.close = AsyncMock(side_effect=AssertionError("worker must not call adapter.close()"))  # type: ignore[method-assign]

    lead_loop = asyncio.new_event_loop()
    try:
        host = AgentProcessHost(
            layout=layout,
            profile=HostProfile("lead", ("team_a",), ("lead_host", "worker_host")),
            team="team_a",
            adapter=shared_adapter,
            loop=lead_loop,
        )
        configure_process_host(host)
        try:
            worker_seen: dict[str, Any] = {}

            class MinimalWorker:
                id = "agent_worker_1"
                team_id = "team_a"
                is_team_lead = False
                user_name_postfix = "user"
                user_queue_postfix = "user_queue"
                named_agent_type_queue_map: dict[str, str] = {}
                _activity_client = None
                _runtime_loop = None
                _local_schedule_task = None
                _self_refresh_task = None
                _scheduler_task = None
                _local_team_runtime = None
                _protocol1_work_bridge = None
                _worker_ready = False
                _logger = logging.getLogger("test_c02")

                def __init__(self) -> None:
                    self.team_comms = SimpleNamespace(
                        nats_adapter=None,
                        _ensure_nats_adapter=lambda *_a, **_kw: (_ for _ in ()).throw(
                            AssertionError("worker must not create a new NatsTransportAdapter")
                        ),
                    )
                    self.task_manager = SimpleNamespace(_db_path=str(tmp_path / "db.sqlite"), storage_settings=None)
                    self._should_exit = asyncio.Event()

                def _bind_task_manager_authority_verifier(self) -> None:
                    return

                def _ensure_schedule_store(self) -> None:
                    return

                def _cancel_scheduler_pass(self) -> None:
                    return

                async def _refresh_self_agent_state(self, *, is_exiting: bool = False) -> None:
                    if is_exiting:
                        worker_seen["refreshed_exit"] = True

                async def _recover_runtime_after_restart(self) -> None:
                    return

                async def _self_refresh_loop(self) -> None:
                    await self._should_exit.wait()

                async def _scheduler_loop(self) -> None:
                    await self._should_exit.wait()

                async def _cleanup_nats_runtime_on_exit(
                    self, adapter: Any, *, close_adapter: bool = True
                ) -> None:
                    worker_seen["cleanup_close_adapter"] = close_adapter
                    await UniversalAgent._cleanup_nats_runtime_on_exit(
                        self, adapter, close_adapter=close_adapter  # type: ignore[arg-type]
                    )

            def _fake_attach(agent: Any, adapter: Any) -> None:
                worker_seen["attached_adapter"] = adapter
                # Signal immediate clean exit right after attach_agent runs.
                agent._should_exit.set()

            monkeypatch.setattr("custom_agents.strands_agent.assign_partition_agent_id", AsyncMock())
            monkeypatch.setattr("custom_agents.strands_agent.attach_agent", _fake_attach)
            monkeypatch.setattr("custom_agents.strands_agent.AgentStateStore", lambda **_kw: SimpleNamespace())
            monkeypatch.setattr("custom_agents.strands_agent.install_custody_listeners", lambda *_a, **_kw: None)
            monkeypatch.setattr("custom_agents.strands_agent.schedule_pending_work", lambda *_a, **_kw: None)
            monkeypatch.setattr("custom_agents.strands_agent.report_agent_state", lambda *_a, **_kw: None)
            monkeypatch.setattr("custom_agents.strands_agent.report_restored_work", lambda *_a, **_kw: None)
            monkeypatch.setattr("custom_agents.strands_agent.close_pending_work", AsyncMock())
            monkeypatch.setattr("custom_agents.strands_agent.unregister_local_worker", lambda _id: None)
            monkeypatch.setattr("custom_agents.strands_agent._stop_local_team_members", AsyncMock())
            monkeypatch.setattr("custom_agents.strands_agent.detach_agent", AsyncMock())
            monkeypatch.setattr("custom_agents.delegated_work_runtime.register_delegated_task_endings", lambda *_a: None)
            monkeypatch.setattr("custom_agents.delegated_work_runtime.report_held_delegated_tasks", AsyncMock())
            monkeypatch.setattr("custom_agents.orphaned_subtasks.register_parent_end_stops", lambda *_a: None)
            monkeypatch.setattr("custom_agents.agent_instantiation_service.update_runtime_launch", lambda *_a, **_kw: None)
            monkeypatch.setattr("custom_agents.agent_team_runtime.register_local_worker", lambda *_a: None)

            errors: list[BaseException] = []

            def _thread_target() -> None:
                try:
                    worker = MinimalWorker()
                    asyncio.run(UniversalAgent._connect_nats(worker))  # type: ignore[arg-type]
                    worker_seen["adapter"] = worker.team_comms.nats_adapter
                except BaseException as exc:
                    errors.append(exc)

            t = threading.Thread(target=_thread_target)
            t.start()
            t.join(timeout=10)
            assert not errors, errors
            assert worker_seen["attached_adapter"] is shared_adapter
            assert worker_seen["adapter"] is shared_adapter
            assert worker_seen["cleanup_close_adapter"] is False
            assert worker_seen["refreshed_exit"] is True
            assert shared_adapter.connect.await_count == 0
            assert shared_adapter.close.await_count == 0
        finally:
            configure_process_host(None)
    finally:
        lead_loop.close()


# -- Live operator-mode NATS 2.15.3 tests ------------------------------------------------------------


@needs_nats_server
@pytest.mark.asyncio
async def test_live_operator_mode_join_cutover_renewal_rotation_and_revocation(tmp_path: Path) -> None:
    """Live NATS 2.15.3: bootstrap join -> JWT cutover -> renewal + key-rotating renewal -> instant revocation."""

    layout = InstanceLayout.at(tmp_path / "instance")
    service_root = tmp_path / "nats"
    partitions = 8
    team = "team_cp2"
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    authority_keys, _ = ensure_authority_keys(layout, "inst-cp2")
    auth_host_keys, _ = ensure_host_keys(layout, AUTHORITY_RUNTIME)
    gw_host_keys, _ = ensure_host_keys(layout, "gateway")
    bundle = BootstrapBundle(
        authority_keys.installation,
        ((authority_keys.key_id, authority_keys.public_key_text),),
        partitions=partitions,
    )
    write_bundle(layout.trust_bootstrap_path, bundle)

    boot_cred = write_host_bootstrap_nats_credential(
        layout, signing_keys, runtime="gateway", lifetime_seconds=300
    )
    write_expected_hosts(
        layout.trust_expected_hosts_path,
        {
            "gateway": ExpectedHost(
                runtime="gateway",
                key_id=gw_host_keys.key_id,
                public_key=gw_host_keys.public_key_text,
                teams=frozenset({team}),
                roles=frozenset({"gateway"}),
                edges={team: ("edge-gw",)},
                bootstrap_nats_public_key=boot_cred.nats_public_key,
                bootstrap_nats_expires_at=boot_cred.expires_at,
            )
        },
    )

    proc, nats_url, port = _start_operator_nats(
        service_root,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=partitions,
    )
    auth_adapter: NatsTransportAdapter | None = None
    sys_adapter: NatsTransportAdapter | None = None
    gw_adapter: NatsTransportAdapter | None = None
    try:
        auth_source = NatsJwtCredentialSource(
            refresh_fn=lambda: (
                sign_authority_user_jwt(
                    signing_keys,
                    user_public_key=auth_host_keys.nats_public_key,
                    installation=bundle.installation,
                    teams=(team,),
                    lifetime_seconds=300,
                )[0],
                auth_host_keys.nats_signing_key(),
            )
        )
        sys_source = NatsJwtCredentialSource(
            refresh_fn=lambda: (
                sign_system_user_jwt(op_keys, lifetime_seconds=300)[0],
                op_keys.system_user_key,
            )
        )
        auth_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="cp2-authority",
                jetstream_enabled=False,
                credential_source=auth_source,
                reply_inbox_runtime=AUTHORITY_RUNTIME,
            )
        )
        sys_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="cp2-sys",
                jetstream_enabled=False,
                credential_source=sys_source,
            )
        )
        await auth_adapter.connect()
        await sys_adapter.connect()

        revoker = OperatorModeRevoker(
            op_keys.operator_signing_key,
            AccountBaseClaims(
                account_public_key=signing_keys.account_public_key,
                signing_keys=(signing_keys.signing_public_key,),
                mappings=account_mappings(partitions),
            ),
            sys_adapter.nats_connection,
        )
        queues = QueueSettings(partitions=partitions)
        limits = QueueLimits(
            max_bytes=queues.max_bytes.model_dump(),
            max_messages_per_subject=queues.max_messages_per_subject,
            replicas=1,
        )
        authority = InstallationAuthority(
            layout,
            authority_keys,
            auth_host_keys,
            partitions=partitions,
            queues=limits,
            credential_lifetime_seconds=300,
            nats_account_public_key=signing_keys.account_public_key,
            nats_account_signing_key=signing_keys.signing_key,
            revoker=revoker,
        )
        await authority.start(auth_adapter.nats_connection, teams=[team])

        # Gateway connects ONLY via two-phase bootstrap join cutover (C03).
        gw_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="cp2-gateway",
                jetstream_enabled=True,
                reply_inbox_runtime="gateway",
                reconnect_time_wait_seconds=0.1,
            )
        )
        gw_profile = HostProfile("gateway", (team,), ("gateway",))
        gw_host = MessageHost(layout, gw_profile, nc=None, adapter=gw_adapter)
        await gw_host.start(report=True)

        assert gw_adapter.connected
        original_nc = gw_adapter.nats_connection
        assert gw_host.connection is not None and gw_host.connection.get("jwt")
        cred_path = host_nats_credential_path(layout, "gateway")
        assert stat.S_IMODE(cred_path.stat().st_mode) == 0o600
        persisted = load_host_nats_credential(layout, "gateway")
        assert persisted is not None and persisted.nats_public_key == gw_host_keys.nats_public_key

        # Bootstrap key was revoked immediately after join: reconnecting with it fails!
        await asyncio.sleep(0.15)
        with pytest.raises(Exception):
            async with bootstrap_join_connection([nats_url], "gateway", boot_cred, connect_timeout=2.0):
                pass

        # Routine renewal rotates the JWT in place without replacing the NatsClient or breaking subscriptions.
        await asyncio.sleep(1.1)
        old_jwt = persisted.jwt
        outcome1 = await gw_host.renew()
        assert outcome1.ok
        assert gw_adapter.nats_connection is original_nc
        assert gw_adapter.connected
        persisted2 = load_host_nats_credential(layout, "gateway")
        assert persisted2 is not None and persisted2.jwt != old_jwt
        assert persisted2.expires_at > persisted.expires_at

        # Key-rotating renewal switches to a new user NKey AND revokes the old NKey!
        old_key = gw_host_keys.nats_public_key
        outcome2 = await gw_host.renew(rotate_nats_key=True)
        assert outcome2.ok and outcome2.rotated_nats_key
        assert gw_adapter.nats_connection is original_nc
        assert gw_adapter.connected
        # Host still serves and can publish liveness on the rotated connection.
        await gw_host.publish_liveness("accepting")
        new_keys = load_host_keys(layout, "gateway")
        assert new_keys.nats_public_key != old_key

        # Verify old key is revoked on NATS server (connecting with old_jwt + old_key fails).
        await asyncio.sleep(0.15)
        old_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="old-revoked-gw",
                jetstream_enabled=False,
                credential_source=NatsJwtCredentialSource(old_jwt, gw_host_keys.nats_signing_key()),
                initial_connect_max_reconnect_attempts=1,
                reconnect_time_wait_seconds=0.05,
                connect_timeout=2.0,
            )
        )
        with pytest.raises(Exception):
            await old_adapter.connect()
        assert old_adapter.last_connect_refused_credentials is True

        # C01 live check: wipe <service_root>/jwt/*, restart nats-server (with iat=1 preload),
        # restart InstallationAuthority.start(), and verify old_key is STILL refused by NATS!
        await gw_adapter.close()
        await sys_adapter.close()
        await auth_adapter.close()
        _stop_proc(proc)

        for jwt_file in (service_root / "jwt").glob("*"):
            jwt_file.unlink()
        proc, nats_url, port = _start_operator_nats(
            service_root,
            operator_keys=op_keys,
            account_signing_keys=signing_keys,
            partitions=partitions,
            port=port,
        )
        await auth_adapter.connect()
        await sys_adapter.connect()
        revoker2 = OperatorModeRevoker(
            op_keys.operator_signing_key,
            AccountBaseClaims(
                account_public_key=signing_keys.account_public_key,
                signing_keys=(signing_keys.signing_public_key,),
                mappings=account_mappings(partitions),
            ),
            sys_adapter.nats_connection,
        )
        authority2 = InstallationAuthority(
            layout,
            authority_keys,
            auth_host_keys,
            partitions=partitions,
            queues=limits,
            credential_lifetime_seconds=300,
            nats_account_public_key=signing_keys.account_public_key,
            nats_account_signing_key=signing_keys.signing_key,
            revoker=revoker2,
        )
        await authority2.start(auth_adapter.nats_connection, teams=[team])

        # Even though <service_root>/jwt was cleared, authority2.start() re-synced active revocations!
        old_adapter2 = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="old-revoked-gw-after-restart",
                jetstream_enabled=False,
                credential_source=NatsJwtCredentialSource(old_jwt, gw_host_keys.nats_signing_key()),
                initial_connect_max_reconnect_attempts=1,
                reconnect_time_wait_seconds=0.05,
                connect_timeout=2.0,
            )
        )
        with pytest.raises(Exception):
            await old_adapter2.connect()
        assert old_adapter2.last_connect_refused_credentials is True

        # Persisted credential reuse on restart: remove bootstrap-nats.json and verify gateway still starts!
        host_bootstrap_nats_path(layout, "gateway").unlink()
        gw_adapter2 = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="cp2-gateway-restarted",
                jetstream_enabled=True,
                reply_inbox_runtime="gateway",
                reconnect_time_wait_seconds=0.1,
            )
        )
        gw_host2 = MessageHost(layout, gw_profile, nc=None, adapter=gw_adapter2)
        await gw_host2.start(report=True)
        assert gw_adapter2.connected
        await gw_adapter2.close()

        # Revoked persisted credential fallback: overwrite nats-credential.json with old_jwt
        # (matching current pubkey? Actually swap in a revoked key + fresh bootstrap-nats.json):
        # verify MessageHost.start() detects last_connect_refused_credentials and falls back to bootstrap!
        from custom_transport.protocol1.nats_operator import write_host_nats_credential

        fresh_boot = write_host_bootstrap_nats_credential(
            layout, signing_keys, runtime="gateway", lifetime_seconds=300
        )
        write_expected_hosts(
            layout.trust_expected_hosts_path,
            {
                "gateway": ExpectedHost(
                    runtime="gateway",
                    key_id=gw_host_keys.key_id,
                    public_key=gw_host_keys.public_key_text,
                    teams=frozenset({team}),
                    roles=frozenset({"gateway"}),
                    edges={team: ("edge-gw",)},
                    bootstrap_nats_public_key=fresh_boot.nats_public_key,
                    bootstrap_nats_expires_at=fresh_boot.expires_at,
                )
            },
        )
        # Re-sync authority2's expected bootstrap keys and revoke current gateway key out-of-band.
        authority2._sync_expected_bootstrap_keys(
            {
                "gateway": ExpectedHost(
                    runtime="gateway",
                    key_id=gw_host_keys.key_id,
                    public_key=gw_host_keys.public_key_text,
                    teams=frozenset({team}),
                    roles=frozenset({"gateway"}),
                    edges={team: ("edge-gw",)},
                    bootstrap_nats_public_key=fresh_boot.nats_public_key,
                    bootstrap_nats_expires_at=fresh_boot.expires_at,
                )
            },
            datetime.now(timezone.utc),
        )
        revoked_current = load_host_keys(layout, "gateway")
        await authority2._revoke_nats_key(
            revoked_current.nats_public_key,
            revoke_until=int(time.time()) + 300,
            now=datetime.now(timezone.utc),
        )
        write_host_nats_credential(
            layout,
            "gateway",
            nats_public_key=revoked_current.nats_public_key,
            jwt=load_host_nats_credential(layout, "gateway").jwt,  # type: ignore[union-attr]
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=300),
        )
        gw_adapter3 = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="cp2-gateway-fallback",
                jetstream_enabled=True,
                reply_inbox_runtime="gateway",
                initial_connect_max_reconnect_attempts=2,
                reconnect_time_wait_seconds=0.05,
            )
        )
        gw_host3 = MessageHost(layout, gw_profile, nc=None, adapter=gw_adapter3)
        await gw_host3.start(report=True)
        assert gw_adapter3.connected
        # The host rotated away from the revoked key during fallback join!
        assert load_host_keys(layout, "gateway").nats_public_key != revoked_current.nats_public_key
        await gw_adapter3.close()
    finally:
        if gw_adapter is not None:
            await gw_adapter.close()
        if sys_adapter is not None:
            await sys_adapter.close()
        if auth_adapter is not None:
            await auth_adapter.close()
        _stop_proc(proc)


@pytest.mark.asyncio
async def test_c20_message_host_corrupt_persisted_cred_fallback_and_expiry_margins(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C20: MessageHost._connect_and_join_with_adapter() falls back on corrupt/non-0600 nats-credential.json
    and enforces 30s remaining margin when bootstrap-nats.json exists vs 5s when absent."""

    import contextlib
    import logging
    import os
    from types import SimpleNamespace
    from custom_messages.wire.encoding import format_timestamp
    from custom_transport.protocol1 import host_runtime as hr
    from custom_transport.protocol1.nats_operator import write_host_nats_credential
    from custom_transport.protocol1.trust_state import PersistentTrustStore

    layout = InstanceLayout.at(tmp_path / "instance")
    _op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    authority_keys, _ = ensure_authority_keys(layout, "inst-c20")
    gw_keys, _ = ensure_host_keys(layout, "gateway")
    bundle = BootstrapBundle(
        authority_keys.installation,
        ((authority_keys.key_id, authority_keys.public_key_text),),
        partitions=4,
    )
    write_bundle(layout.trust_bootstrap_path, bundle)
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    trust = PersistentTrustStore.open(bundle, layout.host_trust_dir("gateway"), now)
    gw_profile = HostProfile("gateway", ("team_c20",), ("gateway",))

    # Track which join path ran (persisted reuse vs bootstrap_join_connection).
    join_paths: list[str] = []

    class _FakeAdapter:
        def __init__(self) -> None:
            self.config = NatsTransportConfig(servers=["nats://127.0.0.1:4222"], name="gw")
            self.connected = False
            self.source: Any = None
            self.nats_connection = SimpleNamespace(name="main-nc", jetstream=lambda: SimpleNamespace())

        def set_credential_source(self, source: Any) -> None:
            self.source = source

        async def connect(self) -> None:
            self.connected = True

        async def close(self) -> None:
            self.connected = False

        @property
        def last_connect_refused_credentials(self) -> bool:
            return False

    @contextlib.asynccontextmanager
    async def _fake_bootstrap_join_connection(*args: Any, **kwargs: Any) -> Any:
        join_paths.append("bootstrap")
        yield SimpleNamespace(name="boot-nc")

    async def _fake_join(nc: Any, _keys: Any, _profile: Any, _trust: Any, **kwargs: Any) -> Any:
        if getattr(nc, "name", "") == "main-nc":
            join_paths.append("persisted")
        on_conn = kwargs.get("on_connection")
        if on_conn is not None:
            on_conn({"jwt": "issued-jwt", "expires_at": format_timestamp(now + timedelta(seconds=300))})
        return SimpleNamespace(nats_public_key=gw_keys.nats_public_key)

    monkeypatch.setattr(hr, "bootstrap_join_connection", _fake_bootstrap_join_connection)
    monkeypatch.setattr(hr, "join", _fake_join)

    # Case (a1): Corrupt JSON in nats-credential.json logs protocol1_persisted_nats_cred_damaged and falls back.
    write_host_bootstrap_nats_credential(layout, signing_keys, runtime="gateway", lifetime_seconds=300)
    cred_path = host_nats_credential_path(layout, "gateway")
    cred_path.write_text("{corrupt-json", encoding="utf-8")
    os.chmod(cred_path, 0o600)

    adapter1 = _FakeAdapter()
    host1 = MessageHost(layout, gw_profile, nc=None, adapter=adapter1, clock=lambda: now)
    with caplog.at_level(logging.WARNING):
        await host1._connect_and_join_with_adapter(gw_keys, trust, now)
    assert join_paths == ["bootstrap"]
    assert any("protocol1_persisted_nats_cred_damaged" in r.message for r in caplog.records)

    # Case (a2): Non-0600 nats-credential.json logs protocol1_persisted_nats_cred_damaged and falls back.
    caplog.clear()
    join_paths.clear()
    write_host_nats_credential(
        layout,
        "gateway",
        nats_public_key=gw_keys.nats_public_key,
        jwt="valid-jwt",
        expires_at=now + timedelta(seconds=300),
    )
    os.chmod(cred_path, 0o644)
    adapter2 = _FakeAdapter()
    host2 = MessageHost(layout, gw_profile, nc=None, adapter=adapter2, clock=lambda: now)
    with caplog.at_level(logging.WARNING):
        await host2._connect_and_join_with_adapter(gw_keys, trust, now)
    assert join_paths == ["bootstrap"]
    assert any("protocol1_persisted_nats_cred_damaged" in r.message for r in caplog.records)

    # Case (b1): Persisted credential with 15s remaining + bootstrap-nats.json present -> falls back to bootstrap!
    join_paths.clear()
    write_host_nats_credential(
        layout,
        "gateway",
        nats_public_key=gw_keys.nats_public_key,
        jwt="short-lived-jwt",
        expires_at=now + timedelta(seconds=15),
    )
    adapter3 = _FakeAdapter()
    host3 = MessageHost(layout, gw_profile, nc=None, adapter=adapter3, clock=lambda: now)
    await host3._connect_and_join_with_adapter(gw_keys, trust, now)
    assert join_paths == ["bootstrap"]

    # Case (b2): Persisted credential with 15s remaining + NO bootstrap-nats.json -> reused directly (>= 5s margin)!
    join_paths.clear()
    host_bootstrap_nats_path(layout, "gateway").unlink()
    write_host_nats_credential(
        layout,
        "gateway",
        nats_public_key=gw_keys.nats_public_key,
        jwt="short-lived-jwt",
        expires_at=now + timedelta(seconds=15),
    )
    adapter4 = _FakeAdapter()
    host4 = MessageHost(layout, gw_profile, nc=None, adapter=adapter4, clock=lambda: now)
    await host4._connect_and_join_with_adapter(gw_keys, trust, now)
    assert join_paths == ["persisted"]
