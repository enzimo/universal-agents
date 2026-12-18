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
    AUTHORITY_SYS_RUNTIME,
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
from runtime_settings.transport import QueueSettings
from ua_kernel.instance_layout import InstanceLayout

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
    """C05/C17/CON-03/ARCH-02: _credential_upkeep_loop uses wall-clock exp and refresh_credentials()."""

    from custom_transport.protocol1.nats_operator import (
        ensure_trust_reader_nats_key,
        load_trust_reader_nats_credential,
        write_trust_reader_nats_credential,
    )
    from installation_authority.process import _credential_upkeep_loop

    layout = InstanceLayout.at(tmp_path / "instance")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    ensure_trust_reader_nats_key(layout, "secure-tool-broker")
    old_time = datetime.now(timezone.utc) - timedelta(seconds=50)
    write_trust_reader_nats_credential(
        layout, signing_keys, reader_id="secure-tool-broker", lifetime_seconds=60, now=old_time
    )

    refreshed_main = 0
    refreshed_sys = 0
    now_wall = [time.time()]
    main_expires_at = [now_wall[0] + 1.0]  # Within lead_margin (6 / 3 = 2s)
    sys_expires_at = [now_wall[0] + 1.0]

    class FakeAdapter:
        def __init__(self, kind: str) -> None:
            self._kind = kind

        async def refresh_credentials(self, **_kwargs: Any) -> str:
            nonlocal refreshed_main, refreshed_sys
            if self._kind == "main":
                refreshed_main += 1
                main_expires_at[0] = now_wall[0] + 60.0
            else:
                refreshed_sys += 1
                sys_expires_at[0] = now_wall[0] + 60.0
            return f"jwt-{self._kind}"

    stop = asyncio.Event()
    task = asyncio.create_task(
        _credential_upkeep_loop(
            stop=stop,
            layout=layout,
            account_signing_keys=signing_keys,
            operator_keys=op_keys,
            credential_lifetime_seconds=6,
            main_adapter=FakeAdapter("main"),  # type: ignore[arg-type]
            sys_adapter=FakeAdapter("sys"),  # type: ignore[arg-type]
            main_expires_at=main_expires_at,
            sys_expires_at=sys_expires_at,
            wall_clock=lambda: now_wall[0],
        )
    )
    try:
        deadline = time.monotonic() + 5.0
        while (not refreshed_main or not refreshed_sys) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
    finally:
        stop.set()
        await task

    assert refreshed_main >= 1
    assert refreshed_sys >= 1
    assert load_trust_reader_nats_credential(layout, "secure-tool-broker").expires_at > datetime.now(timezone.utc)


def test_c17_run_installation_authority_bundled_wires_sys_adapter_and_operator_revoker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C17: run_installation_authority connects sys_adapter and passes OperatorModeRevoker in bundled mode."""

    from types import SimpleNamespace

    import installation_authority.process as authority_process
    from runtime_settings.instance_config import GatewayInstanceConfig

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
                _local_schedule_task = None
                _self_refresh_task = None
                _scheduler_task = None
                logger = logging.getLogger("test_c02")

                def __init__(self) -> None:
                    from custom_agents.agent_runtime_state import (
                        AgentPendingWorkState,
                        AgentProtocol1Collaborators,
                        AgentRuntimeHousekeepingState,
                        AgentStoreRegistry,
                        AgentStrandsRuntimeState,
                        AgentTurnExecutionState,
                        AgentWorkerPoolState,
                    )

                    self.team_comms = SimpleNamespace(
                        nats_adapter=None,
                        ensure_nats_adapter=lambda *_a, **_kw: (_ for _ in ()).throw(
                            AssertionError("worker must not create a new NatsTransportAdapter")
                        ),
                        _ensure_nats_adapter=lambda *_a, **_kw: (_ for _ in ()).throw(
                            AssertionError("worker must not create a new NatsTransportAdapter")
                        ),
                    )
                    self.task_manager = SimpleNamespace(db_path=str(tmp_path / "db.sqlite"), storage_settings=None)
                    self.should_exit = asyncio.Event()
                    self.stores = AgentStoreRegistry()
                    self.pending_work = AgentPendingWorkState()
                    self.turn_execution = AgentTurnExecutionState()
                    self.protocol1 = AgentProtocol1Collaborators()
                    self.worker_pool_state = AgentWorkerPoolState()
                    self.runtime_housekeeping = AgentRuntimeHousekeepingState()
                    self.strands_runtime = AgentStrandsRuntimeState()

                def _bind_task_manager_authority_verifier(self) -> None:
                    return

                _acquire_host_adapter = UniversalAgent._acquire_host_adapter

                def ensure_schedule_store(self) -> None:
                    return

                def _cancel_scheduler_pass(self) -> None:
                    return

                async def refresh_self_agent_state(self, *, is_exiting: bool = False) -> None:
                    if is_exiting:
                        worker_seen["refreshed_exit"] = True

                async def _recover_runtime_after_restart(self) -> None:
                    return

                async def _self_refresh_loop(self) -> None:
                    await self.should_exit.wait()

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
                agent.should_exit.set()

            async def _wait_exit(agent_obj: Any) -> None:
                await agent_obj.should_exit.wait()

            monkeypatch.setattr("custom_agents.strands_agent.scheduler_loop", _wait_exit)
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
                reply_inbox_runtime=AUTHORITY_SYS_RUNTIME,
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

        # Persisted credential reuse on restart: bootstrap-nats.json was already removed on first join (F-03);
        # verify gateway still starts cleanly from nats-credential.json alone!
        assert not host_bootstrap_nats_path(layout, "gateway").exists()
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
        def has_credential_source(self) -> bool:
            return self.source is not None

        @property
        def last_connect_refused_credentials(self) -> bool:
            return False

        @contextlib.asynccontextmanager
        async def planned_credential_rotation(self) -> Any:
            yield

        async def rotate_credentials(self, jwt: str, signing_key: Any, *, key_changed: bool = False) -> None:
            self.rotated = (jwt, signing_key.public_key, key_changed)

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
        return SimpleNamespace(
            runtime=gw_keys.runtime,
            key_id=gw_keys.key_id,
            nats_public_key=gw_keys.nats_public_key,
        )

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
    assert not host_bootstrap_nats_path(layout, "gateway").exists()
    write_host_bootstrap_nats_credential(layout, signing_keys, runtime="gateway", lifetime_seconds=300)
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
    assert not host_bootstrap_nats_path(layout, "gateway").exists()
    write_host_bootstrap_nats_credential(layout, signing_keys, runtime="gateway", lifetime_seconds=300)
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
    assert not host_bootstrap_nats_path(layout, "gateway").exists()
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


@pytest.mark.asyncio
async def test_f5_staging_k2_preserves_k1_on_join_failure_and_preserves_unused_bootstrap_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F5 (CON-02):
    1. When _join_recovering_revoked_nats_key fails during join, keys.json keeps K1 intact.
    2. InstallationAuthority.answer_join only revokes bootstrap_nats_public_key when the request
       arrived on the host's bootstrap join inbox (_INBOX.<runtime>.join.*), NOT on a steady-state
       inbox (_INBOX.<runtime>.*)."""

    from types import SimpleNamespace

    from custom_transport.protocol1 import host_runtime as hr
    from custom_transport.protocol1.host_keys import load_host_keys
    from custom_transport.protocol1.live import _CURRENT_REPLY_SUBJECT
    from custom_transport.protocol1.trust_state import PersistentTrustStore

    layout = InstanceLayout.at(tmp_path / "instance")
    _op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    authority_keys, _ = ensure_authority_keys(layout, "inst_f5")
    gw_keys, _ = ensure_host_keys(layout, "gateway")
    k1_public = gw_keys.nats_public_key
    bundle = BootstrapBundle(
        authority_keys.installation,
        ((authority_keys.key_id, authority_keys.public_key_text),),
        partitions=4,
    )
    write_bundle(layout.trust_bootstrap_path, bundle)
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    trust = PersistentTrustStore.open(bundle, layout.host_trust_dir("gateway"), now)
    gw_profile = HostProfile("gateway", ("team_f5",), ("gateway",))

    # 1. Simulate a revoked-key refusal followed by a failed recovery join: keys.json must still hold K1!
    from custom_transport.protocol1.live import RequestRefused

    join_calls = 0

    async def _failing_join(*args: Any, **kwargs: Any) -> Any:
        nonlocal join_calls
        join_calls += 1
        if join_calls == 1:
            raise RequestRefused("join", "invalid_body", "/body/nats_public_key")
        # Candidate K2 was passed via nats_public_key without touching keys.json yet.
        assert kwargs.get("nats_public_key") not in (None, k1_public)
        raise RuntimeError("simulated authority outage during recovery join")

    monkeypatch.setattr(hr, "join", _failing_join)
    host = MessageHost(layout, gw_profile, nc=None, clock=lambda: now)
    with pytest.raises(RuntimeError, match="simulated authority outage"):
        await host._join_recovering_revoked_nats_key(
            gw_keys, trust, join_nc=SimpleNamespace(name="boot-nc"), fetch_trust=None
        )
    assert join_calls == 2
    assert load_host_keys(layout, "gateway").nats_public_key == k1_public

    # 2. Verify InstallationAuthority.answer_join only revokes bootstrap key for _INBOX.<rt>.join.* replies.
    from custom_transport.protocol1.joining import sign_join
    from installation_authority.expected_hosts import ExpectedHost, write_expected_hosts
    from installation_authority.service import InstallationAuthority

    auth_host_keys, _ = ensure_host_keys(layout, AUTHORITY_RUNTIME)
    boot_cred = write_host_bootstrap_nats_credential(layout, signing_keys, runtime="gateway", lifetime_seconds=300)
    exp = ExpectedHost(
        runtime="gateway",
        key_id=gw_keys.key_id,
        public_key=gw_keys.public_key_text,
        teams=("team_f5",),
        roles=("gateway",),
        edges={"team_f5": ("gateway",)},
        bootstrap_nats_public_key=boot_cred.nats_public_key,
        bootstrap_nats_expires_at=boot_cred.expires_at,
    )
    write_expected_hosts(layout.trust_expected_hosts_path, {"gateway": exp})
    revoked_keys: list[str] = []

    class _RecordingRevoker:
        @property
        def supports_instant_revocation(self) -> bool:
            return True

        async def revoke(self, nats_public_key: str, *, revoke_until: int, **_kw: Any) -> Any:
            revoked_keys.append(nats_public_key)
            from installation_authority.revocation import RevocationOutcome

            return RevocationOutcome(revoked=True, revoked_at=revoke_until, confirmed_revocations={nats_public_key: revoke_until})

    from custom_messages.wire.queues import QueueLimits
    from runtime_settings.transport import QueueSettings

    q_cfg = QueueSettings(partitions=4)
    q_limits = QueueLimits(
        max_bytes=q_cfg.max_bytes.model_dump(),
        max_messages_per_subject=q_cfg.max_messages_per_subject,
        replicas=1,
    )
    authority = InstallationAuthority(
        layout,
        authority_keys,
        auth_host_keys,
        partitions=4,
        queues=q_limits,
        clock=lambda: now,
        nats_account_public_key=signing_keys.account_public_key,
        nats_account_signing_key=signing_keys.signing_key,
        credential_lifetime_seconds=300,
        revoker=_RecordingRevoker(),
    )
    from installation_authority.ledger import IssueLedger

    authority._trust = trust
    authority._ledger = IssueLedger.open(layout.host_trust_dir(AUTHORITY_RUNTIME), authority_keys.installation)
    authority._revocations = {"body": {"revocation_epoch": 0}}
    authority._teams = ("team_f5",)
    authority._started = True

    async def _async_val(val: Any) -> Any:
        return val

    authority._js = SimpleNamespace(
        key_value=lambda _b: _async_val(SimpleNamespace(put=lambda *_a, **_kw: _async_val(1)))
    )
    authority._nc = SimpleNamespace(flush=lambda *_a, **_kw: _async_val(None))
    monkeypatch.setattr(authority, "_latest_certificate", lambda *_a, **_kw: _async_val(None))
    monkeypatch.setattr(authority, "_ensure_gateway_edges", lambda *_a, **_kw: _async_val(None))
    monkeypatch.setattr(authority, "_ensure_pool_consumers", lambda *_a, **_kw: _async_val(None))
    monkeypatch.setattr(authority, "_write_nats_revocations_signal", lambda _now: None)

    from custom_messages.wire.frame import ReplayKey, VerifiedFrame
    from custom_messages.wire.models import HostJoinBody

    def _join_vf(req: dict[str, Any]) -> VerifiedFrame:
        return VerifiedFrame(
            frame=SimpleNamespace(kind="host.join", idempotency_key=req["idempotency_key"]),  # type: ignore[arg-type]
            body=HostJoinBody.model_validate(req["body"]),
            certificate=None,
            session=None,
            authority=None,
            replay_key=ReplayKey(authority_keys.installation, "gateway", 1, req["message_id"]),
            frame_digest="d",
            raw=req,
        )

    join_req = sign_join(
        gw_keys, authority_keys.installation, gw_profile, join_id="join-f5-1", issued=now
    )
    # Steady-state inbox (_INBOX.gateway.steady) -> must NOT revoke unused bootstrap key!
    deferred_steady: list[Any] = []
    token_steady = _CURRENT_REPLY_SUBJECT.set("_INBOX.gateway.steady")
    try:
        resp_steady = await authority.answer_join(_join_vf(join_req), deferred=deferred_steady)
        assert resp_steady["outcome"] == "ok"
    finally:
        _CURRENT_REPLY_SUBJECT.reset(token_steady)
    for fn in deferred_steady:
        await fn()
    assert boot_cred.nats_public_key not in revoked_keys

    # Bootstrap join inbox (_INBOX.gateway.join.1) -> MUST revoke bootstrap key!
    join_req2 = sign_join(
        gw_keys, authority_keys.installation, gw_profile, join_id="join-f5-2", issued=now
    )
    deferred_boot: list[Any] = []
    token_boot = _CURRENT_REPLY_SUBJECT.set("_INBOX.gateway.join.1")
    try:
        resp_boot = await authority.answer_join(_join_vf(join_req2), deferred=deferred_boot)
        assert resp_boot["outcome"] == "ok"
    finally:
        _CURRENT_REPLY_SUBJECT.reset(token_boot)
    for fn in deferred_boot:
        await fn()
    assert boot_cred.nats_public_key in revoked_keys


@pytest.mark.asyncio
async def test_f6_credential_source_guards_host_start_rollback_and_manager_connect_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6 (ARCH-02, F-05, CON-05, F-04, F-08):
    1. NatsJwtCredentialSource enforces push vs pull mutual exclusion and wraps refresh_fn failures
       into cached fallback or nats.errors.Error (never letting arbitrary exceptions kill reconnect).
    2. MessageHost.start() closes its owned adapter when a post-connect step raises.
    3. NatsGatewayManagerRuntime.connect() raises RuntimeError when wait_until_connected() is False."""

    import nats.errors

    from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
    from custom_transport.protocol1.host_keys import KeyFileError
    from custom_transport.protocol1.nats_jwt import NatsSigningKey

    key = NatsSigningKey.generate("user")
    # 1a. Mutual exclusion between push and pull modes.
    with pytest.raises(ValueError, match="cannot combine"):
        NatsJwtCredentialSource("jwt-1", key, refresh_fn=lambda: ("jwt-2", key))

    pull_calls = 0

    def _flaky_refresh() -> tuple[str, NatsSigningKey]:
        nonlocal pull_calls
        pull_calls += 1
        if pull_calls == 1:
            return ("jwt-good", key)
        raise KeyFileError("transient unreadable file")

    pull_source = NatsJwtCredentialSource(refresh_fn=_flaky_refresh)
    with pytest.raises(RuntimeError, match="refresh_fn-backed"):
        pull_source.update("jwt-push", key)
    assert pull_source.user_jwt_cb() == b"jwt-good"
    # Second call fails in refresh_fn -> falls back to cached credential instead of raising KeyFileError!
    assert pull_source.user_jwt_cb() == b"jwt-good"

    # Pull source with NO cached credential wraps failure into nats.errors.Error (F-05).
    always_failing = NatsJwtCredentialSource(refresh_fn=lambda: (_ for _ in ()).throw(KeyFileError("boom")))
    with pytest.raises(nats.errors.Error):
        always_failing.user_jwt_cb()

    # 2. MessageHost.start() closes its owned adapter if post-connect fails (CON-05, F-04).
    layout = InstanceLayout.at(tmp_path / "instance")
    ensure_authority_keys(layout, "inst_f6")
    ensure_host_keys(layout, "gateway")
    closed_calls: list[bool] = []

    class _FailingAdapter:
        def __init__(self) -> None:
            self.config = NatsTransportConfig(servers=["nats://127.0.0.1:4222"], name="gw")
            self.connected = False

        async def close(self) -> None:
            closed_calls.append(True)
            self.connected = False

    bad_adapter = _FailingAdapter()
    host = MessageHost(layout, HostProfile("gateway", ("team_f6",), ("gateway",)), nc=None, adapter=bad_adapter)

    async def _explode_connect(*_a: Any, **_kw: Any) -> Any:
        bad_adapter.connected = True
        raise RuntimeError("post-connect boom")

    monkeypatch.setattr(host, "_connect_and_join_with_adapter", _explode_connect)
    # Write a minimal valid trust bundle so start() reaches _connect_and_join_with_adapter.
    authority_keys, _ = ensure_authority_keys(layout, "inst_f6")
    write_bundle(
        layout.trust_bootstrap_path,
        BootstrapBundle(authority_keys.installation, ((authority_keys.key_id, authority_keys.public_key_text),), partitions=4),
    )
    with pytest.raises(RuntimeError, match="post-connect boom"):
        await host.start()
    assert closed_calls == [True]

    # 3. NatsGatewayManagerRuntime.connect() raises RuntimeError if wait_until_connected returns False (F-08).
    from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntimeSettings

    mh_closed: list[bool] = []

    class _TimeoutMessageHost:
        runtime = "gateway"

        def has_operator_credentials(self) -> bool:
            return True

        def start(self, *_a: Any, **_kw: Any) -> None:
            return None

        async def wait_until_connected(self, *, timeout: float = 10.0) -> bool:
            return False

        async def close(self) -> None:
            mh_closed.append(True)

    settings = NatsGatewayManagerRuntimeSettings(
        instance_name="f6-gw",
        response_route="gateway",
        team_id="team_f6",
        servers=("nats://127.0.0.1:4222",),
        name="f6-gw",
        subject_prefix="agents",
        jetstream_enabled=True,
        storage="file",
        replicas=1,
        ack_wait_seconds=30.0,
        max_deliver=5,
        duplicate_window_seconds=120.0,
        work_max_age_seconds=3600.0,
        process_consumer_inactive_threshold_seconds=300.0,
    )
    runtime = NatsGatewayManagerRuntime(settings=settings, message_host=_TimeoutMessageHost())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="could not authenticate and connect"):
        await runtime.connect()
    assert mh_closed == [True]


@pytest.mark.asyncio
async def test_c31_fetch_trust_checks_local_bootstrap_before_network_kv_when_rotation_armed(
    tmp_path: Path,
) -> None:
    """C31: During a planned credential rotation (or for AUTHORITY_RUNTIME issuers),
    MessageHost.fetch_trust() loads newer records from local trust/bootstrap.json BEFORE
    attempting a 5-second network KV get over a potentially revoked/blocked socket."""

    import json
    from types import SimpleNamespace

    from custom_messages.wire.queues import QueueLimits
    from custom_transport.protocol1.trust_state import PersistentTrustStore
    from installation_authority.service import CertificateRequest, InstallationAuthority
    from runtime_settings.transport import QueueSettings

    layout = InstanceLayout.at(tmp_path / "instance")
    authority_keys, _ = ensure_authority_keys(layout, "inst_c31")
    auth_host_keys, _ = ensure_host_keys(layout, AUTHORITY_RUNTIME)
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)

    # Initial bootstrap bundle has NO authority certificate yet.
    initial_bundle = BootstrapBundle(
        authority_keys.installation,
        ((authority_keys.key_id, authority_keys.public_key_text),),
        partitions=4,
    )
    write_bundle(layout.trust_bootstrap_path, initial_bundle)
    trust = PersistentTrustStore.open(initial_bundle, layout.host_trust_dir("gateway"), now)

    # Authority later writes a freshly signed self-certificate (epoch 2) to trust/bootstrap.json.
    q_cfg = QueueSettings(partitions=4)
    q_limits = QueueLimits(
        max_bytes=q_cfg.max_bytes.model_dump(),
        max_messages_per_subject=q_cfg.max_messages_per_subject,
        replicas=1,
    )
    authority = InstallationAuthority(
        layout,
        authority_keys,
        auth_host_keys,
        partitions=4,
        queues=q_limits,
        clock=lambda: now,
    )
    cert_doc = authority.certificate_record(
        CertificateRequest(
            runtime=AUTHORITY_RUNTIME,
            teams=("team_c31",),
            roles=("installation_authority",),
            agent_types=(),
            session_limit=0,
            connection_class="connected",
            key_id=auth_host_keys.key_id,
            public_key=auth_host_keys.public_key_text,
            nats_public_key=auth_host_keys.nats_public_key,
            deployment="local",
        ),
        epoch=2,
        revocation_epoch=0,
        issued=now,
    )
    write_bundle(
        layout.trust_bootstrap_path,
        BootstrapBundle(
            authority_keys.installation,
            ((authority_keys.key_id, authority_keys.public_key_text),),
            records=(cert_doc,),
            partitions=4,
        ),
    )

    kv_calls: list[tuple[str, str]] = []

    class _ForbidKvRecords:
        async def take_trust_record(self, record: str, key: str, *, now: datetime) -> bool:
            kv_calls.append((record, key))
            raise AssertionError("fetch_trust must check local trust/bootstrap.json before network KV")

    adapter_stub = SimpleNamespace(planned_rotation_armed=True)
    host = MessageHost(
        layout,
        HostProfile("gateway", ("team_c31",), ("gateway",)),
        nc=None,
        adapter=adapter_stub,
        clock=lambda: now,
    )
    host._trust = trust
    host.records = _ForbidKvRecords()  # type: ignore[assignment]

    frame = json.dumps(
        {
            "issuer": {
                "type": "host",
                "installation": authority_keys.installation,
                "runtime": AUTHORITY_RUNTIME,
                "team": "_installation",
                "membership_epoch": 2,
            }
        }
    ).encode("utf-8")
    assert await host.fetch_trust(frame) is True
    assert kv_calls == []
    assert trust.store.certificates_of_runtime(authority_keys.installation, AUTHORITY_RUNTIME)
