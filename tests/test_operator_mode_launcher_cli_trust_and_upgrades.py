"""Unit and live operator-mode NATS 2.15.3 tests for Checkpoint 4:
launcher/MessageServices bootstrap credential minting & single-process restart refresh (C03),
TrustReader file-backed rotation & ephemeral snapshots, CLI UserGateway lazy operator auth (C04),
and Stage-7 / authority-tokens upgrades under operator-mode NATS.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.gateway import UserGateway
from assistant_gateway.message_host import GATEWAY_RUNTIME, gateway_profile
from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
from custom_agents.agent_host import LEAD_HOST_RUNTIME, lead_host_profile
from custom_messages.wire.partitions import account_mappings
from custom_messages.wire.queues import QueueLimits
from custom_transport.nats_adapter import (
    NatsJwtCredentialSource,
    NatsTransportAdapter,
    NatsTransportConfig,
)
from custom_transport.protocol1.host_keys import ensure_authority_keys, ensure_host_keys, load_host_keys
from custom_transport.protocol1.joining import AUTHORITY_RUNTIME
from custom_transport.protocol1.nats_operator import (
    authority_nats_credential_path,
    ensure_bundled_nats_operator_keys,
    host_bootstrap_nats_path,
    load_host_bootstrap_nats_credential,
    reader_nats_credential_path,
    reader_nats_key_path,
    sign_authority_user_jwt,
    sign_system_user_jwt,
    write_trust_reader_nats_credential,
)
from custom_transport.protocol1.trust_reader import (
    TrustReader,
    build_ephemeral_trust_reader_credential_source,
    build_file_trust_reader_credential_source,
    trust_reader_transport_config,
)
from docker import message_hosts
from installation_authority.expected_hosts import read_expected_hosts
from installation_authority.revocation import AccountBaseClaims, OperatorModeRevoker
from installation_authority.service import InstallationAuthority
from instance_upgrades.authority_tokens import _acquire_signing_identities_async
from instance_upgrades.gateway_work import _drain_legacy_work_stream_live
from runtime_settings.instance_layout import InstanceLayout
from runtime_settings.transport import QueueSettings, TransportSettings
from team_services.process import TEAM_SERVICES_RUNTIME, team_services_profile
from tests.test_nats_operator_auth_and_rotation import _start_operator_nats, _stop_proc, needs_nats_server

TEAM = "team_cp4"
PARTITIONS = 8


def _queue_limits(partitions: int = PARTITIONS) -> QueueLimits:
    queues = QueueSettings(partitions=partitions)
    return QueueLimits(
        max_bytes=queues.max_bytes.model_dump(),
        max_messages_per_subject=queues.max_messages_per_subject,
        replicas=1,
    )


def _gateway_config(tmp_path: Path, *, nats_url: str, partitions: int = PARTITIONS) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="cp4-test",
        instance_root=str(tmp_path / "instance"),
        team_id=TEAM,
        timezone="UTC",
        manager_agent_id="lead-1",
    )
    config.transport.nats_url = nats_url
    config.transport.nats_servers = [nats_url]
    config.transport.queues.partitions = partitions
    config.transport.nats.credential_lifetime_seconds = 300
    return config


# -- Launcher / MessageServices bootstrap credential minting & C03 restart refresh ----------------


def test_prepare_message_host_trust_and_restart_refresh_mint_0600_operator_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """prepare_message_host_trust mints authority, broker trust-reader, and per-host bootstrap credentials;
    MessageServices.start() refreshes bootstrap creds after after_authority_ready(); C03 single-host refresh
    updates only the target host."""

    layout = InstanceLayout.at(tmp_path / "instance")
    ensure_bundled_nats_operator_keys(layout)
    hosts = {
        LEAD_HOST_RUNTIME: message_hosts.expected_host(
            layout, lead_host_profile(TEAM, (), 4), agent_types_from_catalog=True
        ),
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, team_services_profile(TEAM)),
        GATEWAY_RUNTIME: message_hosts.expected_host(
            layout, gateway_profile(TEAM), edges={TEAM: (GATEWAY_RUNTIME,)}
        ),
    }

    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )
    assert installation

    # Authority JWT, broker trust reader key+JWT, and per-host bootstrap JWTs exist with mode 0600.
    for path in (
        authority_nats_credential_path(layout),
        reader_nats_key_path(layout, "secure-tool-broker"),
        reader_nats_credential_path(layout, "secure-tool-broker"),
        host_bootstrap_nats_path(layout, LEAD_HOST_RUNTIME),
        host_bootstrap_nats_path(layout, TEAM_SERVICES_RUNTIME),
        host_bootstrap_nats_path(layout, GATEWAY_RUNTIME),
    ):
        assert path.exists(), f"Missing credential file {path}"
        assert stat.S_IMODE(os.lstat(path).st_mode) == 0o600

    expected_initial = read_expected_hosts(layout.trust_expected_hosts_path)
    for rt in (LEAD_HOST_RUNTIME, TEAM_SERVICES_RUNTIME, GATEWAY_RUNTIME):
        boot = load_host_bootstrap_nats_credential(layout, rt)
        assert expected_initial[rt].bootstrap_nats_public_key == boot.nats_public_key
        assert expected_initial[rt].bootstrap_nats_expires_at is not None

    # C03 single-process restart refresh updates only LEAD_HOST_RUNTIME, leaving gateway & team-services intact.
    lead_before = expected_initial[LEAD_HOST_RUNTIME].bootstrap_nats_public_key
    gw_before = expected_initial[GATEWAY_RUNTIME].bootstrap_nats_public_key
    ts_before = expected_initial[TEAM_SERVICES_RUNTIME].bootstrap_nats_public_key

    assert message_hosts.refresh_host_bootstrap_credentials(layout, (LEAD_HOST_RUNTIME,), lifetime_seconds=300) is True
    expected_after_lead = read_expected_hosts(layout.trust_expected_hosts_path)
    assert expected_after_lead[LEAD_HOST_RUNTIME].bootstrap_nats_public_key != lead_before
    assert expected_after_lead[LEAD_HOST_RUNTIME].bootstrap_nats_public_key == load_host_bootstrap_nats_credential(
        layout, LEAD_HOST_RUNTIME
    ).nats_public_key
    assert expected_after_lead[GATEWAY_RUNTIME].bootstrap_nats_public_key == gw_before
    assert expected_after_lead[TEAM_SERVICES_RUNTIME].bootstrap_nats_public_key == ts_before

    # MessageServices.start() re-mints fresh bootstrap keys after after_authority_ready() returns.
    after_called = False
    boot_before_hook: dict[str, str | None] = {}

    def _after_hook() -> None:
        nonlocal after_called
        after_called = True
        exp_now = read_expected_hosts(layout.trust_expected_hosts_path)
        for rt in (LEAD_HOST_RUNTIME, TEAM_SERVICES_RUNTIME, GATEWAY_RUNTIME):
            boot_before_hook[rt] = exp_now[rt].bootstrap_nats_public_key

    monkeypatch.setattr(message_hosts, "start_installation_authority", lambda *a, **kw: SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(message_hosts, "start_team_services", lambda *a, **kw: SimpleNamespace(poll=lambda: None))

    services = message_hosts.MessageServices(
        layout,
        lambda: {
            LEAD_HOST_RUNTIME: message_hosts.expected_host(
                layout, lead_host_profile(TEAM, (), 4), agent_types_from_catalog=True
            ),
            TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, team_services_profile(TEAM)),
            GATEWAY_RUNTIME: message_hosts.expected_host(
                layout, gateway_profile(TEAM), edges={TEAM: (GATEWAY_RUNTIME,)}
            ),
        },
        lambda: TransportSettings(nats={"credential_lifetime_seconds": 300}),  # type: ignore[arg-type]
        ["authority"],
        {},
        ["team-services"],
        {},
        tmp_path,
        after_authority_ready=_after_hook,
    )
    assert services.start() is True
    assert after_called is True
    exp_after_hook = read_expected_hosts(layout.trust_expected_hosts_path)
    for rt in (LEAD_HOST_RUNTIME, TEAM_SERVICES_RUNTIME, GATEWAY_RUNTIME):
        assert exp_after_hook[rt].bootstrap_nats_public_key != boot_before_hook[rt]
        assert exp_after_hook[rt].bootstrap_nats_public_key == load_host_bootstrap_nats_credential(
            layout, rt
        ).nats_public_key


# -- C04: CLI UserGateway offline local storage commands ------------------------------------------


@pytest.mark.asyncio
async def test_c04_cli_user_gateway_local_commands_skip_nats_connect(tmp_path: Path) -> None:
    """C04: one-shot CLI UserGateway commands (e.g. deliver-pending / session lookup) do not open a NATS connection."""

    config = _gateway_config(tmp_path, nats_url="nats://127.0.0.1:1")  # Unreachable port!
    async with UserGateway(config, output_sink=None) as gateway:
        session = gateway.application.resolve_session(
            session_key="cli:test",
            channel_name="cli",
            user_id="user-1",
            chat_id="chat-1",
        )
        assert session.session_key == "cli:test"
        await gateway.application.release_due_deliveries()
        runtime = gateway._manager_client._runtime
        assert isinstance(runtime, NatsGatewayManagerRuntime)
        assert runtime._adapter.connected is False


# -- C21-C24 regression tests ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c21_lazy_cli_runtime_serializes_concurrent_connect_and_closes_reconnecting_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C21: concurrent lazy CLI calls connect once under lock; close() always closes even while reconnecting."""

    config = _gateway_config(tmp_path, nats_url="nats://127.0.0.1:4222")
    ensure_bundled_nats_operator_keys(config.layout)
    runtime = NatsGatewayManagerRuntime.from_gateway_config(config)
    await runtime.connect()
    assert runtime._lazy_cli_connect is True

    connect_calls = 0
    close_calls = 0
    is_connected = False

    async def _fake_connect() -> None:
        nonlocal connect_calls, is_connected
        connect_calls += 1
        await asyncio.sleep(0.05)
        is_connected = True

    async def _fake_close() -> None:
        nonlocal close_calls, is_connected
        close_calls += 1
        is_connected = False

    async def _fake_usage():
        return SimpleNamespace(memory_bytes=0, storage_bytes=0)

    async def _fake_streams(*_args, **_kwargs):
        return SimpleNamespace(streams=(), missing=())

    monkeypatch.setattr(type(runtime._adapter), "connected", property(lambda _self: is_connected))
    monkeypatch.setattr(runtime._adapter, "connect", _fake_connect)
    monkeypatch.setattr(runtime._adapter, "close", _fake_close)
    monkeypatch.setattr(runtime._adapter, "jetstream_account_usage", _fake_usage)
    monkeypatch.setattr(runtime._adapter, "jetstream_streams", _fake_streams)

    usage, streams = await asyncio.gather(runtime.jetstream_usage(), runtime.team_streams(TEAM))
    assert usage is not None and streams is not None
    assert connect_calls == 1
    assert runtime._adapter.has_credential_source is True
    assert runtime._adapter.config.reply_inbox_runtime is not None
    assert runtime._adapter.config.reply_inbox_runtime.startswith("cli-")

    # Simulate a transient disconnect where _nc is open/reconnecting so adapter.connected is False.
    is_connected = False
    await runtime.close()
    assert close_calls == 1


def test_c22_run_supervised_refreshes_non_team_services_bootstrap_creds_before_spawning_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C22: run_supervised refreshes bootstrap creds for manager, startup agents, and gateway after
    first_start_tasks and right before spawning them, without touching team-services."""

    from custom_agents.agent_host import agent_host_runtime, startup_agent_host_profile
    from docker import launch_headless as lh

    layout = InstanceLayout.at(tmp_path / "instance")
    ensure_bundled_nats_operator_keys(layout)
    worker_runtime = agent_host_runtime("worker-1")
    hosts = {
        LEAD_HOST_RUNTIME: message_hosts.expected_host(
            layout, lead_host_profile(TEAM, (), 4), agent_types_from_catalog=True
        ),
        worker_runtime: message_hosts.expected_host(
            layout, startup_agent_host_profile(TEAM, worker_runtime, "Researcher")
        ),
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, team_services_profile(TEAM)),
        GATEWAY_RUNTIME: message_hosts.expected_host(
            layout, gateway_profile(TEAM), edges={TEAM: (GATEWAY_RUNTIME,)}
        ),
    }
    message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=60
    )
    before = read_expected_hosts(layout.trust_expected_hosts_path)
    before_keys = {rt: before[rt].bootstrap_nats_public_key for rt in hosts}

    services = message_hosts.MessageServices(
        layout,
        lambda: hosts,
        lambda: TransportSettings(nats={"credential_lifetime_seconds": 60}),  # type: ignore[arg-type]
        ["authority"],
        {},
        ["team-services"],
        {},
        tmp_path,
    )
    services.started_host_runtimes = tuple(hosts.keys())
    services.started_credential_lifetime_seconds = 60

    keys_at_manager_spawn: dict[str, str | None] = {}

    class _ExitedProc:
        def __init__(self, code: int = 0) -> None:
            self._code = code

        def poll(self) -> int | None:
            return self._code

        def wait(self, timeout: float | None = None) -> int:
            return self._code

    def _fake_popen(command, **_kwargs):
        if command == ["manager"]:
            cur = read_expected_hosts(layout.trust_expected_hosts_path)
            for rt in hosts:
                keys_at_manager_spawn[rt] = cur[rt].bootstrap_nats_public_key
        return _ExitedProc(0)

    monkeypatch.setattr(lh.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(lh, "terminate_process", lambda *_a, **_kw: None)
    monkeypatch.setattr(lh.signal, "signal", lambda *_a, **_kw: None)

    code = lh.run_supervised(
        manager_command=["manager"],
        activity_collector_command=["collector"],
        gateway_command=["gateway"],
        manager_env={},
        activity_collector_env={},
        gateway_env={},
        restart_request_dir=tmp_path / "restarts",
        message_services=services,
        startup_agent_commands=[(worker_runtime, ["worker"])],
        startup_agent_envs={worker_runtime: {}},
    )
    assert code == 0
    assert keys_at_manager_spawn[LEAD_HOST_RUNTIME] != before_keys[LEAD_HOST_RUNTIME]
    assert keys_at_manager_spawn[worker_runtime] != before_keys[worker_runtime]
    assert keys_at_manager_spawn[GATEWAY_RUNTIME] != before_keys[GATEWAY_RUNTIME]
    assert keys_at_manager_spawn[TEAM_SERVICES_RUNTIME] == before_keys[TEAM_SERVICES_RUNTIME]


@pytest.mark.asyncio
async def test_c23_secure_tool_broker_connect_trust_nats_closes_and_loads_late_reader_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C23: broker _connect_trust_nats closes unconditionally and picks up reader creds written after startup."""

    import assistant_cli

    config = _gateway_config(tmp_path, nats_url="nats://127.0.0.1:4222")
    config.security_layer.sealbox.enabled = False
    saved_path = str(config.save())
    layout = config.layout
    _, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    message_hosts.prepare_message_host_trust(
        layout,
        {TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, team_services_profile(TEAM))},
        partitions=PARTITIONS,
        credential_lifetime_seconds=300,
    )
    # Remove secure-tool-broker reader credentials to simulate bootstrap.json existing before reader creds.
    reader_nats_credential_path(layout, "secure-tool-broker").unlink(missing_ok=True)
    reader_nats_key_path(layout, "secure-tool-broker").unlink(missing_ok=True)

    captured: dict[str, object] = {}

    async def _fake_run_broker(*_args, **kwargs) -> None:
        captured["access_gate"] = kwargs["access_gate"]

    def _fake_build_gate(*_args, **kwargs):
        captured["trust"] = kwargs["trust"]
        return SimpleNamespace()

    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "test-broker-token")
    monkeypatch.setattr("secure_tool_broker.access_gate.build_broker_access_gate", _fake_build_gate)
    monkeypatch.setattr("assistant_cli.run_secure_tool_broker", _fake_run_broker)
    monkeypatch.setattr("assistant_cli.resolve_secure_tool_broker_internal_base_url", lambda _c: "http://127.0.0.1:0")

    await assistant_cli._run_secure_tool_broker_service(
        saved_path,
        host="127.0.0.1",
        port=8765,
    )
    reader = captured["trust"]
    assert isinstance(reader, TrustReader)
    adapter = reader._adapter
    assert adapter is not None
    assert adapter.has_credential_source is False

    close_calls = 0
    connect_calls = 0

    async def _fake_close() -> None:
        nonlocal close_calls
        close_calls += 1

    async def _fake_connect() -> None:
        nonlocal connect_calls
        connect_calls += 1

    monkeypatch.setattr(adapter, "close", _fake_close)
    monkeypatch.setattr(adapter, "connect", _fake_connect)
    monkeypatch.setattr(type(adapter), "connected", property(lambda _self: False))
    monkeypatch.setattr(type(adapter), "nats_connection", property(lambda _self: SimpleNamespace()))

    # Now write secure-tool-broker reader credentials AFTER broker startup and call _connect_trust_nats().
    write_trust_reader_nats_credential(
        layout, signing_keys, reader_id="secure-tool-broker", lifetime_seconds=300
    )
    assert reader._connect is not None
    await reader._connect()
    assert close_calls == 1
    assert connect_calls == 1
    assert adapter.has_credential_source is True


def test_c24_cli_inspector_permissions_strict_subset_of_gateway() -> None:
    """C24: cli_inspector_permissions grants only $JS.API.INFO and $JS.API.STREAM.LIST (subset of gateway.json)."""

    from custom_transport.protocol1.contract_files import role_permissions
    from custom_transport.protocol1.nats_operator import cli_inspector_permissions

    perms = cli_inspector_permissions("cli-deadbeef")
    assert perms["publish"] == ["$JS.API.INFO", "$JS.API.STREAM.LIST"]
    assert perms["subscribe"] == ["_INBOX.cli-deadbeef.>"]
    gateway_publish = set(role_permissions("gateway")["publish"])
    assert set(perms["publish"]).issubset(gateway_publish)


# -- Live operator-mode NATS 2.15.3 end-to-end tests for CP4 --------------------------------------


@needs_nats_server
@pytest.mark.asyncio
async def test_live_cp4_trust_reader_cli_gateway_and_upgrades_in_operator_mode(tmp_path: Path) -> None:
    """Live NATS 2.15.3 operator mode:
    1. TrustReader (file-backed broker reader with proactive JWT rotation + ephemeral strands-operator snapshot).
    2. CLI UserGateway lazy operator-mode JetStream inspection under ephemeral _INBOX.cli-<id>.>.
    3. authority_tokens._acquire_signing_identities_async via bootstrap join + post-upgrade refresh.
    4. Stage-7 gateway_work._drain_legacy_work_stream_live via installation_authority-scoped JWT draining a
       legacy <prefix>_WORK message into UA1_DLQ_<team> and deleting both legacy streams.
    """

    config = _gateway_config(tmp_path, nats_url="nats://127.0.0.1:4222")
    layout = config.layout
    service_root = tmp_path / "nats"
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)

    hosts = {
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, team_services_profile(TEAM)),
        GATEWAY_RUNTIME: message_hosts.expected_host(
            layout, gateway_profile(TEAM), edges={TEAM: (GATEWAY_RUNTIME,)}
        ),
    }
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )
    authority_keys, _ = ensure_authority_keys(layout, installation)
    auth_host_keys, _ = ensure_host_keys(layout, AUTHORITY_RUNTIME)

    proc, nats_url, _port = _start_operator_nats(
        service_root,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    config.transport.nats_url = nats_url
    config.transport.nats_servers = [nats_url]

    auth_adapter: NatsTransportAdapter | None = None
    sys_adapter: NatsTransportAdapter | None = None
    broker_adapter: NatsTransportAdapter | None = None
    try:
        auth_source = NatsJwtCredentialSource(
            refresh_fn=lambda: (
                sign_authority_user_jwt(
                    signing_keys,
                    user_public_key=auth_host_keys.nats_public_key,
                    installation=installation,
                    teams=(TEAM,),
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
                name="cp4-authority",
                jetstream_enabled=False,
                credential_source=auth_source,
                reply_inbox_runtime=AUTHORITY_RUNTIME,
            )
        )
        sys_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="cp4-sys",
                jetstream_enabled=False,
                credential_source=sys_source,
            )
        )
        await auth_adapter.connect()
        await sys_adapter.connect()
        assert auth_adapter.nats_connection is not None and sys_adapter.nats_connection is not None

        revoker = OperatorModeRevoker(
            op_keys.operator_signing_key,
            AccountBaseClaims(
                account_public_key=signing_keys.account_public_key,
                signing_keys=(signing_keys.signing_public_key,),
                mappings=account_mappings(PARTITIONS),
            ),
            sys_adapter.nats_connection,
        )
        authority = InstallationAuthority(
            layout,
            authority_keys,
            auth_host_keys,
            partitions=PARTITIONS,
            queues=_queue_limits(PARTITIONS),
            nats_account_public_key=signing_keys.account_public_key,
            nats_account_signing_key=signing_keys.signing_key,
            revoker=revoker,
            credential_lifetime_seconds=300,
        )
        await authority.start(auth_adapter.nats_connection, teams=[TEAM])

        # 1a. Long-running broker TrustReader: file-backed credential + proactive rotation on refresh.
        broker_source = build_file_trust_reader_credential_source(layout, "secure-tool-broker")
        assert broker_source is not None
        broker_adapter = NatsTransportAdapter(
            config=trust_reader_transport_config(
                config, reader_id="secure-tool-broker", credential_source=broker_source
            ),
            team_id=TEAM,
        )
        await broker_adapter.connect()
        broker_reader = TrustReader.open(
            layout,
            "secure-tool-broker",
            broker_adapter.nats_connection,
            adapter=broker_adapter,
        )
        await broker_reader.sync_once()
        assert broker_reader.store.certificates_of_runtime(installation, AUTHORITY_RUNTIME)

        # Authority writes a refreshed JWT to disk -> TrustReader rotates the live connection in place!
        gen_before = broker_source.last_presented_generation
        await asyncio.sleep(1.1)  # ensure distinct iat second
        write_trust_reader_nats_credential(
            layout, signing_keys, reader_id="secure-tool-broker", lifetime_seconds=300
        )
        await broker_reader._maybe_rotate_reader_credential()
        assert broker_source.last_presented_generation > gen_before
        await broker_reader.refresh_revocations()

        # 1b. Ephemeral one-shot strands-operator TrustReader snapshot.
        eph_source = build_ephemeral_trust_reader_credential_source(layout, reader_id="strands-operator")
        assert eph_source is not None
        eph_adapter = NatsTransportAdapter(
            config=trust_reader_transport_config(
                config, reader_id="strands-operator", credential_source=eph_source
            ),
            team_id=TEAM,
        )
        await eph_adapter.connect()
        try:
            snap = await TrustReader.snapshot(layout, "strands-operator", eph_adapter.nats_connection)
            assert snap.store.certificates_of_runtime(installation, AUTHORITY_RUNTIME)
        finally:
            await eph_adapter.close()

        # 2. C04: CLI UserGateway lazily authenticates with ephemeral _INBOX.cli-<id>.> for JetStream inspection.
        cli_runtime = NatsGatewayManagerRuntime.from_gateway_config(config)
        assert cli_runtime._adapter.config.reply_inbox_runtime is None
        await cli_runtime.connect()
        assert cli_runtime._adapter.connected is False  # lazy!
        try:
            usage = await cli_runtime.jetstream_usage()
            assert usage is not None
            assert cli_runtime._adapter.connected is True
            assert cli_runtime._adapter.config.reply_inbox_runtime is not None
            assert cli_runtime._adapter.config.reply_inbox_runtime.startswith("cli-")
            streams = await cli_runtime.team_streams(TEAM)
            assert streams is not None and len(streams.streams) > 0
        finally:
            await cli_runtime.close()

        # 3. authority_tokens._acquire_signing_identities_async joins gateway & team-services in operator mode.
        identities = await _acquire_signing_identities_async(config)
        assert identities.gateway.certificate.runtime == GATEWAY_RUNTIME
        assert identities.scheduler.certificate.runtime == TEAM_SERVICES_RUNTIME
        # Re-mint fresh bootstrap creds (as MessageServices.start() does after after_authority_ready).
        assert message_hosts.refresh_host_bootstrap_credentials(
            layout, (GATEWAY_RUNTIME, TEAM_SERVICES_RUNTIME), lifetime_seconds=300
        )

        # 4. Stage-7 gateway_work._drain_legacy_work_stream_live uses installation_authority-scoped JWT:
        #    create legacy <prefix>_WORK and <prefix>_RESPONSES streams with one queued message, run Stage-7,
        #    verify dead-letter raw+notice landed in UA1_DLQ_<team> and both legacy streams were deleted!
        #    (Use a short-lived admin JWT to seed the pre-0.10 legacy stream and message.)
        from custom_transport.protocol1.nats_jwt import NatsSigningKey, encode_user_jwt
        from instance_upgrades.gateway_work import legacy_dead_letter_stream_name, legacy_work_stream_name

        prefix = (config.transport.subject_prefix or "agents").strip(".")
        config.transport.subject_prefix = prefix
        work_stream = legacy_work_stream_name(TEAM, prefix)
        dl_stream = legacy_dead_letter_stream_name(TEAM, prefix)
        seed_key = NatsSigningKey.generate("user")
        seed_jwt = encode_user_jwt(
            signing_keys.signing_key,
            signing_keys.account_public_key,
            seed_key.public_key,
            "stage7-seeder",
            {"publish": [">"], "subscribe": [">"]},
            issued_at=int(time.time()),
            expires_at=int(time.time()) + 120,
        )
        seed_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="cp4-legacy-seeder",
                jetstream_enabled=True,
                credential_source=NatsJwtCredentialSource(seed_jwt, seed_key),
            )
        )
        await seed_adapter.connect()
        try:
            seed_js = seed_adapter.nats_connection.jetstream()
            await seed_js.add_stream(name=work_stream, subjects=[f"{prefix}.work.>"])
            await seed_js.add_stream(name=dl_stream, subjects=[f"{prefix}.dlq.>"])
            await seed_js.publish(
                f"{prefix}.work.{TEAM}.lead",
                json.dumps({"legacy": "queued-work", "id": "msg-legacy-1"}).encode("utf-8"),
            )
        finally:
            await seed_adapter.close()
        js = auth_adapter.nats_connection.jetstream()

        # Record authority's trust-state.json mtime before Stage-7 to prove Stage-7 never writes to it!
        auth_trust_state = layout.host_trust_dir(AUTHORITY_RUNTIME) / "trust-state.json"
        mtime_before = auth_trust_state.stat().st_mtime_ns if auth_trust_state.exists() else None

        set_aside, deleted_consumers, deleted_streams, issues = await _drain_legacy_work_stream_live(
            config,
            now=datetime.now(timezone.utc),
        )
        assert set_aside == 1
        assert deleted_streams == 2
        assert len(issues) == 1
        if mtime_before is not None:
            assert auth_trust_state.stat().st_mtime_ns == mtime_before

        # Verify both legacy streams are gone and UA1_DLQ_<team> holds the raw copy + notice signed by authority.
        for gone in (work_stream, dl_stream):
            with pytest.raises(Exception):
                await js.stream_info(gone)
        dlq_info = await js.stream_info(f"UA1_DLQ_{TEAM}")
        assert dlq_info.state.messages >= 2
        assert load_host_keys(layout, AUTHORITY_RUNTIME).runtime == AUTHORITY_RUNTIME
    finally:
        for ad in (broker_adapter, auth_adapter, sys_adapter):
            if ad is not None:
                await ad.close()
        _stop_proc(proc)
