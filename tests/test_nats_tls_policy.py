"""Tests for non-loopback NATS TLS enforcement, operator transport.tls settings, and pre-upgrade refusal (Phase 0.3 / D2)."""

from __future__ import annotations

import asyncio
import datetime as dt
import ipaddress
import logging
import os
import shutil
import socket
import ssl
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from runtime_settings.instance_config import (
    INSTANCE_CONFIG_SCHEMA_VERSION,
    MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION,
    GatewayInstanceConfig,
)
from runtime_settings.deployment_environment import apply_deployment_environment
from assistant_gateway.nats_manager_runtime import (
    NatsGatewayManagerRuntime,
    NatsGatewayManagerRuntimeSettings,
)
from custom_transport.nats_adapter import (
    NatsTlsOptions,
    NatsTransportAdapter,
    NatsTransportConfig,
    _disallowed_plaintext_hosts,
    bootstrap_join_connection,
    nats_transport_config_from_settings,
)
from custom_transport.protocol1.trust_reader import trust_reader_transport_config
from custom_transport.tls_policy import (
    prepare_nats_tls_options,
    require_tls_for_remote_nats_endpoints,
)
from installation_authority.federation import FederationStore
from installation_authority.process import (
    system_transport_config as authority_system_transport_config,
    transport_config as authority_transport_config,
)
from runtime_settings.transport import (
    TransportSettings,
    reject_plaintext_remote_nats_env_vars,
)
from team_services.process import transport_config as team_services_transport_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_self_signed_ca(tmp_path: Path, name: str = "ca.pem") -> Path:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ua-test-ca.example.test")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=7))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    ca_path = tmp_path / name
    ca_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return ca_path


def _install_fake_nats_client(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    import nats.aio.client as nats_client_mod

    recorded: list[dict[str, Any]] = []

    class _FakeNatsClient:
        is_connected = True

        async def connect(self, **kwargs: Any) -> None:
            recorded.append(dict(kwargs))

        async def close(self) -> None:
            return None

    monkeypatch.setattr(nats_client_mod, "Client", _FakeNatsClient)
    return recorded


def _fake_bootstrap_cred() -> Any:
    return SimpleNamespace(jwt="eyJ.fake.jwt", signing_key=lambda: SimpleNamespace(sign=lambda nonce: b"sig"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    [
        "nats://10.0.0.5:4222",
        "nats://nats.example.test:4222",
        "nats+tls://nats.example.test:4222",
    ],
)
async def test_connect_and_bootstrap_refuse_non_loopback_plaintext_before_socket_open(
    monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    recorded = _install_fake_nats_client(monkeypatch)

    adapter = NatsTransportAdapter(config=NatsTransportConfig(servers=[endpoint], jetstream_enabled=False))
    with pytest.raises(ValueError, match=r"tls://"):
        await adapter.connect()
    assert recorded == []

    with pytest.raises(ValueError, match=r"tls://"):
        async with bootstrap_join_connection([endpoint], "worker-1", _fake_bootstrap_cred()):
            pass
    assert recorded == []


@pytest.mark.asyncio
async def test_mixed_loopback_plaintext_and_tls_list_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = _install_fake_nats_client(monkeypatch)
    mixed = ["nats://127.0.0.1:4222", "tls://nats.example.test:4222"]

    with pytest.raises(ValueError, match="Mixed plaintext nats:// and tls://"):
        require_tls_for_remote_nats_endpoints(mixed)

    adapter = NatsTransportAdapter(config=NatsTransportConfig(servers=mixed, jetstream_enabled=False))
    with pytest.raises(ValueError, match="Mixed plaintext nats:// and tls://"):
        await adapter.connect()
    assert recorded == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "loopback_url",
    [
        "nats://127.0.0.1:4222",
        "nats://localhost:4222",
        "nats://[::1]:4222",
    ],
)
async def test_loopback_plaintext_connects_without_tls_context(
    monkeypatch: pytest.MonkeyPatch, loopback_url: str
) -> None:
    recorded = _install_fake_nats_client(monkeypatch)
    adapter = NatsTransportAdapter(config=NatsTransportConfig(servers=[loopback_url], jetstream_enabled=False))
    await adapter.connect()
    assert len(recorded) == 1
    assert recorded[0]["servers"] == [loopback_url]
    assert "tls" not in recorded[0]

    async with bootstrap_join_connection([loopback_url], "worker-1", _fake_bootstrap_cred()):
        pass
    assert len(recorded) == 2
    assert "tls" not in recorded[1]


@pytest.mark.asyncio
async def test_config_yaml_to_nats_connect_kwargs_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01: End-to-end config YAML -> GatewayInstanceConfig -> shared builder -> nats-py kwargs."""
    ca_path = _write_self_signed_ca(tmp_path)
    recorded = _install_fake_nats_client(monkeypatch)

    def _load_cfg(name: str, transport_yaml: str) -> GatewayInstanceConfig:
        root = tmp_path / name
        root.mkdir(parents=True, exist_ok=True)
        cfg_path = root / "instance_config.yaml"
        cfg_path.write_text(
            f"schema_version: {INSTANCE_CONFIG_SCHEMA_VERSION}\n"
            f"instance_name: {name}\n"
            f"instance_root: {root}\n"
            "gateway:\n"
            "  team_id: team_tls\n"
            "transport:\n"
            f"{transport_yaml}",
            encoding="utf-8",
        )
        return GatewayInstanceConfig.load_saved(cfg_path)

    # 1. Loopback plaintext -> no tls kwarg
    cfg_local = _load_cfg("local", "  nats_url: nats://127.0.0.1:4222\n  nats_servers: ['nats://127.0.0.1:4222']\n")
    adapter = NatsTransportAdapter(config=nats_transport_config_from_settings(cfg_local.transport, jetstream_enabled=False))
    await adapter.connect()
    assert recorded[-1]["servers"] == ["nats://127.0.0.1:4222"]
    assert "tls" not in recorded[-1]

    # 2. tls:// with system trust -> no custom tls kwarg (nats-py uses system roots)
    cfg_sys = _load_cfg("sys", "  nats_url: tls://nats.example.test:4222\n  nats_servers: ['tls://nats.example.test:4222']\n")
    adapter = NatsTransportAdapter(config=nats_transport_config_from_settings(cfg_sys.transport, jetstream_enabled=False))
    await adapter.connect()
    assert recorded[-1]["servers"] == ["tls://nats.example.test:4222"]
    assert "tls" not in recorded[-1]

    # 3. tls:// with configured private CA -> verified TLS 1.2+ SSLContext passed to nats-py
    cfg_ca = _load_cfg(
        "ca",
        "  nats_url: tls://nats.example.test:4222\n"
        "  nats_servers: ['tls://nats.example.test:4222']\n"
        "  tls:\n"
        f"    ca_cert_path: {ca_path}\n",
    )
    adapter = NatsTransportAdapter(config=nats_transport_config_from_settings(cfg_ca.transport, jetstream_enabled=False))
    await adapter.connect()
    ctx = recorded[-1].get("tls")
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.minimum_version == ssl.TLSVersion.TLSv1_2
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True

    # Also verify bootstrap_join_connection receives the same TLS context
    async with bootstrap_join_connection(
        cfg_ca.transport.nats_servers,
        "worker-1",
        _fake_bootstrap_cred(),
        tls_ca_cert_path=cfg_ca.transport.tls.ca_cert_path,
    ):
        pass
    assert isinstance(recorded[-1].get("tls"), ssl.SSLContext)

    # 4. CA configured beside loopback-only nats:// -> NO tls context passed (avoids SecureConnWantedError)
    cfg_local_with_ca = _load_cfg(
        "local_ca",
        "  nats_url: nats://127.0.0.1:4222\n"
        "  nats_servers: ['nats://127.0.0.1:4222']\n"
        "  tls:\n"
        f"    ca_cert_path: {ca_path}\n",
    )
    adapter = NatsTransportAdapter(
        config=nats_transport_config_from_settings(cfg_local_with_ca.transport, jetstream_enabled=False)
    )
    await adapter.connect()
    assert "tls" not in recorded[-1]

    # Verify all process builders propagate transport.tls.ca_cert_path
    assert team_services_transport_config(cfg_ca).tls_ca_cert_path == ca_path
    assert authority_transport_config(cfg_ca).tls_ca_cert_path == ca_path
    assert authority_system_transport_config(cfg_ca, credential_source=SimpleNamespace()).tls_ca_cert_path == ca_path  # type: ignore[arg-type]
    assert trust_reader_transport_config(cfg_ca, reader_id="reader-1").tls_ca_cert_path == ca_path
    gw_settings = NatsGatewayManagerRuntimeSettings.from_gateway_config(cfg_ca)
    gw_runtime = NatsGatewayManagerRuntime(settings=gw_settings)
    assert gw_runtime._adapter.config.tls_ca_cert_path == ca_path


def test_missing_ca_file_fails_before_socket_open(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.pem"
    with pytest.raises(FileNotFoundError, match="NATS TLS CA certificate not found"):
        prepare_nats_tls_options(["tls://nats.example.test:4222"], ca_cert_path=missing)


def test_settings_and_env_refuse_plaintext_remote_nats_with_setting_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"10\.0\.0\.5.*NATS_URL.*tls://"):
        reject_plaintext_remote_nats_env_vars({"NATS_URL": "nats://10.0.0.5:4222"})

    with pytest.raises(ValueError, match=r"nats\.remote\.test.*NATS_SERVERS.*tls://"):
        reject_plaintext_remote_nats_env_vars({"NATS_SERVERS": "nats://nats.remote.test:4222"})

    with pytest.raises(ValueError, match=r"10\.0\.0\.5.*transport\.nats_url.*tls://"):
        TransportSettings(nats_url="nats://10.0.0.5:4222")

    # apply_deployment_environment propagates NATS_TLS_CA_CERT and enforces TLS policy
    ca_path = _write_self_signed_ca(tmp_path)
    cfg = GatewayInstanceConfig(instance_name="env-tls", instance_root=str(tmp_path))
    apply_deployment_environment(
        cfg,
        {"NATS_URL": "tls://nats.example.test:4222", "NATS_TLS_CA_CERT": str(ca_path)},
    )
    assert cfg.transport.nats_url == "tls://nats.example.test:4222"
    assert cfg.transport.tls.ca_cert_path == str(ca_path)


@pytest.mark.parametrize("launcher", ["launch_headless", "run_bundle"])
@pytest.mark.parametrize("source", ["config_yaml", "env_file"])
def test_launchers_refuse_plaintext_remote_nats_before_any_disk_change_without_leaking_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    launcher: str,
    source: str,
) -> None:
    """C03/C19/C22/C23: Both launchers refuse plaintext remote NATS cleanly before disk writes,
    with no raw Pydantic dump and no leaked URL credentials."""
    from docker import launch_headless, run_bundle

    instance_root = tmp_path / f"instance-{launcher}-{source}"
    instance_root.mkdir(parents=True)
    config_path = instance_root / "instance_config.yaml"
    env_path = tmp_path / f"team-{launcher}-{source}.env"
    secret_user = "secret-nats-user"
    secret_pass = "secret-nats-password"
    bad_url = f"nats://{secret_user}:{secret_pass}@10.0.0.5:4222"

    if source == "config_yaml":
        transport_block = f"transport:\n  nats_url: {bad_url}\n"
        env_contents = "TEAM_LOCAL_NATS_ENABLED=false\n"
        expected_setting = "transport.nats_url"
    else:
        transport_block = ""
        env_contents = f"TEAM_LOCAL_NATS_ENABLED=false\nNATS_URL={bad_url}\n"
        expected_setting = "NATS_URL"

    # Use the oldest upgradeable schema version so the launchers would otherwise
    # migrate instance_config.yaml on disk if precheck_launch_nats_policy did
    # not refuse plaintext remote NATS first.
    original_yaml = (
        f"schema_version: {MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION}\n"
        f"instance_name: legacy-{launcher}-{source}\n"
        f"instance_root: {instance_root}\n"
        "team_id: team_ext\n"
        "timezone: UTC\n"
        f"{transport_block}"
    )
    config_path.write_text(original_yaml, encoding="utf-8")
    env_path.write_text(env_contents, encoding="utf-8")

    for var in (
        "NATS_URL",
        "NATS_SERVERS",
        "NATS_USER",
        "NATS_PASSWORD",
        "NATS_USER_FILE",
        "NATS_PASSWORD_FILE",
        "TEAM_LOCAL_NATS_ENABLED",
    ):
        monkeypatch.delenv(var, raising=False)
    # Fail fast instead of binding the port-18090 upgrade splash screen if a
    # fixture ever triggers the upgrade-order guard.
    monkeypatch.setenv("TEAM_FAIL_FAST_ON_UNSUPPORTED_UPGRADE", "1")
    monkeypatch.setattr(
        sys, "argv", [f"{launcher}.py", "--config", str(config_path), "--env", str(env_path)]
    )

    caplog.set_level(logging.ERROR)
    if launcher == "launch_headless":
        # launch_headless locates ua-telemetry before precheck_launch_nats_policy;
        # provide a non-executed stub outside instance_root so fresh checkouts
        # without a Rust build still reach and verify the NATS TLS refusal.
        stub_telemetry = tmp_path / "ua-telemetry"
        stub_telemetry.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        stub_telemetry.chmod(0o755)
        monkeypatch.setenv("UA_TELEMETRY_BIN", str(stub_telemetry))
        rc = launch_headless.main()
    else:
        monkeypatch.setattr(
            run_bundle, "run_supervised_bundle", lambda **_kw: pytest.fail("bundle must not start")
        )
        rc = run_bundle.main()

    assert rc == 2
    assert config_path.read_text(encoding="utf-8") == original_yaml
    assert env_path.read_text(encoding="utf-8") == env_contents
    assert not (instance_root / "trust").exists()
    assert not (instance_root / "state").exists()
    assert expected_setting in caplog.text
    assert "10.0.0.5" in caplog.text
    assert "tls://" in caplog.text
    assert secret_user not in caplog.text
    assert secret_pass not in caplog.text
    assert "validation error" not in caplog.text.lower()
    assert "errors.pydantic.dev" not in caplog.text


def test_refusal_redacts_url_credentials_and_names_setting_on_malformed_url(
    tmp_path: Path,
) -> None:
    """C19/C28: Embedded URL logins (including short ones) never appear in refusal or Pydantic errors;
    malformed URLs name the setting."""

    # Short login so Pydantic cannot accidentally hide it by length truncation (C28).
    cred_url = "nats://u1:pw9@10.0.0.5:4222"
    for fn, expected_setting in (
        (lambda: reject_plaintext_remote_nats_env_vars({"NATS_URL": cred_url}), "NATS_URL"),
        (lambda: reject_plaintext_remote_nats_env_vars({"NATS_SERVERS": cred_url}), "NATS_SERVERS"),
        (lambda: TransportSettings(nats_url=cred_url), "transport.nats_url"),
        (
            lambda: GatewayInstanceConfig.model_validate(
                {
                    "instance_name": "short-login-test",
                    "instance_root": str(tmp_path / "inst"),
                    "transport": {"nats_url": cred_url},
                }
            ),
            "transport.nats_url",
        ),
    ):
        with pytest.raises(ValueError) as exc_info:
            fn()
        msg = str(exc_info.value)
        assert expected_setting in msg
        assert "10.0.0.5" in msg
        assert "u1" not in msg
        assert "pw9" not in msg

    for fn, expected_setting in (
        (lambda: reject_plaintext_remote_nats_env_vars({"NATS_URL": "nats://[::1"}), "NATS_URL"),
        (lambda: reject_plaintext_remote_nats_env_vars({"NATS_SERVERS": "nats://[::1"}), "NATS_SERVERS"),
        (lambda: TransportSettings(nats_url="nats://[::1"), "transport.nats_url"),
    ):
        with pytest.raises(ValueError) as exc_info:
            fn()
        msg = str(exc_info.value)
        assert expected_setting in msg
        assert "Unreadable NATS address" in msg


@pytest.mark.asyncio
async def test_plaintext_loopback_refuses_non_loopback_discovered_and_reconnected_servers(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C21: A plaintext loopback connection fails closed if a cluster advertises or reconnects to a non-loopback peer."""
    import nats.aio.client as nats_client_mod

    state: dict[str, Any] = {
        "discovered": ["nats://127.0.0.2:4222"],
        "connected_url": "nats://127.0.0.1:4222",
        "closed": 0,
        "callbacks": {},
    }

    class _ClusterFakeNatsClient:
        def __init__(self) -> None:
            self.options: dict[str, Any] = {"allow_reconnect": True}
            self.is_connected = True
            self.is_closed = False
            self.stats = {"reconnects": 1}
            self.last_error = None

        @property
        def discovered_servers(self) -> list[str]:
            return list(state["discovered"])

        @property
        def connected_url(self) -> str:
            return str(state["connected_url"])

        async def connect(self, **kwargs: Any) -> None:
            state["callbacks"] = dict(kwargs)

        async def close(self) -> None:
            self.is_closed = True
            state["closed"] += 1

    monkeypatch.setattr(nats_client_mod, "Client", _ClusterFakeNatsClient)

    # 1. Non-loopback discovered server present right after initial connect -> fails closed immediately
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"], jetstream_enabled=False)
    )
    with pytest.raises(ValueError, match=r"127\.0\.0\.2.*no_advertise: true.*tls://"):
        await adapter.connect()
    assert state["closed"] == 1

    # 2. Clean initial loopback connect, then server advertises a non-loopback peer -> discovered_server_cb closes client
    state["discovered"] = []
    adapter2 = NatsTransportAdapter(
        config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"], jetstream_enabled=False)
    )
    await adapter2.connect()
    state["discovered"] = ["nats://10.20.30.40:4222"]
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        await state["callbacks"]["discovered_server_cb"]()
        if adapter2._lifecycle.force_close_task is not None:
            await adapter2._lifecycle.force_close_task
    assert "event=nats_plaintext_discovered_remote_refused" in caplog.text
    assert "no_advertise: true" in caplog.text
    assert state["closed"] == 2

    # 3. Clean initial loopback connect, then reconnected_cb reports non-loopback connected_url -> closes without firing reconnect hooks
    state["discovered"] = []
    adapter3 = NatsTransportAdapter(
        config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"], jetstream_enabled=False)
    )
    reconnect_fired = False

    def _on_reconnect() -> None:
        nonlocal reconnect_fired
        reconnect_fired = True

    adapter3.add_reconnect_callback(_on_reconnect)
    await adapter3.connect()
    state["connected_url"] = "nats://10.20.30.41:4222"
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        await state["callbacks"]["reconnected_cb"]()
        if adapter3._lifecycle.force_close_task is not None:
            await adapter3._lifecycle.force_close_task
    assert "event=nats_plaintext_reconnect_remote_refused" in caplog.text
    assert not reconnect_fired
    assert state["closed"] == 3

    # 4. TLS connection allows non-loopback discovered peers
    state["connected_url"] = "tls://127.0.0.2:4222"
    state["discovered"] = ["tls://127.0.0.3:4222"]
    adapter4 = NatsTransportAdapter(
        config=NatsTransportConfig(servers=["tls://127.0.0.2:4222"], jetstream_enabled=False)
    )
    await adapter4.connect()
    assert state["closed"] == 3

    # 5. C29: Unknown non-None server shapes fail closed as <unreadable> instead of being skipped
    fake_unknown = SimpleNamespace(
        connected_url="nats://127.0.0.1:4222",
        discovered_servers=[42, object()],
    )
    assert _disallowed_plaintext_hosts(fake_unknown, tls_enabled=False) == ["<unreadable>"]


def test_agent_process_path_propagates_transport_tls_from_yaml_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C22: config.yaml and NATS_TLS_* env vars propagate through config_loader -> TeamComms adapter config."""
    import config_loader
    from custom_agents.strands_team import _transport_agent_kwargs
    from custom_tools.comms_tools import TeamComms

    ca_path = _write_self_signed_ca(tmp_path)
    base_doc = yaml.safe_load((REPO_ROOT / "config.example.yaml").read_text(encoding="utf-8"))

    for var in (
        "NATS_URL",
        "NATS_SERVERS",
        "NATS_TLS_CA_CERT",
        "NATS_TLS_CLIENT_CERT",
        "NATS_TLS_CLIENT_KEY",
        "NATS_TLS_CHECK_HOSTNAME",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. From config.yaml transport.tls
    yaml_doc = yaml.safe_load(yaml.safe_dump(base_doc))
    yaml_doc["transport"]["nats_url"] = "tls://nats.example.test:4222"
    yaml_doc["transport"]["nats_servers"] = ["tls://nats.example.test:4222"]
    yaml_doc["transport"]["tls"] = {
        "ca_cert_path": str(ca_path),
        "check_hostname": False,
    }
    cfg_path = tmp_path / "yaml_tls.yaml"
    cfg_path.write_text(yaml.safe_dump(yaml_doc), encoding="utf-8")

    cfg = config_loader.load_config(str(cfg_path))
    agent_settings = config_loader.resolve_agent_type_settings(cfg, "TeamLead")
    kw = _transport_agent_kwargs(dict(agent_settings))
    comms = TeamComms()
    comms.configure_transport(
        team_id="team_tls",
        named_agent_type_queue_map={},
        **{k: v for k, v in kw.items() if k.startswith("nats_")},
    )
    adapter = comms.ensure_nats_adapter("team_tls")
    assert adapter.config.servers == ["tls://nats.example.test:4222"]
    assert adapter.config.tls_ca_cert_path == ca_path
    assert adapter.config.tls_check_hostname is False

    # 2. From NATS_URL + NATS_TLS_CA_CERT env overrides
    env_cfg_path = tmp_path / "env_tls.yaml"
    env_cfg_path.write_text(yaml.safe_dump(base_doc), encoding="utf-8")
    monkeypatch.setenv("NATS_URL", "tls://env-nats.example.test:4222")
    monkeypatch.setenv("NATS_TLS_CA_CERT", str(ca_path))
    cfg2 = config_loader.load_config(str(env_cfg_path))
    agent_settings2 = config_loader.resolve_agent_type_settings(cfg2, "TeamLead")
    kw2 = _transport_agent_kwargs(dict(agent_settings2))
    comms2 = TeamComms()
    comms2.configure_transport(
        team_id="team_tls",
        named_agent_type_queue_map={},
        **{k: v for k, v in kw2.items() if k.startswith("nats_")},
    )
    adapter2 = comms2.ensure_nats_adapter("team_tls")
    assert adapter2.config.servers == ["tls://env-nats.example.test:4222"]
    assert adapter2.config.tls_ca_cert_path == ca_path
    assert adapter2.config.tls_check_hostname is True


def test_nats_transport_config_from_settings_rejects_unrecognized_inputs() -> None:
    """C24: Shared builder accepts only TransportSettings or NatsTlsOptions and rejects unknown keys."""

    with pytest.raises(TypeError, match="TransportSettings or NatsTlsOptions"):
        nats_transport_config_from_settings({"tls": {}})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unrecognized NATS TLS option"):
        NatsTlsOptions.from_mapping({"unknown_tls_flag": True})

    with pytest.raises(ValueError, match="servers must be passed explicitly"):
        nats_transport_config_from_settings(NatsTlsOptions())


def _write_live_tls_pki(tls_dir: Path) -> dict[str, Path]:
    """Generate test CA, server cert (with SKI/AKI + SAN 127.0.0.2), and client cert/key for Python 3.14."""

    tls_dir.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)

    def _gen_key() -> rsa.RSAPrivateKey:
        return rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def _name(cn: str) -> x509.Name:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    def _make_ca(cn: str) -> tuple[rsa.RSAPrivateKey, x509.Certificate]:
        k = _gen_key()
        c = (
            x509.CertificateBuilder()
            .subject_name(_name(cn))
            .issuer_name(_name(cn))
            .public_key(k.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=5))
            .not_valid_after(now + dt.timedelta(days=2))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(
                x509.KeyUsage(True, False, False, False, False, True, True, False, False),
                critical=True,
            )
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(k.public_key()),
                critical=False,
            )
            .sign(k, hashes.SHA256())
        )
        return k, c

    def _make_leaf(
        ca_key: rsa.RSAPrivateKey,
        ca_cert: x509.Certificate,
        cn: str,
        *,
        sans: list[x509.GeneralName],
        client: bool = False,
    ) -> tuple[rsa.RSAPrivateKey, x509.Certificate]:
        k = _gen_key()
        builder = (
            x509.CertificateBuilder()
            .subject_name(_name(cn))
            .issuer_name(ca_cert.subject)
            .public_key(k.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=5))
            .not_valid_after(now + dt.timedelta(days=2))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(k.public_key()),
                critical=False,
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
                critical=False,
            )
            .add_extension(
                x509.KeyUsage(True, False, True, False, False, False, False, False, False),
                critical=True,
            )
            .add_extension(
                x509.ExtendedKeyUsage(
                    [ExtendedKeyUsageOID.CLIENT_AUTH if client else ExtendedKeyUsageOID.SERVER_AUTH]
                ),
                critical=False,
            )
        )
        if sans:
            builder = builder.add_extension(x509.SubjectAlternativeName(sans), critical=False)
        return k, builder.sign(ca_key, hashes.SHA256())

    ca_key, ca_cert = _make_ca("ua-live-test-ca.example.test")
    srv_key, srv_cert = _make_leaf(
        ca_key,
        ca_cert,
        "nats.example.test",
        sans=[
            x509.DNSName("nats.example.test"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.2")),
        ],
    )
    cli_key, cli_cert = _make_leaf(
        ca_key, ca_cert, "client.example.test", sans=[], client=True
    )

    paths = {
        "ca": tls_dir / "ca.pem",
        "server_cert": tls_dir / "server.pem",
        "server_key": tls_dir / "server.key",
        "client_cert": tls_dir / "client.pem",
        "client_key": tls_dir / "client.key",
    }
    paths["ca"].write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    paths["server_cert"].write_bytes(srv_cert.public_bytes(serialization.Encoding.PEM))
    paths["server_key"].write_bytes(
        srv_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    paths["client_cert"].write_bytes(cli_cert.public_bytes(serialization.Encoding.PEM))
    paths["client_key"].write_bytes(
        cli_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    return paths


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_nats_process(tmp_path: Path, name: str, conf_body: str) -> tuple[subprocess.Popen[bytes], int, Path]:
    configured = os.environ.get("LIVE_TEST_NATS_SERVER")
    if configured:
        if not Path(configured).is_file():
            pytest.fail(f"LIVE_TEST_NATS_SERVER points to a missing file: {configured!r}")
        binary = configured
    else:
        binary = shutil.which("nats-server")
        if not binary:
            pytest.skip("nats-server binary not installed")
    port = _free_tcp_port()
    conf_path = tmp_path / f"{name}.conf"
    log_path = tmp_path / f"{name}.log"
    conf_path.write_text(f"host: 0.0.0.0\nport: {port}\n{conf_body}", encoding="utf-8")
    proc = subprocess.Popen(
        [binary, "-c", str(conf_path), "-l", str(log_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return proc, port, log_path
        except OSError:
            time.sleep(0.05)
    proc.terminate()
    raise RuntimeError(f"nats-server {name} did not open port {port} in time")


@pytest.mark.live
@pytest.mark.nats
@pytest.mark.asyncio
async def test_live_nats_tls_handshake_ca_mtls_and_plaintext_refusal(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C22/C27: Real nats-server TLS handshake matrix through NatsTransportAdapter."""
    from nats.errors import NoServersError

    pki = _write_live_tls_pki(tmp_path / "pki")
    tls_block = f'tls {{\n  cert_file: "{pki["server_cert"]}"\n  key_file: "{pki["server_key"]}"\n}}\n'
    mtls_block = (
        f'tls {{\n  cert_file: "{pki["server_cert"]}"\n  key_file: "{pki["server_key"]}"\n'
        f'  ca_file: "{pki["ca"]}"\n  verify: true\n}}\n'
    )
    procs: list[subprocess.Popen[bytes]] = []
    try:
        p_tls, tls_port, _tls_log_path = _start_nats_process(tmp_path, "tls", tls_block)
        procs.append(p_tls)
        p_plain, plain_port, _plain_log_path = _start_nats_process(tmp_path, "plain", "")
        procs.append(p_plain)
        p_mtls, mtls_port, mtls_log_path = _start_nats_process(tmp_path, "mtls", mtls_block)
        procs.append(p_mtls)

        def _make_adapter(servers: list[str], **tls_kwargs: Any) -> NatsTransportAdapter:
            return NatsTransportAdapter(
                config=NatsTransportConfig(
                    servers=servers,
                    jetstream_enabled=False,
                    connect_timeout=2.0,
                    initial_connect_max_reconnect_attempts=1,
                    reconnect_time_wait_seconds=0.05,
                    **tls_kwargs,
                )
            )

        # 1. Configured CA succeeds over TLS and passes messages
        a_ok = _make_adapter([f"tls://127.0.0.2:{tls_port}"], tls_ca_cert_path=pki["ca"])
        await a_ok.connect()
        try:
            nc = a_ok.nats_connection
            sub = await nc.subscribe("tls.probe")
            await nc.publish("tls.probe", b"encrypted-ok")
            msg = await sub.next_msg(timeout=2.0)
            assert msg.data == b"encrypted-ok"
        finally:
            await a_ok.close()

        # 2. Missing CA is refused against private-CA server
        caplog.clear()
        a_no_ca = _make_adapter([f"tls://127.0.0.2:{tls_port}"])
        with caplog.at_level(logging.WARNING), pytest.raises(NoServersError):
            await asyncio.wait_for(a_no_ca.connect(), timeout=10.0)
        await a_no_ca.close()
        assert "event=nats_connect_failed" in caplog.text
        assert "error_type=SSLCertVerificationError" in caplog.text

        # 3. tls:// pointed at a plaintext server is refused (no downgrade)
        caplog.clear()
        a_plain = _make_adapter([f"tls://127.0.0.2:{plain_port}"], tls_ca_cert_path=pki["ca"])
        with caplog.at_level(logging.WARNING), pytest.raises(NoServersError):
            await asyncio.wait_for(a_plain.connect(), timeout=10.0)
        await a_plain.close()
        assert "event=nats_connect_failed" in caplog.text
        assert "error_type=SecureConnWantedError" in caplog.text

        # 4. mTLS server requires client cert; connects when client cert/key are configured
        caplog.clear()
        prior_cert_refusals = (
            mtls_log_path.read_text(encoding="utf-8", errors="replace").count(
                "client didn't provide a certificate"
            )
            if mtls_log_path.exists()
            else 0
        )
        a_mtls_no_cert = _make_adapter([f"tls://127.0.0.2:{mtls_port}"], tls_ca_cert_path=pki["ca"])
        with caplog.at_level(logging.WARNING), pytest.raises(NoServersError):
            await asyncio.wait_for(a_mtls_no_cert.connect(), timeout=10.0)
        assert not a_mtls_no_cert.connected
        await a_mtls_no_cert.close()

        connect_fail_msgs = [
            rec.getMessage()
            for rec in caplog.records
            if "event=nats_connect_failed" in rec.getMessage()
        ]
        assert connect_fail_msgs, f"expected event=nats_connect_failed in logs, got: {caplog.text!r}"
        logged_error_types = {
            msg.split("error_type=", 1)[1].split(None, 1)[0]
            for msg in connect_fail_msgs
            if "error_type=" in msg
        }
        # In TLS 1.3 (RFC 8446), the client's start_tls() completes as soon as it sends
        # an empty Certificate + Finished; when the mTLS server then sends the
        # certificate_required alert and closes the socket, the client legitimately sees
        # SSLError/SSLEOFError or a peer-close error (BrokenPipeError, ConnectionResetError,
        # EOFError) depending on whether write/drain or readline hits the close first.
        allowed_mtls_error_types = {
            "SSLError",
            "SSLEOFError",
            "BrokenPipeError",
            "ConnectionResetError",
            "EOFError",
        }
        assert logged_error_types, f"missing error_type in connect failure logs: {connect_fail_msgs!r}"
        assert logged_error_types <= allowed_mtls_error_types, (
            f"unexpected mTLS refusal error_type(s) {logged_error_types!r} in logs: {connect_fail_msgs!r}"
        )

        # Confirm on the mTLS server side that the unauthenticated client was genuinely
        # rejected for omitting a client certificate rather than an unrelated disconnect.
        log_deadline = time.monotonic() + 2.0
        mtls_log_text = ""
        while time.monotonic() < log_deadline:
            mtls_log_text = (
                mtls_log_path.read_text(encoding="utf-8", errors="replace")
                if mtls_log_path.exists()
                else ""
            )
            if mtls_log_text.count("client didn't provide a certificate") > prior_cert_refusals:
                break
            await asyncio.sleep(0.02)
        assert mtls_log_text.count("client didn't provide a certificate") > prior_cert_refusals, (
            f"mTLS server log did not record missing client certificate refusal:\n{mtls_log_text}"
        )

        a_mtls_ok = _make_adapter(
            [f"tls://127.0.0.2:{mtls_port}"],
            tls_ca_cert_path=pki["ca"],
            tls_client_cert_path=pki["client_cert"],
            tls_client_key_path=pki["client_key"],
        )
        await a_mtls_ok.connect()
        try:
            nc = a_mtls_ok.nats_connection
            sub = await nc.subscribe("mtls.probe")
            await nc.publish("mtls.probe", b"mtls-ok")
            msg = await sub.next_msg(timeout=2.0)
            assert msg.data == b"mtls-ok"
        finally:
            await a_mtls_ok.close()

        # 5. Loopback plaintext connects even when CA path is configured beside it
        a_local = _make_adapter([f"nats://127.0.0.1:{plain_port}"], tls_ca_cert_path=pki["ca"])
        await a_local.connect()
        await a_local.close()
    finally:
        for proc in procs:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()


def test_unsupported_nats_plus_tls_removed_from_code_and_docs(tmp_path: Path) -> None:
    store = FederationStore(tmp_path / "fed.json", installation="inst_a", local_authority_public_key="pub_a")
    outcome, rec, msg = store.propose_pairing(
        peer="inst_b",
        peer_endpoint="nats+tls://peer.example.test:7422",
        authority_keys=[{"key_id": "k1", "public_key": "A" * 43}],
        scope={"teams": ["team_a"], "kinds": ["task.create"]},
        now=dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc),
    )
    assert outcome == "invalid_scope"
    assert rec is None
    assert "tls://" in msg and "nats+tls://" not in msg

    for rel in (
        "AGENTS.md",
        "README_ARCHITECTURE.md",
        "user_docs_source/permissions.md",
        "installation_authority/federation.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "nats+tls://" not in text, f"Unsupported nats+tls:// still present in {rel}"


def test_relative_tls_paths_in_config_and_env_resolve_against_instance_root_regardless_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F7: Relative transport.tls.* paths resolve against instance_root, not process CWD."""
    inst_root = tmp_path / "my_instance"
    certs_dir = inst_root / "certs"
    certs_dir.mkdir(parents=True)
    ca_file = _write_self_signed_ca(certs_dir, name="ca.pem")
    client_cert = certs_dir / "client.pem"
    client_key = certs_dir / "client.key"
    client_cert.write_text("cert", encoding="utf-8")
    client_key.write_text("key", encoding="utf-8")

    other_cwd = tmp_path / "unrelated_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    cfg_path = inst_root / "instance_config.yaml"
    cfg_path.write_text(
        f"schema_version: {INSTANCE_CONFIG_SCHEMA_VERSION}\n"
        "instance_name: rel_tls\n"
        f"instance_root: {inst_root}\n"
        "gateway:\n"
        "  team_id: team_rel\n"
        "transport:\n"
        "  nats_url: tls://nats.example.test:4222\n"
        "  nats_servers: ['tls://nats.example.test:4222']\n"
        "  tls:\n"
        "    ca_cert_path: certs/ca.pem\n"
        "    client_cert_path: certs/client.pem\n"
        "    client_key_path: certs/client.key\n",
        encoding="utf-8",
    )
    loaded = GatewayInstanceConfig.load_saved(cfg_path)
    assert loaded.transport.tls.ca_cert_path == str(ca_file.resolve())
    assert loaded.transport.tls.client_cert_path == str(client_cert.resolve())
    assert loaded.transport.tls.client_key_path == str(client_key.resolve())

    # Env overrides with relative paths also resolve against config.instance_root_path.
    env_cfg = GatewayInstanceConfig.create(
        instance_name="rel_tls_env",
        instance_root=str(inst_root),
        team_id="team_rel",
        timezone="UTC",
    )
    apply_deployment_environment(
        env_cfg,
        {
            "NATS_URL": "tls://nats.example.test:4222",
            "NATS_TLS_CA_CERT": "certs/ca.pem",
            "NATS_TLS_CLIENT_CERT": "certs/client.pem",
            "NATS_TLS_CLIENT_KEY": "certs/client.key",
        },
    )
    assert env_cfg.transport.tls.ca_cert_path == str(ca_file.resolve())
    assert env_cfg.transport.tls.client_cert_path == str(client_cert.resolve())
    assert env_cfg.transport.tls.client_key_path == str(client_key.resolve())

    # C66: build_process_env hands children resolved instance-root paths for relative NATS_TLS_*
    # in team.env and ambient env, and agent runtime _apply_env_overrides agrees when TEAM_INSTANCE_ROOT is set.
    from docker.launch_headless import build_process_env
    from runtime_settings.environment import _apply_env_overrides

    team_env = inst_root / "team.env"
    team_env.write_text(
        "NATS_URL=tls://nats.example.test:4222\n"
        "NATS_TLS_CA_CERT=certs/ca.pem\n"
        "NATS_TLS_CLIENT_CERT=certs/client.pem\n"
        "NATS_TLS_CLIENT_KEY=certs/client.key\n",
        encoding="utf-8",
    )
    proc_env = build_process_env(env_cfg, env_path=team_env, base_env={})
    assert proc_env["NATS_TLS_CA_CERT"] == str(ca_file.resolve())
    assert proc_env["NATS_TLS_CLIENT_CERT"] == str(client_cert.resolve())
    assert proc_env["NATS_TLS_CLIENT_KEY"] == str(client_key.resolve())

    # Ambient env override with a different relative path also resolves against instance_root.
    alt_ca = _write_self_signed_ca(certs_dir, name="alt-ca.pem")
    proc_env_ambient = build_process_env(
        env_cfg,
        env_path=team_env,
        base_env={"NATS_TLS_CA_CERT": "certs/alt-ca.pem"},
    )
    assert proc_env_ambient["NATS_TLS_CA_CERT"] == str(alt_ca.resolve())

    # Direct agent process startup with TEAM_INSTANCE_ROOT resolves relative NATS_TLS_* identically.
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(inst_root))
    monkeypatch.setenv("NATS_URL", "tls://nats.example.test:4222")
    monkeypatch.setenv("NATS_TLS_CA_CERT", "certs/ca.pem")
    monkeypatch.setenv("NATS_TLS_CLIENT_CERT", "certs/client.pem")
    monkeypatch.setenv("NATS_TLS_CLIENT_KEY", "certs/client.key")
    agent_cfg = _apply_env_overrides({"transport": {}, "agent": {}, "llm": {}, "gateway": {}, "storage": {}, "web_services": {}, "retention": {}, "tool_policy": {}, "execution_control": {}, "authorization": {}})
    assert agent_cfg["transport"]["tls"]["ca_cert_path"] == str(ca_file.resolve())
    assert agent_cfg["transport"]["tls"]["client_cert_path"] == str(client_cert.resolve())
    assert agent_cfg["transport"]["tls"]["client_key_path"] == str(client_key.resolve())

    # C67: Config-file relative transport.tls.* values (without NATS_TLS_* env vars) also resolve against instance_root.
    monkeypatch.delenv("NATS_TLS_CA_CERT", raising=False)
    monkeypatch.delenv("NATS_TLS_CLIENT_CERT", raising=False)
    monkeypatch.delenv("NATS_TLS_CLIENT_KEY", raising=False)
    monkeypatch.delenv("TEAM_INSTANCE_ROOT", raising=False)
    agent_yaml_cfg = _apply_env_overrides(
        {
            "transport": {
                "nats_url": "tls://nats.example.test:4222",
                "tls": {
                    "ca_cert_path": "certs/ca.pem",
                    "client_cert_path": "certs/client.pem",
                    "client_key_path": "certs/client.key",
                },
            },
            "agent": {"instance_root": str(inst_root)},
            "llm": {},
            "gateway": {},
            "storage": {},
            "web_services": {},
            "retention": {},
            "tool_policy": {},
            "execution_control": {},
            "authorization": {},
        }
    )
    assert agent_yaml_cfg["transport"]["tls"]["ca_cert_path"] == str(ca_file.resolve())
    assert agent_yaml_cfg["transport"]["tls"]["client_cert_path"] == str(client_cert.resolve())
    assert agent_yaml_cfg["transport"]["tls"]["client_key_path"] == str(client_key.resolve())


def test_unsupported_non_nats_scheme_reports_unsupported_scheme_not_plaintext() -> None:
    """F11: Non-nats schemes like wss:// or http:// report Unsupported scheme, not Plaintext."""
    for bad in ("wss://nats.example.test:443", "http://nats.example.test:4222"):
        with pytest.raises(ValueError, match="Unsupported NATS endpoint scheme") as exc_info:
            require_tls_for_remote_nats_endpoints([bad])
        assert "Plaintext" not in str(exc_info.value)

    with pytest.raises(ValueError, match="Plaintext NATS endpoint"):
        require_tls_for_remote_nats_endpoints(["nats://nats.example.test:4222"])


def test_nats_transport_config_from_settings_rejects_malformed_objects() -> None:
    """Objects missing tls or lacking the NatsTransportSettingsView fields raise TypeError."""
    missing_tls = SimpleNamespace(
        nats_servers=["nats://127.0.0.1:4222"],
        nats_url="nats://127.0.0.1:4222",
        nats_name="x",
        subject_prefix="ua",
    )
    with pytest.raises(TypeError, match="expects TransportSettings or NatsTlsOptions"):
        nats_transport_config_from_settings(missing_tls)  # type: ignore[arg-type]

    malformed_tls = SimpleNamespace(
        nats_servers=["nats://127.0.0.1:4222"],
        nats_url="nats://127.0.0.1:4222",
        nats_name="x",
        subject_prefix="ua",
        jetstream_enabled=True,
        storage="file",
        replicas=1,
        ack_wait_seconds=30.0,
        max_deliver=5,
        duplicate_window_seconds=120.0,
        work_max_age_seconds=None,
        process_consumer_inactive_threshold_seconds=60.0,
        tls=SimpleNamespace(ca_cert_path=None),
    )
    with pytest.raises(TypeError, match="expects TransportSettings or NatsTlsOptions"):
        nats_transport_config_from_settings(malformed_tls)  # type: ignore[arg-type]


def test_prepare_nats_tls_options_warns_when_check_hostname_disabled_without_ca(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Disabling hostname verification without a custom CA emits a structured warning."""
    import logging
    from custom_transport.tls_policy import prepare_nats_tls_options

    with caplog.at_level(logging.WARNING, logger="custom_transport.tls_policy"):
        endpoints, ctx = prepare_nats_tls_options(
            ["tls://nats.example.test:4222"],
            ca_cert_path=None,
            check_hostname=False,
        )
    assert endpoints == ("tls://nats.example.test:4222",)
    assert ctx is not None
    assert ctx.check_hostname is False
    assert any(
        "event=nats_tls_hostname_check_disabled_without_ca" in rec.getMessage()
        for rec in caplog.records
    )
