"""Tests for non-loopback NATS TLS enforcement, operator transport.tls settings, and pre-upgrade refusal (Phase 0.3 / D2)."""

from __future__ import annotations

import datetime as dt
import ssl
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from assistant_gateway.config import INSTANCE_CONFIG_SCHEMA_VERSION, GatewayInstanceConfig
from assistant_gateway.deployment_environment import apply_deployment_environment
from assistant_gateway.nats_manager_runtime import (
    NatsGatewayManagerRuntime,
    NatsGatewayManagerRuntimeSettings,
)
from custom_transport.nats_adapter import (
    NatsTransportAdapter,
    NatsTransportConfig,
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
    with pytest.raises(ValueError, match=r"NATS_URL.*10\.0\.0\.5.*tls://"):
        reject_plaintext_remote_nats_env_vars({"NATS_URL": "nats://10.0.0.5:4222"})

    with pytest.raises(ValueError, match=r"NATS_SERVERS.*nats\.remote\.test.*tls://"):
        reject_plaintext_remote_nats_env_vars({"NATS_SERVERS": "nats://nats.remote.test:4222"})

    with pytest.raises(ValueError, match=r"transport\.nats_url.*10\.0\.0\.5.*tls://"):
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


def test_launch_headless_refuses_plaintext_remote_nats_before_any_disk_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C03: Plaintext remote NATS in config or env refuses before any upgrade writes under instance_root."""
    from docker import launch_headless

    instance_root = tmp_path / "instance"
    instance_root.mkdir(parents=True)
    config_path = instance_root / "instance_config.yaml"
    original_yaml = (
        "schema_version: 12\n"
        "instance_name: legacy-ext-plain\n"
        f"instance_root: {instance_root}\n"
        "team_id: team_ext\n"
        "timezone: UTC\n"
        "transport:\n"
        "  nats_url: nats://10.0.0.5:4222\n"
    )
    config_path.write_text(original_yaml, encoding="utf-8")
    env_path = tmp_path / "team.env"
    env_path.write_text("TEAM_LOCAL_NATS_ENABLED=false\n", encoding="utf-8")

    for var in ("NATS_URL", "NATS_SERVERS", "NATS_USER", "NATS_PASSWORD", "TEAM_LOCAL_NATS_ENABLED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(sys, "argv", ["launch_headless.py", "--config", str(config_path), "--env", str(env_path)])

    rc = launch_headless.main()
    assert rc == 2
    assert config_path.read_text(encoding="utf-8") == original_yaml
    assert env_path.read_text(encoding="utf-8") == "TEAM_LOCAL_NATS_ENABLED=false\n"
    assert not (instance_root / "trust").exists()
    assert not (instance_root / "state").exists()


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
