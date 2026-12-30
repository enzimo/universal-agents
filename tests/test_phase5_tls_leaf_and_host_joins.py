"""Phase 5 Step 5.4 tests: TLS policy, live NATS TLS leaf server, and Decision 125 host joins."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
from tests.live_nats_support import require_nats_server_binary
import socket
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from cryptography.x509.oid import NameOID

from assistant_gateway.host_joins_client import HostJoinsAuthorityClient
from assistant_gateway.interactive_apps.website_handlers.host_joins import WebsiteHostJoinsHandlers
from custom_messages.wire.frame import Receiver
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT, INSTALLATION_SCOPE, PROTOCOL
from custom_messages.wire.partitions import account_mappings
from custom_messages.wire.trust import AuthorityKey, TrustStore
from custom_transport.protocol1.bootstrap import BootstrapBundle, write_bundle
from custom_transport.protocol1.host_keys import AuthorityKeys, HostKeys
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.joining import AUTHORITY_RUNTIME, HostProfile
from custom_transport.protocol1.live import LiveHost, encode as encode_frame
from custom_transport.protocol1.nkeys import user_public_key
from custom_transport.protocol1.trust_state import PersistentTrustStore
from custom_transport.tls_policy import (
    build_nats_tls_context,
    render_hub_tls_leafnode_block,
    render_remote_leaf_server_config,
    require_tls_for_remote_nats_endpoints,
)
from installation_authority.expected_hosts import ExpectedHost, write_expected_hosts
from installation_authority.joins import (
    derive_review_code,
    public_key_fingerprint_sha256,
)
from installation_authority.service import InstallationAuthority
from ua_kernel.instance_layout import InstanceLayout
from tests.queue_limits_support import TEST_QUEUE_LIMITS


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _generate_tls_certs(tls_dir: Path) -> tuple[Path, Path, Path]:
    """Generate a local CA and a server cert with SAN IP:127.0.0.1 & DNS:localhost."""

    tls_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "UA Test CA")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(hours=1))
        .not_valid_after(now + timedelta(days=7))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    srv_key = ec.generate_private_key(ec.SECP256R1())
    srv_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(srv_name)
        .issuer_name(ca_name)
        .public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(hours=1))
        .not_valid_after(now + timedelta(days=7))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=True,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )

    ca_path = tls_dir / "ca.pem"
    cert_path = tls_dir / "server.pem"
    key_path = tls_dir / "server-key.pem"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    cert_path.write_bytes(srv_cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        srv_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return ca_path, cert_path, key_path


def _start_nats_with_config(conf_path: Path, port: int) -> subprocess.Popen[bytes]:
    binary = require_nats_server_binary(skip_reason="nats-server not on PATH or LIVE_TEST_NATS_SERVER")
    proc = subprocess.Popen(
        [binary, "-c", str(conf_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"nats-server exited early with code {proc.returncode}")
        with contextlib.suppress(OSError):
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return proc
        time.sleep(0.05)
    proc.terminate()
    raise RuntimeError(f"nats-server did not listen on port {port} in time")


def _stop_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5)
    if proc.poll() is None:
        proc.kill()


def _make_nats_keypair() -> tuple[bytes, str]:
    key = Ed25519PrivateKey.generate()
    raw_priv = key.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    raw_pub = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return raw_priv, user_public_key(raw_pub)


# ---------------------------------------------------------------------------
# 1. TLS policy validation
# ---------------------------------------------------------------------------


def test_tls_policy_refuses_remote_plaintext_and_builds_context(tmp_path: Path) -> None:
    assert require_tls_for_remote_nats_endpoints(["nats://127.0.0.1:4222"]) == (
        "nats://127.0.0.1:4222",
    )
    assert require_tls_for_remote_nats_endpoints(["tls://hub.example.com:7422"]) == (
        "tls://hub.example.com:7422",
    )
    with pytest.raises(ValueError, match="Mixed plaintext nats:// and tls://"):
        require_tls_for_remote_nats_endpoints(
            ["nats://127.0.0.1:4222", "tls://hub.example.com:7422"]
        )
    with pytest.raises(ValueError, match="Plaintext NATS endpoint"):
        require_tls_for_remote_nats_endpoints(["nats://10.20.30.40:4222"])
    with pytest.raises(ValueError, match="Plaintext NATS endpoint"):
        require_tls_for_remote_nats_endpoints(["nats://hub.example.com:4222"])

    ca_path, _cert_path, _key_path = _generate_tls_certs(tmp_path / "tls")
    ctx = build_nats_tls_context(ca_cert_path=ca_path)
    assert ctx.verify_mode.name == "CERT_REQUIRED"


# ---------------------------------------------------------------------------
# 2. Live NATS TLS hub + remote leaf server disconnect/reconnect
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_nats_tls_leaf_server_survives_hub_outage_and_reconnects(tmp_path: Path) -> None:
    import nats

    ca_path, cert_path, key_path = _generate_tls_certs(tmp_path / "tls")
    hub_port = _free_port()
    hub_leaf_port = _free_port()
    leaf_port = _free_port()

    hub_conf = tmp_path / "hub.conf"
    hub_store = tmp_path / "hub-store"
    hub_store.mkdir()
    hub_conf.write_text(
        f'server_name: "ua-hub"\n'
        f'listen: "127.0.0.1:{hub_port}"\n'
        f"max_control_line: 32768\n"
        f'jetstream {{\n  store_dir: "{hub_store}"\n  domain: "hub"\n}}\n'
        + render_hub_tls_leafnode_block(
            cert_file=cert_path,
            key_file=key_path,
            ca_file=ca_path,
            leaf_listen_host="127.0.0.1",
            leaf_listen_port=hub_leaf_port,
        ),
        encoding="utf-8",
    )

    leaf_conf = tmp_path / "leaf.conf"
    leaf_conf.write_text(
        render_remote_leaf_server_config(
            hub_leaf_url=f"tls://127.0.0.1:{hub_leaf_port}",
            ca_file=ca_path,
            listen_host="127.0.0.1",
            listen_port=leaf_port,
            server_name="ua-remote-leaf",
            hub_jetstream_domain="hub",
        ),
        encoding="utf-8",
    )
    assert "max_control_line: 32768" in leaf_conf.read_text(encoding="utf-8")

    tls_ctx = build_nats_tls_context(ca_cert_path=ca_path)
    hub_proc = _start_nats_with_config(hub_conf, hub_port)
    leaf_proc = _start_nats_with_config(leaf_conf, leaf_port)
    try:
        hub_nc = await nats.connect(f"tls://127.0.0.1:{hub_port}", tls=tls_ctx, allow_reconnect=False)
        leaf_nc = await nats.connect(f"nats://127.0.0.1:{leaf_port}", allow_reconnect=False)
        try:
            # 1) Cross-machine pub/sub and JetStream KV get/put flow transparently over the TLS leaf link.
            got_on_hub = asyncio.Event()
            hub_payloads: list[bytes] = []

            async def _on_hub(msg: Any) -> None:
                hub_payloads.append(msg.data)
                got_on_hub.set()

            await hub_nc.subscribe("ua.leaf.test", cb=_on_hub)
            await hub_nc.flush()
            for _ in range(30):
                await leaf_nc.publish("ua.leaf.test", b"hello-over-tls-leaf")
                await leaf_nc.flush()
                if got_on_hub.is_set():
                    break
                await asyncio.sleep(0.1)
            assert got_on_hub.is_set() and hub_payloads[-1] == b"hello-over-tls-leaf"

            hub_kv = await hub_nc.jetstream().create_key_value(bucket="UA1_LEAF_TEST")
            await hub_kv.put("hub_key", b"from-hub")
            leaf_kv = await leaf_nc.jetstream().key_value("UA1_LEAF_TEST")
            assert (await leaf_kv.get("hub_key")).value == b"from-hub"
            await leaf_kv.put("leaf_key", b"from-leaf")
            assert (await hub_kv.get("leaf_key")).value == b"from-leaf"

            # 2) Sever the hub: local traffic on the remote leaf server continues uninterrupted!
            await hub_nc.close()
            _stop_proc(hub_proc)

            got_local = asyncio.Event()

            async def _on_local(msg: Any) -> None:
                if msg.data == b"local-while-offline":
                    got_local.set()

            await leaf_nc.subscribe("ua.local.offline", cb=_on_local)
            await leaf_nc.flush()
            await leaf_nc.publish("ua.local.offline", b"local-while-offline")
            await leaf_nc.flush()
            await asyncio.wait_for(got_local.wait(), timeout=3.0)

            # 3) Restart hub and verify leaf reconnects over TLS and resumes cross-machine delivery!
            hub_proc = _start_nats_with_config(hub_conf, hub_port)
            hub_nc2 = await nats.connect(f"tls://127.0.0.1:{hub_port}", tls=tls_ctx, allow_reconnect=False)
            try:
                got_reconnected = asyncio.Event()

                async def _on_reconnected(msg: Any) -> None:
                    if msg.data == b"back-online-over-tls":
                        got_reconnected.set()

                await hub_nc2.subscribe("ua.leaf.reconnected", cb=_on_reconnected)
                await hub_nc2.flush()
                for _ in range(50):
                    await leaf_nc.publish("ua.leaf.reconnected", b"back-online-over-tls")
                    await leaf_nc.flush()
                    if got_reconnected.is_set():
                        break
                    await asyncio.sleep(0.15)
                assert got_reconnected.is_set()
            finally:
                await hub_nc2.close()
        finally:
            await leaf_nc.close()
    finally:
        _stop_proc(leaf_proc)
        _stop_proc(hub_proc)


# ---------------------------------------------------------------------------
# 3. Decision 125 Host-Join Enrollment, Invites, Recommendations, Narrowing, Retirement, and Inbox API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_decision_125_host_join_paths_and_admin_inbox_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nats
    from ua_kernel import protocol_features

    # Exercise the underlying Decision 125 engine explicitly; default-inactive refusal
    # is verified in tests/test_phase04_protocol_features_inactive.py.
    monkeypatch.setattr(protocol_features, "REMOTE_HOSTS_ACTIVE", True)

    now = datetime(2026, 12, 14, 18, 0, 0, tzinfo=timezone.utc)
    installation = "inst_d125"
    team = "team_d125"
    layout = InstanceLayout(tmp_path / "instance")
    layout.trust_authority_dir.mkdir(parents=True, exist_ok=True)
    layout.host_trust_dir(AUTHORITY_RUNTIME).mkdir(parents=True, exist_ok=True)

    auth_priv = Ed25519PrivateKey.generate()
    authority_keys = AuthorityKeys(installation=installation, key_id="auth-k1", private_key=auth_priv)
    auth_host_seed, _auth_host_pub = _make_nats_keypair()
    auth_host_keys = HostKeys(
        runtime=AUTHORITY_RUNTIME,
        key_id="auth-host-k1",
        application_key=Ed25519PrivateKey.generate(),
        nats_seed=auth_host_seed,
    )

    gw_seed, gw_nats_pub = _make_nats_keypair()
    gw_keys = HostKeys(
        runtime="gateway-1",
        key_id="gw-k1",
        application_key=Ed25519PrivateKey.generate(),
        nats_seed=gw_seed,
    )
    lead_seed, lead_nats_pub = _make_nats_keypair()
    lead_keys = HostKeys(
        runtime="lead-host-1",
        key_id="lead-k1",
        application_key=Ed25519PrivateKey.generate(),
        nats_seed=lead_seed,
    )
    write_expected_hosts(
        layout.trust_expected_hosts_path,
        {
            "gateway-1": ExpectedHost(
                runtime="gateway-1",
                key_id=gw_keys.key_id,
                public_key=gw_keys.public_key_text,
                roles=frozenset({"gateway"}),
                teams=frozenset({team}),
                edges={team: ("web-chat",)},
            ),
            "lead-host-1": ExpectedHost(
                runtime="lead-host-1",
                key_id=lead_keys.key_id,
                public_key=lead_keys.public_key_text,
                roles=frozenset({"lead_host"}),
                teams=frozenset({team}),
                agent_types=frozenset({"TeamLead"}),
                session_limit=4,
            ),
        },
    )

    write_bundle(
        layout.trust_bootstrap_path,
        BootstrapBundle(
            installation,
            ((authority_keys.key_id, authority_keys.public_key_text),),
            partitions=DEFAULT_PARTITION_COUNT,
        ),
    )
    authority = InstallationAuthority(
        layout,
        authority_keys,
        auth_host_keys,
        partitions=DEFAULT_PARTITION_COUNT,
        queues=TEST_QUEUE_LIMITS,
        clock=lambda: now,
    )

    # Start an isolated JetStream server so InstallationAuthority serves _install.*.svc live!
    port = _free_port()
    nats_conf = tmp_path / "nats.conf"
    nats_store = tmp_path / "nats-store"
    nats_store.mkdir()
    mapping_lines = "\n".join(
        f'  "{src}": "{dst}"' for src, dst in account_mappings(DEFAULT_PARTITION_COUNT).items()
    )
    nats_conf.write_text(
        f'listen: "127.0.0.1:{port}"\n'
        f'jetstream {{ store_dir: "{nats_store}" }}\n'
        f"mappings {{\n{mapping_lines}\n}}\n",
        encoding="utf-8",
    )
    proc = _start_nats_with_config(nats_conf, port)
    try:
        auth_nc = await nats.connect(f"nats://127.0.0.1:{port}", inbox_prefix=f"_INBOX.{AUTHORITY_RUNTIME}")
        gw_nc = await nats.connect(f"nats://127.0.0.1:{port}", inbox_prefix="_INBOX.gateway-1")
        lead_nc = await nats.connect(f"nats://127.0.0.1:{port}", inbox_prefix="_INBOX.lead-host-1")
        remote_nc = await nats.connect(f"nats://127.0.0.1:{port}", inbox_prefix="_INBOX.edge-laptop-1")
        r2_nc = await nats.connect(f"nats://127.0.0.1:{port}", inbox_prefix="_INBOX.edge-sensor-2")
        r3_nc = await nats.connect(f"nats://127.0.0.1:{port}", inbox_prefix="_INBOX.edge-laptop-3")
        try:
            await authority.start(auth_nc, teams=(team,))
            assert authority.live is not None
            receiver = Receiver(installation, INSTALLATION_SCOPE, "installation_authority", AUTHORITY_RUNTIME, AUTHORITY_RUNTIME)
            sub = await authority.live.serve(
                "svc.install",
                receiver,
                authority.handle,
            )
            await auth_nc.flush()

            # Join local gateway-1 & lead-host-1 first so they hold real certificates.
            def _make_join_frame(host_keys: HostKeys, *, roles: list[str], agent_types: list[str], session_limit: int,
                                 connection_class: str = "connected", deployment: str = "local",
                                 tools: list[str] | None = None, invite: dict[str, str] | None = None,
                                 join_id: str = "join_1"):
                from custom_transport.protocol1.live import build_frame
                from custom_messages.wire.frame import sign_frame

                profile = HostProfile(
                    host_keys.runtime,
                    (team,),
                    tuple(roles),
                    tuple(agent_types),
                    session_limit,
                    connection_class,
                )
                body: dict[str, Any] = {
                    "join_id": join_id,
                    "protocol": PROTOCOL,
                    "installation": installation,
                    "runtime": host_keys.runtime,
                    "teams": [team],
                    "roles": roles,
                    "agent_types": agent_types,
                    "session_limit": session_limit,
                    "connection_class": connection_class,
                    "deployment": deployment,
                    "application_key": {"key_id": host_keys.key_id, "public_key": host_keys.public_key_text},
                    "nats_public_key": host_keys.nats_public_key,
                    "profile_sha256": profile.digest(),
                    "contract_sha256": authority.contract_sha256,
                    "software": {"name": "universal-agents", "version": "0.10.0"},
                }
                if tools is not None:
                    body["tools"] = tools
                if invite is not None:
                    body["invite"] = invite
                unsigned = build_frame(
                    "host.join",
                    body,
                    issuer={
                        "installation": installation,
                        "team": INSTALLATION_SCOPE,
                        "runtime": host_keys.runtime,
                        "membership_epoch": 0,
                        "revocation_epoch": 0,
                        "key_id": host_keys.key_id,
                    },
                    audience={
                        "installation": installation,
                        "team": INSTALLATION_SCOPE,
                        "target": "installation_service",
                        "id": "authority",
                    },
                    subject=f"ua.v1._install.{host_keys.runtime}.svc",
                    issued=now,
                )
                return sign_frame(unsigned, host_keys.application_key)

            async def _send_join(nc_conn: Any, host_keys: HostKeys, **kwargs: Any) -> dict[str, Any]:
                frame = _make_join_frame(host_keys, **kwargs)
                payload, headers = encode_frame(frame)
                msg = await nc_conn.request(
                    frame["subject"],
                    payload,
                    headers=headers,
                    timeout=5.0,
                )
                return json.loads(msg.data)["body"]

            gw_join_reply = await _send_join(gw_nc, gw_keys, roles=["gateway"], agent_types=[], session_limit=0, join_id="j_gw")
            assert gw_join_reply["outcome"] == "ok", gw_join_reply
            lead_join_reply = await _send_join(lead_nc, lead_keys, roles=["lead_host"], agent_types=["TeamLead"], session_limit=4, join_id="j_lead")
            assert lead_join_reply["outcome"] == "ok", lead_join_reply

            # Populate gateway and lead LiveHost trust stores with authority + own certs + revocations.
            def _live_for(nc_conn: Any, host_keys: HostKeys, cert_doc: dict[str, Any]) -> LiveHost:
                ts = TrustStore(
                    installation,
                    (AuthorityKey(installation, "auth-k1", auth_priv.public_key()),),
                    partition_count=DEFAULT_PARTITION_COUNT,
                )
                pts = PersistentTrustStore(ts, tmp_path / f"{host_keys.runtime}-trust.json")
                for doc in (authority._own, authority._revocations, cert_doc):
                    pts.add(json.dumps(doc, separators=(",", ":")).encode("utf-8"), now=now)
                cert_obj = pts.store.certificates_of_runtime(installation, host_keys.runtime)[-1]
                return LiveHost(nc_conn, HostIdentity(keys=host_keys, certificate=cert_obj), pts, clock=lambda: now)

            gw_live = _live_for(gw_nc, gw_keys, gw_join_reply["certificate"])
            lead_live = _live_for(lead_nc, lead_keys, lead_join_reply["certificate"])
            gw_client = HostJoinsAuthorityClient(gw_live)
            lead_client = HostJoinsAuthorityClient(lead_live)

            # ---- PATH 1: Matching-code pairing + TeamLead recommendation + Admin narrowing ----
            r1_seed, _ = _make_nats_keypair()
            r1_keys = HostKeys(
                runtime="edge-laptop-1",
                key_id="edge-k1",
                application_key=Ed25519PrivateKey.generate(),
                nats_seed=r1_seed,
            )
            pending_reply = await _send_join(
                remote_nc,
                r1_keys,
                roles=["worker_host"],
                agent_types=["researcher"],
                session_limit=4,
                connection_class="intermittent",
                deployment="operator_managed",
                tools=["fn:files", "fn:publishing"],
                join_id="join_edge_1",
            )
            assert pending_reply["outcome"] == "pending"
            assert pending_reply["review_code"] == derive_review_code(
                installation, "edge-laptop-1", "edge-k1", r1_keys.public_key_text
            )

            # TeamLead attaches a read-only recommendation!
            admin_person = "p-Admin123456789012345678"
            member_person = "p-Member23456789012345678"
            rec_reply = await lead_client.recommend_join(
                join_id=pending_reply["join_id"],
                suggested_decision="narrow",
                summary="Approve for researcher tasks with fn:files only.",
            )
            assert rec_reply["outcome"] == "ok"
            assert rec_reply["join"]["state"] == "pending"
            assert rec_reply["join"]["recommendation"]["suggested_decision"] == "narrow"
            assert rec_reply["join"]["recommendation"]["recommended_by_runtime"] == "lead-host-1"
            assert rec_reply["join"]["recommendation"]["summary"] == "Approve for researcher tasks with fn:files only."

            # Gateway Inbox HTTP handler enforces admin-only access!
            ops_stub = SimpleNamespace(
                _require_permission_browser_session=lambda req: SimpleNamespace(canonical_user_id=req.headers["X-User"]),
                _require_permission_write_authority=lambda req: SimpleNamespace(canonical_user_id=req.headers["X-User"]),
                _permission_json_response=lambda payload, status=200: web.json_response(payload, status=status),
            )
            handlers = WebsiteHostJoinsHandlers(
                application=SimpleNamespace(),
                operations=ops_stub,
                authority_client_fn=lambda: gw_client,
                is_admin_fn=lambda pid: pid == admin_person,
            )
            non_admin_req = make_mocked_request("GET", "/api/web-chat/host-joins", headers={"X-User": member_person})
            with pytest.raises(web.HTTPForbidden):
                await handlers.list_joins(non_admin_req)

            admin_list_req = make_mocked_request("GET", "/api/web-chat/host-joins?states=pending", headers={"X-User": admin_person})
            list_resp = await handlers.list_joins(admin_list_req)
            assert list_resp.status == 200
            list_data = json.loads(list_resp.text)
            assert len(list_data["joins"]) == 1 and list_data["joins"][0]["review_code"] == pending_reply["review_code"]

            # Widening scope is refused (invalid_scope).
            widen = await gw_client.decide_join(
                join_id=pending_reply["join_id"],
                decision="approve",
                actor_person_id=admin_person,
                approved_scope={
                    "teams": [team],
                    "roles": ["worker_host"],
                    "agent_types": ["researcher"],
                    "session_limit": 8,  # wider than requested 4!
                    "connection_class": "intermittent",
                    "deployment": "operator_managed",
                    "tools": ["fn:files", "fn:publishing"],
                },
            )
            assert widen["outcome"] == "invalid_scope"

            # Narrowing scope succeeds!
            narrow = await gw_client.decide_join(
                join_id=pending_reply["join_id"],
                decision="approve",
                actor_person_id=admin_person,
                approved_scope={
                    "teams": [team],
                    "roles": ["worker_host"],
                    "agent_types": ["researcher"],
                    "session_limit": 2,
                    "connection_class": "intermittent",
                    "deployment": "operator_managed",
                    "tools": ["fn:files"],
                },
            )
            assert narrow["outcome"] == "ok"

            # Remote host retries host.join -> receives certificate with narrowed tools=["fn:files"] & session_limit=2!
            ok_reply = await _send_join(
                remote_nc,
                r1_keys,
                roles=["worker_host"],
                agent_types=["researcher"],
                session_limit=4,
                connection_class="intermittent",
                deployment="operator_managed",
                tools=["fn:files", "fn:publishing"],
                join_id="join_edge_1_retry",
            )
            assert ok_reply["outcome"] == "ok", ok_reply
            assert ok_reply["certificate"]["body"]["tools"] == ["fn:files"]
            assert ok_reply["certificate"]["body"]["session_limit"] == 2

            # ---- PATH 2: Key-pinned single-use invite (auto-admit + secret never stored plaintext) ----
            r2_seed, _ = _make_nats_keypair()
            r2_keys = HostKeys(
                runtime="edge-sensor-2",
                key_id="sensor-k1",
                application_key=Ed25519PrivateKey.generate(),
                nats_seed=r2_seed,
            )
            r2_fp = public_key_fingerprint_sha256(r2_keys.public_key_text)
            inv_reply = await gw_client.create_invite(
                scope={
                    "teams": [team],
                    "roles": ["worker_host"],
                    "agent_types": ["researcher"],
                    "session_limit": 2,
                    "connection_class": "intermittent",
                    "deployment": "operator_managed",
                    "tools": ["fn:files"],
                },
                ttl_seconds=3600,
                actor_person_id=admin_person,
                pinned_public_key_sha256=r2_fp,
                note="Pinned edge sensor",
            )
            assert inv_reply["outcome"] == "ok"
            inv_id = inv_reply["invite"]["invite_id"]
            inv_secret = inv_reply["secret"]
            # Secret must NOT appear in plaintext in host-joins.json!
            raw_store_text = (layout.trust_authority_dir / "host-joins.json").read_text(encoding="utf-8")
            assert inv_secret not in raw_store_text

            # Wrong secret denied.
            bad_sec = await _send_join(
                r2_nc,
                r2_keys,
                roles=["worker_host"],
                agent_types=["researcher"],
                session_limit=2,
                connection_class="intermittent",
                deployment="operator_managed",
                tools=["fn:files"],
                invite={"invite_id": inv_id, "secret": "A" * 43},
                join_id="j_r2_bad",
            )
            assert bad_sec["outcome"] == "denied" and bad_sec["reason"] == "invite_invalid"

            # Valid key-pinned invite auto-admits immediately!
            pinned_ok = await _send_join(
                r2_nc,
                r2_keys,
                roles=["worker_host"],
                agent_types=["researcher"],
                session_limit=2,
                connection_class="intermittent",
                deployment="operator_managed",
                tools=["fn:files"],
                invite={"invite_id": inv_id, "secret": inv_secret},
                join_id="j_r2_ok",
            )
            assert pinned_ok["outcome"] == "ok", pinned_ok

            # Reusing the spent invite is denied as invite_used!
            reused = await _send_join(
                r2_nc,
                r2_keys,
                roles=["worker_host"],
                agent_types=["researcher"],
                session_limit=2,
                connection_class="intermittent",
                deployment="operator_managed",
                tools=["fn:files"],
                invite={"invite_id": inv_id, "secret": inv_secret},
                join_id="j_r2_reuse",
            )
            assert reused["outcome"] == "denied" and reused["reason"] == "invite_used"

            # ---- PATH 3: Unpinned invite -> pending with invite_id, plus hosts.retire ----
            unpinned = await gw_client.create_invite(
                scope={
                    "teams": [team],
                    "roles": ["worker_host"],
                    "agent_types": ["researcher"],
                    "session_limit": 2,
                    "connection_class": "intermittent",
                    "deployment": "operator_managed",
                    "tools": ["fn:files"],
                },
                ttl_seconds=3600,
                actor_person_id=admin_person,
            )
            r3_seed, _ = _make_nats_keypair()
            r3_keys = HostKeys(
                runtime="edge-laptop-3",
                key_id="edge3-k1",
                application_key=Ed25519PrivateKey.generate(),
                nats_seed=r3_seed,
            )
            unpinned_pending = await _send_join(
                r3_nc,
                r3_keys,
                roles=["worker_host"],
                agent_types=["researcher"],
                session_limit=2,
                connection_class="intermittent",
                deployment="operator_managed",
                tools=["fn:files"],
                invite={"invite_id": unpinned["invite"]["invite_id"], "secret": unpinned["secret"]},
                join_id="j_r3",
            )
            assert unpinned_pending["outcome"] == "pending"
            assert unpinned_pending["invite_id"] == unpinned["invite"]["invite_id"]

            # Retire edge-laptop-1 via hosts.retire ->
            # (a) old key is refused at frame verification with UA-Refused=revoked,
            # (b) a brand-new key reusing retired runtime 'edge-laptop-1' is denied with host_retired!
            retire_reply = await gw_client.retire_host(
                runtime="edge-laptop-1",
                reason="decommissioned",
                actor_person_id=admin_person,
            )
            assert retire_reply["outcome"] == "ok" and len(retire_reply["revoked_certificate_ids"]) >= 1
            old_key_frame = _make_join_frame(
                r1_keys,
                roles=["worker_host"],
                agent_types=["researcher"],
                session_limit=2,
                connection_class="intermittent",
                deployment="operator_managed",
                tools=["fn:files"],
                join_id="j_r1_old_key_after_retire",
            )
            old_payload, old_headers = encode_frame(old_key_frame)
            old_msg = await remote_nc.request(old_key_frame["subject"], old_payload, headers=old_headers, timeout=5.0)
            assert (old_msg.headers or {}).get("UA-Refused") == "revoked"

            r1_fresh_seed, _ = _make_nats_keypair()
            r1_fresh_keys = HostKeys(
                runtime="edge-laptop-1",
                key_id="edge-k2",
                application_key=Ed25519PrivateKey.generate(),
                nats_seed=r1_fresh_seed,
            )
            retired_join = await _send_join(
                remote_nc,
                r1_fresh_keys,
                roles=["worker_host"],
                agent_types=["researcher"],
                session_limit=2,
                connection_class="intermittent",
                deployment="operator_managed",
                tools=["fn:files"],
                join_id="j_r1_new_key_after_retire",
            )
            assert retired_join["outcome"] == "denied" and retired_join["reason"] == "host_retired"

            await sub.unsubscribe()
        finally:
            await r3_nc.close()
            await r2_nc.close()
            await remote_nc.close()
            await lead_nc.close()
            await gw_nc.close()
            await auth_nc.close()
    finally:
        _stop_proc(proc)
