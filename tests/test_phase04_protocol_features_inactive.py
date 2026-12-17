"""Tests for Phase 0.4 (D1): Protocol 1.1 remote hosts and Protocol 1.2 federation/external peers disabled cleanly."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from nats.js.errors import KeyNotFoundError

import assistant_cli
from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.interactive_apps.website_handlers.federation import WebsiteFederationHandlers
from assistant_gateway.interactive_apps.website_handlers.host_joins import WebsiteHostJoinsHandlers
from custom_messages.wire.frame import Receiver
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT, PROTOCOL
from custom_messages.wire.refusals import FrameRefused
from custom_tools.providers.runtime_control import recommend_federation_link, recommend_host_join
from custom_transport.protocol1 import host_keys
from custom_transport.protocol1.bootstrap import BootstrapBundle, write_bundle
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.live import LiveHost
from custom_transport.protocol1.trust_state import PersistentTrustStore
from external_adapters.a2a import A2AEdgeAdapter
from external_adapters.base import ExternalPartyAgreement, ExternalTaskRequest
from installation_authority.expected_hosts import ExpectedHost, write_expected_hosts
from installation_authority.service import (
    AUTHORITY_RUNTIME,
    CertificateRequest,
    InstallationAuthority,
)
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.protocol_features import (
    FEDERATION_INACTIVE_MESSAGE,
    REMOTE_HOSTS_INACTIVE_MESSAGE,
    federation_active,
    remote_hosts_active,
)
from tests.queue_limits_support import TEST_QUEUE_LIMITS

REPO_ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)


class _FakeBucket:
    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}

    async def get(self, key: str) -> Any:
        if key not in self.data:
            raise KeyNotFoundError()
        return SimpleNamespace(value=self.data[key])

    async def put(self, key: str, value: bytes) -> None:
        self.data[key] = value

    async def keys(self) -> list[str]:
        return list(self.data.keys())


def _make_authority(tmp_path: Path, *, team: str = "team_d1") -> tuple[InstallationAuthority, InstanceLayout, Any, Any]:
    layout = InstanceLayout.at(tmp_path / "instance")
    auth_keys, _ = host_keys.ensure_authority_keys(layout, "inst_d1")
    auth_host_keys, _ = host_keys.ensure_host_keys(layout, AUTHORITY_RUNTIME)
    local_worker_keys, _ = host_keys.ensure_host_keys(layout, "local-worker-1")

    write_expected_hosts(
        layout.trust_expected_hosts_path,
        {
            "local-worker-1": ExpectedHost(
                runtime="local-worker-1",
                key_id=local_worker_keys.key_id,
                public_key=local_worker_keys.public_key_text,
                roles=frozenset({"worker_host"}),
                teams=frozenset({team}),
                agent_types=frozenset({"Researcher"}),
                session_limit=4,
            ),
        },
    )
    bundle = BootstrapBundle(
        "inst_d1",
        ((auth_keys.key_id, auth_keys.public_key_text),),
        partitions=DEFAULT_PARTITION_COUNT,
    )
    write_bundle(layout.trust_bootstrap_path, bundle)

    authority = InstallationAuthority(
        layout,
        auth_keys,
        auth_host_keys,
        partitions=DEFAULT_PARTITION_COUNT,
        queues=TEST_QUEUE_LIMITS,
        clock=lambda: NOW,
    )
    authority._trust = PersistentTrustStore.open(bundle, layout.host_trust_dir(AUTHORITY_RUNTIME), NOW)
    bucket = _FakeBucket()
    authority._records = AsyncMock(return_value=bucket)  # type: ignore[method-assign]
    authority._known_teams = lambda: frozenset({team, "team_d1_b"})  # type: ignore[method-assign]
    authority._revocations = authority.revocations_record(
        sequence=1, revocation_epoch=1, entries=[], issued=NOW
    )
    authority.live = SimpleNamespace(clock=lambda: NOW)  # type: ignore[assignment]

    async def _fake_latest_certificate(runtime: str, _now: datetime) -> Any:
        prefix = f"host.inst_d1.{runtime}."
        latest_epoch = -1
        latest_doc = None
        for key, raw in bucket.data.items():
            if not key.startswith(prefix):
                continue
            doc = json.loads(raw.decode("utf-8"))
            epoch = int(doc["body"]["membership_epoch"])
            if epoch > latest_epoch:
                latest_epoch = epoch
                latest_doc = doc
        return latest_doc

    authority._latest_certificate = _fake_latest_certificate  # type: ignore[method-assign]
    return authority, layout, auth_keys, local_worker_keys


def _verified_frame(
    kind: str,
    body: dict[str, Any],
    *,
    roles: frozenset[str] = frozenset({"gateway"}),
    runtime: str = "gateway-1",
    idempotency_key: str = "idem-1",
    certificate: Any = None,
) -> Any:
    from pydantic import ValidationError

    from custom_messages.wire.frame import ReplayKey, VerifiedFrame, body_model
    from custom_messages.wire.models import ApplicationKey

    cert = certificate or SimpleNamespace(runtime=runtime, roles=roles)
    adapter, _ = body_model(kind)
    try:
        typed = adapter.validate_python(body)
    except ValidationError:
        full = dict(body)
        if kind == "host.join" and isinstance(full.get("application_key"), dict):
            full["application_key"] = ApplicationKey.model_construct(**full["application_key"])
        typed = adapter._factory().model_construct(**full)
    return VerifiedFrame(
        frame=SimpleNamespace(  # type: ignore[arg-type]
            kind=kind,
            idempotency_key=idempotency_key,
            issuer=SimpleNamespace(runtime=runtime),
        ),
        body=typed,
        raw={"body": body},
        certificate=cert,
        session=None,
        authority=None,
        replay_key=ReplayKey("inst", runtime, 1, idempotency_key),
        frame_digest="d",
    )


def test_protocol_feature_flags_default_to_inactive() -> None:
    assert remote_hosts_active() is False
    assert federation_active() is False
    assert "not yet active" in REMOTE_HOSTS_INACTIVE_MESSAGE.lower()
    assert "not yet active" in FEDERATION_INACTIVE_MESSAGE.lower()


@pytest.mark.asyncio
async def test_authority_refuses_remote_joins_renewals_and_approvals_while_keeping_local_hosts_working(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C04 + C32 + A4: Remote joins, invites, approvals, and stale approved remote renewals are refused
    with REMOTE_HOSTS_INACTIVE_MESSAGE; turning REMOTE_HOSTS_ACTIVE on lets the exact same renewal succeed;
    local expected hosts still join and renew normally."""
    from ua_kernel import protocol_features

    authority, layout, _auth_keys, local_keys = _make_authority(tmp_path)
    remote_keys, _ = host_keys.ensure_host_keys(layout, "remote-laptop-1")

    # Seed a stale previously-approved remote host record and a pending join record (as on a dev install)
    remote_scope = {
        "teams": ["team_d1"],
        "roles": ["worker_host"],
        "agent_types": ["Researcher"],
        "session_limit": 2,
        "connection_class": "intermittent",
        "deployment": "operator_managed",
    }
    authority._joins.record_approved_host(
        runtime="remote-laptop-1",
        key_id=remote_keys.key_id,
        public_key=remote_keys.public_key_text,
        scope=remote_scope,
        now=NOW,
        approved_by="p-Admin1",
    )
    pending = authority._joins.open_or_reuse_pending_join(
        join_id="join_stale_dev_1",
        runtime="remote-laptop-2",
        application_key={"key_id": "rk2", "public_key": remote_keys.public_key_text},
        nats_public_key=remote_keys.nats_public_key,
        requested_scope=remote_scope,
        protocol=PROTOCOL,
        contract_sha256=authority.contract_sha256,
        profile_sha256="A" * 43,
        software={"version": "0.10.0"},
        now=NOW,
    )

    caplog.set_level(logging.WARNING)

    # 1. Remote join (non-local deployment) is refused before opening pending state
    remote_join_body = {
        "join_id": "join_new_remote",
        "runtime": "remote-laptop-3",
        "application_key": {"key_id": "rk3", "public_key": remote_keys.public_key_text},
        "nats_public_key": remote_keys.nats_public_key,
        "teams": ["team_d1"],
        "roles": ["worker_host"],
        "agent_types": ["Researcher"],
        "session_limit": 2,
        "connection_class": "intermittent",
        "deployment": "operator_managed",
        "protocol": PROTOCOL,
        "contract_sha256": authority.contract_sha256,
        "profile_sha256": "A" * 43,
    }
    rep_remote = await authority.answer_join(
        _verified_frame("host.join", remote_join_body, runtime="remote-laptop-3")
    )
    assert rep_remote["outcome"] == "denied"
    assert rep_remote["reason"] == "not_approved"
    assert "not yet active" in rep_remote["message"].lower()
    assert "event=remote_host_admission_inactive" in caplog.text

    # 2. Previously approved remote host claiming deployment="local" is refused
    caplog.clear()
    claimed_local_body = dict(
        remote_join_body,
        join_id="join_spoof_local",
        runtime="remote-laptop-1",
        application_key={"key_id": remote_keys.key_id, "public_key": remote_keys.public_key_text},
        deployment="local",
    )
    rep_spoof = await authority.answer_join(
        _verified_frame("host.join", claimed_local_body, runtime="remote-laptop-1")
    )
    assert rep_spoof["outcome"] == "denied"
    assert rep_spoof["reason"] == "not_approved"
    assert "not yet active" in rep_spoof["message"].lower()
    assert "event=remote_host_admission_inactive" in caplog.text

    # 3. Previously approved remote host renewal is refused with REMOTE_HOSTS_INACTIVE_MESSAGE when off,
    #    and succeeds with the exact same well-formed body when REMOTE_HOSTS_ACTIVE is turned on (C32)
    caplog.clear()
    remote_cert_doc = authority.certificate_record(
        CertificateRequest(
            runtime="remote-laptop-1",
            teams=("team_d1",),
            roles=("worker_host",),
            agent_types=("Researcher",),
            session_limit=2,
            connection_class="intermittent",
            deployment="operator_managed",
            key_id=remote_keys.key_id,
            public_key=remote_keys.public_key_text,
            nats_public_key=remote_keys.nats_public_key,
        ),
        epoch=1,
        revocation_epoch=1,
        issued=NOW - timedelta(days=5),
    )
    assert authority._trust is not None
    authority._trust.add(json.dumps(remote_cert_doc).encode("utf-8"), now=NOW)
    remote_cert = authority._trust.store.certificates_of_runtime("inst_d1", "remote-laptop-1")[-1]
    remote_renew_body = {
        "certificate_id": remote_cert.certificate_id,
        "protocol": PROTOCOL,
        "contract_sha256": authority.contract_sha256,
        "profile_sha256": remote_cert_doc["body"]["profile_sha256"],
    }
    rep_renew = await authority.answer_renew(
        _verified_frame(
            "host.renew",
            remote_renew_body,
            roles=frozenset({"worker_host"}),
            runtime="remote-laptop-1",
            idempotency_key="renew-remote-off-1",
            certificate=remote_cert,
        ),
    )
    assert rep_renew == {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE}
    assert "event=remote_host_admission_inactive" in caplog.text

    # Same well-formed renewal body succeeds when REMOTE_HOSTS_ACTIVE is turned on
    monkeypatch.setattr(protocol_features, "REMOTE_HOSTS_ACTIVE", True)
    try:
        rep_renew_on = await authority.answer_renew(
            _verified_frame(
                "host.renew",
                remote_renew_body,
                roles=frozenset({"worker_host"}),
                runtime="remote-laptop-1",
                idempotency_key="renew-remote-on-1",
                certificate=remote_cert,
            ),
        )
        assert rep_renew_on["outcome"] == "ok", rep_renew_on
        assert "certificate" in rep_renew_on
    finally:
        monkeypatch.setattr(protocol_features, "REMOTE_HOSTS_ACTIVE", False)

    # 4. Admin host_joins.decide(approve), host_invites.create, and host_joins.recommend are refused
    dec_approve = await authority.answer_host_joins_decide(
        _verified_frame(
            "host_joins.decide",
            {"join_id": pending["join_id"], "decision": "approve", "actor_person_id": "p-Admin1"},
        )
    )
    assert dec_approve == {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE}

    inv_create = await authority.answer_host_invites_create(
        _verified_frame(
            "host_invites.create",
            {"scope": remote_scope, "ttl_seconds": 3600, "actor_person_id": "p-Admin1"},
        )
    )
    assert inv_create == {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE}

    rec = await authority.answer_host_joins_recommend(
        _verified_frame(
            "host_joins.recommend",
            {"join_id": pending["join_id"], "suggested_decision": "approve", "summary": "Looks fine"},
            roles=frozenset({"lead_host"}),
            runtime="lead-1",
        )
    )
    assert rec == {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE}

    # 5. Listing and denying stale pending joins remain allowed
    listed = await authority.answer_host_joins_list(_verified_frame("host_joins.list", {}))
    assert listed["outcome"] == "ok" and len(listed["joins"]) == 1
    dec_deny = await authority.answer_host_joins_decide(
        _verified_frame(
            "host_joins.decide",
            {"join_id": pending["join_id"], "decision": "deny", "actor_person_id": "p-Admin1"},
        )
    )
    assert dec_deny["outcome"] == "ok"

    # 6. Local expected host joins and renews completely unchanged!
    local_join_body = {
        "join_id": "join_local_1",
        "runtime": "local-worker-1",
        "application_key": {"key_id": local_keys.key_id, "public_key": local_keys.public_key_text},
        "nats_public_key": local_keys.nats_public_key,
        "teams": ["team_d1"],
        "roles": ["worker_host"],
        "agent_types": ["Researcher"],
        "session_limit": 4,
        "connection_class": "connected",
        "deployment": "local",
        "protocol": PROTOCOL,
        "contract_sha256": authority.contract_sha256,
        "profile_sha256": "B" * 43,
    }
    rep_local = await authority.answer_join(
        _verified_frame("host.join", local_join_body, runtime="local-worker-1")
    )
    assert rep_local["outcome"] == "ok", rep_local
    local_cert = authority._trust.store.certificates_of_runtime("inst_d1", "local-worker-1")[-1]
    rep_local_renew = await authority.answer_renew(
        _verified_frame(
            "host.renew",
            {
                "certificate_id": local_cert.certificate_id,
                "protocol": PROTOCOL,
                "contract_sha256": authority.contract_sha256,
                "profile_sha256": rep_local["certificate"]["body"]["profile_sha256"],
            },
            roles=frozenset({"worker_host"}),
            runtime="local-worker-1",
            idempotency_key="renew-local-1",
            certificate=local_cert,
        ),
    )
    assert rep_local_renew["outcome"] == "ok", rep_local_renew


@pytest.mark.asyncio
async def test_authority_refuses_federation_and_external_peer_admission_while_keeping_team_links_and_cleanup(
    tmp_path: Path,
) -> None:
    """C04 + A4: Federation/external-peer proposals, approvals, invites, and recommendations are refused;
    same-installation team links and read/deny/revoke cleanup stay active."""
    authority, _layout, _auth_keys, _local_keys = _make_authority(tmp_path)
    scope = {
        "teams": ["team_d1"],
        "peer_teams": ["team_peer"],
        "kinds": ["task.request", "task.result"],
        "quotas": {"messages_per_hour": 100, "max_queued_bytes": 1_048_576, "max_dead_letter_copies": 10},
    }

    for kind, body, role in (
        (
            "federation.propose",
            {
                "peer": "inst_peer",
                "peer_endpoint": "tls://peer.example:7422",
                "authority_keys": [{"key_id": "pk1", "public_key": "A" * 43}],
                "scope": scope,
            },
            "gateway",
        ),
        (
            "federation.decide",
            {"pairing_id": "fpair_1", "decision": "approve", "actor_person_id": "p-Admin1"},
            "gateway",
        ),
        (
            "federation.recommend",
            {"pairing_id": "fpair_1", "suggested_decision": "approve", "summary": "Ok"},
            "lead_host",
        ),
        (
            "federation_invites.create",
            {"scope": scope, "ttl_seconds": 3600, "actor_person_id": "p-Admin1"},
            "gateway",
        ),
        (
            "external_peers.propose",
            {
                "adapter_id": "a2a-1",
                "protocol": "a2a",
                "display_name": "Partner",
                "agent_card_url": "https://partner.example/.well-known/agent-card.json",
                "agent_card_sha256": "A" * 43,
                "direction": "bidirectional",
                "teams": ["team_d1"],
            },
            "gateway",
        ),
        (
            "external_peers.decide",
            {"peer_id": "ext_1", "decision": "approve", "actor_person_id": "p-Admin1"},
            "gateway",
        ),
        (
            "external_peers.recommend",
            {"peer_id": "ext_1", "suggested_decision": "approve", "summary": "Ok"},
            "lead_host",
        ),
    ):
        rep = await authority._handle_phase6_admin(
            _verified_frame(kind, body, roles=frozenset({role}))
        )
        assert rep == {"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE}, (kind, rep)

    # Listing remains allowed
    assert (await authority._handle_phase6_admin(_verified_frame("federation.list", {})))["outcome"] == "ok"
    assert (await authority._handle_phase6_admin(_verified_frame("external_peers.list", {})))["outcome"] == "ok"

    # Same-installation team links remain active
    tl_set = await authority._handle_phase6_admin(
        _verified_frame(
            "team_links.set",
            {
                "from_team": "team_d1",
                "to_team": "team_d1_b",
                "kinds": ["task.request", "task.result"],
                "ttl_seconds": 86400,
                "actor_person_id": "p-Admin1",
            },
        )
    )
    assert tl_set["outcome"] == "ok", tl_set
    tl_list = await authority._handle_phase6_admin(_verified_frame("team_links.list", {}))
    assert tl_list["outcome"] == "ok" and len(tl_list["links"]) == 1


@pytest.mark.asyncio
async def test_live_host_and_a2a_adapter_refuse_already_active_federation_and_external_peer_traffic(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Lead intervention on C04: Already-active cross-installation frames and A2A peer traffic
    are refused cleanly while federation_active() is False."""
    from tests import message_contract_support as fixtures

    # 1. Cross-installation frame signed under an existing agreement in TrustStore -> refused by LiveHost.verify
    trust = fixtures.trust_store()
    pts = PersistentTrustStore(trust, tmp_path / "trust.json")
    local_cert = trust.certificates_of_runtime("install_example", "worker-host-1")[-1]
    local_keys = host_keys.HostKeys(
        runtime="worker-host-1",
        key_id=local_cert.key_id,
        application_key=fixtures.private_key(local_cert.key_id),
        nats_seed="SU" + "A" * 56,
    )
    live = LiveHost(
        nc=None,
        identity=HostIdentity(keys=local_keys, certificate=local_cert),
        trust=pts,
        clock=lambda: fixtures.NOW,
    )
    peer_frame = fixtures.example_frame("task.stop", "from-peer")
    peer_raw = json.dumps(peer_frame).encode("utf-8")
    headers = {
        "UA-Kind": peer_frame["kind"],
        "UA-Id": peer_frame["message_id"],
        "Nats-Msg-Id": peer_frame["idempotency_key"],
    }
    receiver = Receiver("install_example", "team_example", "agent", "researcher-2", "worker-host-1")
    caplog.set_level(logging.WARNING)
    with pytest.raises(FrameRefused) as refused:
        await live.verify(
            peer_raw,
            receiver=receiver,
            arrived_on=peer_frame["subject"],
            now=datetime(2026, 10, 22, 4, 30, 1, tzinfo=timezone.utc),
            replay=lambda _k: None,
            headers=headers,
        )
    assert refused.value.code == "wrong_sender"
    assert refused.value.at == "/issuer/installation"
    assert "not yet active" in str(refused.value).lower()
    assert "event=federation_traffic_inactive" in caplog.text

    # 2. Already-registered A2A external peer outbound and inbound traffic -> refused
    agreement = ExternalPartyAgreement(
        peer_id="ext_stale_a2a",
        adapter_id="a2a-stale-1",
        protocol="a2a",
        display_name="Stale Partner",
        agent_card_url="https://partner.example/.well-known/agent-card.json",
        agent_card_sha256="A" * 43,
        direction="bidirectional",
        teams=frozenset({"team_d1"}),
        endpoint_url="https://partner.example/a2a",
        inbound_token_sha256="0" * 64,
    )
    adapter = A2AEdgeAdapter(lead_agent_id="lead", default_team_id="team_d1")
    adapter.register_agreement(agreement)

    with pytest.raises(PermissionError, match="not yet active"):
        await adapter.send_task(
            agreement,
            ExternalTaskRequest(task_id="t1", team_id="team_d1", instructions="hello"),
        )

    req = make_mocked_request(
        "POST",
        "/a2a",
        headers={"Authorization": "Bearer any-token"},
    )
    resp = await adapter.handle_rpc(req)
    assert resp.status == 403
    body = json.loads(resp.text)
    assert "not yet active" in body["error"]["message"].lower()


@pytest.mark.asyncio
async def test_gateway_inbox_http_handlers_refuse_inactive_admission_routes() -> None:
    """Gateway HTTP handlers refuse remote host and federation/external-peer admission with 403."""
    ops = SimpleNamespace(
        _permission_json_response=lambda payload, *, status=200: web.json_response(payload, status=status)
    )
    host_handlers = WebsiteHostJoinsHandlers(
        application=SimpleNamespace(),
        operations=ops,
        authority_client_fn=lambda: pytest.fail("authority should not be called for inactive admission"),
        is_admin_fn=lambda pid: pid == "p-Admin1",
    )
    host_handlers._person = lambda _req, *, write=False: "p-Admin1"  # type: ignore[method-assign]

    req_approve = make_mocked_request(
        "POST",
        "/api/web-chat/host-joins/join_1/decision",
        match_info={"join_id": "join_1"},
        payload=None,
    )
    req_approve.json = AsyncMock(return_value={"decision": "approve"})  # type: ignore[method-assign]
    r1 = await host_handlers.decide_join(req_approve)
    assert r1.status == 403
    assert json.loads(r1.text) == {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE}

    req_inv = make_mocked_request("POST", "/api/web-chat/host-invites")
    r2 = await host_handlers.create_invite(req_inv)
    assert r2.status == 403
    assert json.loads(r2.text) == {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE}

    fed_handlers = WebsiteFederationHandlers(
        application=SimpleNamespace(),
        operations=ops,
        authority_client_fn=lambda: pytest.fail("authority should not be called for inactive admission"),
        is_admin_fn=lambda pid: pid == "p-Admin1",
    )
    fed_handlers._person = lambda _req, *, write=False: "p-Admin1"  # type: ignore[method-assign]
    fed_handlers._json_payload = AsyncMock(return_value={"decision": "approve"})  # type: ignore[method-assign]

    for coro in (
        fed_handlers.propose_pairing(make_mocked_request("POST", "/api/web-chat/federation/pairings")),
        fed_handlers.decide_pairing(
            make_mocked_request("POST", "/api/web-chat/federation/pairings/f1/decision", match_info={"pairing_id": "f1"})
        ),
        fed_handlers.create_invite(make_mocked_request("POST", "/api/web-chat/federation/invites")),
        fed_handlers.propose_external_peer(make_mocked_request("POST", "/api/web-chat/external-peers")),
        fed_handlers.decide_external_peer(
            make_mocked_request("POST", "/api/web-chat/external-peers/e1/decision", match_info={"peer_id": "e1"})
        ),
    ):
        resp = await coro
        assert resp.status == 403
        assert json.loads(resp.text) == {"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE}


def test_real_cli_commands_refuse_inactive_admission_before_config_load_and_support_listing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real assistant_cli.main() runs: admission subcommands refuse with exit 1 and 'not yet active'
    before loading config (no AttributeError: from_yaml), and list subcommands load saved config cleanly."""
    missing_cfg = str(tmp_path / "does-not-exist.yaml")
    for argv, expected_msg in (
        (["hosts", "approve", "--config", missing_cfg, "join_1"], REMOTE_HOSTS_INACTIVE_MESSAGE),
        (
            ["hosts", "create-invite", "--config", missing_cfg, "--team", "team_d1"],
            REMOTE_HOSTS_INACTIVE_MESSAGE,
        ),
        (["federation", "approve", "--config", missing_cfg, "fpair_1"], FEDERATION_INACTIVE_MESSAGE),
        (
            ["federation", "create-invite", "--config", missing_cfg, "--teams", "team_d1"],
            FEDERATION_INACTIVE_MESSAGE,
        ),
        (["external-peers", "approve", "--config", missing_cfg, "ext_1"], FEDERATION_INACTIVE_MESSAGE),
    ):
        capsys.readouterr()
        monkeypatch.setattr("sys.argv", ["assistant_cli.py", *argv])
        with pytest.raises(SystemExit) as exited:
            assistant_cli.main()
        assert exited.value.code == 1
        out = json.loads(capsys.readouterr().out)
        assert out == {"outcome": "not_allowed", "message": expected_msg}

    # Real saved config: read-only list commands work without AttributeError: from_yaml
    instance_root = tmp_path / "cli-instance"
    cfg = GatewayInstanceConfig.create(
        instance_name="cli_d1",
        instance_root=str(instance_root),
        team_id="team_d1",
        timezone="UTC",
    )
    cfg_path = cfg.save()
    host_keys.ensure_authority_keys(cfg.layout, "inst_cli_d1")

    # C30 + C35 + C38: Direct-file CLI write commands (retire, deny, revoke, team-links set/revoke) refuse
    # cleanly with verified gateway administrator HTTP route next steps and browser-session CSRF instructions.
    for argv, expected_route in (
        (["hosts", "retire", "--config", str(cfg_path), "worker-1"], "POST /api/web-chat/hosts/<runtime>/retire"),
        (["hosts", "deny", "--config", str(cfg_path), "join_1"], "POST /api/web-chat/host-joins/<join_id>/decision"),
        (
            ["hosts", "revoke-invite", "--config", str(cfg_path), "hinv_1"],
            "POST /api/web-chat/host-invites/<invite_id>/revoke",
        ),
        (
            ["team-links", "set", "--config", str(cfg_path), "--from-team", "team_d1", "--to-team", "team_d2"],
            "POST /api/web-chat/team-links",
        ),
        (
            ["team-links", "revoke", "--config", str(cfg_path), "--from-team", "team_d1", "--to-team", "team_d2"],
            "POST /api/web-chat/team-links/revoke",
        ),
        (
            ["federation", "revoke", "--config", str(cfg_path), "inst_peer"],
            "POST /api/web-chat/federation/peers/<peer>/revoke",
        ),
        (
            ["external-peers", "revoke", "--config", str(cfg_path), "ext_1"],
            "POST /api/web-chat/external-peers/<peer_id>/revoke",
        ),
    ):
        capsys.readouterr()
        monkeypatch.setattr("sys.argv", ["assistant_cli.py", *argv])
        with pytest.raises(SystemExit) as exited:
            assistant_cli.main()
        assert exited.value.code == 1
        out = json.loads(capsys.readouterr().out)
        assert out["outcome"] == "not_allowed"
        assert "running installation authority" in out["message"].lower()
        assert expected_route in out["message"]
        assert "X-UA-Permission-CSRF" in out["message"]
        assert "web sign-in token" not in out["message"].lower()
        assert "bearer" not in out["message"].lower()

    for argv in (
        ["hosts", "list-joins", "--config", str(cfg_path)],
        ["hosts", "list-invites", "--config", str(cfg_path)],
        ["federation", "list", "--config", str(cfg_path)],
        ["federation", "list-invites", "--config", str(cfg_path)],
        ["team-links", "list", "--config", str(cfg_path)],
        ["external-peers", "list", "--config", str(cfg_path)],
    ):
        capsys.readouterr()
        monkeypatch.setattr("sys.argv", ["assistant_cli.py", *argv])
        assistant_cli.main()
        out = json.loads(capsys.readouterr().out)
        assert out == []


def test_advisory_tools_refuse_cleanly_while_inactive() -> None:
    r_host = json.loads(recommend_host_join("join_1", "approve", "Looks good"))
    assert r_host == {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE}
    r_fed = json.loads(recommend_federation_link("federation", "fpair_1", "approve", "Looks good"))
    assert r_fed == {"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE}


def test_docs_and_skill_template_truthfully_document_inactive_status() -> None:
    """A4 + C05 + C30 + C31 + C33: AGENTS.md, README_ARCHITECTURE.md, permissions.md, SKILL.md,
    and the .mjs UI modules reflect the exact inactive status, name only the four unenforced
    runtime components (never calling the three running team_services modules unwired), keep
    active team_link rules, and stay in sync with ua_kernel.protocol_features."""
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    arch_md = (REPO_ROOT / "README_ARCHITECTURE.md").read_text(encoding="utf-8")
    perms_md = (REPO_ROOT / "user_docs_source" / "permissions.md").read_text(encoding="utf-8")
    skill_md = (
        REPO_ROOT / "custom_agents" / "skill_templates" / "runtime-operations-workflows" / "SKILL.md"
    ).read_text(encoding="utf-8")
    host_joins_mjs = (
        REPO_ROOT / "assistant_gateway" / "onboarding_web" / "assets" / "host_joins.mjs"
    ).read_text(encoding="utf-8")
    federation_links_mjs = (
        REPO_ROOT / "assistant_gateway" / "onboarding_web" / "assets" / "federation_links.mjs"
    ).read_text(encoding="utf-8")

    # C31: Exact 4 unenforced components named; running team_services services NOT called unwired
    assert "not yet active" in agents_md.lower()
    assert "remote_hosts_active()" in agents_md and "federation_active()" in agents_md
    for enforcer in (
        "RemoteAccessDecider",
        "HostCustodyWindowGuard",
        "FederationQuotaTracker",
        "A2AEdgeAdapter",
    ):
        assert enforcer in agents_md
        assert enforcer in arch_md
    assert "TeamBlockListPublisher" in agents_md and "TaskAccessListBuilder" in agents_md
    assert "CustodyWindowRenewalService" in agents_md
    assert "remain unwired" not in agents_md.lower()
    assert "remain unwired" not in arch_md.lower()
    assert "inactive by default" not in arch_md.lower()
    assert "/audience/team" in agents_md
    assert "never approve, deny, create invites, or retire hosts" in agents_md

    # C30 + C33 + C35 + C38: Plain language, real browser-session CSRF instructions, no refused CLI writes,
    # and every documented /api/web-chat/... method+path verified against WebsiteGatewayApplication's route table.
    import re as _re

    assert "not yet active" in perms_md.lower()
    assert "POST /api/web-chat/team-links" in perms_md
    assert "POST /api/web-chat/team-links/revoke" in perms_md
    assert "POST /api/web-chat/team-links" in skill_md
    assert "POST /api/web-chat/team-links/revoke" in skill_md
    assert "X-UA-Permission-CSRF" in perms_md
    assert "X-UA-Permission-CSRF" in skill_md
    assert "running authority API" not in perms_md
    assert "running authority API" not in skill_md
    assert "web sign-in token" not in perms_md.lower()
    assert "web sign-in token" not in skill_md.lower()

    # Extract actual (METHOD, path) routes from WebsiteGatewayApplication in website.py
    website_src = (
        REPO_ROOT / "assistant_gateway" / "interactive_apps" / "website.py"
    ).read_text(encoding="utf-8")
    actual_routes = {
        (method, path)
        for method, path in _re.findall(
            r'\(\s*"(GET|POST|PUT|DELETE|PATCH)"\s*,\s*"(/api/web-chat/[^"]+)"',
            website_src,
        )
    }
    assert ("GET", "/api/web-chat/session") in actual_routes
    assert ("POST", "/api/web-chat/host-joins/{join_id}/decision") in actual_routes
    assert ("POST", "/api/web-chat/host-invites/{invite_id}/revoke") in actual_routes

    # Check every (METHOD, /api/web-chat/...) referenced in CLI hints, permissions.md remote/federation section, and SKILL.md
    import assistant_cli as _cli

    cli_hint_texts = [
        _cli._cli_authority_write_unsupported_message(cmd, sub)
        for cmd, sub in (
            ("team-links", "set"),
            ("team-links", "revoke"),
            ("hosts", "deny"),
            ("hosts", "revoke-invite"),
            ("hosts", "retire"),
            ("federation", "deny"),
            ("federation", "revoke"),
            ("federation", "revoke-invite"),
            ("external-peers", "deny"),
            ("external-peers", "revoke"),
        )
    ]
    perms_remote_section = perms_md[perms_md.index("## Remote hosts and host pairing") :]
    route_ref_re = _re.compile(r"\b(GET|POST|PUT|DELETE|PATCH)\s+(/api/web-chat/[A-Za-z0-9_/<>{}-]+)")
    checked_refs: set[tuple[str, str]] = set()
    for label, text in (
        ("assistant_cli hints", "\n".join(cli_hint_texts)),
        ("permissions.md", perms_remote_section),
        ("SKILL.md", skill_md),
    ):
        for method, raw_path in route_ref_re.findall(text):
            normalized_path = _re.sub(r"<([^>]+)>", r"{\1}", raw_path).rstrip(".,;:")
            checked_refs.add((method, normalized_path))
            assert (method, normalized_path) in actual_routes, (
                f"{label} references nonexistent route {method} {normalized_path!r}"
            )
    assert len(checked_refs) >= 12

    for refused_cli in (
        "assistant_cli team-links set",
        "assistant_cli team-links revoke",
        "assistant_cli hosts invite",
        "assistant_cli hosts create-invite",
        "assistant_cli hosts approve",
        "assistant_cli hosts deny",
        "assistant_cli hosts retire",
        "assistant_cli federation invite",
        "assistant_cli federation create-invite",
        "assistant_cli federation approve",
        "assistant_cli federation deny",
        "assistant_cli federation revoke",
        "assistant_cli external-peers approve",
        "assistant_cli external-peers deny",
        "assistant_cli external-peers revoke",
        "Gateway Inbox → Hosts",
        "Gateway Inbox → Links",
    ):
        assert refused_cli not in perms_md, f"permissions.md should not instruct administrators to use {refused_cli!r}"
    assert "unwired" not in REMOTE_HOSTS_INACTIVE_MESSAGE.lower()
    assert "unwired" not in FEDERATION_INACTIVE_MESSAGE.lower()
    assert "unwired" not in skill_md.lower()
    assert "via **Gateway Inbox**" not in skill_md
    assert "disabled in this release; no setting turns it on" in arch_md.lower()
    assert "assistant_cli/_hosts.py" not in arch_md
    assert "custom_agents/runtime_control_tools.py" not in arch_md

    # C33: Keep JS module flags and notice text strictly synchronized with protocol_features.py
    expected_remote_js = "true" if remote_hosts_active() else "false"
    expected_fed_js = "true" if federation_active() else "false"
    assert f"export const REMOTE_HOSTS_ACTIVE = {expected_remote_js};" in host_joins_mjs
    assert f'"{REMOTE_HOSTS_INACTIVE_MESSAGE}"' in host_joins_mjs
    assert f"export const FEDERATION_ACTIVE = {expected_fed_js};" in federation_links_mjs
    assert f'"{FEDERATION_INACTIVE_MESSAGE}"' in federation_links_mjs
