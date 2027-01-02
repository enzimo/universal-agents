"""Phase 6 Step 6.2 tests: federation pairing, invites, quotas, team links, TLS leaf, and Gateway Inbox."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import nats
import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from assistant_gateway.federation_client import FederationAuthorityClient
from assistant_gateway.interactive_apps.website_handlers.federation import WebsiteFederationHandlers
from custom_messages.wire.frame import Receiver, sign_frame
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT, INSTALLATION_SCOPE, PROTOCOL
from custom_messages.wire.partitions import account_mappings
from custom_messages.wire.queues import QueueLimits
from custom_messages.wire.trust import AuthorityKey, FederationQuotas, TrustStore
from custom_transport.protocol1.bootstrap import BootstrapBundle, write_bundle
from custom_transport.protocol1.contract_files import transport as wire_transport
from custom_transport.protocol1.host_keys import AuthorityKeys, HostKeys
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.joining import AUTHORITY_RUNTIME, HostProfile
from custom_transport.protocol1.live import LiveHost, build_frame, encode as encode_frame
from custom_transport.protocol1.trust_state import PersistentTrustStore
from custom_transport.tls_policy import (
    render_federation_leaf_remote_block,
    render_federation_peer_export_subjects,
)
from installation_authority.expected_hosts import ExpectedHost, write_expected_hosts
from installation_authority.federation import (
    DEFAULT_QUOTAS,
    derive_external_peer_code,
    derive_federation_code,
)
from installation_authority.joins import public_key_fingerprint_sha256
from installation_authority.service import InstallationAuthority
from ua_kernel.instance_layout import InstanceLayout
from team_services.federation_quotas import FederationQuotaTracker, validate_peer_person_ref
from tests.test_phase5_tls_leaf_and_host_joins import _free_port, _start_nats_with_config, _stop_proc


def _raw_ed25519_seed() -> bytes:
    return Ed25519PrivateKey.generate().private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )


def test_matching_codes_and_federation_leaf_config(tmp_path: Path) -> None:
    code_ab = derive_federation_code("inst_a", "PUB_A", "inst_b", "PUB_B", "digest123")
    code_ba = derive_federation_code("inst_b", "PUB_B", "inst_a", "PUB_A", "digest123")
    assert code_ab == code_ba
    assert len(code_ab) == 8
    assert code_ab != derive_federation_code("inst_a", "PUB_A", "inst_b", "PUB_B", "digest999")

    ext_code = derive_external_peer_code("inst_a", "a2a-partner", "cardhash123")
    assert len(ext_code) == 8

    exports = render_federation_peer_export_subjects(peer_installation="inst_peer", allowed_teams=["team_b", "team_a"])
    assert exports == ("ua.v1.team_a.x-inst_peer.work.>", "ua.v1.team_b.x-inst_peer.work.>")

    ca = tmp_path / "ca.pem"
    ca.write_text("dummy", encoding="utf-8")
    block = render_federation_leaf_remote_block(peer_leaf_url="tls://peer.example:7422", ca_file=ca, local_account="PEER_A")
    assert "tls://peer.example:7422" in block
    assert "$JS.API.>" in block
    assert "PEER_A" in block
    with pytest.raises(ValueError):
        render_federation_leaf_remote_block(peer_leaf_url="nats://peer.example:7422", ca_file=ca)


def test_quota_tracker_and_peer_person_validation() -> None:
    t0 = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
    now = [t0]
    tracker = FederationQuotaTracker(clock=lambda: now[0])
    quotas = FederationQuotas(messages_per_hour=2, max_queued_bytes=2048, max_dead_letter_copies=1)

    assert tracker.admit_message("inst_peer", quotas=quotas, payload_bytes=1024).allowed
    assert tracker.admit_message("inst_peer", quotas=quotas, payload_bytes=1024).allowed
    # 3rd message in same hour hits messages_per_hour
    d3 = tracker.admit_message("inst_peer", quotas=quotas, payload_bytes=100)
    assert not d3.allowed and d3.reason == "quota_exceeded" and d3.metric == "messages_per_hour"

    # Advance past 1 hour: message window resets, but queued bytes (2048) still full until released!
    now[0] = t0 + timedelta(hours=1, seconds=1)
    d4 = tracker.admit_message("inst_peer", quotas=quotas, payload_bytes=512)
    assert not d4.allowed and d4.metric == "max_queued_bytes"
    tracker.release_queued_bytes("inst_peer", 1024)
    assert tracker.admit_message("inst_peer", quotas=quotas, payload_bytes=512).allowed

    # Dead letter quota
    assert tracker.admit_dead_letter("inst_peer", quotas=quotas).allowed
    dlq2 = tracker.admit_dead_letter("inst_peer", quotas=quotas)
    assert not dlq2.allowed and dlq2.metric == "max_dead_letter_copies"

    # Peer person validation
    assert validate_peer_person_ref({"installation": "inst_peer", "person_ref": "p-1"}, expected_installation="inst_peer") is None
    err = validate_peer_person_ref({"installation": "inst_third", "person_ref": "p-1"}, expected_installation="inst_peer")
    assert err is not None and "must match" in err
    assert validate_peer_person_ref({"installation": "inst_peer", "person_ref": None}, expected_installation="inst_peer") is not None
    assert validate_peer_person_ref({"installation": None, "person_ref": "p-1"}, expected_installation="inst_peer") is not None
    assert validate_peer_person_ref({"installation": "inst_peer", "person_ref": 123}, expected_installation="inst_peer") is not None
    assert validate_peer_person_ref("inst_peer", expected_installation="inst_peer") is not None  # type: ignore[arg-type]

    # Read-only snapshot for an unseen peer does not allocate state entries.
    snap = tracker.snapshot("inst_unseen")
    assert snap == {"messages_in_last_hour": 0, "queued_bytes": 0, "dead_letter_copies": 0}
    assert "inst_unseen" not in tracker._message_times


@pytest.mark.asyncio
async def test_live_federation_pairing_invites_team_links_and_external_peers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ua_kernel import protocol_features

    # Exercise the underlying Protocol 1.2 engine explicitly; default-inactive refusal
    # is verified in tests/test_phase04_protocol_features_inactive.py.
    monkeypatch.setattr(protocol_features, "FEDERATION_ACTIVE", True)
    port = _free_port()
    store_dir = tmp_path / "nats-store"
    store_dir.mkdir()
    mapping_lines = "\n".join(
        f'  "{src}": "{dst}"' for src, dst in account_mappings(DEFAULT_PARTITION_COUNT).items()
    )
    conf = tmp_path / "nats.conf"
    conf.write_text(
        f'server_name: "ua-p6-test"\nlisten: "127.0.0.1:{port}"\n'
        f'jetstream {{ store_dir: "{store_dir}" }}\n'
        f"mappings {{\n{mapping_lines}\n}}\n",
        encoding="utf-8",
    )
    proc = _start_nats_with_config(conf, port)
    try:
        auth_nc = await nats.connect(f"nats://127.0.0.1:{port}", inbox_prefix=f"_INBOX.{AUTHORITY_RUNTIME}", allow_reconnect=False)
        gw_nc = await nats.connect(f"nats://127.0.0.1:{port}", inbox_prefix="_INBOX.gateway-1", allow_reconnect=False)
        lead_nc = await nats.connect(f"nats://127.0.0.1:{port}", inbox_prefix="_INBOX.lead-1", allow_reconnect=False)
        try:
            installation = "inst_p6_alpha"
            team_a = "team_alpha"
            team_b = "team_beta"
            layout = InstanceLayout.at(tmp_path / "inst")
            auth_keys = AuthorityKeys(installation, "auth-k1", Ed25519PrivateKey.generate())
            auth_host_keys = HostKeys(AUTHORITY_RUNTIME, "auth-hk1", Ed25519PrivateKey.generate(), _raw_ed25519_seed())
            gw_keys = HostKeys("gateway-1", "gw-k1", Ed25519PrivateKey.generate(), _raw_ed25519_seed())
            lead_keys = HostKeys("lead-1", "lead-k1", Ed25519PrivateKey.generate(), _raw_ed25519_seed())

            write_bundle(
                layout.trust_bootstrap_path,
                BootstrapBundle(installation, ((auth_keys.key_id, auth_keys.public_key_text),), partitions=DEFAULT_PARTITION_COUNT),
            )
            write_expected_hosts(
                layout.trust_expected_hosts_path,
                {
                    "gateway-1": ExpectedHost("gateway-1", gw_keys.key_id, gw_keys.public_key_text, frozenset({"gateway"}), frozenset({team_a, team_b}), edges={team_a: ("web-chat",), team_b: ("web-chat",)}),
                    "lead-1": ExpectedHost("lead-1", lead_keys.key_id, lead_keys.public_key_text, frozenset({"lead_host"}), frozenset({team_a}), agent_types=frozenset({"lead"}), session_limit=2),
                },
            )

            size_kinds = tuple(wire_transport()["queues"]["size_kinds"])
            authority = InstallationAuthority(
                layout,
                auth_keys,
                auth_host_keys,
                partitions=DEFAULT_PARTITION_COUNT,
                queues=QueueLimits({k: 1 << 20 for k in size_kinds}, 16, 1),
            )
            await authority.start(auth_nc, teams=(team_a, team_b))
            assert authority.live is not None
            receiver = Receiver(installation, INSTALLATION_SCOPE, "installation_authority", AUTHORITY_RUNTIME, AUTHORITY_RUNTIME)
            sub = await authority.live.serve("svc.install", receiver, authority.handle)
            await auth_nc.flush()

            async def _join_host(nc: Any, hk: HostKeys, roles: tuple[str, ...], teams: tuple[str, ...], atypes: tuple[str, ...], slim: int) -> LiveHost:
                now = datetime.now(timezone.utc)
                prof = HostProfile(hk.runtime, teams, roles, atypes, slim, "connected")
                frame = sign_frame(
                    build_frame(
                        "host.join",
                        {
                            "join_id": f"j_{hk.runtime}",
                            "protocol": PROTOCOL,
                            "installation": installation,
                            "runtime": hk.runtime,
                            "teams": list(teams),
                            "roles": list(roles),
                            "agent_types": list(atypes),
                            "session_limit": slim,
                            "connection_class": "connected",
                            "deployment": "local",
                            "application_key": {"key_id": hk.key_id, "public_key": hk.public_key_text},
                            "nats_public_key": hk.nats_public_key,
                            "profile_sha256": prof.digest(),
                            "contract_sha256": authority.contract_sha256,
                            "software": {"name": "universal-agents", "version": "0.10.0"},
                        },
                        issuer={
                            "installation": installation,
                            "team": INSTALLATION_SCOPE,
                            "runtime": hk.runtime,
                            "membership_epoch": 0,
                            "revocation_epoch": 0,
                            "key_id": hk.key_id,
                        },
                        audience={
                            "installation": installation,
                            "team": INSTALLATION_SCOPE,
                            "target": "installation_service",
                            "id": "authority",
                        },
                        subject=f"ua.v1._install.{hk.runtime}.svc",
                        issued=now,
                    ),
                    hk.application_key,
                )
                payload, headers = encode_frame(frame)
                rep = await nc.request(frame["subject"], payload, headers=headers, timeout=5.0)
                body = json.loads(rep.data)["body"]
                assert body["outcome"] == "ok", body
                ts = TrustStore(
                    installation,
                    [AuthorityKey(installation, auth_keys.key_id, auth_keys.private_key.public_key())],
                    partition_count=DEFAULT_PARTITION_COUNT,
                )
                pts = PersistentTrustStore(ts, tmp_path / f"{hk.runtime}-trust.json")
                for doc in (authority._own, authority._revocations, body["certificate"]):
                    pts.add(json.dumps(doc, separators=(",", ":")).encode("utf-8"), now=now)
                cert = pts.store.certificates_of_runtime(installation, hk.runtime)[-1]
                return LiveHost(nc, HostIdentity(keys=hk, certificate=cert), pts)

            gw_live = await _join_host(gw_nc, gw_keys, ("gateway",), (team_a, team_b), (), 0)
            lead_live = await _join_host(lead_nc, lead_keys, ("lead_host",), (team_a,), ("lead",), 2)
            gw_client = FederationAuthorityClient(gw_live)
            lead_client = FederationAuthorityClient(lead_live)

            peer_auth = AuthorityKeys("inst_p6_beta", "peer-auth-k1", Ed25519PrivateKey.generate())
            scope = {
                "teams": [team_a, team_b],
                "peer_teams": ["team_partner"],
                "kinds": ["task.request", "task.result"],
                "quotas": dict(DEFAULT_QUOTAS),
            }

            # 1) Interactive pairing -> TeamLead recommends -> Admin approves with narrowed scope -> UA1_CERTS verified!
            proposed = await gw_client.propose_pairing(
                peer="inst_p6_beta",
                peer_endpoint="tls://beta.example:7422",
                authority_keys=[{"key_id": peer_auth.key_id, "public_key": peer_auth.public_key_text}],
                scope=scope,
            )
            assert proposed["outcome"] == "ok", proposed
            pairing = proposed["pairing"]
            assert pairing["state"] == "pending" and len(pairing["matching_code"]) == 8

            rec = await lead_client.recommend_pairing(
                pairing_id=pairing["pairing_id"],
                suggested_decision="narrow",
                summary="Allow only team_alpha initially",
                notes="Partner team_partner collaborates only with team_alpha.",
            )
            assert rec["outcome"] == "ok" and rec["pairing"]["recommendation"]["suggested_decision"] == "narrow"

            narrowed = {
                "teams": [team_a],
                "peer_teams": ["team_partner"],
                "kinds": ["task.request", "task.result"],
                "quotas": {"messages_per_hour": 200, "max_queued_bytes": 2 * 1024 * 1024, "max_dead_letter_copies": 25},
            }
            approved = await gw_client.decide_pairing(
                pairing_id=pairing["pairing_id"],
                decision="approve",
                actor_person_id="p-Admin1",
                approved_scope=narrowed,
            )
            assert approved["outcome"] == "ok" and approved["pairing"]["state"] == "active"

            certs_kv = await auth_nc.jetstream().key_value("UA1_CERTS")
            agr_entry = await certs_kv.get("agreement.inst_p6_beta")
            verify_ts = TrustStore(
                installation,
                [AuthorityKey(installation, auth_keys.key_id, auth_keys.private_key.public_key())],
                partition_count=DEFAULT_PARTITION_COUNT,
            )
            assert verify_ts.add(agr_entry.value, now=datetime.now(timezone.utc))
            loaded_agr = verify_ts.agreement("inst_p6_beta")
            assert loaded_agr is not None and loaded_agr.teams == frozenset({team_a})
            assert loaded_agr.quotas == FederationQuotas(200, 2 * 1024 * 1024, 25)

            # 2) Key-pinned invite auto-admits; unpinned invite stays pending for Inbox confirmation!
            peer_gamma = AuthorityKeys("inst_p6_gamma", "gamma-k1", Ed25519PrivateKey.generate())
            pinned_inv = await gw_client.create_invite(
                actor_person_id="p-Admin1",
                scope=narrowed,
                ttl_seconds=3600,
                pinned_public_key_sha256=public_key_fingerprint_sha256(peer_gamma.public_key_text),
            )
            assert pinned_inv["outcome"] == "ok"
            gamma_prop = await gw_client.propose_pairing(
                peer="inst_p6_gamma",
                peer_endpoint="tls://gamma.example:7422",
                authority_keys=[{"key_id": peer_gamma.key_id, "public_key": peer_gamma.public_key_text}],
                scope=narrowed,
                invite={"invite_id": pinned_inv["invite"]["invite_id"], "secret": pinned_inv["secret"]},
            )
            assert gamma_prop["outcome"] == "ok" and gamma_prop["pairing"]["state"] == "active"

            peer_delta = AuthorityKeys("inst_p6_delta", "delta-k1", Ed25519PrivateKey.generate())
            unpinned_inv = await gw_client.create_invite(actor_person_id="p-Admin1", scope=narrowed, ttl_seconds=3600)
            delta_prop = await gw_client.propose_pairing(
                peer="inst_p6_delta",
                peer_endpoint="tls://delta.example:7422",
                authority_keys=[{"key_id": peer_delta.key_id, "public_key": peer_delta.public_key_text}],
                scope=narrowed,
                invite={"invite_id": unpinned_inv["invite"]["invite_id"], "secret": unpinned_inv["secret"]},
            )
            assert delta_prop["outcome"] == "ok" and delta_prop["pairing"]["state"] == "pending"

            # 3) Team link set & revoke publishes signed team_link.<from>.<to> to UA1_CERTS!
            tl_set = await gw_client.set_team_link(
                from_team=team_a,
                to_team=team_b,
                kinds=["task.request", "task.result"],
                ttl_seconds=86400,
                actor_person_id="p-Admin1",
                quotas=narrowed["quotas"],
            )
            assert tl_set["outcome"] == "ok"
            tl_entry = await certs_kv.get(f"team_link.{team_a}.{team_b}")
            assert verify_ts.add(tl_entry.value, now=datetime.now(timezone.utc))
            assert verify_ts.team_link(team_a, team_b) is not None

            # 4) External peer proposal -> TeamLead recommendation -> Admin approve -> revoke!
            ext_p = await gw_client.propose_external_peer(
                adapter_id="a2a-partner-1",
                protocol="a2a",
                display_name="Partner A2A Team",
                agent_card_url="https://partner.example/.well-known/agent-card.json",
                agent_card_sha256="DQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0",
                direction="bidirectional",
                teams=[team_a, team_b],
                standing_tools=["fn:web_research", "fn:files"],
            )
            assert ext_p["outcome"] == "ok" and ext_p["peer"]["state"] == "pending"
            ext_rec = await lead_client.recommend_external_peer(
                peer_id=ext_p["peer"]["peer_id"],
                suggested_decision="narrow",
                summary="Allow fn:web_research only on team_alpha",
            )
            assert ext_rec["outcome"] == "ok"
            ext_dec = await gw_client.decide_external_peer(
                peer_id=ext_p["peer"]["peer_id"],
                decision="approve",
                actor_person_id="p-Admin1",
                teams=[team_a],
                standing_tools=["fn:web_research"],
            )
            assert ext_dec["outcome"] == "ok" and ext_dec["peer"]["teams"] == [team_a]

            # 5) Gateway Inbox HTTP handler enforces admin role!
            handlers = WebsiteFederationHandlers(
                application=SimpleNamespace(),
                operations=SimpleNamespace(),
                authority_client_fn=lambda: gw_client,
                is_admin_fn=lambda pid: pid == "p-Admin1",
            )
            handlers._person = lambda _req, *, write=False: "p-Member"  # type: ignore[method-assign]
            with pytest.raises(web.HTTPForbidden):
                await handlers.list_pairings(make_mocked_request("GET", "/api/web-chat/federation/pairings"))

            handlers._person = lambda _req, *, write=False: "p-Admin1"  # type: ignore[method-assign]
            resp = await handlers.list_pairings(make_mocked_request("GET", "/api/web-chat/federation/pairings"))
            assert resp.status == 200
            data = json.loads(resp.text)
            assert data["outcome"] == "ok" and len(data["pairings"]) == 3

            # 6) Revoke peer agreement!
            rev = await gw_client.revoke_peer(peer="inst_p6_beta", actor_person_id="p-Admin1", reason="Done")
            assert rev["outcome"] == "ok"

            await sub.unsubscribe()
        finally:
            await lead_nc.close()
            await gw_nc.close()
            await auth_nc.close()
    finally:
        _stop_proc(proc)
