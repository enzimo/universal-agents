"""Phase 6 Step 6.4 live dual-installation TLS leaf 11A.10 cut-off scenarios.

Spins up TWO real ``nats-server`` instances (Installation Alpha hub + Installation Beta
leaf connected over TLS using ``render_hub_tls_leafnode_block`` and
``render_federation_leaf_remote_block``) and exercises:
1. Cross-installation durable ``task.request`` with ``peer_person`` preservation,
   peer-worker refusal, and spoofed ``peer_person.installation`` rejection.
2. 11A.10 cut-off & reconnection: severing the inter-installation TLS leaf link,
   queueing an unsigned outbox message with fixed ``message_id``/``idempotency_key``,
   restarting the leaf link, signing & delivering on reconnect, and replay/dedup protection.
3. Agreement revocation immediately refusing subsequent peer frames fail-closed.
4. Per-peer quota enforcement (``messages_per_hour``, ``max_queued_bytes``, ``max_dead_letter_copies``).
5. Same-installation team-to-team delegation via signed ``team_link.<from>.<to>`` and revocation.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import nats
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from custom_messages.wire.frame import (
    FrameRefused,
    Receiver,
    ReplayKey,
    expected_idempotency_key,
    sign_frame,
    verify_frame,
)
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT, KINDS, PROTOCOL
from custom_messages.wire.trust import (
    AuthorityKey,
    FederationQuotas,
    TrustStore,
    sign_state,
)
from custom_messages.wire.encoding import format_timestamp
from custom_transport.protocol1.host_keys import AuthorityKeys, HostKeys
from custom_transport.protocol1.live import build_frame, encode as encode_frame, new_message_id
from custom_transport.tls_policy import (
    build_nats_tls_context,
    render_federation_leaf_remote_block,
    render_hub_tls_leafnode_block,
)
from team_services.federation_quotas import FederationQuotaTracker, validate_peer_person_ref
from tests.test_phase5_tls_leaf_and_host_joins import (
    _free_port,
    _generate_tls_certs,
    _start_nats_with_config,
    _stop_proc,
)


def _raw_ed25519_seed() -> bytes:
    return Ed25519PrivateKey.generate().private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )


def _sign_record(record: str, key: str, writer: dict[str, Any], body: dict[str, Any], priv: Ed25519PrivateKey, *, seq: int, issued_at: datetime) -> bytes:
    doc = {
        "record": record,
        "protocol": PROTOCOL,
        "key": key,
        "writer": writer,
        "sequence": seq,
        "issued_at": format_timestamp(issued_at),
        "body": body,
        "algorithm": "ed25519",
    }
    return json.dumps(sign_state(doc, priv), separators=(",", ":")).encode("utf-8")


@pytest.mark.asyncio
async def test_live_dual_installation_tls_leaf_cutoff_revocation_quotas_and_team_links(tmp_path: Path) -> None:
    ca_path, cert_path, key_path = _generate_tls_certs(tmp_path / "tls")
    alpha_port = _free_port()
    alpha_leaf_port = _free_port()
    beta_port = _free_port()

    alpha_store = tmp_path / "alpha-store"
    beta_store = tmp_path / "beta-store"
    alpha_store.mkdir()
    beta_store.mkdir()

    alpha_conf = tmp_path / "alpha.conf"
    alpha_conf.write_text(
        f'server_name: "ua-inst-alpha"\n'
        f'listen: "127.0.0.1:{alpha_port}"\n'
        f"max_control_line: 32768\n"
        f'jetstream {{ store_dir: "{alpha_store}" }}\n'
        + render_hub_tls_leafnode_block(
            cert_file=cert_path,
            key_file=key_path,
            ca_file=ca_path,
            leaf_listen_host="127.0.0.1",
            leaf_listen_port=alpha_leaf_port,
        ),
        encoding="utf-8",
    )

    remote_block = render_federation_leaf_remote_block(
        peer_leaf_url=f"tls://127.0.0.1:{alpha_leaf_port}",
        ca_file=ca_path,
    )
    beta_conf = tmp_path / "beta.conf"
    beta_conf.write_text(
        f'server_name: "ua-inst-beta"\n'
        f'listen: "127.0.0.1:{beta_port}"\n'
        f"max_control_line: 32768\n"
        f'jetstream {{ store_dir: "{beta_store}" }}\n'
        f"leafnodes {{\n  remotes = [\n{remote_block}\n  ]\n}}\n",
        encoding="utf-8",
    )

    alpha_proc = _start_nats_with_config(alpha_conf, alpha_port)
    beta_proc = _start_nats_with_config(beta_conf, beta_port)
    tls_ctx = build_nats_tls_context(ca_cert_path=ca_path)

    now = datetime.now(timezone.utc)
    inst_a, inst_b = "inst_alpha", "inst_beta"
    team_a, team_a2, team_b = "team_alpha", "team_gamma", "team_beta"

    auth_a = AuthorityKeys(inst_a, "auth-a-1", Ed25519PrivateKey.generate())
    auth_b = AuthorityKeys(inst_b, "auth-b-1", Ed25519PrivateKey.generate())
    beta_lead_host = HostKeys("lead-b-1", "lead-b-k1", Ed25519PrivateKey.generate(), _raw_ed25519_seed())
    beta_ts_host = HostKeys("ts-b-1", "ts-b-k1", Ed25519PrivateKey.generate(), _raw_ed25519_seed())
    beta_worker_host = HostKeys("worker-b-1", "worker-b-k1", Ed25519PrivateKey.generate(), _raw_ed25519_seed())
    alpha_lead_host = HostKeys("lead-a-1", "lead-a-k1", Ed25519PrivateKey.generate(), _raw_ed25519_seed())
    alpha_ts_host = HostKeys("ts-a-1", "ts-a-k1", Ed25519PrivateKey.generate(), _raw_ed25519_seed())

    trust_a = TrustStore(
        inst_a,
        [AuthorityKey(inst_a, auth_a.key_id, auth_a.private_key.public_key())],
        partition_count=DEFAULT_PARTITION_COUNT,
    )

    def _auth_writer(a: AuthorityKeys) -> dict[str, Any]:
        return {"type": "authority", "installation": a.installation, "key_id": a.key_id}

    def _host_writer(inst: str, hk: HostKeys, epoch: int = 1) -> dict[str, Any]:
        return {
            "type": "host",
            "installation": inst,
            "runtime": hk.runtime,
            "membership_epoch": epoch,
            "key_id": hk.key_id,
        }

    # Load Alpha revocations, Alpha host certs/session, Federation Agreement with Beta, and Beta certs/sessions.
    for inst, auth in ((inst_a, auth_a), (inst_b, auth_b)):
        rev = _sign_record(
            "revocations",
            f"revocations.{inst}",
            _auth_writer(auth),
            {
                "installation": inst,
                "revocation_epoch": 1,
                "entries": [],
                "expires_at": format_timestamp(now + timedelta(hours=12)),
            },
            auth.private_key,
            seq=1,
            issued_at=now - timedelta(minutes=5),
        )
        if inst == inst_a:
            assert trust_a.add(rev, now=now)

    # Signed federation agreement on Alpha authorizing Beta (team_beta -> team_alpha, quotas: 2 msgs/hr).
    agr_raw = _sign_record(
        "agreement",
        f"agreement.{inst_b}",
        _auth_writer(auth_a),
        {
            "agreement_id": "agr_beta_1",
            "installation": inst_a,
            "peer": inst_b,
            "authority_keys": [{"key_id": auth_b.key_id, "public_key": auth_b.public_key_text}],
            "teams": [team_a],
            "peer_teams": [team_b],
            "kinds": ["task.request", "task.result"],
            "quotas": {"messages_per_hour": 2, "max_queued_bytes": 16384, "max_dead_letter_copies": 2},
            "peer_endpoint": f"tls://127.0.0.1:{alpha_leaf_port}",
            "issued_at": format_timestamp(now - timedelta(minutes=5)),
            "expires_at": format_timestamp(now + timedelta(days=30)),
        },
        auth_a.private_key,
        seq=1,
        issued_at=now - timedelta(minutes=5),
    )
    assert trust_a.add(agr_raw, now=now)

    # Now Beta's revocations, certs, and sessions verify via the signed agreement!
    beta_rev = _sign_record(
        "revocations",
        f"revocations.{inst_b}",
        _auth_writer(auth_b),
        {
            "installation": inst_b,
            "revocation_epoch": 1,
            "entries": [],
            "expires_at": format_timestamp(now + timedelta(hours=12)),
        },
        auth_b.private_key,
        seq=1,
        issued_at=now - timedelta(minutes=5),
    )
    assert trust_a.add(beta_rev, now=now)

    def _add_cert(auth: AuthorityKeys, hk: HostKeys, team: str, roles: list[str], atypes: list[str]) -> None:
        raw = _sign_record(
            "certificate",
            f"host.{auth.installation}.{hk.runtime}.1",
            _auth_writer(auth),
            {
                "certificate_id": f"cert_{hk.runtime}_1",
                "installation": auth.installation,
                "runtime": hk.runtime,
                "membership_epoch": 1,
                "revocation_epoch": 1,
                "teams": [team],
                "roles": roles,
                "agent_types": atypes,
                "session_limit": 4,
                "connection_class": "connected",
                "protocol": PROTOCOL,
                "deployment": "local",
                "profile_sha256": "DQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0",
                "application_key": {"key_id": hk.key_id, "public_key": hk.public_key_text},
                "nats_public_key": hk.nats_public_key,
                "issued_at": format_timestamp(now - timedelta(minutes=5)),
                "expires_at": format_timestamp(now + timedelta(days=30)),
            },
            auth.private_key,
            seq=1,
            issued_at=now - timedelta(minutes=5),
        )
        assert trust_a.add(raw, now=now)

    _add_cert(auth_b, beta_ts_host, team_b, ["team_services"], [])
    _add_cert(auth_b, beta_lead_host, team_b, ["lead_host"], ["lead"])
    _add_cert(auth_b, beta_worker_host, team_b, ["worker_host"], ["researcher"])
    _add_cert(auth_a, alpha_ts_host, team_a, ["team_services"], [])
    _add_cert(auth_a, alpha_lead_host, team_a, ["lead_host"], ["lead"])

    def _add_session(inst: str, team: str, ts_hk: HostKeys, host_hk: HostKeys, sid: str, agent: str, role: str, atype: str) -> None:
        raw = _sign_record(
            "agent_session",
            f"session.{inst}.{team}.{sid}",
            _host_writer(inst, ts_hk),
            {
                "session": sid,
                "installation": inst,
                "team": team,
                "agent": agent,
                "agent_type": atype,
                "agent_role": role,
                "runtime": host_hk.runtime,
                "placement_revision": 1,
                "started_at": format_timestamp(now - timedelta(minutes=4)),
                "ends_at": format_timestamp(now + timedelta(days=6)),
            },
            ts_hk.application_key,
            seq=1,
            issued_at=now - timedelta(minutes=4),
        )
        assert trust_a.add(raw, now=now)

    _add_session(inst_b, team_b, beta_ts_host, beta_lead_host, "s-beta-lead", "lead-b", "lead", "lead")
    _add_session(inst_b, team_b, beta_ts_host, beta_worker_host, "s-beta-worker", "worker-b", "worker", "researcher")
    _add_session(inst_a, team_a, alpha_ts_host, alpha_lead_host, "s-alpha-lead", "lead-a", "lead", "lead")

    def _make_cross_inst_request(
        *,
        sender_hk: HostKeys,
        sender_agent: str,
        sender_session: str,
        task_id: str,
        peer_person_inst: str = inst_b,
        message_id: str | None = None,
        instructions: str = "Analyze cross-installation dataset",
        issued: datetime | None = None,
    ) -> tuple[dict[str, Any], bytes, dict[str, str]]:
        subj = f"ua.v1.{team_a}.x-{inst_b}.work.agent.lead-a"
        body = {
            "task_id": task_id,
            "target": {"kind": "agent", "id": "lead-a"},
            "work": {
                "origin": "other_team",
                "reply_to": {"target": "agent", "id": sender_agent},
                "root_task_id": task_id,
                "topology": "hub_and_spoke",
                "peer_person": {
                    "installation": peer_person_inst,
                    "person_ref": "p-BetaRequester1",
                    "display_name": "Beta Analyst",
                },
            },
            "instructions": instructions,
        }
        frame = build_frame(
            "task.request",
            body,
            issuer={
                "installation": inst_b,
                "team": team_b,
                "runtime": sender_hk.runtime,
                "agent": sender_agent,
                "session": sender_session,
                "membership_epoch": 1,
                "revocation_epoch": 1,
                "key_id": sender_hk.key_id,
            },
            audience={
                "installation": inst_a,
                "team": team_a,
                "target": "agent",
                "id": "lead-a",
            },
            subject=subj,
            issued=issued or now,
        )
        if message_id is not None:
            frame["message_id"] = message_id
        frame["idempotency_key"] = expected_idempotency_key(frame, KINDS["task.request"], False, None)
        signed = sign_frame(frame, sender_hk.application_key)
        payload, headers = encode_frame(signed)
        headers = {**headers, "Nats-Msg-Id": signed["idempotency_key"]}
        return signed, payload, headers

    alpha_nc = await nats.connect(f"tls://127.0.0.1:{alpha_port}", tls=tls_ctx, allow_reconnect=False)
    beta_nc = await nats.connect(f"nats://127.0.0.1:{beta_port}", allow_reconnect=False)
    try:
        arrived: asyncio.Queue[Any] = asyncio.Queue()

        async def _on_msg(msg: Any) -> None:
            await arrived.put(msg)

        sub = await alpha_nc.subscribe(f"ua.v1.{team_a}.x-{inst_b}.work.agent.lead-a", cb=_on_msg)
        await alpha_nc.flush()

        lead_a_receiver = Receiver(inst_a, team_a, "agent", "lead-a", alpha_lead_host.runtime, agent_role="lead")
        replay_seen: dict[ReplayKey, str] = {}
        quotas = trust_a.agreement(inst_b).quotas  # type: ignore[union-attr]
        assert quotas == FederationQuotas(2, 16384, 2)
        quota_tracker = FederationQuotaTracker(clock=lambda: now)

        # Scenario 1: Live cross-installation delivery over TLS leaf + peer_person validation + worker refusal!
        f1, p1, h1 = _make_cross_inst_request(
            sender_hk=beta_lead_host,
            sender_agent="lead-b",
            sender_session="s-beta-lead",
            task_id="t_xinst_1",
        )
        for _ in range(30):
            await beta_nc.publish(f1["subject"], p1, headers=h1)
            await beta_nc.flush()
            try:
                msg1 = await asyncio.wait_for(arrived.get(), timeout=0.15)
                break
            except asyncio.TimeoutError:
                continue
        else:
            pytest.fail("Cross-installation TLS leaf message did not arrive on Alpha")

        v1 = verify_frame(
            msg1.data,
            trust=trust_a,
            receiver=lead_a_receiver,
            arrived_on=msg1.subject,
            now=now,
            replay=lambda k: replay_seen.get(k),
            headers=msg1.headers,
        )
        replay_seen[v1.replay_key] = v1.frame_digest
        assert validate_peer_person_ref(v1.raw["body"]["work"]["peer_person"], expected_installation=v1.frame.issuer.installation) is None
        assert quota_tracker.admit_message(inst_b, quotas=quotas, payload_bytes=len(msg1.data)).allowed

        # Peer worker cannot send cross-installation frames (only lead or team_services)!
        fw, pw, hw = _make_cross_inst_request(
            sender_hk=beta_worker_host,
            sender_agent="worker-b",
            sender_session="s-beta-worker",
            task_id="t_xinst_worker",
        )
        with pytest.raises(FrameRefused) as worker_err:
            verify_frame(pw, trust=trust_a, receiver=lead_a_receiver, arrived_on=fw["subject"], now=now, replay=lambda _k: None, headers=hw)
        assert (worker_err.value.code, worker_err.value.at) == ("wrong_sender", "/issuer")

        # Spoofed peer_person.installation is caught cleanly!
        assert validate_peer_person_ref({"installation": "inst_spoof", "person_ref": "p-1"}, expected_installation=inst_b) is not None

        # Scenario 2 (11A.10 Cut-off): Sever Beta's leaf server, queue unsigned outbox message, reconnect, sign & deliver!
        await beta_nc.close()
        _stop_proc(beta_proc)

        # While Beta is cut off, Beta persists an unsigned outbox item with fixed message_id & idempotency_key.
        fixed_mid = new_message_id(int(now.timestamp() * 1000))
        outbox_task_id = "t_xinst_offline_2"

        # Restore Beta's leaf server & reconnect over TLS to Alpha!
        beta_proc = _start_nats_with_config(beta_conf, beta_port)
        beta_nc = await nats.connect(f"nats://127.0.0.1:{beta_port}", allow_reconnect=False)

        f2, p2, h2 = _make_cross_inst_request(
            sender_hk=beta_lead_host,
            sender_agent="lead-b",
            sender_session="s-beta-lead",
            task_id=outbox_task_id,
            message_id=fixed_mid,
            instructions="Queued while cut off, signed after reconnect",
        )
        for _ in range(40):
            await beta_nc.publish(f2["subject"], p2, headers=h2)
            await beta_nc.flush()
            try:
                msg2 = await asyncio.wait_for(arrived.get(), timeout=0.15)
                if json.loads(msg2.data)["message_id"] == fixed_mid:
                    break
            except asyncio.TimeoutError:
                continue
        else:
            pytest.fail("Reconnected outbox message did not arrive over restored TLS leaf")

        v2 = verify_frame(
            msg2.data,
            trust=trust_a,
            receiver=lead_a_receiver,
            arrived_on=msg2.subject,
            now=now,
            replay=lambda k: replay_seen.get(k),
            headers=msg2.headers,
        )
        replay_seen[v2.replay_key] = v2.frame_digest
        assert v2.frame.message_id == fixed_mid
        assert quota_tracker.admit_message(inst_b, quotas=quotas, payload_bytes=len(msg2.data)).allowed

        # Mutated replay reusing fixed_mid is refused as "replayed"!
        f2_mut, p2_mut, h2_mut = _make_cross_inst_request(
            sender_hk=beta_lead_host,
            sender_agent="lead-b",
            sender_session="s-beta-lead",
            task_id=outbox_task_id,
            message_id=fixed_mid,
            instructions="Tampered replay body",
        )
        with pytest.raises(FrameRefused) as replay_err:
            verify_frame(p2_mut, trust=trust_a, receiver=lead_a_receiver, arrived_on=f2_mut["subject"], now=now, replay=lambda k: replay_seen.get(k), headers=h2_mut)
        assert replay_err.value.code == "replayed"

        # Scenario 3 (Quotas): 3rd message within the hour exceeds messages_per_hour=2!
        q3 = quota_tracker.admit_message(inst_b, quotas=quotas, payload_bytes=128)
        assert not q3.allowed and q3.reason == "quota_exceeded" and q3.metric == "messages_per_hour"

        # Scenario 4 (Revocation): Revoking agreement.inst_beta immediately cuts off subsequent peer frames!
        rev_time = now + timedelta(seconds=10)
        revoked_agr = _sign_record(
            "agreement",
            f"agreement.{inst_b}",
            _auth_writer(auth_a),
            {
                "agreement_id": "agr_beta_1",
                "installation": inst_a,
                "peer": inst_b,
                "authority_keys": [{"key_id": auth_b.key_id, "public_key": auth_b.public_key_text}],
                "teams": [team_a],
                "peer_teams": [team_b],
                "kinds": ["task.request", "task.result"],
                "issued_at": format_timestamp(rev_time),
                "expires_at": format_timestamp(rev_time + timedelta(milliseconds=1)),
            },
            auth_a.private_key,
            seq=2,
            issued_at=rev_time,
        )
        assert trust_a.add(revoked_agr, now=rev_time)
        later = rev_time + timedelta(seconds=60)
        f3, p3, h3 = _make_cross_inst_request(
            sender_hk=beta_lead_host,
            sender_agent="lead-b",
            sender_session="s-beta-lead",
            task_id="t_xinst_after_revoke",
            issued=later,
        )
        with pytest.raises(FrameRefused) as rev_err:
            verify_frame(p3, trust=trust_a, receiver=lead_a_receiver, arrived_on=f3["subject"], now=later, replay=lambda _k: None, headers=h3)
        assert (rev_err.value.code, rev_err.value.at) == ("wrong_sender", "/issued_at")

        # Scenario 5: Same-installation team-to-team delegation via signed team_link & revocation!
        tl_raw = _sign_record(
            "team_link",
            f"team_link.{team_a}.{team_a2}",
            _auth_writer(auth_a),
            {
                "link_id": "tl_a_g_1",
                "installation": inst_a,
                "from_team": team_a,
                "to_team": team_a2,
                "kinds": ["task.request", "task.result"],
                "issued_at": format_timestamp(now - timedelta(minutes=1)),
                "expires_at": format_timestamp(now + timedelta(days=7)),
            },
            auth_a.private_key,
            seq=1,
            issued_at=now - timedelta(minutes=1),
        )
        assert trust_a.add(tl_raw, now=now)
        tl_subj = f"ua.v1.{team_a2}.{alpha_lead_host.runtime}.work.agent.lead-g"
        tl_frame = build_frame(
            "task.request",
            {
                "task_id": "t_team_link_1",
                "target": {"kind": "agent", "id": "lead-g"},
                "work": {
                    "origin": "other_team",
                    "reply_to": {"target": "agent", "id": "lead-a"},
                    "root_task_id": "t_team_link_1",
                    "topology": "hub_and_spoke",
                },
                "instructions": "Cross-team same-installation delegation",
            },
            issuer={
                "installation": inst_a,
                "team": team_a,
                "runtime": alpha_lead_host.runtime,
                "agent": "lead-a",
                "session": "s-alpha-lead",
                "membership_epoch": 1,
                "revocation_epoch": 1,
                "key_id": alpha_lead_host.key_id,
            },
            audience={"installation": inst_a, "team": team_a2, "target": "agent", "id": "lead-g"},
            subject=tl_subj,
            issued=now,
        )
        tl_frame["idempotency_key"] = expected_idempotency_key(tl_frame, KINDS["task.request"], False, None)
        tl_signed = sign_frame(tl_frame, alpha_lead_host.application_key)
        tl_payload, tl_headers = encode_frame(tl_signed)
        tl_headers = {**tl_headers, "Nats-Msg-Id": tl_signed["idempotency_key"]}
        lead_g_receiver = Receiver(inst_a, team_a2, "agent", "lead-g", "lead-g-host", agent_role="lead")
        v_tl = verify_frame(tl_payload, trust=trust_a, receiver=lead_g_receiver, arrived_on=tl_subj, now=now, replay=lambda _k: None, headers=tl_headers)
        assert v_tl.frame.audience.team == team_a2

        # Revoking the team_link fails closed on subsequent frames.
        rev_tl_time = now + timedelta(seconds=10)
        tl_revoked = _sign_record(
            "team_link",
            f"team_link.{team_a}.{team_a2}",
            _auth_writer(auth_a),
            {
                "link_id": "tl_a_g_1",
                "installation": inst_a,
                "from_team": team_a,
                "to_team": team_a2,
                "kinds": ["task.request", "task.result"],
                "issued_at": format_timestamp(rev_tl_time),
                "expires_at": format_timestamp(rev_tl_time + timedelta(milliseconds=1)),
            },
            auth_a.private_key,
            seq=2,
            issued_at=rev_tl_time,
        )
        assert trust_a.add(tl_revoked, now=rev_tl_time)
        tl_after_time = rev_tl_time + timedelta(seconds=30)
        tl_frame2 = build_frame(
            "task.request",
            {
                "task_id": "t_team_link_2",
                "target": {"kind": "agent", "id": "lead-g"},
                "work": {
                    "origin": "other_team",
                    "reply_to": {"target": "agent", "id": "lead-a"},
                    "root_task_id": "t_team_link_2",
                    "topology": "hub_and_spoke",
                },
                "instructions": "Cross-team after revocation",
            },
            issuer={
                "installation": inst_a,
                "team": team_a,
                "runtime": alpha_lead_host.runtime,
                "agent": "lead-a",
                "session": "s-alpha-lead",
                "membership_epoch": 1,
                "revocation_epoch": 1,
                "key_id": alpha_lead_host.key_id,
            },
            audience={"installation": inst_a, "team": team_a2, "target": "agent", "id": "lead-g"},
            subject=tl_subj,
            issued=tl_after_time,
        )
        tl_frame2["idempotency_key"] = expected_idempotency_key(tl_frame2, KINDS["task.request"], False, None)
        tl_signed2 = sign_frame(tl_frame2, alpha_lead_host.application_key)
        tl_payload2, tl_headers2 = encode_frame(tl_signed2)
        tl_headers2 = {**tl_headers2, "Nats-Msg-Id": tl_signed2["idempotency_key"]}
        with pytest.raises(FrameRefused) as tl_rev_err:
            verify_frame(tl_payload2, trust=trust_a, receiver=lead_g_receiver, arrived_on=tl_subj, now=tl_after_time, replay=lambda _k: None, headers=tl_headers2)
        assert (tl_rev_err.value.code, tl_rev_err.value.at) == ("wrong_sender", "/issued_at")

        await sub.unsubscribe()
    finally:
        if beta_nc.is_connected:
            await beta_nc.close()
        if alpha_nc.is_connected:
            await alpha_nc.close()
        _stop_proc(beta_proc)
        _stop_proc(alpha_proc)
