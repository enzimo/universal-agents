"""Unit and storage tests for Step 7b Checkpoint 1:
- Minimal 1.0-pre contract updates (``task.stop`` copy_to work.team, ``custody.decide`` worker_host + optional authority)
- ``StreamWithdrawalService`` narrowed ``next_by_subj`` scanning & deletion (A1, C07)
- ``TeamCustodyService.handle_task_stop_copy`` (withdrawal + C01 claimed stop_requested + cancelled result)
- Prior-holder ``body.reassignment`` enforcement (A3) & C02 schedule-occurrence handback seeding
- ``CustodyOperations`` (``custody.decide``: windows, host/session liveness, override, target verification,
  expired authority omission, worker_host self-takeover, pool move, and CommandOnce idempotency) (A4, C04).
"""

from __future__ import annotations

import asyncio
import base64
import json
import secrets
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from access_control.people_directory import PeopleDirectory
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, sign_frame, verify_frame
from custom_messages.wire.kinds import KINDS, PROTOCOL
from custom_messages.wire.partitions import agent_partition
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import AuthorityKey, TrustStore, sign_state
from custom_transport.protocol1.authority_tokens import command_token, root_task_token
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
from custom_transport.protocol1.identity import HostIdentity, HostKeys
from custom_transport.protocol1.live import build_frame
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from storage.team_custody_repository import (
    EDGE_TERMINAL_VIEW_TTL_SECONDS,
    SCHEDULE_OCCURRENCE_REQUESTER,
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_HANDED_BACK,
    STATE_QUEUED,
    STATE_WITHDRAWN,
    TeamCustodyRepository,
)
from team_services.custody import CLOCK_SKEW_SECONDS, TeamCustodyService, forwarded_stop_id
from team_services.custody_operations import CustodyOperations
from team_services.sessions import AGENT_SESSION, PLACEMENT, placement_key, session_key
from team_services.stream_withdrawal import StreamWithdrawalService, targets_for_withdrawal
from team_services.team_view import TeamViewTaskWriter, team_view_task_key
from team_services.work_inbox import TeamWorkInbox
from tests.message_contract_support import NOW as FIXTURE_NOW
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM, _FakeClock
from tests.test_step7a_gateway_team_view import _WatchableJetStream, _WatchableStateRecords

NOW = FIXTURE_NOW
PARTITIONS = 16
DEFINITION_SHA = "a" * 43


class _FakeNatsResponse:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.data = json.dumps(dict(payload)).encode("utf-8")


class _FakeStreamNats:
    """In-memory NATS ``$JS.API.STREAM.MSG.GET`` / ``DELETE`` responder for StreamWithdrawalService tests."""

    def __init__(self) -> None:
        # stream -> list of (seq, subject, headers_dict, data_bytes)
        self.streams: dict[str, list[tuple[int, str, dict[str, str], bytes]]] = {}
        self.get_requests: list[tuple[str, dict[str, Any]]] = []
        self.delete_requests: list[tuple[str, int]] = []
        self.failing_streams: set[str] = set()

    def add_message(
        self,
        stream: str,
        *,
        seq: int,
        subject: str,
        frame: Mapping[str, Any],
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        raw = json.dumps(dict(frame), separators=(",", ":")).encode("utf-8")
        hdrs = dict(headers) if headers is not None else {"UA-Kind": str(frame.get("kind", ""))}
        self.streams.setdefault(stream, []).append((seq, subject, hdrs, raw))
        self.streams[stream].sort(key=lambda item: item[0])

    @staticmethod
    def _subject_matches(subject: str, pattern: str) -> bool:
        s_toks = subject.split(".")
        p_toks = pattern.split(".")
        for i, p_tok in enumerate(p_toks):
            if p_tok == ">":
                return True
            if i >= len(s_toks):
                return False
            if p_tok != "*" and p_tok != s_toks[i]:
                return False
        return len(s_toks) == len(p_toks)

    @staticmethod
    def _encode_headers(headers: Mapping[str, str]) -> str:
        lines = ["NATS/1.0"] + [f"{k}: {v}" for k, v in headers.items()] + ["", ""]
        return base64.b64encode("\r\n".join(lines).encode("utf-8")).decode("ascii")

    async def request(self, subject: str, payload: bytes, *, timeout: float = 5.0) -> _FakeNatsResponse:
        _ = timeout
        req = json.loads(payload.decode("utf-8"))
        if subject.startswith("$JS.API.STREAM.MSG.GET."):
            stream = subject.removeprefix("$JS.API.STREAM.MSG.GET.")
            self.get_requests.append((stream, req))
            if stream in self.failing_streams:
                raise RuntimeError(f"simulated error on {stream}")
            if stream not in self.streams:
                return _FakeNatsResponse({"error": {"code": 404, "err_code": 10059}})
            min_seq = int(req.get("seq", 1))
            filt = req.get("next_by_subj")
            for seq, msg_subj, hdrs, raw in self.streams[stream]:
                if seq < min_seq:
                    continue
                if filt and not self._subject_matches(msg_subj, str(filt)):
                    continue
                return _FakeNatsResponse(
                    {
                        "message": {
                            "seq": seq,
                            "subject": msg_subj,
                            "data": base64.b64encode(raw).decode("ascii"),
                            "hdrs": self._encode_headers(hdrs),
                            "time": format_timestamp(NOW),
                        }
                    }
                )
            return _FakeNatsResponse({"error": {"code": 404, "err_code": 10037}})

        if subject.startswith("$JS.API.STREAM.MSG.DELETE."):
            stream = subject.removeprefix("$JS.API.STREAM.MSG.DELETE.")
            seq = int(req["seq"])
            self.delete_requests.append((stream, seq))
            entries = self.streams.get(stream)
            if entries is None:
                return _FakeNatsResponse({"error": {"code": 404, "err_code": 10059}})
            before = len(entries)
            self.streams[stream] = [item for item in entries if item[0] != seq]
            if len(self.streams[stream]) == before:
                return _FakeNatsResponse({"error": {"code": 404, "err_code": 10037}})
            return _FakeNatsResponse({"success": True})

        raise AssertionError(f"Unexpected NATS subject: {subject}")


def _make_session_doc(
    ts_id: HostIdentity,
    *,
    sess_id: str,
    agent_id: str,
    agent_type: str,
    agent_role: str,
    runtime: str,
    placement_revision: int,
    started_at: datetime,
    ends_at: datetime,
    issued_at: datetime,
    sequence: int = 1,
) -> dict[str, Any]:
    return sign_state(
        {
            "record": AGENT_SESSION,
            "protocol": PROTOCOL,
            "key": session_key(INSTALLATION, TEAM, sess_id),
            "writer": {
                "type": "host",
                "installation": INSTALLATION,
                "runtime": ts_id.runtime,
                "membership_epoch": ts_id.certificate.membership_epoch,
                "key_id": ts_id.keys.key_id,
            },
            "sequence": sequence,
            "issued_at": format_timestamp(issued_at),
            "body": {
                "installation": INSTALLATION,
                "team": TEAM,
                "session": sess_id,
                "agent": agent_id,
                "agent_type": agent_type,
                "agent_role": agent_role,
                "runtime": runtime,
                "placement_revision": placement_revision,
                "started_at": format_timestamp(started_at),
                "ends_at": format_timestamp(ends_at),
            },
        },
        ts_id.keys.application_key,
    )


def _make_full_trust_env(tmp_path: Path, clock: _FakeClock) -> dict[str, Any]:
    """Build a complete self-contained TrustStore + identities + StateRecords + People + Custody stack."""

    auth_priv = Ed25519PrivateKey.generate()
    auth_pub = auth_priv.public_key()
    store = TrustStore(
        INSTALLATION,
        [AuthorityKey(INSTALLATION, "auth-key-1", auth_pub)],
        partition_count=PARTITIONS,
    )

    def _issue_host(
        runtime: str,
        *,
        roles: list[str],
        agent_types: list[str],
        connection_class: str = "connected",
        epoch: int = 1,
        issued_at: Optional[datetime] = None,
        expires_at: Optional[datetime] = None,
        replaces: Optional[str] = None,
        add_to_store: bool = True,
    ) -> tuple[HostIdentity, dict[str, Any]]:
        priv = Ed25519PrivateKey.generate()
        keys = HostKeys(
            runtime=runtime,
            key_id=f"{runtime}-k{epoch}",
            application_key=priv,
            nats_seed=secrets.token_bytes(32),
        )
        issued = issued_at or (clock.now - timedelta(hours=1))
        expires = expires_at or (clock.now + timedelta(days=30))
        key = f"host.{INSTALLATION}.{runtime}.{epoch}"
        body: dict[str, Any] = {
            "certificate_id": f"cert.{runtime}.{epoch}",
            "installation": INSTALLATION,
            "runtime": runtime,
            "membership_epoch": epoch,
            "revocation_epoch": 1,
            "teams": [TEAM],
            "roles": list(roles),
            "agent_types": list(agent_types),
            "session_limit": 8,
            "connection_class": connection_class,
            "protocol": PROTOCOL,
            "deployment": "local",
            "application_key": {"key_id": keys.key_id, "public_key": keys.public_key_text},
            "nats_public_key": keys.nats_public_key,
            "profile_sha256": DEFINITION_SHA,
            "issued_at": format_timestamp(issued),
            "expires_at": format_timestamp(expires),
        }
        if replaces is not None:
            body["replaces"] = replaces
        doc = sign_state(
            {
                "record": "certificate",
                "protocol": PROTOCOL,
                "key": key,
                "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "auth-key-1"},
                "sequence": epoch,
                "issued_at": format_timestamp(issued),
                "expires_at": format_timestamp(expires),
                "body": body,
            },
            auth_priv,
        )
        raw_doc = json.dumps(doc).encode("utf-8")
        if add_to_store:
            store.add(raw_doc, now=clock.now)
            cert = store.host_certificate(INSTALLATION, runtime, epoch)
        else:
            tmp_store = TrustStore(
                INSTALLATION,
                [AuthorityKey(INSTALLATION, "auth-key-1", auth_pub)],
                partition_count=PARTITIONS,
            )
            tmp_store.add(raw_doc, now=clock.now)
            cert = tmp_store.host_certificate(INSTALLATION, runtime, epoch)
        assert cert is not None
        ident = HostIdentity(keys, cert)
        return ident, doc

    rev_doc = sign_state(
        {
            "record": "revocations",
            "protocol": PROTOCOL,
            "key": f"revocations.{INSTALLATION}",
            "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "auth-key-1"},
            "sequence": 1,
            "issued_at": format_timestamp(clock.now - timedelta(minutes=5)),
            "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
            "body": {
                "installation": INSTALLATION,
                "revocation_epoch": 1,
                "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
                "entries": [],
            },
        },
        auth_priv,
    )
    store.add(json.dumps(rev_doc).encode("utf-8"), now=clock.now)

    ts_id, ts_cert_doc = _issue_host("team-services-1", roles=["team_services", "scheduler"], agent_types=[])
    gw_id, gw_cert_doc = _issue_host("gateway-1", roles=["gateway"], agent_types=[])
    lead_id, lead_cert_doc = _issue_host("lead-host-1", roles=["lead_host"], agent_types=["TeamArchitect", "Researcher"])
    w1_id, w1_cert_doc = _issue_host("worker-host-1", roles=["worker_host"], agent_types=["Researcher"])
    w2_id, w2_cert_doc = _issue_host("worker-host-2", roles=["worker_host"], agent_types=["Researcher"])
    w_int_id, w_int_cert_doc = _issue_host(
        "worker-host-int",
        roles=["worker_host"],
        agent_types=["Researcher"],
        connection_class="intermittent",
    )

    persistent = PersistentTrustStore(store, tmp_path / "trust.json")
    js = _WatchableJetStream()

    async def _seed_kv_certs() -> None:
        bucket = await js.key_value("UA1_CERTS")
        await bucket.put(rev_doc["key"], json.dumps(rev_doc).encode("utf-8"))
        for _ident, doc in (
            (ts_id, ts_cert_doc),
            (gw_id, gw_cert_doc),
            (lead_id, lead_cert_doc),
            (w1_id, w1_cert_doc),
            (w2_id, w2_cert_doc),
            (w_int_id, w_int_cert_doc),
        ):
            await bucket.put(doc["key"], json.dumps(doc).encode("utf-8"))

    asyncio.run(_seed_kv_certs())

    records = _WatchableStateRecords(js, lambda: ts_id, persistent)
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "custody.db")))
    access_repo = AccessRepository(storage)
    alice_ref = "p-alice7b000000000000001"
    bob_ref = "p-bob7b00000000000000002"
    admin_ref = "p-admin7b000000000000003"
    for pid, pref, roles in (
        ("usr_alice", alice_ref, ()),
        ("usr_bob", bob_ref, ()),
        ("usr_admin", admin_ref, ("admin",)),
    ):
        access_repo.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=pid,
                person_ref=pref,
                standing=PersonStanding.ACTIVE,
                roles=roles,
                changed_at_utc=clock.now,
            )
        )
    people = PeopleDirectory(access_repo, TEAM)
    custody_repo = TeamCustodyRepository(storage)
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team~{TEAM}")
    schedule_store = ScheduleStore(storage_settings=storage, default_cron_timezone="UTC")
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: ts_id,
        clock=lambda: clock.now,
    )
    fake_nc = _FakeStreamNats()
    withdrawal = StreamWithdrawalService(
        team_id=TEAM,
        nc_fn=lambda: fake_nc,
        partition_count_fn=lambda: PARTITIONS,
    )
    team_view = TeamViewTaskWriter(
        team_id=TEAM,
        records_fn=lambda: records,
        repository=custody_repo,
        clock=lambda: clock.now,
    )
    custody_svc = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=team_view,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        people=people,
        stream_withdrawal=withdrawal,
        schedule_store=schedule_store,
        clock=lambda: clock.now,
    )
    custody_ops = CustodyOperations(
        team_id=TEAM,
        custody_service=custody_svc,
        people=people,
        records_fn=lambda: records,
        trust_fn=lambda: persistent,
        clock=lambda: clock.now,
    )
    work_inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: None,
        conversations=None,  # type: ignore[arg-type]
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        custody=custody_svc,
        outbox=outbox,
        clock=lambda: clock.now,
    )

    async def place_and_open_session(
        agent_id: str,
        *,
        host_identity: Any,
        agent_type: str = "Researcher",
        agent_role: str = "worker",
        sess_id: str,
        ends_at: Optional[datetime] = None,
    ) -> dict[str, Any]:
        placed_at = clock.now
        p_key = placement_key(TEAM, agent_id)
        p_body = {
            "team": TEAM,
            "agent": agent_id,
            "agent_type": agent_type,
            "host": host_identity.runtime,
            "host_epoch": host_identity.certificate.membership_epoch,
            "definition_sha256": DEFINITION_SHA,
            "placed_at": format_timestamp(placed_at),
            "reason": "initial",
        }
        p_doc = records.signed(PLACEMENT, p_key, p_body, sequence=1, issued_at=placed_at)
        rev = await records.put(PLACEMENT, p_key, p_doc)
        s_doc = _make_session_doc(
            ts_id,
            sess_id=sess_id,
            agent_id=agent_id,
            agent_type=agent_type,
            agent_role=agent_role,
            runtime=host_identity.runtime,
            placement_revision=rev,
            started_at=placed_at,
            ends_at=ends_at or (clock.now + timedelta(days=7)),
            issued_at=placed_at,
            sequence=1,
        )
        s_bytes = json.dumps(s_doc).encode("utf-8")
        await (await js.key_value("UA1_CERTS")).put(session_key(INSTALLATION, TEAM, sess_id), s_bytes)
        persistent.add(s_bytes, now=clock.now)
        return s_doc

    async def write_host_record(host_identity: Any, *, issued_at: datetime) -> None:
        h_records = _WatchableStateRecords(js, lambda: host_identity, persistent)
        cert = host_identity.certificate
        held = store.held_record(
            "certificate",
            f"host.{INSTALLATION}.{host_identity.runtime}.{cert.membership_epoch}",
        )
        assert held is not None
        body = {
            "runtime": host_identity.runtime,
            "certificate": {
                "certificate_id": cert.certificate_id,
                "membership_epoch": cert.membership_epoch,
                "sha256": held[1],
            },
            "session_limit": cert.session_limit,
            "sessions_active": 1,
            "protocol": PROTOCOL,
            "contract_sha256": store.contract_sha256,
            "state": "accepting",
            "health": "healthy",
            "components": [],
            "placement_labels": [],
            "outbox_depth": 0,
            "revocation_epoch_seen": cert.revocation_epoch,
            "started_at": format_timestamp(NOW),
            "heartbeat_at": format_timestamp(issued_at),
        }
        doc = h_records.signed(
            "host",
            host_identity.runtime,
            body,
            sequence=int(issued_at.timestamp() * 1000),
            issued_at=issued_at,
            expires_at=issued_at + timedelta(seconds=30),
        )
        await h_records.put("host", host_identity.runtime, doc)

    def revoke_host(host_identity: Any) -> None:
        rev2 = sign_state(
            {
                "record": "revocations",
                "protocol": PROTOCOL,
                "key": f"revocations.{INSTALLATION}",
                "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "auth-key-1"},
                "sequence": int(clock.now.timestamp() * 1000) + 100,
                "issued_at": format_timestamp(clock.now),
                "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
                "body": {
                    "installation": INSTALLATION,
                    "revocation_epoch": 2,
                    "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
                    "entries": [
                        {
                            "certificate_id": host_identity.certificate.certificate_id,
                            "runtime": host_identity.runtime,
                            "key_id": host_identity.keys.key_id,
                            "membership_epoch": host_identity.certificate.membership_epoch,
                            "revoked_at": format_timestamp(clock.now),
                            "key_expires_at": format_timestamp(host_identity.certificate.expires_at),
                            "reason": "decommissioned",
                        }
                    ],
                },
            },
            auth_priv,
        )
        persistent.add(json.dumps(rev2).encode("utf-8"), now=clock.now)

    def _issuer_dict(
        sender_identity: Any,
        *,
        agent: Optional[str] = None,
        session: Optional[str] = None,
    ) -> dict[str, Any]:
        issuer = sender_identity.issuer(TEAM)
        if agent is not None:
            issuer["agent"] = agent
        if session is not None:
            issuer["session"] = session
        return issuer

    def verify_to_team_work(
        sender_identity: Any,
        *,
        kind: str,
        body: Mapping[str, Any],
        agent: Optional[str] = None,
        session: Optional[str] = None,
        authority: Optional[Mapping[str, Any]] = None,
    ) -> DurableDelivery:
        subject = f"ua.v1.{TEAM}.{sender_identity.runtime}.work.team"
        audience = {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM}
        issuer = _issuer_dict(sender_identity, agent=agent, session=session)
        frame = sign_frame(
            build_frame(
                kind,
                body,
                audience,
                issuer=issuer,
                issued=clock.now,
                subject=subject,
                authority=authority,
            ),
            sender_identity.keys.application_key,
        )
        raw = json.dumps(frame, separators=(",", ":")).encode("utf-8")
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, ts_id.runtime)
        verified = verify_frame(
            raw,
            arrived_on=subject,
            receiver=receiver,
            trust=store,
            now=clock.now,
            replay=lambda _k: None,
            stored_at=clock.now,
        )
        admission = ReplayAdmission.from_verified(f"team~{TEAM}", verified, now=clock.now)
        return DurableDelivery(
            verified=verified,
            admission=admission,
            message=SimpleNamespace(is_acked=False),
            stored_at=clock.now,
            arrived_on=subject,
        )

    def verify_svc_team_frame(
        sender_identity: Any,
        *,
        kind: str,
        body: Mapping[str, Any],
        agent: Optional[str] = None,
        session: Optional[str] = None,
        authority: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        subject = f"ua.v1.{TEAM}.{sender_identity.runtime}.svc.team"
        audience = {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM}
        issuer = _issuer_dict(sender_identity, agent=agent, session=session)
        frame = sign_frame(
            build_frame(
                kind,
                body,
                audience,
                issuer=issuer,
                issued=clock.now,
                subject=subject,
                authority=authority,
            ),
            sender_identity.keys.application_key,
        )
        raw = json.dumps(frame, separators=(",", ":")).encode("utf-8")
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, ts_id.runtime)
        return verify_frame(
            raw,
            arrived_on=subject,
            receiver=receiver,
            trust=store,
            now=clock.now,
            replay=lambda _k: None,
        )

    return {
        "auth_priv": auth_priv,
        "auth_pub": auth_pub,
        "issue_host": _issue_host,
        "store": store,
        "persistent": persistent,
        "js": js,
        "records": records,
        "ts_id": ts_id,
        "gw_id": gw_id,
        "lead_id": lead_id,
        "w1_id": w1_id,
        "w2_id": w2_id,
        "w_int_id": w_int_id,
        "alice_ref": alice_ref,
        "bob_ref": bob_ref,
        "admin_ref": admin_ref,
        "people": people,
        "custody_repo": custody_repo,
        "outbox_repo": outbox_repo,
        "outbox": outbox,
        "fake_nc": fake_nc,
        "withdrawal": withdrawal,
        "team_view": team_view,
        "custody_svc": custody_svc,
        "custody_ops": custody_ops,
        "work_inbox": work_inbox,
        "schedule_store": schedule_store,
        "place_and_open_session": place_and_open_session,
        "write_host_record": write_host_record,
        "revoke_host": revoke_host,
        "verify_to_team_work": verify_to_team_work,
        "verify_svc_team_frame": verify_svc_team_frame,
    }


# ---------------------------------------------------------------------------
# 1. Minimal 1.0-pre contract updates
# ---------------------------------------------------------------------------


def test_contract_updates_task_stop_copy_and_custody_decide_worker_host(tmp_path: Path) -> None:
    """task.stop carries copy_to=[work.team]; custody.decide accepts worker_host & optional authority."""

    assert KINDS["task.stop"].copies == ("team_services",)
    assert KINDS["task.stop"].addresses["team_services"] == "work.team"
    assert KINDS["custody.decide"].senders == ("lead_host", "worker_host", "gateway")
    assert KINDS["custody.decide"].authority == "optional"

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _setup() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead-1"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1-1"
        )

    asyncio.run(_setup())

    # lead_host can send task.stop directly to work.team without authority.
    stop_delivery = env["verify_to_team_work"](
        env["lead_id"],
        kind="task.stop",
        body={"task_id": "t_1", "stop_id": "s_1", "reason": "cancelled", "cascade_to_subtasks": True},
        agent="lead_1",
        session="s-lead-1",
    )
    assert stop_delivery.verified.frame.kind == "task.stop"

    # worker_host can send custody.decide without authority.
    decide_frame = env["verify_svc_team_frame"](
        env["w1_id"],
        kind="custody.decide",
        body={
            "request_id": "dec_1",
            "task_id": "t_1",
            "seen_custody_token": 1,
            "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_1"}},
        },
        agent="worker_1",
        session="s-w1-1",
    )
    assert decide_frame.frame.kind == "custody.decide"

    # Non-gateway presenting a gateway command token on custody.decide is refused by verify_frame.
    cmd_tok = command_token(
        env["gw_id"],
        team=TEAM,
        command_id="dec_cmd_spoof",
        person_ref=env["alice_ref"],
        issued=clock.now,
    )
    with pytest.raises(FrameRefused) as exc:
        env["verify_svc_team_frame"](
            env["w1_id"],
            kind="custody.decide",
            body={
                "request_id": "dec_cmd_spoof",
                "task_id": "t_1",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_1"}},
            },
            agent="worker_1",
            session="s-w1-1",
            authority=cmd_tok,
        )
    assert exc.value.code == "bad_authority"


# ---------------------------------------------------------------------------
# 2. StreamWithdrawalService (A1, C07)
# ---------------------------------------------------------------------------


def test_stream_withdrawal_narrowed_filters_and_deduplicated_deletion() -> None:
    """C07: Narrow next_by_subj filters per target kind; delete all matching task.request seqs."""

    p_worker = agent_partition(TEAM, "worker_1", PARTITIONS)
    assert [(t.stream, t.filter_subject) for t in targets_for_withdrawal(
        TEAM, partition_count=PARTITIONS, target_kind="agent", target_id="worker_1"
    )] == [(f"UA1_PART_{TEAM}~{p_worker}", f"ua.v1.{TEAM}.*.work.agent.worker_1.{p_worker}")]

    assert [(t.stream, t.filter_subject) for t in targets_for_withdrawal(
        TEAM, partition_count=PARTITIONS, target_kind="pool", target_id="Researcher"
    )] == [(f"UA1_POOL_WORK_{TEAM}", f"ua.v1.{TEAM}.*.work.pool.Researcher")]

    assert [(t.stream, t.filter_subject) for t in targets_for_withdrawal(
        TEAM, partition_count=PARTITIONS, target_kind="edge", target_id="gw_edge"
    )] == [(f"UA1_EDGE_WORK_{TEAM}", f"ua.v1.{TEAM}.*.work.edge.gw_edge")]

    nc = _FakeStreamNats()
    pool_stream = f"UA1_POOL_WORK_{TEAM}"
    nc.add_message(
        pool_stream,
        seq=1,
        subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Researcher",
        frame={"kind": "task.request", "body": {"task_id": "task_other"}},
    )
    nc.add_message(
        pool_stream,
        seq=2,
        subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Researcher",
        frame={"kind": "task.request", "body": {"task_id": "task_target"}},
    )
    nc.add_message(
        pool_stream,
        seq=3,
        subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Coder",
        frame={"kind": "task.request", "body": {"task_id": "task_target"}},
    )
    nc.add_message(
        pool_stream,
        seq=4,
        subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Researcher",
        frame={"kind": "task.request", "body": {"task_id": "task_target"}},
    )

    svc = StreamWithdrawalService(team_id=TEAM, nc_fn=lambda: nc, partition_count_fn=lambda: PARTITIONS)
    res = asyncio.run(svc.withdraw_task("task_target", target_kind="pool", target_id="Researcher"))
    assert res.deleted_count == 2
    assert res.deleted_sequences == ((pool_stream, 2), (pool_stream, 4))
    assert res.scanned_count == 3  # seq 3 on pool.Coder was skipped by next_by_subj!
    assert [seq for seq, *_ in nc.streams[pool_stream]] == [1, 3]
    assert all(req["next_by_subj"] == f"ua.v1.{TEAM}.*.work.pool.Researcher" for _, req in nc.get_requests)


# ---------------------------------------------------------------------------
# 3. task.stop copy handling (A1, C01)
# ---------------------------------------------------------------------------


def test_task_stop_withdraws_queued_pool_task_and_rejects_late_claimant(tmp_path: Path) -> None:
    """Stopping a queued pool task transitions to STATE_WITHDRAWN, withdraws from stream, and answers late claim withdrawn."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        pool_stream = f"UA1_POOL_WORK_{TEAM}"
        env["fake_nc"].add_message(
            pool_stream,
            seq=10,
            subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Researcher",
            frame={"kind": "task.request", "body": {"task_id": "sub_q1"}},
        )
        auth = root_task_token(
            env["gw_id"], team=TEAM, root_task_id="root_1", request_id="req_1", person_ref=env["alice_ref"], issued=clock.now
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_q1",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_1",
                        "parent_task_id": "root_1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "research",
                },
                agent="lead_1",
                session="s-lead",
                authority=auth,
            )
        )
        assert await env["records"].read_report("team_view", team_view_task_key(TEAM, "sub_q1"), now=clock.now) is not None

        # Lead stops the unclaimed pool task.
        status = await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.stop",
                body={"task_id": "sub_q1", "stop_id": "stop_q1", "reason": "user cancelled", "cascade_to_subtasks": True},
                agent="lead_1",
                session="s-lead",
            )
        )
        assert status is ReplayStatus.NEW
        row = env["custody_repo"].get(TEAM, "sub_q1")
        assert row is not None and row.state == STATE_WITHDRAWN and row.authority_token_json is None
        assert env["fake_nc"].streams[pool_stream] == []
        assert await env["records"].read_report("team_view", team_view_task_key(TEAM, "sub_q1"), now=clock.now) is None

        # Late claimant that already pulled sub_q1 sends task.claimed -> gets custody.moved(reason='withdrawn').
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_late_1", "task_id": "sub_q1", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        published_frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        moved = [f for f in published_frames if f["kind"] == "custody.moved" and f["body"]["task_id"] == "sub_q1"]
        assert len(moved) == 1
        assert moved[0]["body"]["reason"] == "withdrawn"
        assert moved[0]["audience"]["id"] == "worker_1"

    asyncio.run(_run())


def test_c01_task_stop_on_claimed_task_keeps_holder_until_cancelled_result(tmp_path: Path) -> None:
    """C01: Stopping a claimed task sets stop_requested_at without clearing holder, forwards task.stop,
    refuses racing claims, and lets the holder's cancelled task.result transition cleanly to STATE_CANCELLED."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        auth = root_task_token(
            env["gw_id"], team=TEAM, root_task_id="root_c01", request_id="req_c01", person_ref=env["alice_ref"], issued=clock.now
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_c01",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_c01",
                        "parent_task_id": "root_c01",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
                },
                agent="lead_1",
                session="s-lead",
                authority=auth,
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c01", "task_id": "sub_c01", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        # Unauthorized non-lead worker cannot stop another task.
        await env["place_and_open_session"](
            "non_lead_on_lh", host_identity=env["lead_id"], agent_type="Researcher", agent_role="worker", sess_id="s-nl"
        )
        with pytest.raises(DeliveryRefused) as exc_unauth:
            await env["work_inbox"].handle_delivery(
                env["verify_to_team_work"](
                    env["lead_id"],
                    kind="task.stop",
                    body={"task_id": "sub_c01", "stop_id": "stop_bad", "cascade_to_subtasks": True},
                    agent="non_lead_on_lh",
                    session="s-nl",
                )
            )
        assert exc_unauth.value.reason == "not_holder"

        # Lead sends task.stop -> row stays STATE_CLAIMED with stop_requested_at set, task.stop forwarded to worker_1.
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.stop",
                body={"task_id": "sub_c01", "stop_id": "stop_c01", "reason": "stop now", "cascade_to_subtasks": True},
                agent="lead_1",
                session="s-lead",
            )
        )
        row_stopping = env["custody_repo"].get(TEAM, "sub_c01")
        assert row_stopping is not None
        assert row_stopping.state == STATE_CLAIMED
        assert row_stopping.stop_requested is True
        assert row_stopping.holder_agent_id == "worker_1"
        assert row_stopping.custody_token == 1

        published_frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        forwarded = [
            f
            for f in published_frames
            if f["kind"] == "task.stop" and f["audience"]["target"] == "agent" and f["audience"]["id"] == "worker_1"
        ]
        assert len(forwarded) == 1
        assert forwarded[0]["body"]["stop_id"] == forwarded_stop_id("stop_c01", "worker_1")

        # Racing claim while stop_requested is refused with custody.moved(reason='cancelled').
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w2_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c01_race", "task_id": "sub_c01", "recovered": False},
                agent="worker_2",
                session="s-w2",
            )
        )
        published_frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        moved_cancel = [
            f for f in published_frames if f["kind"] == "custody.moved" and f["audience"]["id"] == "worker_2"
        ]
        assert len(moved_cancel) == 1 and moved_cancel[0]["body"]["reason"] == "cancelled"

        # Holder sends cancelled task.result -> accepted cleanly, transitions to STATE_CANCELLED!
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.result",
                body={
                    "task_id": "sub_c01",
                    "sequence": 1,
                    "outcome": {"state": "cancelled", "custody_token": 1, "reason": "stopped"},
                },
                agent="worker_1",
                session="s-w1",
            )
        )
        row_done = env["custody_repo"].get(TEAM, "sub_c01")
        assert row_done is not None and row_done.state == STATE_CANCELLED and row_done.authority_token_json is None

        # A second idempotent cancelled task.result from the same holder with matching token is NOT dead-lettered!
        status_dup = await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.result",
                body={
                    "task_id": "sub_c01",
                    "sequence": 2,
                    "outcome": {"state": "cancelled", "custody_token": 1, "reason": "stopped"},
                },
                agent="worker_1",
                session="s-w1",
            )
        )
        assert status_dup is ReplayStatus.NEW

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Prior-holder reassignment rule (A3) & C02 schedule-occurrence handback
# ---------------------------------------------------------------------------


def test_c02_schedule_occurrence_handback_seeds_row_and_enforces_reassignment(tmp_path: Path) -> None:
    """C02 + A3: Locally-claimed scheduled run handback seeds STATE_HANDED_BACK and enforces body.reassignment."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )

        # Register schedule + locally-claimed worker occurrence (no task.request copy on work.team!).
        from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta

        sched = ScheduledMessage(
            schedule_id="sched_c02",
            team_id=TEAM,
            payload=Task(task_id="tpl", task_type=MessageMetaType.REQUEST, problem_statement="scheduled job"),
            payload_meta=MessageMeta(
                gateway_context=GatewayContext(canonical_user_id="usr_alice"),
                to_named_agent_type="Researcher",
            ),
            cron_expression="0 * * * *",
            to_routing_path=f"{TEAM}_Researcher",
            response_routing_key="gateway-1",
            source_id="src_c02",
            created_by_agent_id="lead_1",
        )
        env["schedule_store"].add(sched)
        occ = ScheduleOccurrenceV1(
            occurrence_id="occ_c02",
            schedule_id="sched_c02",
            due_at=format_timestamp(clock.now),
            task_id="task_sched_c02",
            team_id=TEAM,
            owner_canonical_user_id="usr_alice",
            named_agent_type="Researcher",
            execution_digest="digest_1",
            agent_id="worker_1",
            claim_token="ct_1",
            state="admitted",
            created_at_utc=clock.now,
            admitted_at_utc=clock.now,
        )
        with env["schedule_store"].worker_records._connect() as conn:
            conn.execute(
                """INSERT INTO schedule_occurrences
                   (occurrence_id, schedule_id, task_id, team_id, owner_id, agent_id,
                    state, due_at, admitted_at, finished_at, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    occ.occurrence_id,
                    occ.schedule_id,
                    occ.task_id,
                    occ.team_id,
                    occ.owner_canonical_user_id,
                    occ.agent_id,
                    occ.state,
                    format_timestamp(clock.now),
                    format_timestamp(clock.now),
                    None,
                    occ.model_dump_json(),
                ),
            )
            conn.commit()

        # Spoofed handback from worker_2 (not occurrence.agent_id) is refused as task_unknown.
        with pytest.raises(DeliveryRefused) as exc_spoof:
            await env["work_inbox"].handle_delivery(
                env["verify_to_team_work"](
                    env["w2_id"],
                    kind="task.handback",
                    body={
                        "handback_id": "hb_spoof",
                        "task_id": "task_sched_c02",
                        "disposition": "interrupted",
                        "custody_token": 1,
                        "launch_id": "launch-w2",
                        "reason": "lease_lost",
                        "actions": [],
                    },
                    agent="worker_2",
                    session="s-w2",
                )
            )
        assert exc_spoof.value.reason == "task_unknown"

        # Real worker_1 handback seeds STATE_HANDED_BACK row!
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.handback",
                body={
                    "handback_id": "hb_sched_1",
                    "task_id": "task_sched_c02",
                    "disposition": "interrupted",
                    "custody_token": 1,
                    "launch_id": "launch-w1",
                    "reason": "lease_lost",
                    "actions": [],
                },
                agent="worker_1",
                session="s-w1",
            )
        )
        seeded = env["custody_repo"].get(TEAM, "task_sched_c02")
        assert seeded is not None
        assert seeded.state == STATE_HANDED_BACK
        assert seeded.requester_id == SCHEDULE_OCCURRENCE_REQUESTER
        assert seeded.requester_target == "edge"
        assert seeded.origin == "schedule_run"
        assert seeded.prior_holder_agent_id == "worker_1"
        assert seeded.last_handback_id == "hb_sched_1"
        assert seeded.person_ref == env["alice_ref"]

        sched_auth = root_task_token(
            env["ts_id"],
            team=TEAM,
            root_task_id="task_sched_c02",
            request_id="schedule_run_c02",
            person_ref=env["alice_ref"],
            schedule_id="sched_c02",
            issued=clock.now,
        )

        # Redispatch with wrong prior_holder is refused.
        with pytest.raises(DeliveryRefused) as exc_bad_prior:
            await env["work_inbox"].handle_delivery(
                env["verify_to_team_work"](
                    env["lead_id"],
                    kind="task.request",
                    body={
                        "task_id": "task_sched_c02",
                        "target": {"kind": "pool", "id": "Researcher"},
                        "work": {
                            "origin": "schedule_run",
                            "root_task_id": "task_sched_c02",
                            "reply_to": {"target": "edge", "id": "gateway-1"},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": "redispatch",
                        "reassignment": {
                            "handback_id": "hb_sched_1",
                            "prior_holder": "worker_2",
                            "prior_disposition": "interrupted",
                            "interruption_count": 1,
                            "actions": [],
                        },
                    },
                    agent="lead_1",
                    session="s-lead",
                    authority=sched_auth,
                )
            )
        assert exc_bad_prior.value.reason == "not_holder"

        # Valid lead pool redispatch with matching body.reassignment transitions to STATE_QUEUED!
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "task_sched_c02",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "schedule_run",
                        "root_task_id": "task_sched_c02",
                        "reply_to": {"target": "edge", "id": "gateway-1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "redispatch",
                    "reassignment": {
                        "handback_id": "hb_sched_1",
                        "prior_holder": "worker_1",
                        "prior_disposition": "interrupted",
                        "interruption_count": 1,
                        "actions": [],
                    },
                },
                agent="lead_1",
                session="s-lead",
                authority=sched_auth,
            )
        )
        requeued = env["custody_repo"].get(TEAM, "task_sched_c02")
        assert requeued is not None and requeued.state == STATE_QUEUED and requeued.requester_id == "gateway-1"

        # Sending body.reassignment on a brand-new or non-handed_back task is refused.
        with pytest.raises(DeliveryRefused) as exc_brand_new:
            await env["work_inbox"].handle_delivery(
                env["verify_to_team_work"](
                    env["lead_id"],
                    kind="task.request",
                    body={
                        "task_id": "task_brand_new_reass",
                        "target": {"kind": "pool", "id": "Researcher"},
                        "work": {
                            "origin": "delegation",
                            "root_task_id": "root_new",
                            "parent_task_id": "root_new",
                            "reply_to": {"target": "agent", "id": "lead_1"},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": "invalid",
                        "reassignment": {
                            "prior_holder": "worker_1",
                            "prior_disposition": "not_started",
                            "interruption_count": 1,
                            "actions": [],
                        },
                    },
                    agent="lead_1",
                    session="s-lead",
                )
            )
        assert exc_brand_new.value.reason == "not_holder"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. custody.decide (A4, C04)
# ---------------------------------------------------------------------------


def test_custody_decide_windows_liveness_worker_takeover_and_c04_guards(tmp_path: Path) -> None:
    """A4 + C04: custody_window_open final storage, fresh request_id after window, expired authority
    omission, target placement/session/connection_class verification, session-end & revocation bypass,
    gateway override, pool move, and worker_host restrictions."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["place_and_open_session"](
            "worker_int", host_identity=env["w_int_id"], agent_type="Researcher", agent_role="worker", sess_id="s-wint"
        )
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)

        # Short-lived authority token (expires in 120s < 330s custody window!) to test C04 expired authority omission.
        short_auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="root_dec1",
            request_id="req_dec1",
            person_ref=env["alice_ref"],
            issued=clock.now,
            lifetime_seconds=120,
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_dec1",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_dec1",
                        "parent_task_id": "root_dec1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
                },
                agent="lead_1",
                session="s-lead",
                authority=short_auth,
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_dec1", "task_id": "sub_dec1", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        row1 = env["custody_repo"].get(TEAM, "sub_dec1")
        assert row1 is not None and row1.holder_session_id == "s-w1" and row1.custody_token == 1

        # (a) While worker_1's host_record window is open, worker_2 self-takeover gets custody_window_open.
        reply_open = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["w2_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_open_1",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                },
                agent="worker_2",
                session="s-w2",
            )
        )
        assert reply_open["outcome"] == "custody_window_open"
        expected_end = format_timestamp(NOW + timedelta(seconds=300 + CLOCK_SKEW_SECONDS))
        assert reply_open["window_ends_at"] == expected_end

        # (b) worker_2 trying to reassign to someone else or to a pool is refused not_allowed.
        reply_other_target = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["w2_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_w2_other",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "pool", "pool": "Researcher"}},
                },
                agent="worker_2",
                session="s-w2",
            )
        )
        assert reply_other_target["outcome"] == "not_allowed"

        # (c) Non-gateway override is refused not_allowed.
        reply_bad_ovr = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_bad_ovr",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                    "override": {"warning_shown": "both_holders_may_act"},
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        assert reply_bad_ovr["outcome"] == "not_allowed"

        # (d) Advance clock past custody window (335s > 330s) AND past short_auth expiry (120s)!
        clock.advance(335.0)
        # Re-sending the SAME request_id ('dec_open_1') returns the stored custody_window_open final outcome!
        reply_open_retry = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["w2_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_open_1",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                },
                agent="worker_2",
                session="s-w2",
            )
        )
        assert reply_open_retry == reply_open

        # (e) C04: Fresh request_id after window_ends_at succeeds even though stored authority expired!
        env["js"].published.clear()
        reply_takeover = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["w2_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_takeover_2",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                },
                agent="worker_2",
                session="s-w2",
            )
        )
        assert reply_takeover == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}
        row2 = env["custody_repo"].get(TEAM, "sub_dec1")
        assert row2 is not None and row2.holder_agent_id == "worker_2" and row2.custody_token == 2
        assert row2.holder_session_id == "s-w2" and row2.prior_holder_agent_id == "worker_1"

        # Verify UA1_TEAM_VIEW_<team> updated to worker_2, token 2!
        tv = await env["records"].read_report("team_view", team_view_task_key(TEAM, "sub_dec1"), now=clock.now)
        assert tv is not None and tv.record.body.holder == "worker_2" and tv.record.body.custody_token == 2

        # Verify custody.moved(adopted_elsewhere) to worker_1 and custody.confirmed(reassigned) to worker_2 WITHOUT expired authority!
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        moved = [f for f in frames if f["kind"] == "custody.moved"]
        confirmed = [f for f in frames if f["kind"] == "custody.confirmed"]
        assert len(moved) == 1
        assert moved[0]["audience"]["id"] == "worker_1"
        assert moved[0]["body"]["reason"] == "adopted_elsewhere"
        assert moved[0]["body"]["custody_token"] == 1
        assert len(confirmed) == 1
        assert confirmed[0]["audience"]["id"] == "worker_2"
        assert confirmed[0]["body"]["reason"] == "reassigned"
        assert confirmed[0]["body"]["custody_token"] == 2
        assert confirmed[0]["body"]["custody_window"]["renewed_by"] == "host_record"
        assert "authority" not in confirmed[0]  # C04: expired authority omitted!

        # (f) Retry of dec_takeover_2 returns exact stored ok reply without mutating token!
        reply_takeover_retry = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["w2_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_takeover_2",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                },
                agent="worker_2",
                session="s-w2",
            )
        )
        assert reply_takeover_retry == reply_takeover
        assert env["custody_repo"].get(TEAM, "sub_dec1").custody_token == 2

        # (g) C04: Lead reassigning to unplaced target agent is refused not_allowed.
        # First close worker_2's session so window check passes immediately.
        closed_s2 = _make_session_doc(
            env["ts_id"],
            sess_id="s-w2",
            agent_id="worker_2",
            agent_type="Researcher",
            agent_role="worker",
            runtime=env["w2_id"].runtime,
            placement_revision=1,
            started_at=NOW,
            ends_at=clock.now - timedelta(seconds=1),
            issued_at=clock.now,
            sequence=int(clock.now.timestamp() * 1000) + 50,
        )
        closed_bytes = json.dumps(closed_s2).encode("utf-8")
        await (await env["js"].key_value("UA1_CERTS")).put(session_key(INSTALLATION, TEAM, "s-w2"), closed_bytes)

        reply_unplaced = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_unplaced",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 2,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "ghost_worker"}},
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        assert reply_unplaced["outcome"] == "not_allowed"

        # (h) C04: Lead reassigning to intermittent target host assigns reconnection custody_window!
        env["js"].published.clear()
        reply_int = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_to_int",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 2,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_int"}},
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        assert reply_int == {"outcome": "ok", "custody_token": 3, "holder": "worker_int"}
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        confirmed_int = [f for f in frames if f["kind"] == "custody.confirmed"]
        assert len(confirmed_int) == 1
        assert confirmed_int[0]["body"]["custody_window"]["renewed_by"] == "reconnection"

        # (i) Gateway override by non-owner/non-admin Bob is refused not_allowed; owner Alice succeeds!
        bob_cmd = command_token(
            env["gw_id"], team=TEAM, command_id="dec_bob_ovr", person_ref=env["bob_ref"], issued=clock.now
        )
        reply_bob = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["gw_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_bob_ovr",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 3,
                    "decision": {"type": "reassign", "to": {"target": "pool", "pool": "Researcher"}},
                    "override": {"warning_shown": "both_holders_may_act"},
                },
                authority=bob_cmd,
            )
        )
        assert reply_bob["outcome"] == "not_allowed"

        alice_cmd = command_token(
            env["gw_id"], team=TEAM, command_id="dec_alice_ovr", person_ref=env["alice_ref"], issued=clock.now
        )
        env["js"].published.clear()
        reply_alice = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["gw_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_alice_ovr",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 3,
                    "decision": {"type": "reassign", "to": {"target": "pool", "pool": "Researcher"}},
                    "override": {"warning_shown": "both_holders_may_act"},
                },
                authority=alice_cmd,
            )
        )
        assert reply_alice == {"outcome": "ok", "custody_token": 4}
        row_pool = env["custody_repo"].get(TEAM, "sub_dec1")
        assert row_pool is not None and row_pool.state == STATE_HANDED_BACK and row_pool.target_kind == "pool"

        # (j) stale_custody and adopt_late_work -> late_work_not_found.
        reply_stale = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_stale",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_1"}},
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        assert reply_stale["outcome"] == "stale_custody" and reply_stale["current_custody_token"] == 4

        reply_late = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_late",
                    "task_id": "sub_dec1",
                    "seen_custody_token": 4,
                    "decision": {
                        "type": "adopt_late_work",
                        "late_message_id": "01960000-0000-7000-8000-000000000001",
                        "stop_current": False,
                    },
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        assert reply_late["outcome"] == "late_work_not_found"

    asyncio.run(_run())


def test_custody_decide_host_revocation_bypasses_window_and_carries_live_authority(tmp_path: Path) -> None:
    """Revoking the holder host certificate allows immediate custody takeover and preserves live authority."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)

        live_auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="root_rev1",
            request_id="req_rev1",
            person_ref=env["alice_ref"],
            issued=clock.now,
            lifetime_seconds=3600,
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_rev1",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_rev1",
                        "parent_task_id": "root_rev1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
                },
                agent="lead_1",
                session="s-lead",
                authority=live_auth,
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_rev1", "task_id": "sub_rev1", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )

        # Revoke worker-host-1 certificate -> immediate takeover succeeds despite fresh host_record!
        env["revoke_host"](env["w1_id"])
        env["js"].published.clear()
        reply = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["w2_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_rev_takeover",
                    "task_id": "sub_rev1",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                },
                agent="worker_2",
                session="s-w2",
            )
        )
        assert reply == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        confirmed = [f for f in frames if f["kind"] == "custody.confirmed"]
        assert len(confirmed) == 1
        assert confirmed[0]["authority"]["token_id"] == live_auth["token_id"]

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. C10-C13 Checkpoint 1 critique fixes
# ---------------------------------------------------------------------------


def test_c10_host_watch_survives_30s_ttl_restart_and_prevents_window_revival(tmp_path: Path) -> None:
    """C10: UA1_HOSTS watcher preserves host_record windows past 30s KV TTL, restarts keep a
    conservative lower bound, and a gap > seconds is never revived by a later heartbeat."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        # Start the background UA1_HOSTS watcher wired into CustodyOperations.family(run=...).
        family = env["custody_ops"].family()
        assert family.prepare is not None and family.run is not None
        await family.prepare()
        stop_watch = asyncio.Event()
        watch_task = asyncio.create_task(family.run(stop_watch))
        await asyncio.sleep(0)

        try:
            # Claim task_long at T=0 and heartbeat every 30s up to T=600s (> 330s!).
            await env["work_inbox"].handle_delivery(
                env["verify_to_team_work"](
                    env["lead_id"],
                    kind="task.request",
                    body={
                        "task_id": "task_long",
                        "target": {"kind": "pool", "id": "Researcher"},
                        "work": {
                            "origin": "delegation",
                            "root_task_id": "root_c10",
                            "parent_task_id": "root_c10",
                            "reply_to": {"target": "agent", "id": "lead_1"},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": "long work",
                    },
                    agent="lead_1",
                    session="s-lead",
                )
            )
            await env["work_inbox"].handle_delivery(
                env["verify_to_team_work"](
                    env["w1_id"],
                    kind="task.claimed",
                    body={"claim_id": "clm_long", "task_id": "task_long", "recovered": False},
                    agent="worker_1",
                    session="s-w1",
                )
            )
            for step in range(0, 601, 30):
                clock.now = NOW + timedelta(seconds=step)
                await env["write_host_record"](env["w1_id"], issued_at=clock.now)
                await asyncio.sleep(0)

            # Host loses connectivity after T=600s; 30s UA1_HOSTS entry expires at T=630s.
            hosts_bucket = await env["js"].key_value("UA1_HOSTS")
            await hosts_bucket.delete(env["w1_id"].runtime)
            await asyncio.sleep(0)
            clock.now = NOW + timedelta(seconds=635)
            assert await env["records"].read_report("host", env["w1_id"].runtime, now=clock.now) is None

            # At T=635s, 295s remain on worker_1's window (ends at T=600+330=930s) -> MUST refuse!
            reply_still_open = await env["custody_ops"].handle(
                env["verify_svc_team_frame"](
                    env["w2_id"],
                    kind="custody.decide",
                    body={
                        "request_id": "dec_c10_open",
                        "task_id": "task_long",
                        "seen_custody_token": 1,
                        "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                    },
                    agent="worker_2",
                    session="s-w2",
                )
            )
            assert reply_still_open["outcome"] == "custody_window_open"
            assert reply_still_open["window_ends_at"] == format_timestamp(NOW + timedelta(seconds=930))

            # (2) Cold restart of team_services at T=635s (before T=930s): conservative startup lower bound
            # prevents collapsing an active task's custody window back to claimed_at (T=0)!
            restarted_ops = CustodyOperations(
                team_id=TEAM,
                custody_service=env["custody_svc"],
                people=env["people"],
                records_fn=lambda: env["records"],
                trust_fn=lambda: env["persistent"],
                clock=lambda: clock.now,
            )
            await restarted_ops.prepare()
            reply_after_restart = await restarted_ops.handle(
                env["verify_svc_team_frame"](
                    env["w2_id"],
                    kind="custody.decide",
                    body={
                        "request_id": "dec_c10_restart",
                        "task_id": "task_long",
                        "seen_custody_token": 1,
                        "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                    },
                    agent="worker_2",
                    session="s-w2",
                )
            )
            assert reply_after_restart["outcome"] == "custody_window_open"
            assert reply_after_restart["window_ends_at"] == format_timestamp(NOW + timedelta(seconds=635 + 330))

            # (3a) Decide between T=930 and T=950 while host has NO record (T=935 > 600+330) -> approved (C14).
            clock.now = NOW + timedelta(seconds=935)
            reply_during_gap = await env["custody_ops"].handle(
                env["verify_svc_team_frame"](
                    env["w2_id"],
                    kind="custody.decide",
                    body={
                        "request_id": "dec_c14_during_gap",
                        "task_id": "task_long",
                        "seen_custody_token": 1,
                        "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                    },
                    agent="worker_2",
                    session="s-w2",
                )
            )
            assert reply_during_gap == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}

            # (3b) Separate task claimed at T=0, heartbeating until T=600, gap until T=950, then host record
            # returns at T=950: decide at T=955 MUST be refused with window_ends_at=T=1280 (C14 lead ruling).
            clock.now = NOW
            await env["work_inbox"].handle_delivery(
                env["verify_to_team_work"](
                    env["lead_id"],
                    kind="task.request",
                    body={
                        "task_id": "task_long_resumed",
                        "target": {"kind": "pool", "id": "Researcher"},
                        "work": {
                            "origin": "delegation",
                            "root_task_id": "root_c14",
                            "parent_task_id": "root_c14",
                            "reply_to": {"target": "agent", "id": "lead_1"},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": "long work resumed after pause",
                    },
                    agent="lead_1",
                    session="s-lead",
                )
            )
            await env["work_inbox"].handle_delivery(
                env["verify_to_team_work"](
                    env["w1_id"],
                    kind="task.claimed",
                    body={"claim_id": "clm_long_resumed", "task_id": "task_long_resumed", "recovered": False},
                    agent="worker_1",
                    session="s-w1",
                )
            )
            clock.now = NOW + timedelta(seconds=950)
            await env["write_host_record"](env["w1_id"], issued_at=clock.now)
            await asyncio.sleep(0)
            clock.now = NOW + timedelta(seconds=955)
            reply_after_return = await env["custody_ops"].handle(
                env["verify_svc_team_frame"](
                    env["w2_id"],
                    kind="custody.decide",
                    body={
                        "request_id": "dec_c14_after_return",
                        "task_id": "task_long_resumed",
                        "seen_custody_token": 1,
                        "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                    },
                    agent="worker_2",
                    session="s-w2",
                )
            )
            assert reply_after_return["outcome"] == "custody_window_open"
            assert reply_after_return["window_ends_at"] == format_timestamp(NOW + timedelta(seconds=1280))
        finally:
            stop_watch.set()
            watch_task.cancel()
            await asyncio.gather(watch_task, return_exceptions=True)

    asyncio.run(_run())


def test_c11_forwarded_task_stop_distinct_idempotency_keys_and_loopback(tmp_path: Path) -> None:
    """C11: team_services-forwarded task.stop derives a deterministic distinct stop_id so primary
    and work.team loopback copies never collide with the requester's Nats-Msg-Id or replay ledger."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        assert forwarded_stop_id("stop_1", "worker_1") == forwarded_stop_id("stop_1", "worker_1")
        assert forwarded_stop_id("stop_1", "worker_1") != forwarded_stop_id("stop_1", "worker_2")
        assert forwarded_stop_id("stop_1", "worker_1") != "stop_1"

        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_c11",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_c11",
                        "parent_task_id": "root_c11",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w2_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c11", "task_id": "sub_c11", "recovered": False},
                agent="worker_2",
                session="s-w2",
            )
        )

        # Lead sends primary task.stop to former holder worker_1 + work.team copy with stop_id='stop_c11'.
        lead_primary_frame = sign_frame(
            build_frame(
                "task.stop",
                {"task_id": "sub_c11", "stop_id": "stop_c11", "reason": "cancel", "cascade_to_subtasks": True},
                {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
                issuer={**env["lead_id"].issuer(TEAM), "agent": "lead_1", "session": "s-lead"},
                issued=clock.now,
                subject=f"ua.v1.{TEAM}.{env['lead_id'].runtime}.work.control.worker_1.{agent_partition(TEAM, 'worker_1', PARTITIONS)}",
            ),
            env["lead_id"].keys.application_key,
        )
        lead_copy_delivery = env["verify_to_team_work"](
            env["lead_id"],
            kind="task.stop",
            body={"task_id": "sub_c11", "stop_id": "stop_c11", "reason": "cancel", "cascade_to_subtasks": True},
            agent="lead_1",
            session="s-lead",
        )
        env["js"].published.clear()
        await env["work_inbox"].handle_delivery(lead_copy_delivery)

        published = [(subj, json.loads(data.decode("utf-8")), hdrs) for subj, data, hdrs in env["js"].published]
        fwd_primaries = [
            (subj, frame, hdrs)
            for subj, frame, hdrs in published
            if frame["kind"] == "task.stop" and frame["audience"]["target"] == "agent"
        ]
        fwd_copies = [
            (subj, frame, hdrs)
            for subj, frame, hdrs in published
            if frame["kind"] == "task.stop" and frame["audience"]["target"] == "team_services"
        ]
        assert len(fwd_primaries) == 1 and len(fwd_copies) == 1
        _p_subj, fwd_primary, fwd_primary_hdrs = fwd_primaries[0]
        _c_subj, fwd_copy, fwd_copy_hdrs = fwd_copies[0]

        # Primary idempotency_key (Nats-Msg-Id) is distinct from lead_host's primary!
        assert fwd_primary["body"]["stop_id"] == forwarded_stop_id("stop_c11", "worker_2")
        assert fwd_primary["idempotency_key"] != lead_primary_frame["idempotency_key"]
        assert fwd_primary_hdrs.get("Nats-Msg-Id") == fwd_primary["idempotency_key"]

        # work.team loopback copy idempotency_key is distinct from lead_host's work.team copy!
        assert fwd_copy["idempotency_key"] != lead_copy_delivery.verified.raw["idempotency_key"]
        assert fwd_copy_hdrs.get("Nats-Msg-Id") == fwd_copy["idempotency_key"]

        # Delivering team_services's loopback work.team copy into work_inbox succeeds as ReplayStatus.NEW
        # (no ReplayStatus.CONFLICT dead-lettering!).
        loopback_raw = json.dumps(fwd_copy, separators=(",", ":")).encode("utf-8")
        loopback_subj = f"ua.v1.{TEAM}.{env['ts_id'].runtime}.work.team"
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, env["ts_id"].runtime)
        loopback_verified = verify_frame(
            loopback_raw,
            arrived_on=loopback_subj,
            receiver=receiver,
            trust=env["store"],
            now=clock.now,
            replay=lambda _k: None,
            stored_at=clock.now,
        )
        loopback_delivery = DurableDelivery(
            verified=loopback_verified,
            admission=ReplayAdmission.from_verified(f"team~{TEAM}", loopback_verified, now=clock.now),
            message=SimpleNamespace(is_acked=False),
            stored_at=clock.now,
            arrived_on=loopback_subj,
        )
        status = await env["work_inbox"].handle_delivery(loopback_delivery)
        assert status is ReplayStatus.NEW

    asyncio.run(_run())


def test_c12_handback_after_stop_and_claim_retry_on_stop_requested(tmp_path: Path) -> None:
    """C12: Handback after stop transitions to STATE_WITHDRAWN + withdraws stream + refuses late
    claims; holder claim retry on stop_requested atomically transitions to STATE_CANCELLED."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )

        # --- Path 1: Handback after stop -> STATE_WITHDRAWN, stream withdrawal, no later confirmation ---
        pool_stream = f"UA1_POOL_WORK_{TEAM}"
        env["fake_nc"].add_message(
            pool_stream,
            seq=20,
            subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Researcher",
            frame={"kind": "task.request", "body": {"task_id": "sub_c12_hb"}},
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_c12_hb",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_c12",
                        "parent_task_id": "root_c12",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c12_1", "task_id": "sub_c12_hb", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.stop",
                body={"task_id": "sub_c12_hb", "stop_id": "stop_c12_hb", "reason": "stop", "cascade_to_subtasks": True},
                agent="lead_1",
                session="s-lead",
            )
        )
        # worker_1 hands the task back (e.g. lease loss) before receiving task.stop.
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.handback",
                body={
                    "handback_id": "hb_c12_after_stop",
                    "task_id": "sub_c12_hb",
                    "disposition": "interrupted",
                    "custody_token": 1,
                    "launch_id": "launch-w1",
                    "reason": "lease_lost",
                    "actions": [],
                },
                agent="worker_1",
                session="s-w1",
            )
        )
        row_hb = env["custody_repo"].get(TEAM, "sub_c12_hb")
        assert row_hb is not None
        assert row_hb.state == STATE_WITHDRAWN
        assert row_hb.holder_agent_id is None
        assert row_hb.authority_token_json is None
        assert env["fake_nc"].streams[pool_stream] == []
        assert await env["records"].read_report("team_view", team_view_task_key(TEAM, "sub_c12_hb"), now=clock.now) is None

        # A redelivered claim by worker_2 MUST get custody.moved(reason='withdrawn'), never custody.confirmed!
        env["js"].published.clear()
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w2_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c12_late", "task_id": "sub_c12_hb", "recovered": False},
                agent="worker_2",
                session="s-w2",
            )
        )
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        assert not any(f["kind"] == "custody.confirmed" for f in frames)
        moved = [f for f in frames if f["kind"] == "custody.moved" and f["audience"]["id"] == "worker_2"]
        assert len(moved) == 1 and moved[0]["body"]["reason"] == "withdrawn"

        # --- Path 2: Current holder retries task.claimed while stop_requested (edge-bound) ---
        auth_edge = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="root_c12_edge",
            request_id="req_c12_edge",
            person_ref=env["alice_ref"],
            issued=clock.now,
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["gw_id"],
                kind="task.request",
                body={
                    "task_id": "root_c12_edge",
                    "target": {"kind": "agent", "id": "lead_1"},
                    "work": {
                        "origin": "person_request",
                        "root_task_id": "root_c12_edge",
                        "reply_to": {"target": "edge", "id": "gateway-1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "edge task",
                },
                authority=auth_edge,
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.claimed",
                body={"claim_id": "clm_edge_1", "task_id": "root_c12_edge", "recovered": False},
                agent="lead_1",
                session="s-lead",
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.stop",
                body={"task_id": "root_c12_edge", "stop_id": "stop_edge", "reason": "stop", "cascade_to_subtasks": True},
                agent="lead_1",
                session="s-lead",
            )
        )
        # Holder retries task.claimed -> atomically transitions to STATE_CANCELLED with EDGE_TERMINAL_VIEW_TTL_SECONDS!
        env["js"].published.clear()
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.claimed",
                body={"claim_id": "clm_edge_retry", "task_id": "root_c12_edge", "recovered": False},
                agent="lead_1",
                session="s-lead",
            )
        )
        row_edge = env["custody_repo"].get(TEAM, "root_c12_edge")
        assert row_edge is not None
        assert row_edge.state == STATE_CANCELLED
        assert row_edge.holder_agent_id is None
        assert row_edge.prior_holder_agent_id == "lead_1"
        assert row_edge.authority_token_json is None
        assert row_edge.team_view_delete_after is not None
        assert row_edge.team_view_delete_after == clock.now + timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        moved_holder = [f for f in frames if f["kind"] == "custody.moved" and f["audience"]["id"] == "lead_1"]
        assert len(moved_holder) == 1 and moved_holder[0]["body"]["reason"] == "cancelled"

        # If lead_1 still sends a racing cancelled task.result with matching custody_token, it is accepted idempotently!
        status_res = await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.result",
                body={
                    "task_id": "root_c12_edge",
                    "sequence": 1,
                    "outcome": {"state": "cancelled", "custody_token": 1, "reason": "stopped"},
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        assert status_res is ReplayStatus.NEW

        # --- Path 3: Defensive guard: STATE_HANDED_BACK row with stop_requested_at set can never be confirmed ---
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_c12_def",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_c12",
                        "parent_task_id": "root_c12",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        with env["custody_repo"]._connect() as conn:
            conn.execute(
                "UPDATE team_services_task_custody SET state = ?, stop_requested_at = ? "
                "WHERE team_id = ? AND task_id = ?",
                (STATE_HANDED_BACK, format_timestamp(clock.now), TEAM, "sub_c12_def"),
            )
            conn.commit()
        env["js"].published.clear()
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w2_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c12_def", "task_id": "sub_c12_def", "recovered": False},
                agent="worker_2",
                session="s-w2",
            )
        )
        row_def = env["custody_repo"].get(TEAM, "sub_c12_def")
        assert row_def is not None and row_def.state == STATE_WITHDRAWN
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        assert not any(f["kind"] == "custody.confirmed" for f in frames)
        moved_def = [f for f in frames if f["kind"] == "custody.moved" and f["audience"]["id"] == "worker_2"]
        assert len(moved_def) == 1 and moved_def[0]["body"]["reason"] == "withdrawn"

    asyncio.run(_run())


def test_c13_fresh_revocations_renewed_target_cert_and_public_session_lookup(tmp_path: Path) -> None:
    """C13: CustodyOperations refreshes revocations.<installation> and missing holder certs from
    UA1_CERTS, resolves renewed target host certs at epoch >= host_epoch, and uses public TrustStore API."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )

        # Public TrustStore.agent_sessions_of_agent helper check.
        w2_sessions = env["store"].agent_sessions_of_agent(INSTALLATION, TEAM, "worker_2")
        assert [s.session for s in w2_sessions] == ["s-w2"]

        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_c13",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_c13",
                        "parent_task_id": "root_c13",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c13", "task_id": "sub_c13", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )

        # (1) Write a fresh revocations.<installation> listing worker-host-1 ONLY to UA1_CERTS (NOT in memory!),
        # and build a cold TrustStore missing worker-host-1's cert (simulating a fresh team_services restart).
        certs_bucket = await env["js"].key_value("UA1_CERTS")
        rev_fresh = sign_state(
            {
                "record": "revocations",
                "protocol": PROTOCOL,
                "key": f"revocations.{INSTALLATION}",
                "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "auth-key-1"},
                "sequence": int(clock.now.timestamp() * 1000) + 200,
                "issued_at": format_timestamp(clock.now),
                "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
                "body": {
                    "installation": INSTALLATION,
                    "revocation_epoch": 2,
                    "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
                    "entries": [
                        {
                            "certificate_id": env["w1_id"].certificate.certificate_id,
                            "runtime": env["w1_id"].runtime,
                            "key_id": env["w1_id"].keys.key_id,
                            "membership_epoch": env["w1_id"].certificate.membership_epoch,
                            "revoked_at": format_timestamp(clock.now),
                            "key_expires_at": format_timestamp(env["w1_id"].certificate.expires_at),
                            "reason": "decommissioned",
                        }
                    ],
                },
            },
            env["auth_priv"],
        )
        await certs_bucket.put(f"revocations.{INSTALLATION}", json.dumps(rev_fresh).encode("utf-8"))

        # (2) Renew worker-host-2 from epoch 1 to epoch 2 (replacing epoch 1) and advance past epoch-1 overlap
        # while keeping epoch-2 ONLY in UA1_CERTS (not yet loaded in cold_trust)!
        w2_e2_id, w2_e2_doc = env["issue_host"](
            env["w2_id"].runtime,
            roles=["worker_host"],
            agent_types=["Researcher"],
            epoch=2,
            issued_at=clock.now,
            expires_at=clock.now + timedelta(days=30),
            replaces=env["w2_id"].certificate.certificate_id,
            add_to_store=False,
        )
        await certs_bucket.put(w2_e2_doc["key"], json.dumps(w2_e2_doc).encode("utf-8"))

        # Construct a cold TrustStore holding only team_services + worker-host-2 epoch 1 + old revocations
        # (neither worker-host-1 cert nor fresh revocations nor worker-host-2 epoch 2!).
        cold_store = TrustStore(
            INSTALLATION,
            [AuthorityKey(INSTALLATION, "auth-key-1", env["auth_pub"])],
            partition_count=PARTITIONS,
        )
        for key_name in (
            f"host.{INSTALLATION}.{env['ts_id'].runtime}.1",
            f"host.{INSTALLATION}.{env['w2_id'].runtime}.1",
        ):
            entry = await certs_bucket.get(key_name)
            cold_store.add(entry.value, now=clock.now)
        # Also simulate epoch-1 cert already expired in cold_store by loading a short-lived epoch-1 cert?
        # Even better: advance clock 31 days? No, session ends in 7 days; instead load epoch-2 replacement
        # into cold_store OR advance clock 31 minutes past OVERLAP (30 min) after adding epoch-2 in UA1_CERTS!
        # Wait: let's test BOTH:
        # (a) cold_store has epoch-1 (valid), fresh revocations only in UA1_CERTS, worker-host-1 cert only in UA1_CERTS ->
        #     first advance clock by 40 minutes after adding epoch-2 replacement to env['store'] so epoch-1 is
        #     retained in env['store'] with replaced_at set and cert.valid_at(now) == False!
        env["store"].add(json.dumps(w2_e2_doc).encode("utf-8"), now=clock.now)
        # Advance 40 minutes (> 30m OVERLAP + 30s SKEW): worker-host-2 epoch 1 is retained in store, NOT revoked,
        # and valid_at(now) is False; epoch 2 is valid!
        clock.advance(40 * 60.0)
        w2_e1_in_store = env["store"].host_certificate(INSTALLATION, env["w2_id"].runtime, 1)
        assert w2_e1_in_store is not None and not w2_e1_in_store.valid_at(clock.now)

        # Verify worker-host-1 is NOT yet marked revoked in env['store'] before custody.decide runs!
        assert not env["store"].revoked(env["w1_id"].certificate)

        # Call custody.decide signed with worker-host-2's renewed epoch-2 identity -> MUST:
        # 1. Refresh revocations.<installation> from UA1_CERTS and recognize worker-host-1 is retired!
        # 2. Fall back from expired/replaced worker-host-2 epoch-1 cert (from placement) to valid epoch-2 cert!
        reply_ok = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                w2_e2_id,
                kind="custody.decide",
                body={
                    "request_id": "dec_c13_renewed_and_revoked",
                    "task_id": "sub_c13",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                },
                agent="worker_2",
                session="s-w2",
            )
        )
        assert reply_ok == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}

        # (3) Also verify cold_store missing holder cert fetches host.<inst>.<runtime>.* from UA1_CERTS!
        cold_persistent = PersistentTrustStore(cold_store, tmp_path / "cold-trust.json")
        cold_records = _WatchableStateRecords(env["js"], lambda: env["ts_id"], cold_persistent)
        cold_ops = CustodyOperations(
            team_id=TEAM,
            custody_service=env["custody_svc"],
            people=env["people"],
            records_fn=lambda: cold_records,
            trust_fn=lambda: cold_persistent,
            clock=lambda: clock.now,
        )
        row_for_w1 = env["custody_repo"].get(TEAM, "sub_c13")
        assert row_for_w1 is not None
        fake_w1_row = SimpleNamespace(holder_runtime_id=env["w1_id"].runtime)
        assert await cold_ops._holder_host_retired(
            fake_w1_row,  # type: ignore[arg-type]
            installation=INSTALLATION,
            records=cold_records,
            trust=cold_persistent,
            now=clock.now,
        )
        # (4) Cold store resolving target host certificate with placement host_epoch=1 when epoch-1 is
        # expired in memory and epoch-2 exists ONLY in UA1_CERTS fetches epoch-2 from UA1_CERTS;
        # revoked epoch-1 returns None.
        w_short_e1, w_short_e1_doc = env["issue_host"](
            "worker-host-short",
            roles=["worker_host"],
            agent_types=["Researcher"],
            epoch=1,
            issued_at=NOW - timedelta(hours=1),
            expires_at=NOW + timedelta(minutes=10),
            add_to_store=False,
        )
        _w_short_e2, w_short_e2_doc = env["issue_host"](
            "worker-host-short",
            roles=["worker_host"],
            agent_types=["Researcher"],
            epoch=2,
            issued_at=NOW,
            expires_at=NOW + timedelta(days=30),
            replaces=w_short_e1.certificate.certificate_id,
            add_to_store=False,
        )
        await certs_bucket.put(w_short_e1_doc["key"], json.dumps(w_short_e1_doc).encode("utf-8"))
        await certs_bucket.put(w_short_e2_doc["key"], json.dumps(w_short_e2_doc).encode("utf-8"))
        cold_store.add(json.dumps(w_short_e1_doc).encode("utf-8"), now=NOW)
        assert cold_store.host_certificate(INSTALLATION, "worker-host-short", 2) is None
        resolved_short = await cold_ops._resolve_host_certificate(
            installation=INSTALLATION,
            runtime="worker-host-short",
            host_epoch=1,
            records=cold_records,
            trust=cold_persistent,
            now=clock.now,
        )
        assert resolved_short is not None and resolved_short.membership_epoch == 2
        resolved_revoked_w1 = await cold_ops._resolve_host_certificate(
            installation=INSTALLATION,
            runtime=env["w1_id"].runtime,
            host_epoch=1,
            records=cold_records,
            trust=cold_persistent,
            now=clock.now,
        )
        assert resolved_revoked_w1 is None

    asyncio.run(_run())


def test_c15_host_watch_reopen_silence_and_refused_record_logging(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C15: Reopening a closed or silent UA1_HOSTS watch raises _started_at so missed records never
    cut a holder's window short, and refused host records are logged with runtime and code."""

    import logging

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "task_c15",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_c15",
                        "parent_task_id": "root_c15",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "c15 work",
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c15", "task_id": "task_c15", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        await env["write_host_record"](env["w1_id"], issued_at=NOW)

        ops = CustodyOperations(
            team_id=TEAM,
            custody_service=env["custody_svc"],
            people=env["people"],
            records_fn=lambda: env["records"],
            trust_fn=lambda: env["persistent"],
            clock=lambda: clock.now,
            watch_retry_seconds=0.02,
            watch_silence_seconds=0.08,
        )
        await ops.prepare()

        # (1) Close the watch right after initial replay; advance clock during blind interval
        #     while KV entry expires -> reopened watch raises _started_at to T=400, protecting window!
        env["records"].close_next_watch_after_init = True
        stop_watch = asyncio.Event()
        with caplog.at_level(logging.WARNING, logger="team_services.custody_operations"):
            watch_task = asyncio.create_task(ops.run(stop_watch))
            try:
                await asyncio.sleep(0.01)
                hosts_bucket = await env["js"].key_value("UA1_HOSTS")
                await hosts_bucket.delete(env["w1_id"].runtime)
                clock.now = NOW + timedelta(seconds=400)
                await asyncio.sleep(0.05)

                # Even though last observed host record was at T=0 and KV is empty at T=405,
                # reopening the watch raised _started_at to T=400 -> window ends at T=730!
                clock.now = NOW + timedelta(seconds=405)
                reply = await ops.handle(
                    env["verify_svc_team_frame"](
                        env["w2_id"],
                        kind="custody.decide",
                        body={
                            "request_id": "dec_c15_after_close",
                            "task_id": "task_c15",
                            "seen_custody_token": 1,
                            "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                        },
                        agent="worker_2",
                        session="s-w2",
                    )
                )
                assert reply["outcome"] == "custody_window_open"
                assert reply["window_ends_at"] == format_timestamp(NOW + timedelta(seconds=400 + 330))

                # (2) Silent watch (no deliveries for watch_silence_seconds=0.08s) logs and raises _started_at.
                clock.now = NOW + timedelta(seconds=500)
                await asyncio.sleep(0.12)
                assert ops._started_at >= NOW + timedelta(seconds=500)
                assert any("event=custody_host_watch_silent" in rec.message for rec in caplog.records)

                # (3) Refused host record (bad signature / malformed) logs runtime and refusal code.
                await ops._observe_raw_host_record(
                    env["w1_id"].runtime,
                    b"{not-valid-json",
                    records=env["records"],
                    trust=env["persistent"],
                )
                assert any(
                    "event=custody_host_record_refused" in rec.message
                    and env["w1_id"].runtime in rec.message
                    and "code=malformed" in rec.message
                    for rec in caplog.records
                )
            finally:
                stop_watch.set()
                watch_task.cancel()
                await asyncio.gather(watch_task, return_exceptions=True)

    asyncio.run(_run())
