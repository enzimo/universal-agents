"""Phase 5 Step 5.3 tests: 11A.14 custody windows, renewal, residency, and 11A.12 remote coordination."""

from __future__ import annotations

import contextlib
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
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from ua_kernel.agent_constants import AGENT_ROLE_TEAM_LEAD, AGENT_ROLE_WORKER
from access_control.people_directory import PeopleDirectory
from custom_agents.custody_window_guard import HostCustodyWindowGuard
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.wire.encoding import b64url, format_timestamp
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT, PROTOCOL
from custom_messages.wire.trust import AuthorityKey, TrustStore, sign_state
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.identity import HostIdentity, HostKeys
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.coordination_repository import create_coordination_repository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.access_lists import TaskAccessListBuilder
from team_services.custody import custody_window_open_until
from team_services.custody_renewal import CustodyWindowRenewalService
from team_services.shared_work import SharedWorkOperations


def _now() -> datetime:
    return datetime(2026, 12, 14, 17, 0, 0, tzinfo=timezone.utc)


@contextlib.contextmanager
def _run_nats_server(store_dir: Path):
    binary = require_nats_server_binary(skip_reason="nats-server not on PATH or LIVE_TEST_NATS_SERVER")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    store_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [binary, "-a", "127.0.0.1", "-p", str(port), "-js", "-sd", str(store_dir)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 10.0
    try:
        while time.monotonic() < deadline:
            with contextlib.suppress(OSError):
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            time.sleep(0.05)
        yield f"nats://127.0.0.1:{port}"
    finally:
        proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)
        if proc.poll() is None:
            proc.kill()


def _make_trust_fixture(tmp_path: Path):
    now = _now()
    auth_key = Ed25519PrivateKey.generate()
    ts_key = Ed25519PrivateKey.generate()
    conn_key = Ed25519PrivateKey.generate()
    int_key = Ed25519PrivateKey.generate()

    installation = "inst_p5_3"
    team = "team_p5_3"
    store = TrustStore(
        installation,
        (AuthorityKey(installation, "auth-k1", auth_key.public_key()),),
        partition_count=DEFAULT_PARTITION_COUNT,
    )

    def _cert(runtime: str, roles: list[str], key_id: str, key: Ed25519PrivateKey, nats_pub: str, *, conn: str, tools=None):
        pub = b64url(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
        body: dict[str, Any] = {
            "certificate_id": f"cert_{runtime}_1",
            "installation": installation,
            "runtime": runtime,
            "membership_epoch": 1,
            "revocation_epoch": 1,
            "application_key": {"key_id": key_id, "public_key": pub},
            "nats_public_key": nats_pub,
            "teams": [team],
            "roles": roles,
            "agent_types": ["researcher"] if "worker_host" in roles else [],
            "session_limit": 8,
            "profile_sha256": b64url(b"\x20" * 32),
            "connection_class": conn,
            "protocol": PROTOCOL,
            "deployment": "local" if tools is None else "operator_managed",
            "software": {"name": "universal-agents", "version": "0.10.0"},
            "issued_at": format_timestamp(now - timedelta(hours=1)),
            "expires_at": format_timestamp(now + timedelta(days=30)),
        }
        if tools is not None:
            body["tools"] = list(tools)
        return sign_state(
            {
                "record": "certificate",
                "protocol": PROTOCOL,
                "key": f"host.{installation}.{runtime}.1",
                "writer": {"type": "authority", "installation": installation, "key_id": "auth-k1"},
                "sequence": 1,
                "issued_at": format_timestamp(now - timedelta(hours=1)),
                "expires_at": format_timestamp(now + timedelta(days=30)),
                "body": body,
            },
            auth_key,
        )

    ts_doc = _cert(
        "team-services",
        ["team_services", "scheduler"],
        "ts-k1",
        ts_key,
        "UTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT",
        conn="connected",
    )
    conn_doc = _cert(
        "connected-worker",
        ["worker_host"],
        "cw-k1",
        conn_key,
        "UCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC",
        conn="connected",
    )
    int_doc = _cert(
        "edge-laptop-1",
        ["worker_host"],
        "ew-k1",
        int_key,
        "UWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW",
        conn="intermittent",
        tools=["fn:files", "fn:publishing"],
    )
    rev_doc = sign_state(
        {
            "record": "revocations",
            "protocol": PROTOCOL,
            "key": f"revocations.{installation}",
            "writer": {"type": "authority", "installation": installation, "key_id": "auth-k1"},
            "sequence": 1,
            "issued_at": format_timestamp(now),
            "expires_at": format_timestamp(now + timedelta(hours=24)),
            "body": {
                "installation": installation,
                "revocation_epoch": 1,
                "entries": [],
                "expires_at": format_timestamp(now + timedelta(hours=24)),
            },
        },
        auth_key,
    )
    persistent = PersistentTrustStore(store, tmp_path / "trust.json")
    for doc in (ts_doc, conn_doc, int_doc, rev_doc):
        persistent.add(json.dumps(doc, separators=(",", ":")).encode("utf-8"), now=now)

    return SimpleNamespace(
        installation=installation,
        team=team,
        now=now,
        auth_key=auth_key,
        ts_key=ts_key,
        conn_key=conn_key,
        int_key=int_key,
        persistent=persistent,
        ts_cert=persistent.store.certificates_of_runtime(installation, "team-services")[-1],
        conn_cert=persistent.store.certificates_of_runtime(installation, "connected-worker")[-1],
        int_cert=persistent.store.certificates_of_runtime(installation, "edge-laptop-1")[-1],
    )


# ---------------------------------------------------------------------------
# 1. HostCustodyWindowGuard (connected host_record & intermittent reconnection)
# ---------------------------------------------------------------------------


def test_host_custody_window_guard_connected_gap_never_self_revives_until_renewed() -> None:
    t0 = _now()
    guard = HostCustodyWindowGuard(clock=lambda: t0)
    guard.on_host_record_acked(t0)
    assert guard.on_custody_confirmed(
        task_id="task_c1",
        custody_token=1,
        sequence=1,
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=t0,
    )

    # Inside 300s window -> both in-team and outward actions run.
    assert guard.check_action("task_c1", tool_id="fn:files", now=t0 + timedelta(seconds=120)).allowed
    assert guard.check_action("task_c1", tool_id="cli:github", now=t0 + timedelta(seconds=120)).allowed

    # Normal acked host record at +200s extends the window to +500s.
    guard.on_host_record_acked(t0 + timedelta(seconds=200))
    assert guard.check_action("task_c1", tool_id="cli:github", now=t0 + timedelta(seconds=450)).allowed

    # Gap > 300s (next ack arrives at +550s, 350s after +200s): window ended and CANNOT revive!
    guard.on_host_record_acked(t0 + timedelta(seconds=550))
    outward_after_gap = guard.check_action("task_c1", tool_id="cli:github", now=t0 + timedelta(seconds=555))
    assert not outward_after_gap.allowed
    assert outward_after_gap.hold_until_renewed is True
    assert outward_after_gap.code == "custody_window_ended"
    # In-team work still continues!
    assert guard.check_action("task_c1", tool_id="fn:files", now=t0 + timedelta(seconds=555)).allowed

    # Renewed confirmation (higher sequence=2) restores the window and unblocks outward actions.
    assert guard.on_custody_confirmed(
        task_id="task_c1",
        custody_token=1,
        sequence=2,
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=t0 + timedelta(seconds=560),
    )
    assert guard.check_action("task_c1", tool_id="cli:github", now=t0 + timedelta(seconds=570)).allowed


def test_host_custody_window_guard_intermittent_5_day_hold_and_moved_fencing() -> None:
    t0 = _now()
    guard = HostCustodyWindowGuard(clock=lambda: t0)
    ends_at = t0 + timedelta(days=5)
    assert guard.on_custody_confirmed(
        task_id="task_i1",
        custody_token=1,
        sequence=1,
        custody_window={"renewed_by": "reconnection", "ends_at": format_timestamp(ends_at)},
        now=t0,
    )

    # Day 4 offline -> outward actions run freely.
    assert guard.check_action("task_i1", tool_id="http:exa", now=t0 + timedelta(days=4)).allowed

    # Day 6 offline -> outward actions held, in-team work continues.
    day6 = t0 + timedelta(days=6)
    held = guard.check_action("task_i1", tool_id="http:exa", now=day6)
    assert not held.allowed and held.hold_until_renewed is True
    assert guard.check_action("task_i1", tool_id="fn:files", now=day6).allowed

    # Custody moved (sequence 3) fences out any lower-sequence delayed renewal (sequence 2)!
    assert guard.on_custody_moved(task_id="task_i1", sequence=3)
    assert not guard.on_custody_confirmed(
        task_id="task_i1",
        custody_token=1,
        sequence=2,
        custody_window={"renewed_by": "reconnection", "ends_at": format_timestamp(day6 + timedelta(days=5))},
        now=day6,
    )
    lost = guard.check_action("task_i1", tool_id="fn:files", now=day6)
    assert not lost.allowed and lost.custody_lost is True and lost.code == "custody_moved"


# ---------------------------------------------------------------------------
# 2. CustodyWindowRenewalService (gap, 7-day reconnect, proactive, startup, retired)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_custody_renewal_service_gap_reconnect_proactive_startup_and_retired(tmp_path: Path) -> None:
    fx = _make_trust_fixture(tmp_path)
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "team.db")))
    access_repo = AccessRepository(storage)
    custody_repo = TeamCustodyRepository(storage)
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    catalog = load_catalog()
    clock_box = [fx.now]

    access_repo.replace_people(
        fx.team,
        [
            TeamPersonV1(
                team_id=fx.team,
                person_id="p_alice",
                person_ref="p-alice00000000000000001",
                standing=PersonStanding.ACTIVE,
                roles=("member",),
                changed_at_utc=fx.now,
            )
        ],
        at=fx.now,
    )
    people = PeopleDirectory(access_repo, fx.team)
    access_svc = AccessService(
        store=access_repo,
        catalog=catalog,
        cedar=CedarAccessClient(),
        team_id=fx.team,
        agent_role_of=lambda t: AGENT_ROLE_TEAM_LEAD if t == "TeamLead" else AGENT_ROLE_WORKER,
        lead_agent_type="TeamLead",
        clock=lambda: clock_box[0],
    )
    ts_identity = HostIdentity(
        keys=HostKeys(
            runtime="team-services",
            key_id="ts-k1",
            application_key=fx.ts_key,
            nats_seed="SUAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        ),
        certificate=fx.ts_cert,
    )
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        lambda: None,
        owner_scope=f"team_services:{fx.team}",
        identity_provider=lambda: ts_identity,
        clock=lambda: clock_box[0],
    )
    builder = TaskAccessListBuilder(
        team_id=fx.team,
        access_service_fn=lambda: access_svc,
        people=people,
        trust_fn=lambda: fx.persistent,
        installation_fn=lambda: fx.installation,
        clock=lambda: clock_box[0],
    )
    renewal = CustodyWindowRenewalService(
        team_id=fx.team,
        custody_repository=custody_repo,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: fx.installation,
        trust_fn=lambda: fx.persistent,
        records_fn=lambda: None,
        access_list_builder=builder,
        clock=lambda: clock_box[0],
    )

    # Seed two claimed tasks: one on connected-worker (300s), one on edge-laptop-1 (5d intermittent).
    for tid, runtime, agent_id, window in (
        ("task_conn", "connected-worker", "researcher-c1", {"renewed_by": "host_record", "seconds": 300}),
        (
            "task_int",
            "edge-laptop-1",
            "researcher-i1",
            {"renewed_by": "reconnection", "ends_at": format_timestamp(fx.now + timedelta(days=5))},
        ),
    ):
        custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=fx.team,
                task_id=tid,
                root_task_id=f"root_{tid}",
                parent_task_id=None,
                request_id=f"root_{tid}",
                task_number=1,
                origin="delegation",
                requester_id="lead-1",
                requester_target="agent",
                target_kind="pool",
                target_id="researcher",
                dispatch_message_id=f"msg_{tid}",
                authority_token=None,
                person_ref="p-alice00000000000000001",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=fx.now + timedelta(days=7),
                now=fx.now,
            )
        )
        res = custody_repo.process_claim(
            team_id=fx.team,
            task_id=tid,
            claimant_agent_id=agent_id,
            claimant_runtime_id=runtime,
            claimant_agent_type="researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"researcher"}),
            claimant_session_role="worker",
            custody_window=window,
            now=fx.now,
        )
        assert res.decision == "confirmed"

    def _renewed_frames(task_id: str) -> list[dict[str, Any]]:
        entries = outbox_repo.list_due(f"team_services:{fx.team}", now_utc=clock_box[0] + timedelta(days=30), limit=50)
        return [
            json.loads(e.primary_frame_text)
            for e in entries
            if e.kind == "custody.confirmed"
            and json.loads(e.primary_frame_text)["body"]["task_id"] == task_id
            and json.loads(e.primary_frame_text)["body"]["reason"] == "renewed"
        ]

    # A) Startup with current host record renews connected-worker; expired host record renews nothing.
    assert await renewal.on_startup_live_host(
        "connected-worker",
        issued_at=fx.now,
        expires_at=fx.now + timedelta(seconds=30),
        now=fx.now,
    ) == 1
    assert len(_renewed_frames("task_conn")) == 1
    assert "authority" not in _renewed_frames("task_conn")[0]
    assert "access_list" not in _renewed_frames("task_conn")[0]["body"]  # connected-worker has no tools list

    # B) Normal connected heartbeat (+10s) triggers no extra renewal; >300s gap triggers renewal!
    clock_box[0] = fx.now + timedelta(seconds=10)
    assert await renewal.on_host_record_observed(
        "connected-worker",
        issued_at=clock_box[0],
        expires_at=clock_box[0] + timedelta(seconds=30),
        now=clock_box[0],
    ) == 0
    clock_box[0] = fx.now + timedelta(seconds=360)
    assert await renewal.on_host_record_observed(
        "connected-worker",
        issued_at=clock_box[0],
        expires_at=clock_box[0] + timedelta(seconds=30),
        now=clock_box[0],
    ) == 1
    assert len(_renewed_frames("task_conn")) == 2

    # C) Intermittent host online at t0, then cut off for 7 days:
    #    During cut-off (day 4.5, host record expired), maintain() must NOT renew!
    await renewal.on_host_record_observed(
        "edge-laptop-1",
        issued_at=fx.now,
        expires_at=fx.now + timedelta(seconds=30),
        now=fx.now,
    )
    clock_box[0] = fx.now + timedelta(days=4, hours=12)
    assert await renewal.maintain() == 0
    assert len(_renewed_frames("task_int")) == 0

    #    On day 7, host reconnects (issued_at > previous expires_at) -> renewed with fresh 5-day window + access_list!
    clock_box[0] = fx.now + timedelta(days=7)
    assert await renewal.on_host_record_observed(
        "edge-laptop-1",
        issued_at=clock_box[0],
        expires_at=clock_box[0] + timedelta(seconds=30),
        now=clock_box[0],
    ) == 1
    int_frames = _renewed_frames("task_int")
    assert len(int_frames) == 1
    assert "authority" not in int_frames[0]
    assert int_frames[0]["body"]["custody_window"]["renewed_by"] == "reconnection"
    assert "access_list" in int_frames[0]["body"]  # edge-laptop-1 cert names tools

    # D) Proactive renewal: when edge-laptop-1 stays live at day 11.5 (<= 24h before day 12 expiry),
    #    maintain() renews proactively!
    clock_box[0] = fx.now + timedelta(days=11, hours=12)
    renewal._observed_hosts["edge-laptop-1"] = renewal._observed_hosts["edge-laptop-1"].__class__(
        issued_at=clock_box[0],
        expires_at=clock_box[0] + timedelta(seconds=30),
    )
    assert await renewal.maintain() == 1
    assert len(_renewed_frames("task_int")) == 2

    # E) Host retirement (revoked certificate) ends window immediately and stops all future renewals!
    rev_doc = sign_state(
        {
            "record": "revocations",
            "protocol": PROTOCOL,
            "key": f"revocations.{fx.installation}",
            "writer": {"type": "authority", "installation": fx.installation, "key_id": "auth-k1"},
            "sequence": 2,
            "issued_at": format_timestamp(clock_box[0]),
            "expires_at": format_timestamp(clock_box[0] + timedelta(hours=24)),
            "body": {
                "installation": fx.installation,
                "revocation_epoch": 2,
                "entries": [
                    {
                        "certificate_id": fx.int_cert.certificate_id,
                        "runtime": "edge-laptop-1",
                        "key_id": "ew-k1",
                        "key_expires_at": format_timestamp(fx.now + timedelta(days=30)),
                        "membership_epoch": 1,
                        "revoked_at": format_timestamp(clock_box[0]),
                        "reason": "decommissioned",
                    }
                ],
                "expires_at": format_timestamp(clock_box[0] + timedelta(hours=24)),
            },
        },
        fx.auth_key,
    )
    fx.persistent.add(json.dumps(rev_doc, separators=(",", ":")).encode("utf-8"), now=clock_box[0])
    row_int = custody_repo.get(fx.team, "task_int")
    assert row_int is not None
    open_until = await custody_window_open_until(
        row_int,
        team_id=fx.team,
        installation=fx.installation,
        records=None,
        trust=fx.persistent,
        now=clock_box[0],
        latest_host_issued_at=lambda _r, fallback: fallback,
    )
    assert open_until is None
    assert await renewal.on_startup_live_host(
        "edge-laptop-1",
        issued_at=clock_box[0],
        expires_at=clock_box[0] + timedelta(seconds=30),
        now=clock_box[0],
    ) == 0


# ---------------------------------------------------------------------------
# 3. 11A.12 Remote-host covered coordination over Protocol 1.1 svc.team
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_remote_worker_coordination_over_protocol1_without_local_db(tmp_path: Path) -> None:
    """Verify a remote worker host (no local DB) performs claims.acquire/release over live NATS svc.team."""

    import nats

    from custom_messages.wire.frame import Receiver, sign_authority_token
    from custom_transport.protocol1.live import LiveHost
    from custom_transport.protocol1.state_records import StateRecords
    from team_services.service import TeamServices
    from team_services.sessions import SessionService

    fx = _make_trust_fixture(tmp_path)
    # Add a gateway certificate so we can sign a real root_task authority token.
    gw_key = Ed25519PrivateKey.generate()
    gw_pub = b64url(gw_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
    gw_doc = sign_state(
        {
            "record": "certificate",
            "protocol": PROTOCOL,
            "key": f"host.{fx.installation}.gateway-1.1",
            "writer": {"type": "authority", "installation": fx.installation, "key_id": "auth-k1"},
            "sequence": 1,
            "issued_at": format_timestamp(fx.now - timedelta(hours=1)),
            "expires_at": format_timestamp(fx.now + timedelta(days=30)),
            "body": {
                "certificate_id": "cert_gateway_1",
                "installation": fx.installation,
                "runtime": "gateway-1",
                "membership_epoch": 1,
                "revocation_epoch": 1,
                "application_key": {"key_id": "gw-k1", "public_key": gw_pub},
                "nats_public_key": "UGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG",
                "teams": [fx.team],
                "roles": ["gateway"],
                "agent_types": [],
                "session_limit": 0,
                "profile_sha256": b64url(b"\x20" * 32),
                "connection_class": "connected",
                "protocol": PROTOCOL,
                "deployment": "local",
                "software": {"name": "universal-agents", "version": "0.10.0"},
                "issued_at": format_timestamp(fx.now - timedelta(hours=1)),
                "expires_at": format_timestamp(fx.now + timedelta(days=30)),
            },
        },
        fx.auth_key,
    )
    fx.persistent.add(json.dumps(gw_doc, separators=(",", ":")).encode("utf-8"), now=fx.now)
    authority_token = sign_authority_token(
        {
            "token_id": "01928f3a-7b2c-7c0e-9000-000000000c0e",
            "issuer": {
                "installation": fx.installation,
                "runtime": "gateway-1",
                "membership_epoch": 1,
                "key_id": "gw-k1",
            },
            "audience": {"installation": fx.installation, "team": fx.team},
            "person": "p-alice00000000000000001",
            "bound_to": {
                "type": "root_task",
                "id": "root_remote_coord",
                "request_id": "root_remote_coord",
            },
            "issued_at": format_timestamp(fx.now - timedelta(minutes=1)),
            "expires_at": format_timestamp(fx.now + timedelta(hours=24)),
        },
        gw_key,
    )
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "team_coord.db")))
    access_repo = AccessRepository(storage)
    custody_repo = TeamCustodyRepository(storage)
    coord_repo = create_coordination_repository(storage)

    access_repo.replace_people(
        fx.team,
        [
            TeamPersonV1(
                team_id=fx.team,
                person_id="p_alice",
                person_ref="p-alice00000000000000001",
                standing=PersonStanding.ACTIVE,
                roles=("member",),
                changed_at_utc=fx.now,
            )
        ],
        at=fx.now,
    )
    people = PeopleDirectory(access_repo, fx.team)

    # Register an agent_session for remote worker `researcher-remote` on `edge-laptop-1`.
    sess_doc = sign_state(
        {
            "record": "agent_session",
            "protocol": PROTOCOL,
            "key": f"session.{fx.installation}.{fx.team}.sess_remote_1",
            "writer": {
                "type": "host",
                "installation": fx.installation,
                "runtime": "team-services",
                "membership_epoch": 1,
                "key_id": "ts-k1",
            },
            "sequence": 1,
            "issued_at": format_timestamp(fx.now),
            "expires_at": format_timestamp(fx.now + timedelta(days=7)),
            "body": {
                "session": "sess_remote_1",
                "installation": fx.installation,
                "team": fx.team,
                "agent": "researcher-remote",
                "agent_type": "researcher",
                "agent_role": "worker",
                "runtime": "edge-laptop-1",
                "placement_revision": 1,
                "started_at": format_timestamp(fx.now),
                "ends_at": format_timestamp(fx.now + timedelta(days=7)),
            },
        },
        fx.ts_key,
    )
    fx.persistent.add(json.dumps(sess_doc, separators=(",", ":")).encode("utf-8"), now=fx.now)
    sess_record = fx.persistent.store.agent_session(fx.installation, fx.team, "sess_remote_1")
    assert sess_record is not None

    # Seed an active claimed task for researcher-remote in custody_repo.
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=fx.team,
            task_id="task_remote_coord",
            root_task_id="root_remote_coord",
            parent_task_id=None,
            request_id="root_remote_coord",
            task_number=1,
            origin="delegation",
            requester_id="lead-1",
            requester_target="agent",
            target_kind="pool",
            target_id="researcher",
            dispatch_message_id="msg_remote_coord",
            authority_token=None,
            person_ref="p-alice00000000000000001",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=fx.now + timedelta(days=2),
            now=fx.now,
        )
    )
    custody_repo.process_claim(
        team_id=fx.team,
        task_id="task_remote_coord",
        claimant_agent_id="researcher-remote",
        claimant_runtime_id="edge-laptop-1",
        claimant_agent_type="researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "reconnection", "ends_at": format_timestamp(fx.now + timedelta(days=5))},
        now=fx.now,
    )

    ts_identity = HostIdentity(
        keys=HostKeys(
            runtime="team-services",
            key_id="ts-k1",
            application_key=fx.ts_key,
            nats_seed="SUAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        ),
        certificate=fx.ts_cert,
    )
    remote_identity = HostIdentity(
        keys=HostKeys(
            runtime="edge-laptop-1",
            key_id="ew-k1",
            application_key=fx.int_key,
            nats_seed="SUAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        ),
        certificate=fx.int_cert,
        sessions={"researcher-remote": "sess_remote_1"},
        session_records={"researcher-remote": sess_record},
    )

    with _run_nats_server(tmp_path / "nats") as nats_url:
        ts_nc = await nats.connect(nats_url, inbox_prefix="_INBOX.team-services")
        remote_nc = await nats.connect(nats_url, inbox_prefix="_INBOX.edge-laptop-1")
        try:
            js = ts_nc.jetstream()
            ts_live = LiveHost(ts_nc, ts_identity, fx.persistent, clock=lambda: fx.now)
            remote_live = LiveHost(remote_nc, remote_identity, fx.persistent, clock=lambda: fx.now)
            records = StateRecords(js, lambda: ts_identity, fx.persistent)
            sessions = SessionService(records, fx.persistent, fx.installation, lambda: fx.now)
            shared_work = SharedWorkOperations(
                coord_repo,
                people,
                custody_repo,
                clock=lambda: fx.now,
            )
            services = TeamServices(sessions, [shared_work.family()])
            receiver = Receiver(fx.installation, fx.team, "team_services", fx.team, "team-services")
            sub = await ts_live.serve("svc.team", receiver, services.handle, side_by_side_kinds=services.side_by_side)
            await ts_nc.flush()
            try:
                # Remote worker calls shared_work.claim over live NATS with zero local DB access!
                acq_reply = await remote_live.request(
                    "shared_work.claim",
                    team=fx.team,
                    agent="researcher-remote",
                    audience={"installation": fx.installation, "team": fx.team, "target": "team_services", "id": fx.team},
                    authority=authority_token,
                    body={
                        "request_id": "req_claim_acq_1",
                        "task_id": "task_remote_coord",
                        "resources": ["file:team/reports/remote-check.md"],
                        "reason": "Remote host updating shared report over Protocol 1.1.",
                    },
                )
                assert acq_reply.raw["body"]["outcome"] == "ok", acq_reply.raw["body"]
                claim_id = acq_reply.raw["body"]["claim"]["claim_id"]

                # Remote worker releases the claim over live NATS!
                rel_reply = await remote_live.request(
                    "shared_work.release",
                    team=fx.team,
                    agent="researcher-remote",
                    audience={"installation": fx.installation, "team": fx.team, "target": "team_services", "id": fx.team},
                    authority=authority_token,
                    body={
                        "request_id": "req_claim_rel_1",
                        "task_id": "task_remote_coord",
                        "claim_id": claim_id,
                    },
                )
                assert rel_reply.raw["body"]["outcome"] == "ok", rel_reply.raw["body"]
            finally:
                await sub.unsubscribe()
        finally:
            await remote_nc.close()
            await ts_nc.close()
