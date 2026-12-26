"""Phase 5 Step 5.2 tests: 11A.13 remote access enforcement (unit + live NATS)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_catalog.catalog import CatalogError, ToolCatalog, load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from ua_kernel.agent_constants import AGENT_ROLE_TEAM_LEAD, AGENT_ROLE_WORKER
from access_control.people_directory import PeopleDirectory
from access_control.remote_access import (
    OneTimeApprovalLedger,
    RemoteAccessDecider,
    RemoteBlockListState,
    RemoteBlockListWatcher,
    certificate_tools,
    validate_task_access_list,
)
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantKind,
    GrantLifetime,
    GrantV1,
    PersonStanding,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
    TeamPersonV1,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import AuthorityKey, TrustStore, sign_state
from custom_transport.protocol1.state_records import StateRecords
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.access_lists import (
    TaskAccessListBuilder,
    TaskAccessListNotifier,
)
from team_services.block_list import TeamBlockListPublisher, build_block_list_body

import contextlib
from tests.live_nats_support import require_nats_server_binary
import socket
import subprocess
import time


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


def _now() -> datetime:
    return datetime(2026, 12, 14, 16, 0, 0, tzinfo=timezone.utc)


def _make_trust_fixture(tmp_path: Path, *, host_tools: tuple[str, ...] | None = ("fn:files", "fn:publishing", "cli:github")):
    """Build real Ed25519 authority, team_services cert, remote host cert, and TrustStore."""

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from custom_messages.wire.encoding import b64url
    from custom_messages.wire.kinds import PROTOCOL

    now = _now()
    auth_key = Ed25519PrivateKey.generate()
    auth_pub = b64url(auth_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
    ts_key = Ed25519PrivateKey.generate()
    ts_pub = b64url(ts_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
    host_key = Ed25519PrivateKey.generate()
    host_pub = b64url(host_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
    ts_nats_pub = "UTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT"
    host_nats_pub = "UWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW"

    installation = "inst_p5"
    team = "team_p5"
    store = TrustStore(
        installation,
        (AuthorityKey(installation, "auth-k1", auth_key.public_key()),),
        partition_count=DEFAULT_PARTITION_COUNT,
    )

    def _cert_doc(runtime: str, roles: list[str], key_id: str, pub: str, nats_pub: str, *, tools=None, conn="connected"):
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
            "profile_sha256": b64url(b"\x10" * 32),
            "connection_class": conn,
            "protocol": PROTOCOL,
            "deployment": "local" if tools is None else "operator_managed",
            "software": {"name": "universal-agents", "version": "0.10.0"},
            "issued_at": format_timestamp(now - timedelta(hours=1)),
            "expires_at": format_timestamp(now + timedelta(days=30)),
        }
        if tools is not None:
            body["tools"] = list(tools)
        doc = {
            "record": "certificate",
            "protocol": PROTOCOL,
            "key": f"host.{installation}.{runtime}.1",
            "writer": {"type": "authority", "installation": installation, "key_id": "auth-k1"},
            "sequence": 1,
            "issued_at": format_timestamp(now - timedelta(hours=1)),
            "expires_at": format_timestamp(now + timedelta(days=30)),
            "body": body,
        }
        return sign_state(doc, auth_key)

    ts_cert_doc = _cert_doc("team-services", ["team_services", "scheduler"], "ts-k1", ts_pub, ts_nats_pub)
    host_cert_doc = _cert_doc(
        "remote-worker-1",
        ["worker_host"],
        "rw-k1",
        host_pub,
        host_nats_pub,
        tools=list(host_tools) if host_tools is not None else None,
        conn="intermittent",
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

    persistent = PersistentTrustStore(store, tmp_path / "trust-state.json")
    for doc in (ts_cert_doc, host_cert_doc, rev_doc):
        persistent.add(json.dumps(doc, separators=(",", ":")).encode("utf-8"), now=now)

    return SimpleNamespace(
        installation=installation,
        team=team,
        now=now,
        auth_key=auth_key,
        auth_pub=auth_pub,
        ts_key=ts_key,
        host_key=host_key,
        ts_cert_doc=ts_cert_doc,
        host_cert_doc=host_cert_doc,
        rev_doc=rev_doc,
        persistent=persistent,
        ts_cert=persistent.store.certificates_of_runtime(installation, "team-services")[-1],
        host_cert=persistent.store.certificates_of_runtime(installation, "remote-worker-1")[-1],
    )


def _sign_block_list(fixture: Any, *, body: dict[str, Any], sequence: int, issued_at: datetime, expires_at: datetime) -> bytes:
    from custom_messages.wire.kinds import PROTOCOL

    doc = sign_state(
        {
            "record": "block_list",
            "protocol": PROTOCOL,
            "key": fixture.team,
            "writer": {
                "type": "host",
                "installation": fixture.installation,
                "runtime": "team-services",
                "membership_epoch": 1,
                "key_id": "ts-k1",
            },
            "sequence": sequence,
            "issued_at": format_timestamp(issued_at),
            "expires_at": format_timestamp(expires_at),
            "body": body,
        },
        fixture.ts_key,
    )
    return json.dumps(doc, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Catalog fresh_check metadata
# ---------------------------------------------------------------------------


def test_catalog_fresh_check_defaults_and_validation(tmp_path: Path) -> None:
    catalog = load_catalog()
    for expected_fresh in (
        "cli:github",
        "cli:google",
        "cli:x",
        "cli:huggingface",
        "http:github",
        "procedure:credentials",
        "fn:publishing",
        "fn:knowledge_publish",
    ):
        assert catalog.tools[expected_fresh].fresh_check is True, expected_fresh

    assert catalog.tools["fn:files"].fresh_check is False
    assert catalog.tools["fn:calculator"].fresh_check is False

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        "tools:\n"
        "  - tool_id: fn:sample\n"
        "    provider: sample\n"
        "    display_name: Sample\n"
        "    fresh_check: 'yes'\n"
        "    functions:\n"
        "      sample_fn: read\n",
        encoding="utf-8",
    )
    cat = ToolCatalog()
    with pytest.raises(CatalogError, match="fresh_check must be a boolean"):
        cat.load_file(bad_yaml)


# ---------------------------------------------------------------------------
# 2. Block list builder (expansion + request scoping + departed standing)
# ---------------------------------------------------------------------------


def test_build_block_list_body_expands_sets_roles_operations_and_standing(tmp_path: Path) -> None:
    now = _now()
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "access.db")))
    repo = AccessRepository(storage)
    team = "team_p5"
    repo.replace_people(
        team,
        [
            TeamPersonV1(
                team_id=team,
                person_id="p_alice",
                person_ref="p-alice00000000000000001",
                standing=PersonStanding.ACTIVE,
                roles=("member", "finance"),
                changed_at_utc=now,
            ),
            TeamPersonV1(
                team_id=team,
                person_id="p_bob",
                person_ref="p-bob0000000000000000002",
                standing=PersonStanding.DISABLED,
                roles=(),
                changed_at_utc=now,
            ),
            TeamPersonV1(
                team_id=team,
                person_id="p_carol",
                person_ref="p-carol00000000000000003",
                standing=PersonStanding.REMOVED,
                roles=(),
                changed_at_utc=now,
            ),
        ],
        at=now,
    )
    people = PeopleDirectory(repo, team)
    catalog = load_catalog()

    grants = [
        # Tool-set block on team
        GrantV1(
            grant_id="blk_github_set",
            team_id=team,
            kind=GrantKind.BLOCK,
            subject=SubjectRefV1(kind=SubjectKind.TEAM, id=team),
            target=TargetRefV1(kind=TargetKind.TOOL_SET, id="github"),
            level=AccessLevel.FULL,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id="p_alice"),
            created_at_utc=now,
        ),
        # Role block on operation (uses canonical "<team>/<role>" subject id)
        GrantV1(
            grant_id="blk_role_op",
            team_id=team,
            kind=GrantKind.BLOCK,
            subject=SubjectRefV1(kind=SubjectKind.ROLE, id=f"{team}/finance"),
            target=TargetRefV1(kind=TargetKind.OPERATION, id="fn:publishing#publish_single_page_site"),
            level=AccessLevel.WRITE,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id="p_alice"),
            created_at_utc=now,
        ),
        # Agent-created block scoped to request + person (canonical "<team>/<agent_type>")
        GrantV1(
            grant_id="blk_agent_req",
            team_id=team,
            kind=GrantKind.BLOCK,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{team}/researcher"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:files"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id="root_req_42",
            for_person_id="p_alice",
            granted_by=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="TeamLead"),
            created_at_utc=now,
        ),
        # Schedule block
        GrantV1(
            grant_id="blk_sched",
            team_id=team,
            kind=GrantKind.BLOCK,
            subject=SubjectRefV1(kind=SubjectKind.SCHEDULE, id=f"{team}/sched_9"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:calculator"),
            level=AccessLevel.READ,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id="p_alice"),
            created_at_utc=now,
        ),
    ]

    body = build_block_list_body(team_id=team, grants=grants, people=people, catalog=catalog, now=now)
    assert body["team"] == team
    assert body["people"] == [
        {"person": "p-bob0000000000000000002", "standing": "disabled"},
        {"person": "p-carol00000000000000003", "standing": "removed"},
    ]

    github_tools = {b["tool_id"] for b in body["blocks"] if b["block_id"].startswith("blk_github_set")}
    assert github_tools == {"cli:github", "http:github"}
    assert all(b["subject"] == {"kind": "team"} and "request" not in b for b in body["blocks"] if b["block_id"].startswith("blk_github_set"))

    role_blocks = [b for b in body["blocks"] if b["block_id"].startswith("blk_role_op")]
    assert len(role_blocks) == 1
    assert role_blocks[0]["subject"] == {"kind": "person", "person": "p-alice00000000000000001"}
    assert role_blocks[0]["tool_id"] == "fn:publishing"
    assert role_blocks[0]["operation"] == "publish_single_page_site"
    assert "request" not in role_blocks[0]

    agent_blocks = [b for b in body["blocks"] if b["block_id"] == "blk_agent_req"]
    assert len(agent_blocks) == 1
    assert agent_blocks[0]["request"] == {"root_task_id": "root_req_42", "person": "p-alice00000000000000001"}

    sched_blocks = [b for b in body["blocks"] if b["block_id"] == "blk_sched"]
    assert len(sched_blocks) == 1
    assert sched_blocks[0]["subject"] == {"kind": "schedule", "schedule_id": "sched_9"}


def test_build_block_list_body_never_widens_unscoped_agent_created_blocks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    now = _now()
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "access.db")))
    repo = AccessRepository(storage)
    team = "team_p5"
    repo.replace_people(
        team,
        [
            TeamPersonV1(
                team_id=team,
                person_id="p_alice",
                person_ref="p-alice00000000000000001",
                standing=PersonStanding.ACTIVE,
                roles=("member",),
                changed_at_utc=now,
            ),
        ],
        at=now,
    )
    people = PeopleDirectory(repo, team)
    catalog = load_catalog()
    unscoped_grants = [
        GrantV1(
            grant_id="blk_agent_unscoped",
            team_id=team,
            kind=GrantKind.BLOCK,
            subject=SubjectRefV1(kind=SubjectKind.TEAM, id=team),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:files"),
            level=AccessLevel.WRITE,
            granted_by=SubjectRefV1(kind=SubjectKind.AGENT, id="agent_1"),
            created_at_utc=now,
        ),
        GrantV1(
            grant_id="blk_agent_no_person",
            team_id=team,
            kind=GrantKind.BLOCK,
            subject=SubjectRefV1(kind=SubjectKind.TEAM, id=team),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:files"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id="root_req_99",
            granted_by=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="TeamLead"),
            created_at_utc=now,
        ),
    ]

    with caplog.at_level("WARNING"):
        body = build_block_list_body(team_id=team, grants=unscoped_grants, people=people, catalog=catalog, now=now)

    assert body["blocks"] == []
    assert "event=block_list_agent_block_unscoped" in caplog.text


# ---------------------------------------------------------------------------
# 3. TaskAccessListBuilder (three lists + one-time separation + local omission)
# ---------------------------------------------------------------------------


def test_task_access_list_builder_and_one_time_separation(tmp_path: Path) -> None:
    fx = _make_trust_fixture(tmp_path, host_tools=("fn:files", "fn:publishing", "cli:github"))
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "access.db")))
    repo = AccessRepository(storage)
    custody_repo = TeamCustodyRepository(storage)
    catalog = load_catalog()
    repo.replace_people(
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
    people = PeopleDirectory(repo, fx.team)
    access_svc = AccessService(
        store=repo,
        catalog=catalog,
        cedar=CedarAccessClient(),
        team_id=fx.team,
        agent_role_of=lambda t: AGENT_ROLE_TEAM_LEAD if t == "TeamLead" else AGENT_ROLE_WORKER,
        lead_agent_type="TeamLead",
        clock=lambda: fx.now,
    )

    # Grant reusable write on fn:files and fn:publishing to both researcher and Alice,
    # plus a one-time approval on cli:github with action_digest.
    for subj in (
        SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{fx.team}/researcher"),
        SubjectRefV1(kind=SubjectKind.USER, id="p_alice"),
    ):
        for tool_id in ("fn:files", "fn:publishing"):
            repo.create(
                GrantV1(
                    grant_id=f"gr_{subj.id.replace('/', '_')}_{tool_id.replace(':', '_')}",
                    team_id=fx.team,
                    kind=GrantKind.ACCESS,
                    subject=subj,
                    target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
                    level=AccessLevel.WRITE,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id="p_alice"),
                    created_at_utc=fx.now,
                )
            )
    repo.create(
        GrantV1(
            grant_id="gr_once_github",
            team_id=fx.team,
            kind=GrantKind.ACCESS,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{fx.team}/researcher"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="req_root_1",
            uses_remaining=1,
            for_person_id="p_alice",
            action_digest="a" * 64,
            custody_token=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id="p_alice"),
            created_at_utc=fx.now,
        )
    )

    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=fx.team,
            task_id="task_1",
            root_task_id="req_root_1",
            parent_task_id=None,
            request_id="req_root_1",
            task_number=1,
            origin="delegation",
            requester_id="lead-1",
            requester_target="agent",
            target_kind="pool",
            target_id="researcher",
            dispatch_message_id="msg_1",
            authority_token=None,
            person_ref="p-alice00000000000000001",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=fx.now + timedelta(days=2),
            now=fx.now,
        )
    )
    claim_out = custody_repo.process_claim(
        team_id=fx.team,
        task_id="task_1",
        claimant_agent_id="researcher-1",
        claimant_runtime_id="remote-worker-1",
        claimant_agent_type="researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "reconnection", "ends_at": format_timestamp(fx.now + timedelta(days=5))},
        now=fx.now,
    )
    assert claim_out.decision == "confirmed"
    row = claim_out.record
    assert row is not None and row.access_list_sequence == 1

    builder = TaskAccessListBuilder(
        team_id=fx.team,
        access_service_fn=lambda: access_svc,
        people=people,
        trust_fn=lambda: fx.persistent,
        installation_fn=lambda: fx.installation,
        clock=lambda: fx.now,
    )

    # Host certificate without `tools` (team-services) -> returns None (local DB mode).
    assert builder.host_tools_for_runtime("team-services") is None

    access_list = builder.build_for_custody_row(row, sequence=row.access_list_sequence, now=fx.now)
    assert access_list is not None
    assert access_list["sequence"] == 1
    assert access_list["holder"] == "researcher-1"
    assert access_list["task_id"] == "task_1"
    assert access_list["root_task_id"] == "req_root_1"
    assert access_list["person"] == "p-alice00000000000000001"
    assert access_list["runtime"] == "remote-worker-1"

    tools_by_id = {entry["tool_id"]: entry for entry in access_list["tools"]}
    # fn:files is in the standard tool set (full), fn:publishing carries fresh_check=True.
    assert tools_by_id["fn:files"] == {"tool_id": "fn:files", "level": "full", "fresh_check": False}
    assert tools_by_id["fn:publishing"]["tool_id"] == "fn:publishing"
    assert tools_by_id["fn:publishing"]["level"] in {"write", "full"}
    assert tools_by_id["fn:publishing"]["fresh_check"] is True
    # One-time grant must NOT inflate reusable tools!
    assert "cli:github" not in tools_by_id
    assert access_list["one_time"] == [
        {
            "approval_id": "gr_once_github",
            "tool_id": "cli:github",
            "level": "write",
            "action_digest": "a" * 64,
        }
    ]


# ---------------------------------------------------------------------------
# 4. Host-side RemoteAccessDecider (offline, fresh_check, blocks, one-time durability, rollback)
# ---------------------------------------------------------------------------


def test_remote_access_decider_enforces_all_11a13_invariants(tmp_path: Path) -> None:
    fx = _make_trust_fixture(tmp_path, host_tools=("fn:files", "fn:publishing", "cli:github"))
    stopped_people: list[tuple[str, str]] = []
    block_state = RemoteBlockListState(
        team_id=fx.team,
        trust=fx.persistent,
        on_person_stopped=lambda pref, standing: stopped_people.append((pref, standing)),
    )
    ledger_path = tmp_path / "one-time.db"
    ledger = OneTimeApprovalLedger(ledger_path)
    decider = RemoteAccessDecider(
        team_id=fx.team,
        runtime_id="remote-worker-1",
        host_tools_fn=lambda: certificate_tools(fx.host_cert),
        block_list_state=block_state,
        one_time_ledger=ledger,
        known_operations_fn=lambda tid: ("read_file", "write_file") if tid == "fn:files" else None,
        clock=lambda: fx.now,
    )

    valid_list = {
        "sequence": 2,
        "holder": "researcher-1",
        "task_id": "task_1",
        "root_task_id": "req_root_1",
        "person": "p-alice00000000000000001",
        "runtime": "remote-worker-1",
        "issued_at": format_timestamp(fx.now),
        "ends_at": format_timestamp(fx.now + timedelta(days=5)),
        "tools": [
            {"tool_id": "fn:files", "level": "write", "fresh_check": False},
            {"tool_id": "fn:publishing", "level": "write", "fresh_check": True},
        ],
        "one_time": [
            {
                "approval_id": "gr_once_github",
                "tool_id": "cli:github",
                "level": "write",
                "action_digest": "a" * 64,
            }
        ],
    }

    # Handler validation refuses tool outside host certificate.
    bad_tool_list = dict(valid_list, tools=[{"tool_id": "code:shell", "level": "read", "fresh_check": False}])
    with pytest.raises(FrameRefused) as refused:
        validate_task_access_list(
            bad_tool_list,
            host_tools=("fn:files", "fn:publishing", "cli:github"),
            expected_holder="researcher-1",
            expected_task_id="task_1",
            expected_runtime="remote-worker-1",
            expected_root_task_id="req_root_1",
            expected_person_ref="p-alice00000000000000001",
        )
    assert refused.value.code == "invalid_body"
    assert refused.value.at == "/body/access_list/tools/0/tool_id"

    assert decider.install_task_access_list(
        valid_list,
        expected_holder="researcher-1",
        expected_task_id="task_1",
        expected_root_task_id="req_root_1",
        expected_person_ref="p-alice00000000000000001",
    )
    # Lower sequence is ignored.
    assert not decider.install_task_access_list(
        dict(valid_list, sequence=1, tools=[]),
        expected_holder="researcher-1",
        expected_task_id="task_1",
        expected_root_task_id="req_root_1",
        expected_person_ref="p-alice00000000000000001",
    )

    # Without block list -> refuses everything.
    d0 = decider.decide(
        task_id="task_1",
        root_task_id="req_root_1",
        agent_id="researcher-1",
        agent_type="researcher",
        person_ref="p-alice00000000000000001",
        schedule_id=None,
        tool_id="fn:files",
        operation="read_file",
        level=AccessLevel.READ,
        now=fx.now,
    )
    assert not d0.allowed and d0.code == "block_list_missing_or_expired"

    # Install fresh block list (seq 10, valid 7 days).
    bl_seq10 = _sign_block_list(
        fx,
        body={"team": fx.team, "blocks": [], "people": []},
        sequence=10,
        issued_at=fx.now,
        expires_at=fx.now + timedelta(days=7),
    )
    block_state.ingest_bytes(bl_seq10, now=fx.now)

    # Both normal and fresh_check tools allowed while block list is fresh.
    assert decider.decide(
        task_id="task_1",
        root_task_id="req_root_1",
        agent_id="researcher-1",
        agent_type="researcher",
        person_ref="p-alice00000000000000001",
        schedule_id=None,
        tool_id="fn:publishing",
        operation="publish_single_page_site",
        level=AccessLevel.WRITE,
        now=fx.now + timedelta(minutes=5),
    ).allowed

    # Offline after 2 hours: normal tool runs, fresh_check tool waits for reconnect.
    offline_t = fx.now + timedelta(hours=2)
    assert decider.decide(
        task_id="task_1",
        root_task_id="req_root_1",
        agent_id="researcher-1",
        agent_type="researcher",
        person_ref="p-alice00000000000000001",
        schedule_id=None,
        tool_id="fn:files",
        operation="write_file",
        level=AccessLevel.WRITE,
        now=offline_t,
    ).allowed
    fresh_wait = decider.decide(
        task_id="task_1",
        root_task_id="req_root_1",
        agent_id="researcher-1",
        agent_type="researcher",
        person_ref="p-alice00000000000000001",
        schedule_id=None,
        tool_id="fn:publishing",
        operation="publish_single_page_site",
        level=AccessLevel.WRITE,
        now=offline_t,
    )
    assert not fresh_wait.allowed and fresh_wait.wait_for_fresh_block_list is True and fresh_wait.code == "fresh_check_stale"

    # Durable one-time approval: wrong digest refused, right digest consumed once,
    # same call_operation_id idempotent, second call_operation_id refused even after restart!
    assert not decider.decide(
        task_id="task_1",
        root_task_id="req_root_1",
        agent_id="researcher-1",
        agent_type="researcher",
        person_ref="p-alice00000000000000001",
        schedule_id=None,
        tool_id="cli:github",
        operation="pr.create",
        level=AccessLevel.WRITE,
        action_digest="b" * 64,
        call_operation_id="op_1",
        now=fx.now,
    ).allowed
    first_use = decider.decide(
        task_id="task_1",
        root_task_id="req_root_1",
        agent_id="researcher-1",
        agent_type="researcher",
        person_ref="p-alice00000000000000001",
        schedule_id=None,
        tool_id="cli:github",
        operation="pr.create",
        level=AccessLevel.WRITE,
        action_digest="a" * 64,
        call_operation_id="op_1",
        now=fx.now,
    )
    assert first_use.allowed and first_use.consumed_approval_id == "gr_once_github"
    # Same call_operation_id retries idempotently (Strands resume).
    assert decider.decide(
        task_id="task_1",
        root_task_id="req_root_1",
        agent_id="researcher-1",
        agent_type="researcher",
        person_ref="p-alice00000000000000001",
        schedule_id=None,
        tool_id="cli:github",
        operation="pr.create",
        level=AccessLevel.WRITE,
        action_digest="a" * 64,
        call_operation_id="op_1",
        now=fx.now,
    ).allowed
    # Simulate restart by opening a fresh OneTimeApprovalLedger on the same SQLite path.
    restarted_decider = RemoteAccessDecider(
        team_id=fx.team,
        runtime_id="remote-worker-1",
        host_tools_fn=lambda: certificate_tools(fx.host_cert),
        block_list_state=block_state,
        one_time_ledger=OneTimeApprovalLedger(ledger_path),
        clock=lambda: fx.now,
    )
    restarted_decider.install_task_access_list(
        valid_list,
        expected_holder="researcher-1",
        expected_task_id="task_1",
        expected_root_task_id="req_root_1",
        expected_person_ref="p-alice00000000000000001",
    )
    assert not restarted_decider.decide(
        task_id="task_1",
        root_task_id="req_root_1",
        agent_id="researcher-1",
        agent_type="researcher",
        person_ref="p-alice00000000000000001",
        schedule_id=None,
        tool_id="cli:github",
        operation="pr.create",
        level=AccessLevel.WRITE,
        action_digest="a" * 64,
        call_operation_id="op_2",
        now=fx.now,
    ).allowed

    # Block naming an operation unknown to the host's tool stops the whole tool;
    # and disabled person triggers on_person_stopped immediately.
    bl_seq11 = _sign_block_list(
        fx,
        body={
            "team": fx.team,
            "blocks": [
                {
                    "block_id": "blk_unknown_op",
                    "subject": {"kind": "team"},
                    "tool_id": "fn:files",
                    "operation": "removed_legacy_op",
                }
            ],
            "people": [{"person": "p-alice00000000000000001", "standing": "disabled"}],
        },
        sequence=11,
        issued_at=fx.now + timedelta(minutes=1),
        expires_at=fx.now + timedelta(days=7),
    )
    block_state.ingest_bytes(bl_seq11, now=fx.now + timedelta(minutes=1))
    assert stopped_people == [("p-alice00000000000000001", "disabled")]

    # Rollback to seq 10 must be refused even after reloading PersistentTrustStore from disk!
    reloaded_trust = PersistentTrustStore(
        TrustStore(
            fx.installation,
            (AuthorityKey(fx.installation, "auth-k1", fx.auth_key.public_key()),),
            partition_count=DEFAULT_PARTITION_COUNT,
        ),
        tmp_path / "trust-state.json",
    )
    for doc in (fx.ts_cert_doc, fx.host_cert_doc, fx.rev_doc):
        reloaded_trust.add(json.dumps(doc, separators=(",", ":")).encode("utf-8"), now=fx.now)
    with pytest.raises(FrameRefused) as replayed:
        reloaded_trust.verify_block_list(bl_seq10, team=fx.team, now=fx.now + timedelta(minutes=2))
    assert replayed.value.code == "replayed"

    # Unknown-operation block stops whole tool even for another active person.
    d_unknown_op = decider.decide(
        task_id="task_1",
        root_task_id="req_root_1",
        agent_id="researcher-1",
        agent_type="researcher",
        person_ref="p-other00000000000000004",
        schedule_id=None,
        tool_id="fn:files",
        operation="read_file",
        level=AccessLevel.READ,
        now=fx.now + timedelta(minutes=1),
    )
    assert not d_unknown_op.allowed and d_unknown_op.code == "blocked"


# ---------------------------------------------------------------------------
# 5. Live operator-mode NATS end-to-end: block_list watch + access_changed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_block_list_publish_watch_and_access_changed_over_nats(tmp_path: Path) -> None:
    import nats
    from nats.js.api import KeyValueConfig

    from protocol1_durable.durable_outbox import Protocol1DurableOutbox
    from custom_transport.protocol1.identity import HostIdentity, HostKeys

    fx = _make_trust_fixture(tmp_path, host_tools=("fn:files", "fn:publishing"))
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
    grant_files = GrantV1(
        grant_id="gr_files_worker",
        team_id=fx.team,
        kind=GrantKind.ACCESS,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{fx.team}/researcher"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:files"),
        level=AccessLevel.WRITE,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id="p_alice"),
        created_at_utc=fx.now,
    )
    grant_files_alice = GrantV1(
        grant_id="gr_files_alice",
        team_id=fx.team,
        kind=GrantKind.ACCESS,
        subject=SubjectRefV1(kind=SubjectKind.USER, id="p_alice"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:files"),
        level=AccessLevel.WRITE,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id="p_alice"),
        created_at_utc=fx.now,
    )
    access_repo.create(grant_files)
    access_repo.create(grant_files_alice)

    # Seed claimed remote task in custody_repo.
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=fx.team,
            task_id="task_live_1",
            root_task_id="req_live_1",
            parent_task_id=None,
            request_id="req_live_1",
            task_number=1,
            origin="delegation",
            requester_id="lead-1",
            requester_target="agent",
            target_kind="pool",
            target_id="researcher",
            dispatch_message_id="msg_live_1",
            authority_token=None,
            person_ref="p-alice00000000000000001",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=fx.now + timedelta(days=2),
            now=fx.now,
        )
    )
    claim_out = custody_repo.process_claim(
        team_id=fx.team,
        task_id="task_live_1",
        claimant_agent_id="researcher-1",
        claimant_runtime_id="remote-worker-1",
        claimant_agent_type="researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "reconnection", "ends_at": format_timestamp(fx.now + timedelta(days=5))},
        now=fx.now,
    )
    assert claim_out.record is not None

    ts_identity = HostIdentity(
        keys=HostKeys(
            runtime="team-services",
            key_id="ts-k1",
            application_key=fx.ts_key,
            nats_seed="SUAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        ),
        certificate=fx.ts_cert,
    )

    with _run_nats_server(tmp_path / "nats") as nats_url:
        nc = await nats.connect(nats_url)
        try:
            js = nc.jetstream()
            await js.create_key_value(config=KeyValueConfig(bucket=f"UA1_BLOCK_LIST_{fx.team}"))
            records = StateRecords(js, lambda: ts_identity, fx.persistent)

            outbox = Protocol1DurableOutbox(
                outbox_repo,
                lambda: None,  # verify committed outbox entry cleanly without partition stream setup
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
            notifier = TaskAccessListNotifier(
                team_id=fx.team,
                custody_repository=custody_repo,
                builder=builder,
                outbox_fn=lambda: outbox,
                installation_fn=lambda: fx.installation,
                clock=lambda: clock_box[0],
            )
            publisher = TeamBlockListPublisher(
                team_id=fx.team,
                access_repository=access_repo,
                people=people,
                catalog_fn=lambda: catalog,
                records_fn=lambda: records,
                on_access_version_changed=notifier.notify_changed_tasks,
                clock=lambda: clock_box[0],
            )

            # Remote host watcher on a separate PersistentTrustStore
            remote_store = PersistentTrustStore(
                TrustStore(
            fx.installation,
            (AuthorityKey(fx.installation, "auth-k1", fx.auth_key.public_key()),),
            partition_count=DEFAULT_PARTITION_COUNT,
        ),
                tmp_path / "remote-trust-state.json",
            )
            for doc in (fx.ts_cert_doc, fx.host_cert_doc, fx.rev_doc):
                remote_store.add(json.dumps(doc, separators=(",", ":")).encode("utf-8"), now=fx.now)
            stopped_event = asyncio.Event()
            stopped_people: list[tuple[str, str]] = []

            def _on_stop(pref: str, standing: str) -> None:
                stopped_people.append((pref, standing))
                stopped_event.set()

            remote_block_state = RemoteBlockListState(
                team_id=fx.team,
                trust=remote_store,
                on_person_stopped=_on_stop,
            )
            remote_records = StateRecords(js, lambda: ts_identity, remote_store)
            watcher = RemoteBlockListWatcher(
                team_id=fx.team,
                records_fn=lambda: remote_records,
                state=remote_block_state,
                clock=lambda: clock_box[0],
            )
            stop = asyncio.Event()
            watch_task = asyncio.create_task(watcher.run(stop))
            try:
                await publisher.prepare()
                for _ in range(40):
                    if remote_block_state.latest is not None:
                        break
                    await asyncio.sleep(0.05)
                assert remote_block_state.latest is not None
                first_seq = remote_block_state.latest.document.sequence

                # Now revoke fn:files grant, add a block, and disable Alice!
                clock_box[0] = fx.now + timedelta(seconds=10)
                access_repo.revoke(
                    grant_files.grant_id,
                    actor=SubjectRefV1(kind=SubjectKind.USER, id="p_alice"),
                    at=clock_box[0],
                )
                access_repo.replace_people(
                    fx.team,
                    [
                        TeamPersonV1(
                            team_id=fx.team,
                            person_id="p_alice",
                            person_ref="p-alice00000000000000001",
                            standing=PersonStanding.DISABLED,
                            roles=(),
                            changed_at_utc=clock_box[0],
                        )
                    ],
                    at=clock_box[0],
                )
                assert await publisher.maintain() is True
                await asyncio.wait_for(stopped_event.wait(), timeout=5.0)
                assert stopped_people == [("p-alice00000000000000001", "disabled")]
                assert remote_block_state.latest is not None
                assert remote_block_state.latest.document.sequence > first_seq

                # Verify access_changed custody.confirmed was committed to outbox with NO authority token.
                pending_entries = outbox_repo.list_due(f"team_services:{fx.team}", now_utc=clock_box[0] + timedelta(seconds=5), limit=20)
                access_changed = [
                    json.loads(e.primary_frame_text)
                    for e in pending_entries
                    if e.kind == "custody.confirmed" and json.loads(e.primary_frame_text)["body"]["reason"] == "access_changed"
                ]
                assert len(access_changed) == 1
                frame = access_changed[0]
                assert "authority" not in frame
                assert frame["body"]["access_list"]["sequence"] >= 2
                assert frame["body"]["access_list"]["tools"] == []
            finally:
                stop.set()
                watch_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await watch_task
        finally:
            await nc.close()
