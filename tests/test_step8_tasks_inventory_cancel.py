"""Unit and SQLite/PostgreSQL storage tests for Step 8 Checkpoint 1a:

- Shared stop state machine extraction (C06): ``record_task_stop_copy`` / ``record_service_task_stop`` /
  ``depart_person_tasks`` share one transactional transition and one post-commit finalizer.
- ``depart_person_tasks`` + ``TeamCustodyService.depart_person`` stop-before-forget (C01):
  withdraws queued tasks and sends signed ``task.stop`` to claimed root + worker holders instead of
  clearing holders before ``people.set_standing`` runs.
- ``TeamTaskStopper`` and ``TaskOperations`` (``tasks.inventory`` with Decision 78 schedule action types
  and ``tasks.cancel`` with stream withdrawal, child tree stops, CommandOnce idempotency, and
  ``access_control.ownership`` / ``access_control.people`` scoping) (A1, C06, C07).
- ``team_services.process.team_operations`` registration of ``tasks.inventory`` and ``tasks.cancel``.

Step 8 Checkpoint 2 adds:

- C09: ``tasks.inventory`` shows each root's blocker, real latest activity and
  ``objective_work_session_id`` from the shared ``team_services.task_activity`` read (a waiting
  root with a pending access request, a pending clarifying question, the generic waiting text).
- C10: a repeated ``tasks.cancel`` whose first run withdrew everything before its reply was
  stored answers from the restart barriers, and a stop reply that cannot be stored is still sent.
- C11: a root claimed by the lead counts as unconfirmed, not cancelled.
- C12: a service stop of a missing row answers ``not_found`` and records no early stop.
"""

from __future__ import annotations

import asyncio
import json
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from access_control.people_directory import PeopleDirectory
from runtime_settings.instance_config import GatewayInstanceConfig
from ua_kernel.durable_owner_scope import manager_durable_scope_id
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccessRequestV1,
    PersonStanding,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
    TeamPersonV1,
)
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, PlanStatus, ScheduleManagementClass, SystemScheduleKind
from custom_messages.records.plans import PlanRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, sign_frame, verify_frame
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import AuthorityKey, TrustStore, sign_state
from custom_transport.protocol1.authority_tokens import command_token
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.identity import HostIdentity, HostKeys
from custom_transport.protocol1.live import build_frame
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.plan_repository import create_plan_repository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_fsm import (
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_COMPLETED,
    STATE_QUEUED,
    STATE_WITHDRAWN,
)
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.custody import TeamCustodyService, forwarded_stop_id
from team_services.process import team_operations
from team_services.stream_withdrawal import StreamWithdrawalService
from team_services.task_activity import TaskActivityReader
from runtime_settings.task_blocker_rules import ACCESS_REQUESTS_BLOCKER, WAITING_BLOCKER
from team_services.tasks import TASK_KINDS, TaskOperations, TeamTaskStopper
from team_services.team_view import TeamViewTaskWriter
from custom_messages.team_view_keys import team_view_task_key
from tests.message_contract_support import NOW as FIXTURE_NOW
from tests.test_pinned_memory_stale_edits import BACKENDS
from tests.test_pinned_memory_stale_edits import _storage as backend_storage
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM, _FakeClock
from tests.protocol1_custody_support import (
    FakeStreamNats as _FakeStreamNats,
    WatchableJetStream as _WatchableJetStream,
    WatchableStateRecords as _WatchableStateRecords,
)

NOW = FIXTURE_NOW
PARTITIONS = 16


DEFINITION_SHA = "a" * 43


def _issue_host(
    *,
    auth_priv: Ed25519PrivateKey,
    store: TrustStore,
    runtime: str,
    roles: tuple[str, ...],
    now: datetime,
) -> HostIdentity:
    priv = Ed25519PrivateKey.generate()
    keys = HostKeys(
        runtime=runtime,
        key_id=f"{runtime}-k1",
        application_key=priv,
        nats_seed=secrets.token_bytes(32),
    )
    issued = now - timedelta(hours=1)
    expires = now + timedelta(days=30)
    doc = sign_state(
        {
            "record": "certificate",
            "protocol": PROTOCOL,
            "key": f"host.{INSTALLATION}.{runtime}.1",
            "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "auth-k1"},
            "sequence": 1,
            "issued_at": format_timestamp(issued),
            "expires_at": format_timestamp(expires),
            "body": {
                "certificate_id": f"cert.{runtime}.1",
                "installation": INSTALLATION,
                "runtime": runtime,
                "membership_epoch": 1,
                "revocation_epoch": 1,
                "teams": [TEAM],
                "roles": list(roles),
                "agent_types": [],
                "session_limit": 8,
                "connection_class": "connected",
                "protocol": PROTOCOL,
                "deployment": "local",
                "application_key": {"key_id": keys.key_id, "public_key": keys.public_key_text},
                "nats_public_key": keys.nats_public_key,
                "profile_sha256": DEFINITION_SHA,
                "issued_at": format_timestamp(issued),
                "expires_at": format_timestamp(expires),
            },
        },
        auth_priv,
    )
    store.add(json.dumps(doc).encode("utf-8"), now=now)
    cert = store.host_certificate(INSTALLATION, runtime, 1)
    assert cert is not None
    return HostIdentity(keys, cert)


def _setup_env(storage: StorageSettings, tmp_path: Path) -> dict[str, Any]:
    clock = _FakeClock(NOW)
    auth_priv = Ed25519PrivateKey.generate()
    auth_pub = auth_priv.public_key()
    store = TrustStore(
        INSTALLATION,
        [AuthorityKey(INSTALLATION, "auth-k1", auth_pub)],
        partition_count=PARTITIONS,
    )
    rev_doc = sign_state(
        {
            "record": "revocations",
            "protocol": PROTOCOL,
            "key": f"revocations.{INSTALLATION}",
            "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "auth-k1"},
            "sequence": 1,
            "issued_at": format_timestamp(clock.now - timedelta(minutes=1)),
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
    services_id = _issue_host(
        auth_priv=auth_priv,
        store=store,
        runtime="team-services",
        roles=("team_services", "scheduler"),
        now=clock.now,
    )
    gw_id = _issue_host(
        auth_priv=auth_priv,
        store=store,
        runtime="gateway-1",
        roles=("gateway",),
        now=clock.now,
    )
    other_gw_id = _issue_host(
        auth_priv=auth_priv,
        store=store,
        runtime="gateway-2",
        roles=("gateway",),
        now=clock.now,
    )
    trust = PersistentTrustStore(store, tmp_path / f"trust_{secrets.token_hex(4)}.json")

    access_repo = AccessRepository(storage)
    alice_ref = "p-alice11111111111111111"
    bob_ref = "p-bob2222222222222222222"
    admin_ref = "p-admin33333333333333333"
    disabled_ref = "p-disab44444444444444444"
    for person_id, person_ref, standing, roles in (
        ("usr_alice", alice_ref, PersonStanding.ACTIVE, ("member",)),
        ("usr_bob", bob_ref, PersonStanding.ACTIVE, ("member",)),
        ("usr_admin", admin_ref, PersonStanding.ACTIVE, ("admin",)),
        ("usr_disabled", disabled_ref, PersonStanding.DISABLED, ()),
    ):
        access_repo.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=person_id,
                person_ref=person_ref,
                standing=standing,
                roles=roles,
                changed_at_utc=clock.now,
            )
        )
    people = PeopleDirectory(access_repo, TEAM)

    js = _WatchableJetStream()
    records = _WatchableStateRecords(js, lambda: services_id, trust)
    stream_nats = _FakeStreamNats()
    custody_repo = TeamCustodyRepository(storage)
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        lambda: js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: services_id,
        clock=lambda: clock.now,
    )
    team_view = TeamViewTaskWriter(
        team_id=TEAM,
        records_fn=lambda: records,
        repository=custody_repo,
        clock=lambda: clock.now,
    )
    stream_withdrawal = StreamWithdrawalService(
        team_id=TEAM,
        nc_fn=lambda: stream_nats,
        partition_count_fn=lambda: PARTITIONS,
    )
    custody_service = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=team_view,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        people=people,
        stream_withdrawal=stream_withdrawal,
        clock=lambda: clock.now,
    )
    runtime_state_repo = create_runtime_state_repository(storage_settings=storage)
    schedule_store = ScheduleStore(storage_settings=storage, default_cron_timezone="UTC")
    plan_repo = create_plan_repository(storage_settings=storage)
    stopper = TeamTaskStopper(
        team_id=TEAM,
        custody_repository=custody_repo,
        custody_service=custody_service,
        people=people,
        runtime_state_repository=runtime_state_repo,
        clock=lambda: clock.now,
    )
    activity = TaskActivityReader(
        team_id=TEAM,
        held_records=runtime_state_repo,
        access_requests=access_repo,
        clock=lambda: clock.now,
    )
    ops = TaskOperations(
        team_id=TEAM,
        custody_repository=custody_repo,
        custody_service=custody_service,
        stopper=stopper,
        people=people,
        schedule_store=schedule_store,
        plan_repository=plan_repo,
        activity=activity,
        lead_agent_type="TeamArchitect",
        clock=lambda: clock.now,
    )

    receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services")

    def verify_cmd(
        kind: str,
        body: Mapping[str, Any],
        *,
        person_ref: str,
        sender: HostIdentity = gw_id,
        token_signer: Optional[HostIdentity] = None,
    ) -> Any:
        signer = token_signer or sender
        tok = command_token(
            signer,
            team=TEAM,
            command_id=str(body["request_id"]),
            person_ref=person_ref,
            issued=clock.now,
        )
        subject = f"ua.v1.{TEAM}.{sender.certificate.runtime}.svc.team"
        unsigned = build_frame(
            kind,
            dict(body),
            {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            issuer=sender.issuer(TEAM),
            issued=clock.now,
            subject=subject,
            authority=tok,
        )
        signed = sign_frame(unsigned, sender.keys.application_key)
        return verify_frame(
            json.dumps(signed, separators=(",", ":")).encode("utf-8"),
            trust=trust.store,
            receiver=receiver,
            arrived_on=subject,
            now=clock.now,
            replay=lambda _key: None,
        )

    return {
        "clock": clock,
        "access_repo": access_repo,
        "people": people,
        "alice_ref": alice_ref,
        "bob_ref": bob_ref,
        "admin_ref": admin_ref,
        "disabled_ref": disabled_ref,
        "gw_id": gw_id,
        "other_gw_id": other_gw_id,
        "services_id": services_id,
        "js": js,
        "stream_nats": stream_nats,
        "custody_repo": custody_repo,
        "outbox_repo": outbox_repo,
        "custody_service": custody_service,
        "runtime_state_repo": runtime_state_repo,
        "schedule_store": schedule_store,
        "plan_repo": plan_repo,
        "stopper": stopper,
        "activity": activity,
        "ops": ops,
        "verify_cmd": verify_cmd,
        "outbox": outbox,
        "trust": trust,
        "storage": storage,
    }


def _seed_task(
    repo: TeamCustodyRepository,
    *,
    task_id: str,
    root_task_id: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    person_ref: Optional[str],
    now: datetime,
    target_kind: str = "agent",
    target_id: str = "lead_1",
    conversation_id: Optional[str] = None,
    delivery_ref: Optional[str] = None,
    objective_id: Optional[str] = None,
    claim_by: Optional[tuple[str, str, str]] = None,
    complete: bool = False,
) -> None:
    root_id = root_task_id or task_id
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=task_id,
            root_task_id=root_id,
            parent_task_id=parent_task_id,
            request_id=f"req_{task_id}",
            task_number=1 if parent_task_id is None else 2,
            origin="person_request" if parent_task_id is None else "delegation",
            requester_id="web" if parent_task_id is None else "lead_1",
            requester_target="edge" if parent_task_id is None else "agent",
            target_kind=target_kind,
            target_id=target_id,
            dispatch_message_id=f"msg_{task_id}",
            authority_token={"token_id": f"tok_{task_id}"},
            person_ref=person_ref,
            schedule_id=None,
            objective_id=objective_id,
            delivery_ref=delivery_ref,
            conversation_id=conversation_id,
            copy_expires_at=now + timedelta(hours=1),
            now=now,
        )
    )
    if claim_by is not None:
        agent_id, agent_type, role = claim_by
        res = repo.process_claim(
            team_id=TEAM,
            task_id=task_id,
            claimant_agent_id=agent_id,
            claimant_runtime_id=f"rt_{agent_id}",
            claimant_agent_type=agent_type,
            claimant_roles=frozenset({"lead_host" if role == "lead" else "worker_host"}),
            claimant_agent_types=frozenset({agent_type}),
            claimant_session_role=role,
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=now,
        )
        assert res.decision == "confirmed"
        if complete:
            done = repo.record_task_result_copy(
                team_id=TEAM,
                task_id=task_id,
                sender_agent_id=agent_id,
                sender_is_team_services=False,
                outcome_state="completed",
                outcome_custody_token=1,
                now=now + timedelta(seconds=1),
            )
            assert done.applied and done.record is not None and done.record.state == STATE_COMPLETED


def _save_held_records(
    runtime_repo: Any,
    *,
    owner_agent_id: str,
    task_id: str,
    task: Optional[Mapping[str, Any]] = None,
    queries: Optional[list[Mapping[str, Any]]] = None,
    blocker: Optional[Mapping[str, Any]] = None,
    pauses: Optional[list[Mapping[str, Any]]] = None,
) -> None:
    """Write a holder's saved records of one task as its snapshot save would (``runtime_snapshot_layout``)."""

    from storage.runtime_snapshot_layout import canonical_json, payload_digest

    records: list[tuple[str, str, Any]] = []
    if task is not None:
        records.append(("tasks", task_id, task))
    if queries is not None:
        records.append(("task_queries", task_id, queries))
    if blocker is not None:
        records.append(("human_interaction_blockers", task_id, blocker))
    for pause in pauses or []:
        records.append(("recoverable_pause_records", str(pause["pause_id"]), pause))
    p = runtime_repo._dialect.bind
    with runtime_repo._connect() as conn:
        for section, record_id, payload in records:
            text = canonical_json(payload)
            conn.execute(
                f"INSERT INTO active_task_runtime_records "
                f"(owner_agent_id, section, record_id, payload_json, payload_digest) VALUES ({p}, {p}, {p}, {p}, {p})",
                (owner_agent_id, section, record_id, text, payload_digest(text)),
            )
        conn.commit()


def _saved_task(
    task_id: str,
    *,
    state: str,
    history: Optional[list[Mapping[str, Any]]] = None,
    task_state: Optional[list[tuple[str, str]]] = None,
    objective_work_session_id: Optional[str] = None,
) -> dict[str, Any]:
    """A ``TaskSnapshotRecord``-shaped saved task with the fields the activity read uses."""

    meta: dict[str, Any] = {"conversation_id": "conv"}
    if objective_work_session_id is not None:
        meta["objective_work_session_id"] = objective_work_session_id
    return {
        "task_id": task_id,
        "state": state,
        "task": {
            "task_id": task_id,
            "task_state": [list(item) for item in (task_state or [])],
            "execution_history": list(history or []),
        },
        "meta": meta,
    }


def _access_request(request_id: str, *, task_id: str, person_id: str, now: datetime) -> AccessRequestV1:
    return AccessRequestV1(
        request_id=request_id,
        team_id=TEAM,
        requester_agent_id="worker_1",
        requester_agent_type="Researcher",
        person_id=person_id,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/Researcher"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=AccessLevel.WRITE,
        reason="Needs schedules",
        task_id=task_id,
        status=AccessRequestStatus.WAITING,
        created_at_utc=now,
    )


def _list_outbox_stops(outbox_repo: Protocol1DurableOutboxRepository, owner_scope: str) -> list[dict[str, Any]]:
    p = outbox_repo.dialect.bind
    with outbox_repo._connect() as conn:  # type: ignore[attr-defined]
        rows = conn.execute(
            f"SELECT kind, correlation_json, primary_frame_text FROM protocol1_durable_outbox "
            f"WHERE owner_scope = {p} AND kind = {p} ORDER BY created_at_utc ASC, message_id ASC",
            (owner_scope, "task.stop"),
        ).fetchall()
    return [
        {
            "kind": str(row["kind"]),
            "correlation": json.loads(str(row["correlation_json"] or "{}")),
            "body": json.loads(str(row["primary_frame_text"]))["body"],
        }
        for row in rows
    ]


def _seed_schedule(
    store: ScheduleStore,
    *,
    schedule_id: str,
    owner_id: Optional[str],
    name: str,
    next_fire_at: str,
    enabled: bool = True,
    objective_id: Optional[str] = None,
    system_kind: Optional[SystemScheduleKind] = None,
) -> None:
    meta = MessageMeta(
        conversation_id=f"conv_{schedule_id}",
        gateway_context=(
            GatewayContext(
                channel="web",
                canonical_user_id=owner_id,
                session_key=f"web:{owner_id}",
                team_id=TEAM,
            )
            if owner_id is not None
            else None
        ),
    )
    sched = ScheduledMessage(
        schedule_id=schedule_id,
        schedule_name=name,
        owner_canonical_user_id=owner_id,
        claim_team_id=TEAM,
        target_routing_key="TeamArchitect",
        payload=Task(
            task_id=f"task_{schedule_id}",
            task_type=MessageMetaType.REQUEST,
            problem_statement=f"Run {name}",
        ),
        payload_meta=meta,
        schedule_type="interval",
        interval_seconds=3600,
        next_fire_at=next_fire_at,
        enabled=enabled,
        objective_id=objective_id,
        management_class=(
            ScheduleManagementClass.SYSTEM if system_kind is not None else ScheduleManagementClass.USER
        ),
        system_schedule_kind=system_kind,
    )
    store.add(sched)


@pytest.mark.parametrize("backend", BACKENDS)
def test_tasks_inventory_roots_children_schedules_pagination_and_scoping(
    backend: str, tmp_path: Path
) -> None:
    """A1 / Decision 78 / C07: tasks.inventory lists open roots, children, plans, and owned schedules."""

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = env["ops"]
        plan_repo = env["plan_repo"]
        schedule_store: ScheduleStore = env["schedule_store"]
        clock: _FakeClock = env["clock"]

        # Alice has two open roots (newest root_2, older root_1) and one finished root_done.
        _seed_task(
            repo,
            task_id="root_1",
            person_ref=env["alice_ref"],
            now=clock.now,
            conversation_id="conv_a1",
            objective_id="obj_a1",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="child_1a",
            root_task_id="root_1",
            parent_task_id="root_1",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
            target_kind="pool",
            target_id="Researcher",
            claim_by=("worker_1", "Researcher", "worker"),
        )
        _seed_task(
            repo,
            task_id="child_1b",
            root_task_id="root_1",
            parent_task_id="root_1",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=2),
            target_kind="pool",
            target_id="Writer",
        )
        _seed_task(
            repo,
            task_id="child_1c_done",
            root_task_id="root_1",
            parent_task_id="root_1",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=3),
            target_kind="pool",
            target_id="Analyst",
            claim_by=("worker_2", "Analyst", "worker"),
            complete=True,
        )
        _seed_task(
            repo,
            task_id="root_2",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=10),
            conversation_id="conv_a2",
        )
        _seed_task(
            repo,
            task_id="root_done",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=20),
            claim_by=("lead_1", "TeamArchitect", "lead"),
            complete=True,
        )
        # Bob's open root and a system task must never leak into Alice's OR Admin's inventory.
        _seed_task(
            repo,
            task_id="root_bob",
            person_ref=env["bob_ref"],
            now=clock.now + timedelta(seconds=30),
            conversation_id="conv_bob",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="root_sys",
            person_ref=None,
            now=clock.now + timedelta(seconds=31),
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )

        # Plan attached to root_1 under durable manager scope.
        scope = manager_durable_scope_id(team_id=TEAM, named_agent_type="TeamArchitect")
        assert scope is not None
        plan_repo.save_plan(
            PlanRecord(
                plan_id="plan_a1",
                root_task_id="root_1",
                owner_agent_id=scope,
                team_id=TEAM,
                plan_summary="Research plan",
                status=PlanStatus.ACTIVE,
            )
        )

        # Schedules: Alice's schedule, Bob's schedule, and an unowned system schedule.
        _seed_schedule(
            schedule_store,
            schedule_id="sched_alice_1",
            owner_id="usr_alice",
            name="Morning brief",
            next_fire_at=format_timestamp(clock.now + timedelta(hours=1)),
            enabled=True,
            objective_id="obj_a1",
        )
        _seed_schedule(
            schedule_store,
            schedule_id="sched_bob_1",
            owner_id="usr_bob",
            name="Bob private schedule",
            next_fire_at=format_timestamp(clock.now + timedelta(hours=2)),
            enabled=True,
        )
        _seed_schedule(
            schedule_store,
            schedule_id="sched_sys_1",
            owner_id=None,
            name="System upkeep",
            next_fire_at=format_timestamp(clock.now + timedelta(hours=3)),
            enabled=True,
            system_kind=SystemScheduleKind.INTERNAL_IMPROVEMENT,
        )

        async def _run() -> None:
            # 1. DOC-1: combined sequence [root_1, root_2, sched_alice_1] sorted ascending by id; total=3.
            # Page 1 (offset=0, limit=1, child_limit=2) -> root_1 with plan_id and paginated children.
            frame_p1 = env["verify_cmd"](
                "tasks.inventory",
                {"request_id": "inv_1", "offset": 0, "limit": 1, "child_offset": 0, "child_limit": 2},
                person_ref=env["alice_ref"],
            )
            r1 = await ops.handle(frame_p1)
            assert r1["outcome"] == "ok"
            assert r1["total"] == 3
            assert r1["next_offset"] == 1
            assert r1["schedules"] == []
            root_1 = r1["roots"][0]
            assert root_1["root_task_id"] == "root_1"
            assert root_1["plan_id"] == "plan_a1"
            assert root_1["conversation_id"] == "conv_a1"
            assert root_1["objective_id"] == "obj_a1"
            assert root_1["children_total"] == 3
            assert root_1["next_child_offset"] == 2
            assert [c["task_id"] for c in root_1["children"]] == ["child_1a", "child_1b"]
            assert root_1["children"][0]["agent_id"] == "worker_1"
            assert root_1["children"][0]["agent_type"] == "Researcher"
            assert root_1["children"][1]["agent_type"] == "Writer"
            assert root_1["children"][1]["state"] == "not_started"

            # 2. Child page 2 of root_1 shows finished child_1c_done.
            frame_p1c = env["verify_cmd"](
                "tasks.inventory",
                {"request_id": "inv_1c", "offset": 0, "limit": 1, "child_offset": 2, "child_limit": 2},
                person_ref=env["alice_ref"],
            )
            r1c = await ops.handle(frame_p1c)
            assert [c["task_id"] for c in r1c["roots"][0]["children"]] == ["child_1c_done"]
            assert r1c["roots"][0]["children"][0]["state"] == "completed"
            assert "next_child_offset" not in r1c["roots"][0]

            # 3. Page 2 (offset=1, limit=2) -> root_2 AND sched_alice_1, finishing the combined sequence.
            frame_p2 = env["verify_cmd"](
                "tasks.inventory",
                {"request_id": "inv_2", "offset": 1, "limit": 2, "child_offset": 0, "child_limit": 2},
                person_ref=env["alice_ref"],
            )
            r2 = await ops.handle(frame_p2)
            assert r2["outcome"] == "ok"
            assert r2["total"] == 3
            assert "next_offset" not in r2
            assert [item["root_task_id"] for item in r2["roots"]] == ["root_2"]
            assert r2["roots"][0]["state"] == "not_started"
            assert len(r2["schedules"]) == 1
            sched = r2["schedules"][0]
            assert sched["schedule_id"] == "sched_alice_1"
            assert sched["action"] == {"type": "task"}
            assert sched["name"] == "Morning brief"
            assert sched["enabled"] is True
            assert sched["objective_id"] == "obj_a1"

            # 4. Admin sees ONLY their own private work (empty), never Alice's or Bob's tasks/schedules.
            frame_admin = env["verify_cmd"](
                "tasks.inventory",
                {"request_id": "inv_admin", "offset": 0, "limit": 20, "child_offset": 0, "child_limit": 20},
                person_ref=env["admin_ref"],
            )
            r_admin = await ops.handle(frame_admin)
            assert r_admin["outcome"] == "ok"
            assert r_admin["roots"] == []
            assert r_admin["schedules"] == []
            assert r_admin["total"] == 0

            # 5. Disabled caller is refused with runtime_error.
            frame_dis = env["verify_cmd"](
                "tasks.inventory",
                {"request_id": "inv_dis", "offset": 0, "limit": 10, "child_offset": 0, "child_limit": 10},
                person_ref=env["disabled_ref"],
            )
            r_dis = await ops.handle(frame_dis)
            assert r_dis["outcome"] == "runtime_error"

            # 6. Command token signed by another gateway runtime is refused with FrameRefused(bad_authority).
            frame_spoof = env["verify_cmd"](
                "tasks.inventory",
                {"request_id": "inv_spoof", "offset": 0, "limit": 10, "child_offset": 0, "child_limit": 10},
                person_ref=env["alice_ref"],
                sender=env["gw_id"],
                token_signer=env["other_gw_id"],
            )
            with pytest.raises(FrameRefused) as exc_bad:
                await ops.handle(frame_spoof)
            assert exc_bad.value.code == "bad_authority"

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_tasks_cancel_tree_withdrawal_stop_signals_idempotency_and_cross_person_refusal(
    backend: str, tmp_path: Path
) -> None:
    """A1 / C06: tasks.cancel stops root + children, withdraws queued work, enforces idempotency and ownership."""

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        outbox_repo: Protocol1DurableOutboxRepository = env["outbox_repo"]
        runtime_repo = env["runtime_state_repo"]
        stream_nats: _FakeStreamNats = env["stream_nats"]
        ops: TaskOperations = env["ops"]
        clock: _FakeClock = env["clock"]

        # Alice tree 1: claimed root + claimed child + queued pool child.
        _seed_task(
            repo,
            task_id="root_a",
            person_ref=env["alice_ref"],
            now=clock.now,
            conversation_id="conv_a",
            delivery_ref="dr_alice_0000000000000001",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="child_claimed",
            root_task_id="root_a",
            parent_task_id="root_a",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
            target_kind="pool",
            target_id="Researcher",
            conversation_id="conv_a",
            claim_by=("worker_1", "Researcher", "worker"),
        )
        _seed_task(
            repo,
            task_id="child_queued",
            root_task_id="root_a",
            parent_task_id="root_a",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=2),
            target_kind="pool",
            target_id="Writer",
            conversation_id="conv_a",
        )
        # Seed queued pool message in fake NATS stream to verify physical stream withdrawal.
        stream_nats.add_message(
            f"UA1_POOL_WORK_{TEAM}",
            seq=11,
            subject=f"ua.v1.{TEAM}.lead-host.work.pool.Writer",
            frame={"protocol": PROTOCOL, "kind": "task.request", "body": {"task_id": "child_queued"}},
        )

        # Alice tree 2 (different conversation + delivery_ref) and Bob tree (different owner).
        _seed_task(
            repo,
            task_id="root_a2",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=5),
            conversation_id="conv_a2",
            delivery_ref="dr_alice_0000000000000002",
        )
        _seed_task(
            repo,
            task_id="root_bob",
            person_ref=env["bob_ref"],
            now=clock.now + timedelta(seconds=6),
            conversation_id="conv_bob",
            delivery_ref="dr_bob_000000000000000001",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )

        async def _run() -> None:
            # 1. Cross-person refusal: Bob AND Admin cannot cancel Alice's task (no existence leakage).
            for ref, req_id in ((env["bob_ref"], "can_bob_cross"), (env["admin_ref"], "can_admin_cross")):
                cross_frame = env["verify_cmd"](
                    "tasks.cancel",
                    {"request_id": req_id, "selector": {"by": "task", "task_id": "root_a"}},
                    person_ref=ref,
                )
                cross_reply = await ops.handle(cross_frame)
                assert cross_reply["outcome"] == "no_matching_work"
            assert repo.get(TEAM, "root_a").stop_requested is False  # type: ignore[union-attr]
            assert repo.get(TEAM, "child_queued").state == STATE_QUEUED  # type: ignore[union-attr]

            # 2. Alice cancels by naming child_claimed -> stops entire root_a execution graph!
            cancel_frame = env["verify_cmd"](
                "tasks.cancel",
                {
                    "request_id": "can_alice_1",
                    "reason": "User cancelled tree",
                    "selector": {"by": "task", "task_id": "child_claimed"},
                },
                person_ref=env["alice_ref"],
            )
            reply = await ops.handle(cancel_frame)
            assert reply["outcome"] == "ok"
            assert reply["all_confirmed"] is True
            # C11: only the withdrawn queued child is cancelled for certain; the root claimed by the
            # lead and the claimed worker child were only sent task.stop, so both are unconfirmed.
            assert reply["receipts"] == [
                {
                    "root_task_id": "root_a",
                    "cancelled_task_count": 1,
                    "stop_signals_sent": 2,
                    "unconfirmed_worker_count": 2,
                    "state": "confirmed",
                }
            ]

            # Queued child was withdrawn in custody AND deleted from UA1_POOL_WORK stream.
            q_row = repo.get(TEAM, "child_queued")
            assert q_row is not None and q_row.state == STATE_WITHDRAWN
            assert (f"UA1_POOL_WORK_{TEAM}", 11) in stream_nats.delete_requests

            # Claimed root and claimed child stay STATE_CLAIMED with stop_requested_at + holder intact.
            root_row = repo.get(TEAM, "root_a")
            child_row = repo.get(TEAM, "child_claimed")
            assert root_row is not None and root_row.state == STATE_CLAIMED and root_row.stop_requested
            assert root_row.holder_agent_id == "lead_1" and root_row.custody_token == 1
            assert child_row is not None and child_row.state == STATE_CLAIMED and child_row.stop_requested
            assert child_row.holder_agent_id == "worker_1" and child_row.custody_token == 1

            # Both signed task.stop frames were persisted in durable outbox with deterministic stop_ids.
            stop_entries = _list_outbox_stops(outbox_repo, f"team_services:{TEAM}")
            assert len(stop_entries) == 2
            by_task = {e["correlation"]["task_id"]: e["body"] for e in stop_entries}
            assert by_task["root_a"]["stop_id"] == forwarded_stop_id("can_alice_1", "lead_1")
            assert by_task["root_a"]["cascade_to_subtasks"] is True
            assert by_task["child_claimed"]["stop_id"] == forwarded_stop_id(
                "can_alice_1:child_claimed", "worker_1"
            )
            assert by_task["child_claimed"]["cascade_to_subtasks"] is True

            # Restart cancellation barriers persisted for all three tasks.
            for tid in ("root_a", "child_claimed", "child_queued"):
                assert runtime_repo.get_task_cancellation(team_id=TEAM, task_id=tid) is not None

            # Unrelated Alice tree 2 and Bob's tree remain untouched.
            assert repo.get(TEAM, "root_a2").state == STATE_QUEUED  # type: ignore[union-attr]
            assert repo.get(TEAM, "root_bob").stop_requested is False  # type: ignore[union-attr]

            # 3. Idempotent retry returns exact stored reply and inserts zero extra outbox entries.
            retry_reply = await ops.handle(cancel_frame)
            assert retry_reply == reply
            assert len(_list_outbox_stops(outbox_repo, f"team_services:{TEAM}")) == 2

            # 4. Another person reusing Alice's request_id gets runtime_error (OutcomeKeyTaken), never Alice's reply.
            bob_reuse = env["verify_cmd"](
                "tasks.cancel",
                {"request_id": "can_alice_1", "selector": {"by": "all"}},
                person_ref=env["bob_ref"],
            )
            reuse_reply = await ops.handle(bob_reuse)
            assert reuse_reply["outcome"] == "runtime_error"

            # 5. Delivery selector withdraws root_a2 cleanly.
            deliv_frame = env["verify_cmd"](
                "tasks.cancel",
                {
                    "request_id": "can_alice_deliv",
                    "selector": {"by": "delivery", "delivery_ref": "dr_alice_0000000000000002"},
                },
                person_ref=env["alice_ref"],
            )
            deliv_reply = await ops.handle(deliv_frame)
            assert deliv_reply["outcome"] == "ok" and deliv_reply["all_confirmed"] is True
            assert deliv_reply["receipts"][0]["root_task_id"] == "root_a2"
            assert deliv_reply["receipts"][0]["stop_signals_sent"] == 0
            assert repo.get(TEAM, "root_a2").state == STATE_WITHDRAWN  # type: ignore[union-attr]

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_depart_person_stops_claimed_root_and_worker_before_forgetting_holders(
    backend: str, tmp_path: Path
) -> None:
    """C01 / C06: depart_person_tasks sends signed task.stop to claimed root & worker and withdraws queued work.

    Reproduces the gateway's real order (team.delete_person_data -> depart_person, then
    people.set_standing -> TeamTaskStopper.stop_for_person) and verifies neither order loses task.stop.
    """

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        outbox_repo: Protocol1DurableOutboxRepository = env["outbox_repo"]
        custody_service: TeamCustodyService = env["custody_service"]
        stopper: TeamTaskStopper = env["stopper"]
        stream_nats: _FakeStreamNats = env["stream_nats"]
        js: _WatchableJetStream = env["js"]
        clock: _FakeClock = env["clock"]

        _seed_task(
            repo,
            task_id="dep_root",
            person_ref=env["alice_ref"],
            now=clock.now,
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="dep_worker",
            root_task_id="dep_root",
            parent_task_id="dep_root",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
            target_kind="pool",
            target_id="Researcher",
            claim_by=("worker_1", "Researcher", "worker"),
        )
        _seed_task(
            repo,
            task_id="dep_queued",
            root_task_id="dep_root",
            parent_task_id="dep_root",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=2),
            target_kind="pool",
            target_id="Writer",
        )
        stream_nats.add_message(
            f"UA1_POOL_WORK_{TEAM}",
            seq=42,
            subject=f"ua.v1.{TEAM}.lead-host.work.pool.Writer",
            frame={"protocol": PROTOCOL, "kind": "task.request", "body": {"task_id": "dep_queued"}},
        )

        async def _run() -> None:
            # Step 1: team.delete_person_data calls custody_service.depart_person FIRST.
            count = await custody_service.depart_person(env["alice_ref"], now=clock.now + timedelta(seconds=5))
            assert count == 3

            # Queued child is withdrawn + deleted from pool stream + KV entry deleted.
            q_row = repo.get(TEAM, "dep_queued")
            assert q_row is not None and q_row.state == STATE_WITHDRAWN and q_row.authority_token is None
            assert (f"UA1_POOL_WORK_{TEAM}", 42) in stream_nats.delete_requests
            bucket_name = f"UA1_TEAM_VIEW_{TEAM}"
            if bucket_name in js.buckets:
                assert team_view_task_key(TEAM, "dep_queued") not in js.buckets[bucket_name].entries

            # Claimed root and worker KEEP holder & custody_token, set stop_requested_at, scrub authority_token,
            # and atomically enqueue signed task.stop frames!
            for tid, holder in (("dep_root", "lead_1"), ("dep_worker", "worker_1")):
                row = repo.get(TEAM, tid)
                assert row is not None
                assert row.state == STATE_CLAIMED
                assert row.stop_requested is True
                assert row.holder_agent_id == holder
                assert row.custody_token == 1
                assert row.authority_token is None

            stops_after_depart = _list_outbox_stops(outbox_repo, f"team_services:{TEAM}")
            assert {e["correlation"]["task_id"] for e in stops_after_depart} == {"dep_root", "dep_worker"}
            assert {e["correlation"]["holder"] for e in stops_after_depart} == {"lead_1", "worker_1"}

            # Step 2: people.set_standing runs TeamTaskStopper.stop_for_person AFTER depart_person ->
            # claimed holders are still visible and restart barriers are persisted cleanly!
            receipts = await stopper.stop_for_person(
                "usr_alice",
                command_id="stand_1",
                reason="Person disabled by administrator.",
            )
            assert len(receipts) == 1
            assert receipts[0]["root_task_id"] == "dep_root"
            assert receipts[0]["stop_signals_sent"] == 2
            assert receipts[0]["state"] == "confirmed"

            # Step 3: When holders answer task.stop with cancelled task.result, custody closes cleanly.
            for tid, holder in (("dep_root", "lead_1"), ("dep_worker", "worker_1")):
                res = repo.record_task_result_copy(
                    team_id=TEAM,
                    task_id=tid,
                    sender_agent_id=holder,
                    sender_is_team_services=False,
                    outcome_state="cancelled",
                    outcome_custody_token=1,
                    now=clock.now + timedelta(seconds=10),
                )
                assert res.applied and res.record is not None and res.record.state == STATE_CANCELLED

        asyncio.run(_run())


def test_tasks_cancel_reports_barrier_not_saved_while_still_sending_stops(tmp_path: Path) -> None:
    """When restart barrier persistence fails, active stop signals still go out and state='barrier_not_saved'."""

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "barrier.db")))
    env = _setup_env(storage, tmp_path)
    repo: TeamCustodyRepository = env["custody_repo"]
    outbox_repo: Protocol1DurableOutboxRepository = env["outbox_repo"]
    clock: _FakeClock = env["clock"]

    _seed_task(
        repo,
        task_id="root_barrier",
        person_ref=env["alice_ref"],
        now=clock.now,
        claim_by=("lead_1", "TeamArchitect", "lead"),
    )

    class _FailingRuntimeRepo:
        def record_task_cancellations(self, **kwargs: Any) -> None:
            _ = kwargs
            raise RuntimeError("simulated sqlite disk full")

    failing_stopper = TeamTaskStopper(
        team_id=TEAM,
        custody_repository=repo,
        custody_service=env["custody_service"],
        people=env["people"],
        runtime_state_repository=_FailingRuntimeRepo(),  # type: ignore[arg-type]
        clock=lambda: clock.now,
    )
    failing_ops = TaskOperations(
        team_id=TEAM,
        custody_repository=repo,
        custody_service=env["custody_service"],
        stopper=failing_stopper,
        people=env["people"],
        clock=lambda: clock.now,
    )

    async def _run() -> None:
        frame = env["verify_cmd"](
            "tasks.cancel",
            {"request_id": "can_barrier_1", "selector": {"by": "task", "task_id": "root_barrier"}},
            person_ref=env["alice_ref"],
        )
        reply = await failing_ops.handle(frame)
        assert reply["outcome"] == "ok"
        assert reply["all_confirmed"] is False
        assert reply["receipts"][0]["state"] == "barrier_not_saved"
        assert reply["receipts"][0]["stop_signals_sent"] == 1
        assert len(_list_outbox_stops(outbox_repo, f"team_services:{TEAM}")) == 1

    asyncio.run(_run())


def test_team_operations_registers_task_inventory_and_cancel(tmp_path: Path) -> None:
    """team_services/process.py registers tasks.inventory and tasks.cancel when host is present."""

    cfg = GatewayInstanceConfig(instance_name="test-instance", instance_root=str(tmp_path))
    fake_host = SimpleNamespace(live=None, records=None, nc=None, refresh_trust=None)
    families = team_operations(cfg, lambda: datetime.now(timezone.utc), host=fake_host)  # type: ignore[arg-type]
    registered = {kind for family in families for kind in family.handlers}
    for kind in TASK_KINDS:
        assert kind in registered


@pytest.mark.parametrize("backend", BACKENDS)
def test_tasks_cancel_conversation_all_and_objective_selectors(backend: str, tmp_path: Path) -> None:
    """A1 / C07: conversation, all, and objective stop selectors stay strictly caller-scoped on SQLite & Postgres."""

    from team_services.people import CommandPerson

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = env["ops"]
        stopper: TeamTaskStopper = env["stopper"]
        clock: _FakeClock = env["clock"]

        _seed_task(
            repo,
            task_id="root_conv1",
            person_ref=env["alice_ref"],
            now=clock.now,
            conversation_id="conv_target",
        )
        _seed_task(
            repo,
            task_id="root_obj1",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
            conversation_id="conv_other",
            objective_id="obj_target",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="root_all_left",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=2),
            conversation_id="conv_left",
        )
        _seed_task(
            repo,
            task_id="root_bob_obj",
            person_ref=env["bob_ref"],
            now=clock.now + timedelta(seconds=3),
            conversation_id="conv_target",
            objective_id="obj_target",
        )

        async def _run() -> None:
            # 1. Conversation selector stops only Alice's conv_target root, never Bob's matching conversation_id.
            conv_frame = env["verify_cmd"](
                "tasks.cancel",
                {"request_id": "can_conv_1", "selector": {"by": "conversation", "conversation_id": "conv_target"}},
                person_ref=env["alice_ref"],
            )
            r_conv = await ops.handle(conv_frame)
            assert r_conv["outcome"] == "ok" and [x["root_task_id"] for x in r_conv["receipts"]] == ["root_conv1"]
            assert repo.get(TEAM, "root_conv1").state == STATE_WITHDRAWN  # type: ignore[union-attr]
            assert repo.get(TEAM, "root_bob_obj").state == STATE_QUEUED  # type: ignore[union-attr]

            # 2. stop_by_objective stops only Alice's obj_target root, never Bob's matching objective_id.
            alice_cmd = CommandPerson(
                person_id="usr_alice",
                team_id=TEAM,
                roles=("member",),
            )
            obj_receipts = await stopper.stop_by_objective(
                "obj_target",
                person=alice_cmd,
                command_id="obj_stop_1",
                reason="Objective paused",
            )
            assert [x["root_task_id"] for x in obj_receipts] == ["root_obj1"]
            assert repo.get(TEAM, "root_obj1").stop_requested is True  # type: ignore[union-attr]
            assert repo.get(TEAM, "root_bob_obj").state == STATE_QUEUED  # type: ignore[union-attr]

            # 3. by="all" stops Alice's remaining open work (root_all_left + claimed root_obj1), never Bob's.
            all_frame = env["verify_cmd"](
                "tasks.cancel",
                {"request_id": "can_all_1", "selector": {"by": "all"}},
                person_ref=env["alice_ref"],
            )
            r_all = await ops.handle(all_frame)
            assert r_all["outcome"] == "ok"
            assert {x["root_task_id"] for x in r_all["receipts"]} == {"root_all_left", "root_obj1"}
            assert repo.get(TEAM, "root_all_left").state == STATE_WITHDRAWN  # type: ignore[union-attr]
            assert repo.get(TEAM, "root_bob_obj").state == STATE_QUEUED  # type: ignore[union-attr]

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_tasks_inventory_shows_blockers_latest_activity_and_work_session(backend: str, tmp_path: Path) -> None:
    """C09: each root shows what it waits for, its real latest activity and objective_work_session_id."""

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = env["ops"]
        clock: _FakeClock = env["clock"]
        runtime_repo = env["runtime_state_repo"]
        access_repo: AccessRepository = env["access_repo"]

        # Root A: claimed by the lead and waiting; its worker child asked for access in the Inbox.
        _seed_task(
            repo, task_id="root_wait", person_ref=env["alice_ref"], now=clock.now,
            conversation_id="conv_w", objective_id="obj_w", claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo, task_id="child_wait", root_task_id="root_wait", parent_task_id="root_wait",
            person_ref=env["alice_ref"], now=clock.now + timedelta(seconds=1), target_kind="pool",
            target_id="Researcher", claim_by=("worker_1", "Researcher", "worker"),
        )
        _save_held_records(
            runtime_repo, owner_agent_id="lead_1", task_id="root_wait",
            task=_saved_task(
                "root_wait",
                state="waiting",
                history=[
                    {"timestamp": (clock.now - timedelta(minutes=5)).isoformat(), "summary": "Planned the work."},
                    {"timestamp": (clock.now - timedelta(minutes=1)).isoformat(), "summary": "Delegated research."},
                ],
                objective_work_session_id="ows_1",
            ),
        )
        access_repo.create_request(_access_request("areq_1", task_id="child_wait", person_id="usr_alice", now=clock.now))

        # Root B: the lead asked the person a clarifying question; the question wins over a timed wait.
        _seed_task(
            repo, task_id="root_question", person_ref=env["alice_ref"], now=clock.now + timedelta(seconds=2),
            conversation_id="conv_q", claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _save_held_records(
            runtime_repo, owner_agent_id="lead_1", task_id="root_question",
            task=_saved_task("root_question", state="waiting"),
            queries=[{"query_type": "request", "message": "Which quarter should the report cover?"}],
            blocker={"kind": "timed_wait", "interrupt_id": "i1", "minutes": 5, "reason": "cool down",
                     "resume_at": (clock.now + timedelta(minutes=5)).isoformat()},
        )

        # Root C: queued, nobody holds it, its progress says waiting: the generic waiting text.
        _seed_task(
            repo, task_id="root_generic", person_ref=env["alice_ref"], now=clock.now + timedelta(seconds=3),
            conversation_id="conv_g", claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        progressed = repo.record_task_progress_or_account_copy(
            team_id=TEAM, task_id="root_generic", sender_agent_id="lead_1", custody_token=1,
            progress_state="waiting", now=clock.now + timedelta(seconds=4),
        )
        assert progressed.applied

        # Root D: paused recoverably; the pause's reason is the blocker.
        _seed_task(
            repo, task_id="root_paused", person_ref=env["alice_ref"], now=clock.now + timedelta(seconds=5),
            conversation_id="conv_p", claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _save_held_records(
            runtime_repo, owner_agent_id="lead_1", task_id="root_paused",
            task=_saved_task("root_paused", state="paused"),
            pauses=[{"task_id": "root_paused", "pause_id": "pause_1", "trigger": "tool_budget", "status": "pending",
                     "created_at": clock.now.isoformat(), "friendly_reason": "The tool budget ran out; continue?"}],
        )

        async def _run() -> None:
            frame = env["verify_cmd"](
                "tasks.inventory",
                {"request_id": "inv_c09", "offset": 0, "limit": 20, "child_offset": 0, "child_limit": 20},
                person_ref=env["alice_ref"],
            )
            reply = await ops.handle(frame)
            assert reply["outcome"] == "ok"
            roots = {root["root_task_id"]: root for root in reply["roots"]}

            waiting = roots["root_wait"]
            assert waiting["state"] == "waiting"
            assert waiting["blocker"] == {"type": "inline", "text": ACCESS_REQUESTS_BLOCKER.format(ids="areq_1")}
            assert waiting["latest_activity"] == "Delegated research."
            assert waiting["latest_activity_at"] == format_timestamp(clock.now - timedelta(minutes=1))
            assert waiting["objective_work_session_id"] == "ows_1"

            assert roots["root_question"]["blocker"]["text"] == "Which quarter should the report cover?"
            assert roots["root_generic"]["state"] == "waiting"
            assert roots["root_generic"]["blocker"]["text"] == WAITING_BLOCKER
            assert roots["root_paused"]["blocker"]["text"] == "The tool budget ran out; continue?"
            assert "objective_work_session_id" not in roots["root_question"]

            # Bob never sees Alice's blockers.
            bob_frame = env["verify_cmd"](
                "tasks.inventory",
                {"request_id": "inv_c09_bob", "offset": 0, "limit": 20, "child_offset": 0, "child_limit": 20},
                person_ref=env["bob_ref"],
            )
            assert (await ops.handle(bob_frame))["roots"] == []

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_tasks_cancel_repeat_after_unstored_reply_answers_from_barriers(backend: str, tmp_path: Path) -> None:
    """C10: a repeat whose first run withdrew everything before storing its reply is not answered no_matching_work."""

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = env["ops"]
        stopper: TeamTaskStopper = env["stopper"]
        clock: _FakeClock = env["clock"]
        _seed_task(repo, task_id="root_p", person_ref=env["alice_ref"], now=clock.now, conversation_id="conv_p")
        _seed_task(
            repo, task_id="child_p", root_task_id="root_p", parent_task_id="root_p", person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1), target_kind="pool", target_id="Writer",
        )
        _seed_task(
            repo, task_id="root_claimed", person_ref=env["alice_ref"], now=clock.now + timedelta(seconds=2),
            conversation_id="conv_c", claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        from team_services.people import CommandPerson

        alice = CommandPerson(person_id="usr_alice", team_id=TEAM, roles=("member",))

        async def _run() -> None:
            # The first run stopped everything, then the team services restarted before storing its reply.
            first = await stopper.stop_matching(
                person=alice, selector={"by": "conversation", "conversation_id": "conv_p"},
                command_id="can_partial", reason="stop",
            )
            assert first[0]["cancelled_task_count"] == 2
            assert repo.get(TEAM, "root_p").state == STATE_WITHDRAWN  # type: ignore[union-attr]

            frame = env["verify_cmd"](
                "tasks.cancel",
                {"request_id": "can_partial", "selector": {"by": "conversation", "conversation_id": "conv_p"}},
                person_ref=env["alice_ref"],
            )
            repeat = await ops.handle(frame)
            assert repeat == {
                "outcome": "ok",
                "receipts": [
                    {
                        "root_task_id": "root_p",
                        "cancelled_task_count": 2,
                        "stop_signals_sent": 0,
                        "unconfirmed_worker_count": 0,
                        "state": "confirmed",
                    }
                ],
                "all_confirmed": True,
            }
            # The rebuilt reply is stored now: a further repeat gets the same answer.
            assert await ops.handle(frame) == repeat

            # Another person reusing the command id over a fresh run never sees Alice's barriers.
            bob_frame = env["verify_cmd"](
                "tasks.cancel",
                {"request_id": "can_partial_bob", "selector": {"by": "all"}},
                person_ref=env["bob_ref"],
            )
            assert (await ops.handle(bob_frame))["outcome"] == "no_matching_work"
            assert stopper.rebuild_receipts(command_id="can_partial", person_id="usr_bob") == []

            # A stop reply that cannot be stored is still sent: the stops happened.
            def _store_fails(*_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError("simulated outcome store outage")

            original = repo.save_command_outcome
            repo.save_command_outcome = _store_fails  # type: ignore[method-assign]
            try:
                claimed_frame = env["verify_cmd"](
                    "tasks.cancel",
                    {"request_id": "can_unstored", "selector": {"by": "task", "task_id": "root_claimed"}},
                    person_ref=env["alice_ref"],
                )
                unstored = await ops.handle(claimed_frame)
            finally:
                repo.save_command_outcome = original  # type: ignore[method-assign]
            assert unstored["outcome"] == "ok"
            # C11: the root claimed by the lead was only sent task.stop, so it is unconfirmed.
            assert unstored["receipts"][0]["cancelled_task_count"] == 0
            assert unstored["receipts"][0]["unconfirmed_worker_count"] == 1
            # Its repeat finds the claimed root still open and signals it again (holders ignore repeats).
            again = await ops.handle(claimed_frame)
            assert again["outcome"] == "ok" and again["receipts"][0]["stop_signals_sent"] == 1

        asyncio.run(_run())


def test_service_stop_of_missing_row_is_not_found_without_early_stop(tmp_path: Path) -> None:
    """C12: the unused early-stop option is gone; a missing row answers not_found and records nothing."""

    import inspect

    from storage.team_custody_repository import TEAM_EARLY_STOPS_TABLE

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c12.db")))
    repo = TeamCustodyRepository(storage)
    assert "record_early_stop_if_missing" not in inspect.signature(repo.record_service_task_stop).parameters
    assert "record_early_stop_if_missing" not in inspect.signature(TeamCustodyService.stop_task_from_service).parameters
    result = repo.record_service_task_stop(team_id=TEAM, task_id="task_missing", stop_id="stop_missing", now=NOW)
    assert result.action == "not_found" and result.record is None
    with repo._connect() as conn:
        count = conn.execute(f"SELECT COUNT(*) FROM {TEAM_EARLY_STOPS_TABLE}").fetchone()[0]
    assert count == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_c16_tasks_cancel_partial_retry_merges_mixed_queued_and_claimed_barriers(
    backend: str, tmp_path: Path
) -> None:
    """C16: an unstored retry after a partial crash merges already-withdrawn roots and children from barriers."""

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = env["ops"]
        stopper: TeamTaskStopper = env["stopper"]
        clock: _FakeClock = env["clock"]
        from team_services.people import CommandPerson

        alice = CommandPerson(person_id="usr_alice", team_id=TEAM, roles=("member",))

        # Scenario A: two roots matching selector={"by": "all"} — one queued (withdrawn on attempt 1),
        # one claimed (still open on retry) with a queued child (withdrawn on attempt 1).
        _seed_task(repo, task_id="root_q", person_ref=env["alice_ref"], now=clock.now, conversation_id="conv_m1")
        _seed_task(
            repo,
            task_id="root_c",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
            conversation_id="conv_m2",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="child_c_q",
            root_task_id="root_c",
            parent_task_id="root_c",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=2),
            target_kind="pool",
            target_id="Writer",
            conversation_id="conv_m2",
        )

        async def _run() -> None:
            # Attempt 1 stops both trees (withdrawing root_q and child_c_q, signalling root_c),
            # then crashes before saving operation_outcomes.
            first = await stopper.stop_matching(
                person=alice,
                selector={"by": "all"},
                command_id="can_mixed_retry",
                reason="stop all",
            )
            assert len(first) == 2
            assert repo.get(TEAM, "root_q").state == STATE_WITHDRAWN  # type: ignore[union-attr]
            assert repo.get(TEAM, "child_c_q").state == STATE_WITHDRAWN  # type: ignore[union-attr]
            assert repo.get(TEAM, "root_c").state == STATE_CLAIMED  # type: ignore[union-attr]

            # Attempt 2 arrives at tasks.cancel with the same request_id (no stored outcome yet).
            retry_frame = env["verify_cmd"](
                "tasks.cancel",
                {"request_id": "can_mixed_retry", "selector": {"by": "all"}},
                person_ref=env["alice_ref"],
            )
            reply = await ops.handle(retry_frame)
            assert reply["outcome"] == "ok"
            assert reply["all_confirmed"] is True
            by_root = {item["root_task_id"]: item for item in reply["receipts"]}
            assert set(by_root) == {"root_c", "root_q"}
            assert by_root["root_q"] == {
                "root_task_id": "root_q",
                "cancelled_task_count": 1,
                "stop_signals_sent": 0,
                "unconfirmed_worker_count": 0,
                "state": "confirmed",
            }
            assert by_root["root_c"] == {
                "root_task_id": "root_c",
                "cancelled_task_count": 1,
                "stop_signals_sent": 1,
                "unconfirmed_worker_count": 1,
                "state": "confirmed",
            }

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_f8_tasks_inventory_combined_pagination_past_100_schedules(backend: str, tmp_path: Path) -> None:
    """F8 / DOC-1: tasks.inventory pages [roots..., schedules...] sorted asc by id with no 100-schedule cap."""

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = env["ops"]
        schedule_store: ScheduleStore = env["schedule_store"]
        clock: _FakeClock = env["clock"]

        for idx in (3, 1, 2):
            _seed_task(
                repo,
                task_id=f"root_{idx:03d}",
                person_ref=env["alice_ref"],
                now=clock.now + timedelta(seconds=idx),
            )
        for idx in range(105):
            _seed_schedule(
                schedule_store,
                schedule_id=f"sched_{idx:03d}",
                owner_id="usr_alice",
                name=f"Job {idx:03d}",
                next_fire_at=format_timestamp(clock.now + timedelta(hours=1)),
                enabled=True,
            )

        async def _run() -> None:
            collected_roots: list[str] = []
            collected_schedules: list[str] = []
            offset = 0
            pages = 0
            while True:
                pages += 1
                frame = env["verify_cmd"](
                    "tasks.inventory",
                    {"request_id": f"inv_big_{pages}", "offset": offset, "limit": 50, "child_offset": 0, "child_limit": 10},
                    person_ref=env["alice_ref"],
                )
                reply = await ops.handle(frame)
                assert reply["outcome"] == "ok"
                assert reply["total"] == 108
                collected_roots.extend(item["root_task_id"] for item in reply["roots"])
                collected_schedules.extend(item["schedule_id"] for item in reply["schedules"])
                if "next_offset" not in reply:
                    break
                assert reply["next_offset"] > offset
                offset = int(reply["next_offset"])
            assert pages == 3
            assert collected_roots == ["root_001", "root_002", "root_003"]
            assert collected_schedules == [f"sched_{idx:03d}" for idx in range(105)]

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_f13_tasks_cancel_does_not_cache_failed_receipts_and_counts_concurrent_barriers(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F13 / CON-5: failed receipts stay uncached in CommandOnce, and concurrent retries count own-barrier stops."""

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        custody_service = env["custody_service"]
        ops: TaskOperations = env["ops"]
        stopper: TeamTaskStopper = env["stopper"]
        clock: _FakeClock = env["clock"]

        _seed_task(repo, task_id="root_f13", person_ref=env["alice_ref"], now=clock.now)
        _seed_task(
            repo,
            task_id="child_f13",
            root_task_id="root_f13",
            parent_task_id="root_f13",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
        )

        orig_stop = custody_service.stop_task_from_service
        fail_once = {"flag": True}

        async def _flaky_stop(task_id: str, **kwargs: Any) -> Any:
            if fail_once["flag"] and task_id == "child_f13":
                fail_once["flag"] = False
                raise RuntimeError("transient jetstream outage")
            return await orig_stop(task_id, **kwargs)

        monkeypatch.setattr(custody_service, "stop_task_from_service", _flaky_stop)

        async def _run() -> None:
            frame = env["verify_cmd"](
                "tasks.cancel",
                {"request_id": "req_f13_retry", "selector": {"by": "task", "task_id": "root_f13"}},
                person_ref=env["alice_ref"],
            )
            r1 = await ops.handle(frame)
            assert r1["outcome"] == "ok"
            assert r1["all_confirmed"] is False
            assert r1["receipts"][0]["state"] == "failed"

            # Same request_id retry MUST NOT serve cached state="failed"; it retries and confirms!
            r2 = await ops.handle(frame)
            assert r2["outcome"] == "ok"
            assert r2["all_confirmed"] is True
            assert r2["receipts"][0]["state"] == "confirmed"
            assert r2["receipts"][0]["cancelled_task_count"] == 2

            # Concurrent retry simulation: open_rows discovered before sibling withdrew them -> already_terminal
            # rows whose barrier belongs to this command_id are still counted.
            _seed_task(repo, task_id="root_f13_conc", person_ref=env["alice_ref"], now=clock.now)
            row = repo.get(TEAM, "root_f13_conc")
            assert row is not None
            # Sibling already withdrew row and wrote barrier for req_f13_conc.
            await orig_stop("root_f13_conc", stop_id="req_f13_conc", reason="stop", cascade_to_subtasks=True, now=clock.now)
            receipt = await stopper.stop_root_tree(
                root_task_id="root_f13_conc",
                open_rows=[row],
                canonical_user_id="usr_alice",
                command_id="req_f13_conc",
                reason="stop",
            )
            assert receipt["state"] == "confirmed"
            assert receipt["cancelled_task_count"] == 1

        asyncio.run(_run())
