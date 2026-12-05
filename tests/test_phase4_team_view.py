"""Tests for Phase 4 Step 1 A2: Full 5-entry UA1_TEAM_VIEW_<team> writer."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import jsonschema
import pytest
from referencing import Registry, Resource

from access_control.people_directory import PeopleDirectory
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.enums import ObjectiveHorizon, ObjectivePriority, ObjectiveStatus
from custom_messages.records.objectives import ObjectiveRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.models import TeamViewStateAdapter
from custom_transport.protocol1.team_agents import READER_STOPPED, TeamAgent
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.durable_owner_scope_repository import create_durable_owner_scope_repository
from storage.objective_repository import create_objective_repository
from storage.plan_repository import create_plan_repository
from storage.team_custody_repository import (
    NewTaskCustodyRequest,
    TEAM_CUSTODY_TABLE,
    TeamCustodyRepository,
)
from team_services.custody import TeamCustodyService
from team_services.objectives import ObjectiveOperations
from team_services.team_view import (
    OPEN_OBJECTIVE_TEAM_VIEW_STATES,
    TEAM_VIEW_RECORD,
    TeamViewWriter,
    roster_availability_for_agent_state,
    team_view_objective_key,
    team_view_request_key,
    team_view_roster_key,
    team_view_task_key,
    team_view_topologies_key,
)
from tests.message_contract_support import CONTRACT, NOW as FIXTURE_NOW
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _build_trust_and_hosts,
    _FakeClock,
    example_identity,
)
from tests.test_step7a_gateway_team_view import (
    _WatchableJetStream,
    _WatchableStateRecords,
)

NOW = FIXTURE_NOW
_PERSON_ALICE_ID = "u_alice_canonical"
_PERSON_ALICE_REF = "p-aliceOpaqueRef00000001"
_PERSON_BOB_ID = "u_bob_canonical"
_PERSON_BOB_REF = "p-bobOpaqueRef0000000002"
_PERSON_NOREF_ID = "u_noref_canonical"


def _team_view_schema_validator() -> jsonschema.Draft202012Validator:
    schemas_dir = CONTRACT / "schemas"
    common_schema = json.loads((schemas_dir / "common.schema.json").read_text(encoding="utf-8"))
    team_view_schema = json.loads((schemas_dir / "state" / "team_view.schema.json").read_text(encoding="utf-8"))
    registry = Registry().with_resources(
        [
            (common_schema["$id"], Resource.from_contents(common_schema)),
            (team_view_schema["$id"], Resource.from_contents(team_view_schema)),
        ]
    )
    return jsonschema.Draft202012Validator(team_view_schema, registry=registry)


class _FakeTeamAgents:
    """In-memory stand-in for ``TeamAgents`` driving ``TeamViewWriter`` roster tests."""

    def __init__(self) -> None:
        self.ready = asyncio.Event()
        self.running = True
        self._live: dict[str, TeamAgent] = {}
        self._departed: dict[str, TeamAgent] = {}
        self._reasons: dict[str, str] = {}
        self._left_for_good: set[str] = set()
        self._listeners: list[Callable[[frozenset[str]], None]] = []

    def live(self) -> Mapping[str, TeamAgent]:
        return dict(self._live)

    def agent(self, agent_id: str) -> Optional[TeamAgent]:
        return self._live.get(agent_id)

    def lead(self) -> Optional[TeamAgent]:
        leads = [item for item in self._live.values() if item.is_lead]
        return leads[0] if len(leads) == 1 else None

    def departed_agent(self, agent_id: str) -> Optional[TeamAgent]:
        return self._departed.get(agent_id)

    def departure_reason(self, agent_id: str) -> Optional[str]:
        return self._reasons.get(agent_id)

    def left_for_good(self, agent_id: str) -> bool:
        return agent_id in self._left_for_good

    def listen(self, listener: Callable[[frozenset[str]], None]) -> None:
        self._listeners.append(listener)

    def set_live(self, item: TeamAgent, *, notify: bool = True) -> None:
        self._live[item.agent] = item
        self._departed.pop(item.agent, None)
        self._reasons.pop(item.agent, None)
        self._left_for_good.discard(item.agent)
        if notify:
            self._notify(frozenset({item.agent}))

    def drop_temporarily(self, agent_id: str, *, reason: str = "host_unavailable") -> None:
        last = self._live.pop(agent_id, None)
        if last is not None:
            self._departed[agent_id] = last
        self._reasons[agent_id] = reason
        self._left_for_good.discard(agent_id)
        self._notify(frozenset({agent_id}))

    def leave_for_good(self, agent_id: str, *, reason: str = "session_closed") -> None:
        last = self._live.pop(agent_id, None)
        if last is not None:
            self._departed[agent_id] = last
        self._reasons[agent_id] = reason
        self._left_for_good.add(agent_id)
        self._notify(frozenset({agent_id}))

    def stop_reader(self) -> None:
        ids = frozenset(self._live.keys())
        for aid in ids:
            self._reasons[aid] = READER_STOPPED
        self._live.clear()
        self._notify(ids)

    def _notify(self, changed: frozenset[str]) -> None:
        for listener in list(self._listeners):
            listener(changed)


class _CountingWatchableStateRecords(_WatchableStateRecords):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.put_counts: dict[str, int] = {}

    async def put(self, record: str, key: str, value: bytes, *, last_revision: Optional[int] = None) -> int:
        self.put_counts[key] = self.put_counts.get(key, 0) + 1
        return await super().put(record, key, value, last_revision=last_revision)


def _make_storage(tmp_path: Path) -> StorageSettings:
    return StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / "team.db")),
    )


def _seed_people(access_repo: AccessRepository, *, now: datetime) -> PeopleDirectory:
    access_repo.replace_people(
        TEAM,
        [
            TeamPersonV1(
                team_id=TEAM,
                person_id=_PERSON_ALICE_ID,
                standing=PersonStanding.ACTIVE,
                roles=["member"],
                display_name="Alice",
                person_ref=_PERSON_ALICE_REF,
                changed_at_utc=now,
            ),
            TeamPersonV1(
                team_id=TEAM,
                person_id=_PERSON_BOB_ID,
                standing=PersonStanding.ACTIVE,
                roles=["member"],
                display_name="Bob",
                person_ref=_PERSON_BOB_REF,
                changed_at_utc=now,
            ),
        ],
        at=now,
    )
    return PeopleDirectory(access_repo, TEAM)


def _make_objective(
    objective_id: str,
    *,
    owner_canonical_user_id: Optional[str] = _PERSON_ALICE_ID,
    title: str = "Track deployment readiness",
    status: ObjectiveStatus = ObjectiveStatus.ACTIVE,
    updated_at: Optional[datetime] = None,
) -> ObjectiveRecord:
    ts = format_timestamp(updated_at or NOW)
    return ObjectiveRecord(
        objective_id=objective_id,
        owner_agent_id=f"manager_scope:{TEAM}:TeamLead",
        owner_agent_name="TeamLead",
        team_id=TEAM,
        owner_named_agent_type="TeamLead",
        owner_canonical_user_id=owner_canonical_user_id,
        title=title,
        desired_outcome="Complete the tracked milestone cleanly.",
        why="Exercise team_view objective publication and lifecycle.",
        status=status,
        horizon=ObjectiveHorizon.FINITE,
        priority=ObjectivePriority.NORMAL,
        created_at=ts,
        updated_at=ts,
    )


def _make_agent(
    agent_id: str,
    *,
    agent_type: str = "Developer",
    display_name: Optional[str] = "Dev One",
    state: str = "idle",
    accepting_work: bool = True,
    is_lead: bool = False,
    since: Optional[datetime] = None,
    session: str = "s-1",
    requests: tuple[str, ...] = (),
) -> TeamAgent:
    return TeamAgent(
        agent=agent_id,
        agent_type=agent_type,
        display_name=display_name,
        state=state,
        accepting_work=accepting_work,
        since=since or NOW,
        host="worker-host-1",
        session=session,
        is_lead=is_lead,
        requests=requests,
    )


def _setup_writer_env(
    tmp_path: Path,
    *,
    objective_sync_interval_seconds: float = 0.05,
) -> dict[str, Any]:
    clock = _FakeClock(NOW)
    trust, _gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    services_id = example_identity("team-services-1", "test-services-key-1", 2)
    persistent_trust = PersistentTrustStore(trust, tmp_path / "ts-trust.json")
    js = _WatchableJetStream()
    records = _CountingWatchableStateRecords(js, lambda: services_id, persistent_trust)
    storage = _make_storage(tmp_path)
    custody_repo = TeamCustodyRepository(storage)
    objective_repo = create_objective_repository(storage_settings=storage)
    access_repo = AccessRepository(storage)
    people = _seed_people(access_repo, now=NOW)
    team_agents = _FakeTeamAgents()
    team_agents.ready.set()
    writer = TeamViewWriter(
        team_id=TEAM,
        records_fn=lambda: records,
        repository=custody_repo,
        team_agents=team_agents,
        objective_repository=objective_repo,
        people=people,
        objective_sync_interval_seconds=objective_sync_interval_seconds,
        clock=clock,
    )
    bucket_name = f"UA1_TEAM_VIEW_{TEAM}"
    return {
        "clock": clock,
        "trust": trust,
        "js": js,
        "records": records,
        "storage": storage,
        "custody_repo": custody_repo,
        "objective_repo": objective_repo,
        "access_repo": access_repo,
        "people": people,
        "team_agents": team_agents,
        "writer": writer,
        "bucket_name": bucket_name,
    }


def _verify_all_bucket_entries(
    env: dict[str, Any],
    *,
    now: Optional[datetime] = None,
) -> dict[str, dict[str, Any]]:
    """Verify every KV entry in UA1_TEAM_VIEW_<team> against TrustStore, TeamViewStateAdapter, and JSON Schema."""

    validator = _team_view_schema_validator()
    bucket = env["js"].buckets[env["bucket_name"]]
    check_now = now or env["clock"].now
    verified_bodies: dict[str, dict[str, Any]] = {}
    for key, (_rev, raw) in bucket.entries.items():
        verified = env["trust"].verify(raw, record=TEAM_VIEW_RECORD, now=check_now)
        assert verified.document.key == key
        doc = json.loads(raw.decode("utf-8"))
        body = doc["body"]
        validator.validate(body)
        TeamViewStateAdapter.validate_python(body)
        verified_bodies[key] = body
    return verified_bodies


@pytest.mark.asyncio
async def test_all_five_entries_valid_against_schema_and_trust_store(tmp_path: Path) -> None:
    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    objective_repo = env["objective_repo"]
    team_agents: _FakeTeamAgents = env["team_agents"]

    # Verify C05: no topology or intent_version columns added to team_services_task_custody.
    with sqlite3.connect(env["storage"].sqlite_path) as conn:
        cols = {row[1] for row in conn.execute(f"PRAGMA table_info({TEAM_CUSTODY_TABLE})").fetchall()}
    assert "topology" not in cols
    assert "intent_version" not in cols

    lead = _make_agent("lead_stable_1", agent_type="TeamLead", display_name="Lead", is_lead=True, state="idle")
    worker = _make_agent("dev_stable_1", agent_type="Developer", display_name="Dev", is_lead=False, state="busy")
    team_agents.set_live(lead, notify=False)
    team_agents.set_live(worker, notify=False)

    _st, req_rec, _ch = custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_root_1",
            root_task_id="task_root_1",
            parent_task_id=None,
            request_id="req_alpha_1",
            task_number=1,
            origin="person_request",
            requester_id="gateway-1",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_stable_1",
            dispatch_message_id="01950000-0000-7000-8000-000000000001",
            authority_token=None,
            person_ref=_PERSON_ALICE_REF,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    assert req_rec is not None

    objective_repo.insert_objective(_make_objective("obj_alpha_1", title="Ship Phase 4"))

    published, deleted = await writer.reconcile_all(now=NOW)
    assert published >= 5
    assert deleted == 0
    assert writer.startup_reconciled is True

    bodies = _verify_all_bucket_entries(env)
    roster_lead_key = team_view_roster_key(TEAM, "lead_stable_1")
    roster_worker_key = team_view_roster_key(TEAM, "dev_stable_1")
    task_key = team_view_task_key(TEAM, "task_root_1")
    request_key = team_view_request_key(TEAM, "req_alpha_1")
    objective_key = team_view_objective_key(TEAM, "obj_alpha_1")
    topologies_key = team_view_topologies_key(TEAM)

    assert set(bodies.keys()) == {
        roster_lead_key,
        roster_worker_key,
        task_key,
        request_key,
        objective_key,
        topologies_key,
    }
    assert bodies[roster_lead_key]["entry"] == "roster"
    assert bodies[roster_lead_key]["role"] == "lead"
    assert bodies[roster_lead_key]["availability"] == "available"
    assert bodies[roster_worker_key]["role"] == "worker"
    assert bodies[roster_worker_key]["availability"] == "busy"
    assert bodies[task_key]["entry"] == "task"
    assert bodies[task_key]["task_id"] == "task_root_1"
    assert bodies[request_key]["entry"] == "request"
    assert bodies[request_key]["request_id"] == "req_alpha_1"
    assert bodies[request_key]["topology"] == "hub_and_spoke"
    assert bodies[request_key]["intent_version"] == 0
    assert bodies[request_key]["lead"] == "lead_stable_1"
    assert bodies[request_key]["person"] == _PERSON_ALICE_REF
    assert bodies[request_key]["state"] == "open"
    assert bodies[objective_key]["entry"] == "objective"
    assert bodies[objective_key]["objective_id"] == "obj_alpha_1"
    assert bodies[objective_key]["owner"] == _PERSON_ALICE_REF
    assert _PERSON_ALICE_ID not in json.dumps(bodies)
    assert bodies[topologies_key] == {
        "entry": "topologies",
        "allowed": ["hub_and_spoke"],
        "default": "hub_and_spoke",
    }


@pytest.mark.asyncio
async def test_roster_no_churn_on_unchanged_refreshes_and_offline_exit_restart(tmp_path: Path) -> None:
    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    records: _CountingWatchableStateRecords = env["records"]
    team_agents: _FakeTeamAgents = env["team_agents"]

    assert roster_availability_for_agent_state("idle", accepting_work=True) == "available"
    assert roster_availability_for_agent_state("idle", accepting_work=False) == "paused"
    assert roster_availability_for_agent_state("busy") == "busy"
    assert roster_availability_for_agent_state("paused") == "paused"
    assert roster_availability_for_agent_state("exiting") == "exiting"
    assert roster_availability_for_agent_state("starting") == "offline"

    dev = _make_agent("dev_1", state="idle", since=NOW, session="s-1", requests=("req_1",))
    team_agents.set_live(dev, notify=False)
    written, deleted = await writer.sync_roster_changes(["dev_1"], now=NOW)
    assert (written, deleted) == (1, 0)
    key = team_view_roster_key(TEAM, "dev_1")
    assert records.put_counts[key] == 1

    # C06: refresh with changed since/session/requests but identical (display_name, agent_type, role, availability)
    # must produce ZERO KV writes.
    refreshed = _make_agent(
        "dev_1",
        state="idle",
        since=NOW + timedelta(seconds=60),
        session="s-2",
        requests=("req_1", "req_2"),
    )
    team_agents.set_live(refreshed, notify=False)
    written, deleted = await writer.sync_roster_changes(["dev_1"], now=NOW + timedelta(seconds=60))
    assert (written, deleted) == (0, 0)
    assert records.put_counts[key] == 1

    # Meaningful availability change triggers a write.
    t65 = NOW + timedelta(seconds=65)
    busy_dev = _make_agent("dev_1", state="busy", since=t65)
    team_agents.set_live(busy_dev, notify=False)
    written, deleted = await writer.sync_roster_changes(["dev_1"], now=t65)
    assert (written, deleted) == (1, 0)
    assert records.put_counts[key] == 2
    bodies = _verify_all_bucket_entries(env, now=t65)
    assert bodies[key]["availability"] == "busy"

    # Temporary host drop marks offline (and repeated offline notification does not churn).
    t70 = NOW + timedelta(seconds=70)
    team_agents.drop_temporarily("dev_1", reason="host_unavailable")
    written, deleted = await writer.sync_roster_changes(["dev_1"], now=t70)
    assert (written, deleted) == (1, 0)
    assert records.put_counts[key] == 3
    assert _verify_all_bucket_entries(env, now=t70)[key]["availability"] == "offline"

    t75 = NOW + timedelta(seconds=75)
    written, deleted = await writer.sync_roster_changes(["dev_1"], now=t75)
    assert (written, deleted) == (0, 0)
    assert records.put_counts[key] == 3

    # Leaving for good deletes the roster entry.
    seq_before_delete = json.loads(env["js"].buckets[env["bucket_name"]].entries[key][1].decode("utf-8"))["sequence"]
    team_agents.leave_for_good("dev_1", reason="session_closed")
    written, deleted = await writer.sync_roster_changes(["dev_1"], now=t75)
    assert (written, deleted) == (0, 1)
    assert key not in env["js"].buckets[env["bucket_name"]].entries

    # Restarting with the SAME stable agent_id at the exact same timestamp gets a strictly higher sequence.
    team_agents.set_live(_make_agent("dev_1", state="idle"), notify=False)
    written, deleted = await writer.sync_roster_changes(["dev_1"], now=t75)
    assert (written, deleted) == (1, 0)
    seq_after_restart = json.loads(env["js"].buckets[env["bucket_name"]].entries[key][1].decode("utf-8"))["sequence"]
    assert seq_after_restart > seq_before_delete
    assert _verify_all_bucket_entries(env, now=t75)[key]["availability"] == "available"


@pytest.mark.asyncio
async def test_request_lifecycle_states_and_delete_when_last_task_closes(tmp_path: Path) -> None:
    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]

    _st, root_rec, _ch = custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="root_req_1",
            root_task_id="root_req_1",
            parent_task_id=None,
            request_id="req_lifecycle_1",
            task_number=1,
            origin="person_request",
            requester_id="gateway-1",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="01950000-0000-7000-8000-000000000010",
            authority_token=None,
            person_ref=_PERSON_ALICE_REF,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    assert root_rec is not None
    await writer.sync_record(root_rec, now=NOW)
    req_key = team_view_request_key(TEAM, "req_lifecycle_1")
    assert _verify_all_bucket_entries(env)[req_key]["state"] == "open"

    # Claim and move progress to waiting -> request state becomes "held".
    claim = custody_repo.process_claim(
        team_id=TEAM,
        task_id="root_req_1",
        claimant_agent_id="lead_1",
        claimant_runtime_id="lead-host-1",
        claimant_agent_type="TeamLead",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset({"TeamLead"}),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=NOW + timedelta(seconds=1),
    )
    assert claim.record is not None
    prog_res = custody_repo.record_task_progress_or_account_copy(
        team_id=TEAM,
        task_id="root_req_1",
        sender_agent_id="lead_1",
        custody_token=claim.record.custody_token,
        progress_state="waiting",
        now=NOW + timedelta(seconds=2),
    )
    assert prog_res.record is not None
    await writer.sync_record(prog_res.record, now=NOW + timedelta(seconds=2))
    assert _verify_all_bucket_entries(env, now=NOW + timedelta(seconds=2))[req_key]["state"] == "held"

    # Pause -> request state becomes "paused".
    paused_res = custody_repo.record_task_progress_or_account_copy(
        team_id=TEAM,
        task_id="root_req_1",
        sender_agent_id="lead_1",
        custody_token=claim.record.custody_token,
        progress_state="paused",
        now=NOW + timedelta(seconds=3),
    )
    assert paused_res.record is not None
    await writer.sync_record(paused_res.record, now=NOW + timedelta(seconds=3))
    assert _verify_all_bucket_entries(env, now=NOW + timedelta(seconds=3))[req_key]["state"] == "paused"

    # Complete the last open task -> request KV entry deleted immediately (C04), even while edge task remains.
    done_res = custody_repo.record_task_result_copy(
        team_id=TEAM,
        task_id="root_req_1",
        sender_agent_id="lead_1",
        sender_is_team_services=False,
        outcome_state="completed",
        outcome_custody_token=claim.record.custody_token,
        now=NOW + timedelta(seconds=4),
    )
    assert done_res.record is not None
    await writer.sync_record(done_res.record, now=NOW + timedelta(seconds=4))
    bucket_entries = env["js"].buckets[env["bucket_name"]].entries
    assert req_key not in bucket_entries
    assert team_view_task_key(TEAM, "root_req_1") in bucket_entries


@pytest.mark.asyncio
async def test_objective_short_loop_lead_writes_owner_ref_and_closed_deletion(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = _setup_writer_env(tmp_path, objective_sync_interval_seconds=0.05)
    writer: TeamViewWriter = env["writer"]
    objective_repo = env["objective_repo"]

    # Insert an open objective with valid person_ref, one without person_ref, and one without owner.
    objective_repo.insert_objective(_make_objective("obj_lead_1", owner_canonical_user_id=_PERSON_ALICE_ID))
    objective_repo.insert_objective(_make_objective("obj_noref_1", owner_canonical_user_id=_PERSON_NOREF_ID))
    objective_repo.insert_objective(_make_objective("obj_team_1", owner_canonical_user_id=None))

    stop = asyncio.Event()
    caplog.set_level(logging.DEBUG)
    runner = asyncio.create_task(writer.run(stop))
    try:
        obj_key = team_view_objective_key(TEAM, "obj_lead_1")
        bucket_name = env["bucket_name"]
        # C02: Wait for short background sync loop to pick up lead-inserted Objective without calling ObjectiveOperations.
        for _ in range(40):
            if bucket_name in env["js"].buckets and obj_key in env["js"].buckets[bucket_name].entries:
                break
            await asyncio.sleep(0.03)
        assert obj_key in env["js"].buckets[bucket_name].entries

        bodies = _verify_all_bucket_entries(env)
        assert bodies[obj_key]["owner"] == _PERSON_ALICE_REF
        assert team_view_objective_key(TEAM, "obj_noref_1") not in bodies
        assert team_view_objective_key(TEAM, "obj_team_1") not in bodies
        # C03: Omissions logged at DEBUG naming objective_id; canonical user IDs never appear in KV.
        assert "obj_noref_1" in caplog.text
        assert "obj_team_1" in caplog.text
        assert _PERSON_ALICE_ID not in json.dumps(bodies)

        # Lead process mutates Objective directly in ObjectiveRepository -> updated within short loop.
        objective_repo.change_objective(
            "obj_lead_1",
            owner_agent_id=f"manager_scope:{TEAM}:TeamLead",
            change=lambda rec: (
                setattr(rec, "status", ObjectiveStatus.PAUSED),
                setattr(rec, "updated_at", format_timestamp(NOW + timedelta(seconds=10))),
            ) is not None,
        )
        for _ in range(40):
            raw = env["js"].buckets[bucket_name].entries[obj_key][1]
            if json.loads(raw.decode("utf-8"))["body"]["state"] == "paused":
                break
            await asyncio.sleep(0.03)
        assert _verify_all_bucket_entries(env)[obj_key]["state"] == "paused"

        # C04: Lead process closes Objective -> deleted within short loop.
        objective_repo.change_objective(
            "obj_lead_1",
            owner_agent_id=f"manager_scope:{TEAM}:TeamLead",
            change=lambda rec: (
                setattr(rec, "status", ObjectiveStatus.SATISFIED),
                setattr(rec, "updated_at", format_timestamp(NOW + timedelta(seconds=20))),
            ) is not None,
        )
        for _ in range(40):
            if obj_key not in env["js"].buckets[bucket_name].entries:
                break
            await asyncio.sleep(0.03)
        assert obj_key not in env["js"].buckets[bucket_name].entries
    finally:
        stop.set()
        await runner

    # C03: Also verify active person with person_ref=None is omitted (reason=missing_person_ref) and never leaks canonical ID.
    from access_control.people_directory import PersonNow

    class _NoRefPeople:
        def person(self, person_id: str) -> PersonNow:
            return PersonNow(person_id=person_id, standing=PersonStanding.ACTIVE, roles=("member",), person_ref=None)

        def person_by_ref(self, _person_ref: str) -> Optional[PersonNow]:
            return None

    noref_writer = TeamViewWriter(
        team_id=TEAM,
        records_fn=lambda: env["records"],
        repository=env["custody_repo"],
        objective_repository=objective_repo,
        people=_NoRefPeople(),  # type: ignore[arg-type]
        clock=env["clock"],
    )
    caplog.clear()
    assert await noref_writer.sync_objective(_make_objective("obj_active_noref", owner_canonical_user_id=_PERSON_NOREF_ID), now=NOW) is False
    assert team_view_objective_key(TEAM, "obj_active_noref") not in env["js"].buckets[env["bucket_name"]].entries
    assert "obj_active_noref" in caplog.text
    assert "missing_person_ref" in caplog.text

    # C04: Every non-open state (including deleting) triggers deletion via sync_objective.
    for closed_status in ObjectiveStatus:
        if closed_status.value in OPEN_OBJECTIVE_TEAM_VIEW_STATES:
            continue
        oid = f"obj_closed_{closed_status.value}"
        open_obj = _make_objective(oid, status=ObjectiveStatus.ACTIVE)
        assert await writer.sync_objective(open_obj, now=NOW) is True
        closed_obj = _make_objective(oid, status=closed_status)
        await writer.sync_objective(closed_obj, now=NOW + timedelta(seconds=1))
        assert team_view_objective_key(TEAM, oid) not in env["js"].buckets[env["bucket_name"]].entries


@pytest.mark.asyncio
async def test_person_departure_deletes_request_and_objective_entries_only_for_departed_person(
    tmp_path: Path,
) -> None:
    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    objective_repo = env["objective_repo"]
    access_repo: AccessRepository = env["access_repo"]

    # Seed open requests and objectives for both Alice and Bob.
    for task_id, req_id, person_ref in (
        ("task_alice", "req_alice", _PERSON_ALICE_REF),
        ("task_bob", "req_bob", _PERSON_BOB_REF),
    ):
        _st, rec, _ch = custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=task_id,
                root_task_id=task_id,
                parent_task_id=None,
                request_id=req_id,
                task_number=1,
                origin="person_request",
                requester_id="gateway-1",
                requester_target="edge",
                target_kind="agent",
                target_id="lead_1",
                dispatch_message_id=f"01950000-0000-7000-8000-0000000000{len(task_id):02d}",
                authority_token=None,
                person_ref=person_ref,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW,
            )
        )
        assert rec is not None
        await writer.sync_record(rec, now=NOW)

    objective_repo.insert_objective(_make_objective("obj_alice", owner_canonical_user_id=_PERSON_ALICE_ID))
    objective_repo.insert_objective(_make_objective("obj_bob", owner_canonical_user_id=_PERSON_BOB_ID))
    await writer.sync_objectives_from_repository(now=NOW)

    bucket_entries = env["js"].buckets[env["bucket_name"]].entries
    assert team_view_request_key(TEAM, "req_alice") in bucket_entries
    assert team_view_request_key(TEAM, "req_bob") in bucket_entries
    assert team_view_objective_key(TEAM, "obj_alice") in bucket_entries
    assert team_view_objective_key(TEAM, "obj_bob") in bucket_entries

    # Disable Alice in PeopleDirectory and run TeamCustodyService.depart_person.
    access_repo.replace_people(
        TEAM,
        [
            TeamPersonV1(
                team_id=TEAM,
                person_id=_PERSON_ALICE_ID,
                standing=PersonStanding.DISABLED,
                roles=[],
                display_name="Alice",
                person_ref=_PERSON_ALICE_REF,
                changed_at_utc=NOW + timedelta(seconds=5),
            ),
            TeamPersonV1(
                team_id=TEAM,
                person_id=_PERSON_BOB_ID,
                standing=PersonStanding.ACTIVE,
                roles=["member"],
                display_name="Bob",
                person_ref=_PERSON_BOB_REF,
                changed_at_utc=NOW,
            ),
        ],
        at=NOW + timedelta(seconds=5),
    )
    custody_service = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=writer,
        outbox_fn=lambda: None,
        installation_fn=lambda: INSTALLATION,
        people=env["people"],
        clock=env["clock"],
    )
    await custody_service.depart_person(_PERSON_ALICE_REF, now=NOW + timedelta(seconds=5))

    # Alice's request & objective entries are deleted; Bob's stay intact and valid.
    assert team_view_request_key(TEAM, "req_alice") not in bucket_entries
    assert team_view_objective_key(TEAM, "obj_alice") not in bucket_entries
    assert team_view_request_key(TEAM, "req_bob") in bucket_entries
    assert team_view_objective_key(TEAM, "obj_bob") in bucket_entries
    _verify_all_bucket_entries(env)

    # Also verify ObjectiveOperations.stop_person_objectives deletes KV entries directly.
    objective_ops = ObjectiveOperations(
        team_id=TEAM,
        lead_agent_type="TeamLead",
        objective_repository=objective_repo,
        durable_owner_scope_repository=create_durable_owner_scope_repository(storage_settings=env["storage"]),
        plan_repository=create_plan_repository(storage_settings=env["storage"]),
        custody_repository=custody_repo,
        stopper=_NoopStopper(),  # type: ignore[arg-type]
        people=env["people"],
        team_view=writer,
        clock=env["clock"],
    )
    await objective_ops.stop_person_objectives(
        _PERSON_BOB_ID,
        reason="Person departed.",
        command_id="cmd-depart-bob",
    )
    assert team_view_objective_key(TEAM, "obj_bob") not in bucket_entries


class _NoopStopper:
    async def stop_by_objective(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []


@pytest.mark.asyncio
async def test_startup_reconciliation_cleans_stale_and_departed_keys_across_all_five_types(
    tmp_path: Path,
) -> None:
    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    records: _CountingWatchableStateRecords = env["records"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    objective_repo = env["objective_repo"]
    access_repo: AccessRepository = env["access_repo"]
    team_agents: _FakeTeamAgents = env["team_agents"]

    # Seed stale keys across all five entry types as if left by a crash before startup.
    stale_keys = {
        team_view_roster_key(TEAM, "ghost_agent_1"): {
            "entry": "roster",
            "agent": "ghost_agent_1",
            "agent_type": "Developer",
            "role": "worker",
            "availability": "available",
            "updated_at": format_timestamp(NOW),
        },
        team_view_task_key(TEAM, "stale_task_1"): {
            "entry": "task",
            "task_id": "stale_task_1",
            "request_id": "stale_req_1",
            "number": 1,
            "requester": "gateway-1",
            "state": "in_progress",
            "since": format_timestamp(NOW),
        },
        team_view_request_key(TEAM, "stale_req_1"): {
            "entry": "request",
            "request_id": "stale_req_1",
            "topology": "hub_and_spoke",
            "intent_version": 0,
            "lead": "lead_1",
            "person": _PERSON_ALICE_REF,
            "state": "open",
            "opened_at": format_timestamp(NOW),
        },
        team_view_objective_key(TEAM, "stale_obj_1"): {
            "entry": "objective",
            "objective_id": "stale_obj_1",
            "title": "Closed before crash",
            "state": "active",
            "owner": _PERSON_ALICE_REF,
            "updated_at": format_timestamp(NOW),
        },
        f"{TEAM}.topologies.legacy": {
            "entry": "topologies",
            "allowed": ["hub_and_spoke"],
            "default": "hub_and_spoke",
        },
    }
    for key, body in stale_keys.items():
        doc = records.signed(TEAM_VIEW_RECORD, key, body, sequence=1, issued_at=NOW)
        await records.put(TEAM_VIEW_RECORD, key, doc)

    # Also seed a closed objective and a departed-person objective in DB to confirm startup omits & cleans both.
    access_repo.replace_people(
        TEAM,
        [
            TeamPersonV1(
                team_id=TEAM,
                person_id=_PERSON_ALICE_ID,
                standing=PersonStanding.ACTIVE,
                roles=["member"],
                display_name="Alice",
                person_ref=_PERSON_ALICE_REF,
                changed_at_utc=NOW,
            ),
            TeamPersonV1(
                team_id=TEAM,
                person_id=_PERSON_BOB_ID,
                standing=PersonStanding.REMOVED,
                roles=[],
                display_name="Bob",
                person_ref=_PERSON_BOB_REF,
                changed_at_utc=NOW,
            ),
        ],
        at=NOW,
    )
    objective_repo.insert_objective(_make_objective("obj_live_1", owner_canonical_user_id=_PERSON_ALICE_ID))
    objective_repo.insert_objective(
        _make_objective("obj_closed_1", owner_canonical_user_id=_PERSON_ALICE_ID, status=ObjectiveStatus.CANCELLED)
    )
    objective_repo.insert_objective(_make_objective("obj_departed_1", owner_canonical_user_id=_PERSON_BOB_ID))

    # One live agent and one open request/task for Alice.
    team_agents.set_live(_make_agent("lead_1", agent_type="TeamLead", is_lead=True, state="idle"), notify=False)
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_live_1",
            root_task_id="task_live_1",
            parent_task_id=None,
            request_id="req_live_1",
            task_number=1,
            origin="person_request",
            requester_id="gateway-1",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="01950000-0000-7000-8000-000000000099",
            authority_token=None,
            person_ref=_PERSON_ALICE_REF,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )

    published, deleted = await writer.reconcile_all(now=NOW + timedelta(seconds=2))
    assert published == 5
    assert deleted == len(stale_keys)

    bodies = _verify_all_bucket_entries(env, now=NOW + timedelta(seconds=2))
    for key in stale_keys:
        assert key not in bodies
    assert set(bodies.keys()) == {
        team_view_roster_key(TEAM, "lead_1"),
        team_view_task_key(TEAM, "task_live_1"),
        team_view_request_key(TEAM, "req_live_1"),
        team_view_objective_key(TEAM, "obj_live_1"),
        team_view_topologies_key(TEAM),
    }


@pytest.mark.asyncio
async def test_run_loop_roster_listener_reader_stopped_and_request_closing_and_system_work(
    tmp_path: Path,
) -> None:
    env = _setup_writer_env(tmp_path, objective_sync_interval_seconds=10.0)
    writer: TeamViewWriter = env["writer"]
    team_agents: _FakeTeamAgents = env["team_agents"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    bucket_name = env["bucket_name"]

    # System work (person_ref=None) must NOT emit an invalid request entry.
    _st, sys_rec, _ch = custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sys_task_1",
            root_task_id="sys_task_1",
            parent_task_id=None,
            request_id="sys_req_1",
            task_number=1,
            origin="system_work",
            requester_id="scheduler-1",
            requester_target="agent",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="01950000-0000-7000-8000-000000000077",
            authority_token=None,
            person_ref=None,
            schedule_id="sched_1",
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    assert sys_rec is not None
    await writer.sync_record(sys_rec, now=NOW)
    assert team_view_request_key(TEAM, "sys_req_1") not in env["js"].buckets[bucket_name].entries

    # Claimed task with stop_requested transitions request entry to "closing".
    _st, root_rec, _ch = custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="closing_task_1",
            root_task_id="closing_task_1",
            parent_task_id=None,
            request_id="req_closing_1",
            task_number=1,
            origin="person_request",
            requester_id="gateway-1",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="01950000-0000-7000-8000-000000000078",
            authority_token=None,
            person_ref=_PERSON_ALICE_REF,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    assert root_rec is not None
    claim = custody_repo.process_claim(
        team_id=TEAM,
        task_id="closing_task_1",
        claimant_agent_id="lead_1",
        claimant_runtime_id="lead-host-1",
        claimant_agent_type="TeamLead",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset({"TeamLead"}),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=NOW + timedelta(seconds=1),
    )
    assert claim.record is not None
    stop_res = custody_repo.record_service_task_stop(
        team_id=TEAM,
        task_id="closing_task_1",
        now=NOW + timedelta(seconds=2),
    )
    assert stop_res.record is not None
    await writer.sync_record(stop_res.record, now=NOW + timedelta(seconds=2))
    closing_key = team_view_request_key(TEAM, "req_closing_1")
    assert _verify_all_bucket_entries(env, now=NOW + timedelta(seconds=2))[closing_key]["state"] == "closing"

    # Background run(stop) drives roster updates from TeamAgents listener and ignores READER_STOPPED.
    stop = asyncio.Event()
    runner = asyncio.create_task(writer.run(stop))
    try:
        worker_key = team_view_roster_key(TEAM, "worker_live_1")
        team_agents.set_live(_make_agent("worker_live_1", state="idle"))
        for _ in range(40):
            if worker_key in env["js"].buckets[bucket_name].entries:
                break
            await asyncio.sleep(0.02)
        assert worker_key in env["js"].buckets[bucket_name].entries
        assert json.loads(env["js"].buckets[bucket_name].entries[worker_key][1].decode("utf-8"))["body"][
            "availability"
        ] == "available"

        # READER_STOPPED must NOT delete or mark offline.
        team_agents.stop_reader()
        await asyncio.sleep(0.05)
        assert worker_key in env["js"].buckets[bucket_name].entries
        assert json.loads(env["js"].buckets[bucket_name].entries[worker_key][1].decode("utf-8"))["body"][
            "availability"
        ] == "available"
    finally:
        stop.set()
        await runner


@pytest.mark.asyncio
async def test_c18_objective_startup_fault_isolated_from_task_mirror_and_no_double_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C18: Objective fault at startup does not re-write tasks or block dirty task flushing; custody.prepare is no-op."""

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    records: _CountingWatchableStateRecords = env["records"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    objective_repo = env["objective_repo"]

    _st, task_rec, _ch = custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_c18_1",
            root_task_id="task_c18_1",
            parent_task_id=None,
            request_id="req_c18_1",
            task_number=1,
            origin="person_request",
            requester_id="gateway-1",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="01950000-0000-7000-8000-000000000181",
            authority_token=None,
            person_ref=_PERSON_ALICE_REF,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    assert task_rec is not None
    objective_repo.insert_objective(_make_objective("obj_c18_1", owner_canonical_user_id=_PERSON_ALICE_ID))

    # Inject transient Objective repository failure during startup reconciliation.
    real_list_team_objectives = objective_repo.list_team_objectives
    fail_objectives = True

    def _flaky_list(*args: Any, **kwargs: Any) -> Any:
        if fail_objectives:
            raise RuntimeError("transient objective DB outage")
        return real_list_team_objectives(*args, **kwargs)

    monkeypatch.setattr(objective_repo, "list_team_objectives", _flaky_list)

    custody_service = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=writer,
        outbox_fn=lambda: None,
        installation_fn=lambda: INSTALLATION,
        people=env["people"],
        clock=env["clock"],
    )

    # TeamViewWriter.prepare_once runs first; then custody.prepare runs.
    await writer.prepare_once()
    await custody_service.prepare()

    task_key = team_view_task_key(TEAM, "task_c18_1")
    obj_key = team_view_objective_key(TEAM, "obj_c18_1")
    # Task was published ONCE (not twice!) and startup_reconciled is True despite objective failure.
    assert writer.startup_reconciled is True
    assert records.put_counts[task_key] == 1
    assert obj_key not in env["js"].buckets[env["bucket_name"]].entries

    # Subsequent custody upkeep flushes dirty task rows cleanly without forcing task re-writes or raising.
    _st, task_rec2, _ch = custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_c18_2",
            root_task_id="task_c18_2",
            parent_task_id=None,
            request_id="req_c18_2",
            task_number=1,
            origin="person_request",
            requester_id="gateway-1",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="01950000-0000-7000-8000-000000000182",
            authority_token=None,
            person_ref=_PERSON_ALICE_REF,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW + timedelta(seconds=1),
        )
    )
    assert task_rec2 is not None
    await custody_service.sync_pending_team_view(now=NOW + timedelta(seconds=1))
    assert records.put_counts[task_key] == 1
    assert records.put_counts[team_view_task_key(TEAM, "task_c18_2")] == 1

    # Once objective DB recovers, writer.maintain() reconciles the missed Objective entry.
    fail_objectives = False
    await writer.maintain(now=NOW + timedelta(seconds=2))
    assert obj_key in env["js"].buckets[env["bucket_name"]].entries
    _verify_all_bucket_entries(env, now=NOW + timedelta(seconds=2))


@pytest.mark.asyncio
async def test_c19_objective_sync_batches_people_lookup_and_skips_unchanged_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C19: Objective sync uses a single bulk people() call (zero per-objective person() calls) and skips unchanged passes."""

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    objective_repo = env["objective_repo"]
    people: PeopleDirectory = env["people"]

    for i in range(5):
        objective_repo.insert_objective(
            _make_objective(f"obj_c19_{i}", owner_canonical_user_id=_PERSON_ALICE_ID)
        )

    bulk_calls = 0
    single_calls = 0
    real_people = people.people
    real_person = people.person

    def _counting_people() -> Any:
        nonlocal bulk_calls
        bulk_calls += 1
        return real_people()

    def _counting_person(person_id: str) -> Any:
        nonlocal single_calls
        single_calls += 1
        return real_person(person_id)

    monkeypatch.setattr(people, "people", _counting_people)
    monkeypatch.setattr(people, "person", _counting_person)

    pub1, del1 = await writer.sync_objectives_from_repository(now=NOW)
    assert (pub1, del1) == (5, 0)
    assert bulk_calls == 1
    assert single_calls == 0

    # Second pass with no changes: zero additional people lookups and zero writes.
    pub2, del2 = await writer.sync_objectives_from_repository(now=NOW + timedelta(seconds=2))
    assert (pub2, del2) == (0, 0)
    assert bulk_calls == 1
    assert single_calls == 0


@pytest.mark.asyncio
async def test_c20_last_sequences_pops_non_roster_deletes_and_retains_roster_keys(
    tmp_path: Path,
) -> None:
    """C20: Deleted task/request/objective keys are popped from _last_sequences while roster keys stay retained."""

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    team_agents: _FakeTeamAgents = env["team_agents"]

    # Roster write + delete retains sequence memory.
    team_agents.set_live(_make_agent("dev_c20", state="idle"), notify=False)
    await writer.sync_roster_changes(["dev_c20"], now=NOW)
    roster_key = team_view_roster_key(TEAM, "dev_c20")
    assert roster_key in writer._last_sequences
    await writer.delete_roster_agent("dev_c20")
    assert roster_key in writer._last_sequences

    # Objective write + delete pops sequence memory.
    obj = _make_objective("obj_c20_1", owner_canonical_user_id=_PERSON_ALICE_ID)
    await writer.sync_objective(obj, now=NOW)
    obj_key = team_view_objective_key(TEAM, "obj_c20_1")
    assert obj_key in writer._last_sequences
    await writer.delete_objective("obj_c20_1")
    assert obj_key not in writer._last_sequences

    # Task & request write + delete pop sequence memory.
    _st, rec, _ch = custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_c20_1",
            root_task_id="task_c20_1",
            parent_task_id=None,
            request_id="req_c20_1",
            task_number=1,
            origin="person_request",
            requester_id="gateway-1",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="01950000-0000-7000-8000-000000000201",
            authority_token=None,
            person_ref=_PERSON_ALICE_REF,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    assert rec is not None
    await writer.sync_record(rec, now=NOW)
    task_key = team_view_task_key(TEAM, "task_c20_1")
    req_key = team_view_request_key(TEAM, "req_c20_1")
    assert task_key in writer._last_sequences
    assert req_key in writer._last_sequences
    await writer.delete_task("task_c20_1")
    await writer.depart_person_entries(_PERSON_ALICE_REF, request_ids=["req_c20_1"])
    assert task_key not in writer._last_sequences
    assert req_key not in writer._last_sequences


