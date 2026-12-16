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
from tests.protocol1_custody_support import (
    WatchableJetStream as _WatchableJetStream,
    WatchableStateRecords as _WatchableStateRecords,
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
        stop_id="stop_closing_task_1",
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

    # Roster write + delete moves sequence memory to bounded _deleted_roster_sequences LRU (C20, F5).
    team_agents.set_live(_make_agent("dev_c20", state="idle"), notify=False)
    await writer.sync_roster_changes(["dev_c20"], now=NOW)
    roster_key = team_view_roster_key(TEAM, "dev_c20")
    assert roster_key in writer._last_sequences
    await writer.delete_roster_agent("dev_c20")
    assert roster_key not in writer._last_sequences
    assert roster_key in writer._deleted_roster_sequences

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


# -- Checkpoint 3 (A3): Agent TeamViewReader & Gateway Offline Cached Status ----------


@pytest.mark.asyncio
async def test_a3_team_view_reader_watches_all_five_entries_rejects_key_mismatch_and_scopes_digest(
    tmp_path: Path,
) -> None:
    """A3, C03, C06, C07: TeamViewReader verifies all 5 entries, enforces strict person/worker scoping,
    ignores timestamp/sequence-only churn, and isolates cursors per (agent_id, scope)."""

    from custom_agents.team_view_reader import TeamViewReader

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    objective_repo = env["objective_repo"]
    team_agents: _FakeTeamAgents = env["team_agents"]
    records: _CountingWatchableStateRecords = env["records"]
    clock: _FakeClock = env["clock"]

    team_agents.set_live(_make_agent("lead_1", agent_type="TeamLead", display_name="Lead", is_lead=True), notify=False)
    team_agents.set_live(_make_agent("dev_1", agent_type="Developer", display_name="Dev", state="idle"), notify=False)

    # Seed work for BOTH Alice and Bob.
    for task_id, req_id, person_ref, obj_id in (
        ("task_a_1", "req_a_1", _PERSON_ALICE_REF, "obj_a_1"),
        ("task_b_1", "req_b_1", _PERSON_BOB_REF, "obj_b_1"),
    ):
        custody_repo.record_task_request_copy(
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
                dispatch_message_id=f"01950000-0000-7000-8000-0000000003{len(task_id):02d}",
                authority_token=None,
                person_ref=person_ref,
                schedule_id=None,
                objective_id=obj_id,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW,
            )
        )
    objective_repo.insert_objective(
        _make_objective("obj_a_1", owner_canonical_user_id=_PERSON_ALICE_ID, title="Alice Milestone")
    )
    objective_repo.insert_objective(
        _make_objective("obj_b_1", owner_canonical_user_id=_PERSON_BOB_ID, title="Bob Secret Goal")
    )
    await writer.reconcile_all(now=NOW)

    # Inject a key-mismatched objective entry to prove TeamViewReader refuses it.
    bad_key = team_view_objective_key(TEAM, "spoofed_target")
    bad_body = {
        "entry": "objective",
        "objective_id": "different_objective_id",
        "title": "Spoofed",
        "state": "active",
        "owner": _PERSON_ALICE_REF,
        "updated_at": format_timestamp(NOW),
    }
    bad_doc = records.signed(TEAM_VIEW_RECORD, bad_key, bad_body, sequence=1, issued_at=NOW)
    await records.put(TEAM_VIEW_RECORD, bad_key, bad_doc)

    reader = TeamViewReader(
        TEAM,
        records_fn=lambda: records,
        trust_fn=lambda: env["trust"],
        clock=clock,
        liveness_interval_seconds=10.0,
    )
    assert reader.last_watch_alive_at is None
    assert reader.cache_age_seconds() is None

    stop = asyncio.Event()
    watch_task = asyncio.create_task(reader.run(None, stop))
    try:
        await asyncio.wait_for(reader.ready.wait(), timeout=2.0)
        assert reader.last_watch_alive_at == NOW
        snap = reader.snapshot()
        assert set(snap.roster) == {"lead_1", "dev_1"}
        assert set(snap.requests) == {"req_a_1", "req_b_1"}
        assert set(snap.tasks) == {"task_a_1", "task_b_1"}
        assert set(snap.objectives) == {"obj_a_1", "obj_b_1"}
        assert "different_objective_id" not in snap.objectives
        assert snap.topologies is not None and snap.topologies.default == "hub_and_spoke"

        # Lead turn for Alice: sees Alice's work + roster/topologies, NEVER Bob's, ZERO canonical user IDs.
        alice_initial = reader.render_turn_digest(
            agent_id="lead_1",
            is_team_lead=True,
            person_ref=_PERSON_ALICE_REF,
        )
        assert "Team View (current):" in alice_initial
        assert "req_a_1" in alice_initial
        assert "task_a_1" in alice_initial
        assert "Alice Milestone" in alice_initial
        assert "req_b_1" not in alice_initial
        assert "task_b_1" not in alice_initial
        assert "Bob Secret Goal" not in alice_initial
        assert _PERSON_ALICE_ID not in alice_initial
        assert _PERSON_BOB_ID not in alice_initial

        # C07: Bob's scope on the same lead agent has an independent cursor and still gets its initial digest.
        bob_initial = reader.render_turn_digest(
            agent_id="lead_1",
            is_team_lead=True,
            person_ref=_PERSON_BOB_REF,
        )
        assert "Team View (current):" in bob_initial
        assert "req_b_1" in bob_initial
        assert "Bob Secret Goal" in bob_initial
        assert "req_a_1" not in bob_initial
        assert "Alice Milestone" not in bob_initial

        # System work (person_ref=None): sees roster & topologies ONLY, zero requests/tasks/objectives.
        sys_digest = reader.render_turn_digest(
            agent_id="lead_1",
            is_team_lead=True,
            person_ref=None,
        )
        assert "lead_1" in sys_digest or "Lead" in sys_digest
        assert "req_a_1" not in sys_digest
        assert "req_b_1" not in sys_digest
        assert "Alice Milestone" not in sys_digest
        assert "Bob Secret Goal" not in sys_digest

        # Worker turn scoped to req_a_1 for Alice: sees req_a_1, task_a_1, and linked obj_a_1; NEVER Bob's.
        worker_digest = reader.render_turn_digest(
            agent_id="dev_1",
            is_team_lead=False,
            person_ref=_PERSON_ALICE_REF,
            request_id="req_a_1",
        )
        assert "req_a_1" in worker_digest
        assert "task_a_1" in worker_digest
        assert "Alice Milestone" in worker_digest
        assert "req_b_1" not in worker_digest
        assert "Bob Secret Goal" not in worker_digest

        # C06: Re-write roster with newer updated_at & higher sequence but unchanged meaningful fields.
        clock.advance(10)
        await writer.sync_roster_agent(
            _make_agent("dev_1", agent_type="Developer", display_name="Dev", state="idle", since=clock.now),
            now=clock.now,
            force=True,
        )
        await asyncio.sleep(0.05)
        # System scope (no open work) stays completely silent on timestamp-only roster churn.
        assert reader.render_turn_digest(
            agent_id="lead_1",
            is_team_lead=True,
            person_ref=None,
        ) == ""
        # Alice's scope has active open work: emits bounded standing work (C21), ZERO Team View Changes / Dev noise.
        alice_unchanged = reader.render_turn_digest(
            agent_id="lead_1",
            is_team_lead=True,
            person_ref=_PERSON_ALICE_REF,
        )
        assert "Team View (still open):" in alice_unchanged
        assert "Team View Changes:" not in alice_unchanged
        assert "Dev" not in alice_unchanged
        assert "req_a_1" in alice_unchanged
        assert "task_a_1" in alice_unchanged
        assert "Alice Milestone" in alice_unchanged

        # Meaningful state change (dev_1 -> busy) produces Team View Changes PLUS Still open work!
        clock.advance(5)
        team_agents.set_live(
            _make_agent("dev_1", agent_type="Developer", display_name="Dev", state="busy", since=clock.now),
            notify=False,
        )
        await writer.sync_roster_changes(["dev_1"], now=clock.now)
        for _ in range(30):
            if reader.roster_agent("dev_1") and reader.roster_agent("dev_1").availability == "busy":  # type: ignore[union-attr]
                break
            await asyncio.sleep(0.02)

        alice_diff = reader.render_turn_digest(
            agent_id="lead_1",
            is_team_lead=True,
            person_ref=_PERSON_ALICE_REF,
        )
        assert "Team View Changes:" in alice_diff
        assert "Dev" in alice_diff and "busy" in alice_diff
        assert "Still open:" in alice_diff
        assert "Alice Milestone" in alice_diff  # standing work retained for stateless turns (C21)

        # Next turn with no further changes emits standing open work only (no Team View Changes, no Dev).
        alice_steady = reader.render_turn_digest(
            agent_id="lead_1",
            is_team_lead=True,
            person_ref=_PERSON_ALICE_REF,
        )
        assert "Team View (still open):" in alice_steady
        assert "Team View Changes:" not in alice_steady
        assert "Dev" not in alice_steady
        assert "req_a_1" in alice_steady
        # System scope with no open work emits empty string once changes have been seen.
        assert reader.render_turn_digest(agent_id="lead_1", is_team_lead=True, person_ref=None) != ""
        assert reader.render_turn_digest(agent_id="lead_1", is_team_lead=True, person_ref=None) == ""
    finally:
        stop.set()
        await watch_task


@pytest.mark.asyncio
async def test_c07_context_engine_advances_team_view_cursor_only_after_successful_assembly(
    tmp_path: Path,
) -> None:
    """C07: DefaultContextEngine commits the team-view cursor only after assembly succeeds (not on budget failure or degradation)."""

    from custom_agents.context_engine.base import ContextAssemblyRequest, ContextBudgetExceededError
    from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
    from custom_agents.team_view_reader import TeamViewReader
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    team_agents: _FakeTeamAgents = env["team_agents"]
    team_agents.set_live(_make_agent("lead_1", agent_type="TeamLead", display_name="Lead", is_lead=True), notify=False)
    await writer.reconcile_all(now=NOW)

    reader = TeamViewReader(
        TEAM,
        records_fn=lambda: env["records"],
        trust_fn=lambda: env["trust"],
        clock=env["clock"],
    )
    stop = asyncio.Event()
    watch_task = asyncio.create_task(reader.run(None, stop))
    try:
        await asyncio.wait_for(reader.ready.wait(), timeout=2.0)

        header = MessageHeader(sender_id="gateway", receiver_id="lead_1")
        meta = MessageMeta(message_type=MessageMetaType.REQUEST, correlation_id="corr_c07")
        task = Task(task_id="task_c07", problem_statement="Check team status", task_type=MessageMetaType.REQUEST)

        class _MinimalTaskManager:
            def render_earlier_turn_work_markdown(self, *_args: Any, **_kwargs: Any) -> str:
                return ""

            def render_execution_digest_markdown(self, *_args: Any, **_kwargs: Any) -> str:
                return ""

            def summarize_task_history_markdown(self, *_args: Any, **_kwargs: Any) -> str:
                return ""

            def get_task_info(self, *_args: Any, **_kwargs: Any) -> Any:
                return None

        adapters = ContextEngineAdapters(
            build_request_time_context=lambda _m: "",
            build_request_conversation_context=lambda _m, _t: "",
            build_team_routing_prompt_context=lambda: "",
            verified_person_of=lambda _m: None,
            build_team_view_context=lambda _m: reader.build_turn_digest(
                agent_id="lead_1",
                is_team_lead=True,
                person_ref=_PERSON_ALICE_REF,
            ),
        )

        class _FakeModel:
            def count_tokens(self, messages: Any, **_kwargs: Any) -> int:
                return max(1, len(str(messages)) // 4)

        # 1. Failing assembly (hard budget exceeded): cursor MUST NOT advance.
        tiny_engine = DefaultContextEngine(
            agent_id="lead_1",
            logger=logging.getLogger("test.c07.tiny"),
            task_manager=_MinimalTaskManager(),
            conversation_store=None,
            conversation_compactor=None,
            model=_FakeModel(),
            context_window_tokens=20,
            reserved_output_tokens=15,
            hard_limit_behavior="error",
            is_team_lead=True,
            adapters=adapters,
        )
        req = ContextAssemblyRequest(
            incoming_header=header,
            incoming_meta=meta,
            identity_meta=meta,
            incoming_content=task,
            execution_task_id="task_c07",
            incoming_message_json=task.model_dump_json(),
        )
        with pytest.raises(ContextBudgetExceededError):
            tiny_engine.assemble(req)

        # 2. Degraded assembly omitting team_view_context: cursor MUST NOT advance.
        normal_engine = DefaultContextEngine(
            agent_id="lead_1",
            logger=logging.getLogger("test.c07.normal"),
            task_manager=_MinimalTaskManager(),
            conversation_store=None,
            conversation_compactor=None,
            model=_FakeModel(),
            context_window_tokens=100_000,
            reserved_output_tokens=1024,
            is_team_lead=True,
            adapters=adapters,
        )
        degraded_assembly = normal_engine.assemble(
            ContextAssemblyRequest(
                incoming_header=header,
                incoming_meta=meta,
                identity_meta=meta,
                incoming_content=task,
                execution_task_id="task_c07",
                incoming_message_json=task.model_dump_json(),
                degraded_sections=("team_view_context",),
            )
        )
        assert "Team View (current):" not in degraded_assembly.prompt

        # 3. First successful non-degraded assembly receives initial digest AND commits cursor.
        first_ok = normal_engine.assemble(req)
        assert "Team View (current):" in first_ok.prompt
        assert "Lead" in first_ok.prompt

        # 4. Next successful assembly with no changes emits empty digest.
        second_ok = normal_engine.assemble(req)
        assert "Team View" not in second_ok.prompt
    finally:
        stop.set()
        await watch_task


@pytest.mark.asyncio
async def test_a3_c09_gateway_offline_cached_status_fallback_and_frozen_freshness(
    tmp_path: Path,
) -> None:
    """A3, C09: Gateway serves person-scoped cached status with cache age when team_services is unreachable;
    last_watch_alive_at freezes on disconnect and stays None before initial catch-up."""

    from assistant_gateway.application.local_responses import (
        GatewayLocalResponseFactory,
        GatewayLocalResponseSettings,
    )
    from assistant_gateway.application.operational_control import (
        GatewayOperationalControlApplication,
        GatewayOperationalControlSettings,
        GatewayStopControlRequest,
    )
    from assistant_gateway.application.ports import GatewayMessageServerReconnecting
    from assistant_gateway.application.task_progress import (
        TASK_STATUS_RECONNECTING_TEXT,
        GatewayTaskProgressRequest,
        GatewayTaskProgressService,
        GatewayTaskProgressSettings,
    )
    from assistant_gateway.application.team_commands import TeamServicesUnavailable
    from assistant_gateway.domain.sessions import SessionRecord
    from assistant_gateway.team_view_tasks import GatewayTeamViewTasks

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    objective_repo = env["objective_repo"]
    team_agents: _FakeTeamAgents = env["team_agents"]
    clock: _FakeClock = env["clock"]

    team_agents.set_live(_make_agent("lead_1", agent_type="TeamLead", display_name="Lead", is_lead=True), notify=False)
    for task_id, req_id, person_ref in (
        ("task_off_alice", "req_off_alice", _PERSON_ALICE_REF),
        ("task_off_bob", "req_off_bob", _PERSON_BOB_REF),
    ):
        custody_repo.record_task_request_copy(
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
                dispatch_message_id=f"01950000-0000-7000-8000-0000000004{len(task_id):02d}",
                authority_token=None,
                person_ref=person_ref,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW,
            )
        )
    objective_repo.insert_objective(
        _make_objective("obj_off_alice", owner_canonical_user_id=_PERSON_ALICE_ID, title="Alice Offline Obj")
    )
    objective_repo.insert_objective(
        _make_objective("obj_off_bob", owner_canonical_user_id=_PERSON_BOB_ID, title="Bob Offline Obj")
    )
    await writer.reconcile_all(now=NOW)

    gw_cache = GatewayTeamViewTasks(
        TEAM,
        records_fn=lambda: env["records"],
        trust_fn=lambda: env["trust"],
        clock=clock,
        liveness_interval_seconds=0.05,
    )

    class _FakeSessions:
        def resolve_session(self, **_kwargs: Any) -> SessionRecord:
            return SessionRecord(
                session_key="web:alice",
                session_alias="alice",
                conversation_id="conv_alice",
                last_task_id=None,
                manager_agent_id="lead_1",
                channel_name="website",
                user_id="alice",
                chat_id="chat_alice",
                thread_id=None,
                status="active",
                created_at=format_timestamp(NOW),
                updated_at=format_timestamp(NOW),
                owner_canonical_user_id=_PERSON_ALICE_ID,
            )

    class _FakeRequestContext:
        users_enabled = True

        def canonical_user_id(self, _route: Any) -> str:
            return _PERSON_ALICE_ID

        def requester_presentation_for_session(self, _session: Any, _route: Any) -> Any:
            return type("Pres", (), {"canonical_user_id": _PERSON_ALICE_ID})()

        def manager_principal(self, _route: Any) -> Any:
            return type("P", (), {"canonical_user_id": _PERSON_ALICE_ID})()

    class _FakeRequests:
        def record(self, **_kwargs: Any) -> None:
            return None

        def update_status(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    class _FakeIdGen:
        def new_correlation_id(self) -> str:
            return "corr_offline_1"

        def new_message_id(self) -> str:
            return "msg_offline_1"

    class _OfflineTeamCommands:
        def __init__(self, exc: Exception) -> None:
            self.exc = exc

        async def request(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise self.exc

    person_refs = {_PERSON_ALICE_ID: _PERSON_ALICE_REF, _PERSON_BOB_ID: _PERSON_BOB_REF}
    local_responses = GatewayLocalResponseFactory(
        settings=GatewayLocalResponseSettings(instance_name="gw-test", response_route="resp"),
        id_generator=_FakeIdGen(),  # type: ignore[arg-type]
    )

    progress_reconnecting = GatewayTaskProgressService(
        settings=GatewayTaskProgressSettings(
            default_session_key="web:alice",
            default_owner_canonical_user_id=_PERSON_ALICE_ID,
        ),
        sessions=_FakeSessions(),  # type: ignore[arg-type]
        request_context=_FakeRequestContext(),  # type: ignore[arg-type]
        manager=type("M", (), {"manager_id": "lead_1"})(),  # type: ignore[arg-type]
        id_generator=_FakeIdGen(),  # type: ignore[arg-type]
        local_responses=local_responses,
        team_commands=_OfflineTeamCommands(GatewayMessageServerReconnecting()),  # type: ignore[arg-type]
        team_view_cache=gw_cache,
        person_ref_resolver=person_refs.get,
    )

    # 1. Before initial catch-up: last_watch_alive_at is None -> existing fallback text preserved!
    assert gw_cache.last_watch_alive_at is None
    before_resp = await progress_reconnecting.request(GatewayTaskProgressRequest(conversation_id="conv_alice"))
    assert before_resp.text == TASK_STATUS_RECONNECTING_TEXT

    # 2. Catch up the gateway watcher, verify liveness advances while live, then disconnect -> timestamp freezes!
    stop = asyncio.Event()
    watch_task = asyncio.create_task(gw_cache.run(None, stop))
    await asyncio.wait_for(gw_cache.ready.wait(), timeout=2.0)
    assert gw_cache.last_watch_alive_at == NOW

    clock.advance(10)
    await asyncio.sleep(0.08)
    alive_before_disconnect = gw_cache.last_watch_alive_at
    assert alive_before_disconnect == NOW + timedelta(seconds=10)
    # Record that team_services was also alive right before the watch disconnected (C22).
    gw_cache.record_team_services_seen(alive_before_disconnect)

    # Disconnect watch (stop it) and advance clock by 95 seconds: last_watch_alive_at stays frozen!
    stop.set()
    await watch_task
    clock.advance(95)
    assert gw_cache.last_watch_alive_at == alive_before_disconnect
    assert gw_cache.cache_age_seconds() == 95.0

    # 3. Offline progress query serves Alice's cached status with exact as_of + cache age, never Bob's!
    progress_unavail = GatewayTaskProgressService(
        settings=GatewayTaskProgressSettings(
            default_session_key="web:alice",
            default_owner_canonical_user_id=_PERSON_ALICE_ID,
        ),
        sessions=_FakeSessions(),  # type: ignore[arg-type]
        request_context=_FakeRequestContext(),  # type: ignore[arg-type]
        manager=type("M", (), {"manager_id": "lead_1"})(),  # type: ignore[arg-type]
        id_generator=_FakeIdGen(),  # type: ignore[arg-type]
        local_responses=local_responses,
        team_commands=_OfflineTeamCommands(TeamServicesUnavailable("team_services offline")),  # type: ignore[arg-type]
        team_view_cache=gw_cache,
        person_ref_resolver=person_refs.get,
    )
    prog_resp = await progress_unavail.request(GatewayTaskProgressRequest(conversation_id="conv_alice"))
    assert "cached status" in prog_resp.text.lower()
    assert format_timestamp(alive_before_disconnect) in prog_resp.text
    assert "1m 35s ago" in prog_resp.text
    assert "req_off_alice" in prog_resp.text
    assert "task_off_alice" in prog_resp.text
    assert "req_off_bob" not in prog_resp.text
    assert "task_off_bob" not in prog_resp.text

    # 4. Operational controls: read-only inventory & list_objectives serve cached status; cancel does NOT!
    ops = GatewayOperationalControlApplication(
        settings=GatewayOperationalControlSettings(
            response_route="resp",
            default_session_key="web:alice",
            default_owner_canonical_user_id=_PERSON_ALICE_ID,
        ),
        sessions=_FakeSessions(),  # type: ignore[arg-type]
        request_context=_FakeRequestContext(),  # type: ignore[arg-type]
        requests=_FakeRequests(),  # type: ignore[arg-type]
        manager=type("M", (), {"manager_id": "lead_1"})(),  # type: ignore[arg-type]
        id_generator=_FakeIdGen(),  # type: ignore[arg-type]
        team_commands=_OfflineTeamCommands(TeamServicesUnavailable("team_services offline")),  # type: ignore[arg-type]
        local_responses=local_responses,
        team_view_cache=gw_cache,
        person_ref_resolver=person_refs.get,
    )
    inv_resp = await ops.stop(GatewayStopControlRequest(action="inventory", conversation_id="conv_alice"))
    assert "cached status" in inv_resp.text.lower()
    assert "1m 35s ago" in inv_resp.text
    assert "req_off_alice" in inv_resp.text
    assert "Lead" in inv_resp.text
    assert "req_off_bob" not in inv_resp.text

    obj_resp = await ops.stop(GatewayStopControlRequest(action="list_objectives", conversation_id="conv_alice"))
    assert "cached objectives" in obj_resp.text.lower()
    assert "1m 35s ago" in obj_resp.text
    assert "Alice Offline Obj" in obj_resp.text
    assert "Bob Offline Obj" not in obj_resp.text

    cancel_resp = await ops.stop(
        GatewayStopControlRequest(action="cancel", target_task_id="task_off_alice", conversation_id="conv_alice")
    )
    assert "cached status" not in cancel_resp.text.lower()
    assert "team_services offline" in cancel_resp.text


def test_c03_verified_meta_team_view_scope_ignores_unverified_meta_fields(tmp_path: Path) -> None:
    """C03, F6: verified_meta_team_view_scope verifies real storage-backed AuthorityTokenVerifier
    tokens via runtime_access(), rejects spoofed/tampered metadata, and resolves person_ref for
    both task_context and schedule_run.permit (including when people_store lookup fails)."""

    from datetime import timezone
    from types import SimpleNamespace

    from access_control.authority_verifier import AuthorityTokenVerifier, use_process_verifier
    from custom_agents.access_runtime import verified_meta_team_view_scope
    from custom_agents.schedule_store import ScheduleStore
    from custom_messages.contracts.access_v2 import AuthorityTokenRecord, ScheduleRunIdentityV1
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ScheduleManagementClass
    from custom_transport.protocol1.authority_tokens import root_task_token, schedule_permit_token
    from tests.broker_access_support import (
        broker_gateway_identity,
        broker_scheduler_identity,
        broker_trust_store,
    )

    now_auth = datetime.now(timezone.utc)
    storage = _make_storage(tmp_path)
    access_repo = AccessRepository(storage)
    _seed_people(access_repo, now=now_auth)
    assert storage.sqlite_path is not None
    schedule_store = ScheduleStore(db_path=storage.sqlite_path, storage_settings=storage)

    gw_identity = broker_gateway_identity(TEAM)
    ts_identity = broker_scheduler_identity(TEAM)
    trust = broker_trust_store()

    schedule_id = "sched_f6_1"
    schedule_store.add(
        ScheduledMessage(
            schedule_id=schedule_id,
            payload=Task(
                task_id="task_sched_f6",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Scheduled work",
            ),
            payload_header=MessageHeader(from_agent_id="lead_1", to_agent_id="lead_1"),
            payload_meta=MessageMeta(
                msg_type=MessageMetaType.REQUEST,
                gateway_context=GatewayContext(canonical_user_id=_PERSON_ALICE_ID),
            ),
            repeat_count=1,
            next_fire_at=format_timestamp(now_auth),
            management_class=ScheduleManagementClass.USER,
            owner_canonical_user_id=_PERSON_ALICE_ID,
            claim_team_id=TEAM,
            claim_named_agent_type="TeamLead",
        ),
        claim_team_id=TEAM,
        claim_named_agent_type="TeamLead",
    )

    verifier = AuthorityTokenVerifier(trust, people=access_repo, clock=lambda: now_auth)
    real_agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        authorization_config={},
        instance_root=str(tmp_path),
        task_manager=SimpleNamespace(storage_settings=storage),
    )

    with use_process_verifier(verifier):
        # 1. Spoofed canonical_user_id with NO signed token -> (None, None).
        spoofed_meta = MessageMeta(
            message_type=MessageMetaType.REQUEST,
            correlation_id="corr_spoof",
            gateway_context=GatewayContext(
                canonical_user_id=_PERSON_ALICE_ID,
                chat_id="chat-secret-999",
                user_id="alice_raw",
            ),
        )
        assert verified_meta_team_view_scope(
            real_agent, spoofed_meta, valid_at=now_auth, reached_at=now_auth
        ) == (None, None)

        # 2. Valid gateway-signed task_context for Alice (even with spoofed Bob canonical_user_id) -> Alice's ref.
        alice_token = AuthorityTokenRecord.model_validate(
            root_task_token(
                gw_identity,
                team=TEAM,
                root_task_id="task_f6_alice",
                request_id="req_f6_alice",
                person_ref=_PERSON_ALICE_REF,
                issued=now_auth,
                lifetime_seconds=3600,
            )
        )
        valid_meta = MessageMeta(
            message_type=MessageMetaType.REQUEST,
            correlation_id="corr_valid",
            gateway_context=GatewayContext(
                canonical_user_id=_PERSON_BOB_ID,  # spoofed claim must be ignored!
                task_context=alice_token,
            ),
        )
        assert verified_meta_team_view_scope(
            real_agent, valid_meta, valid_at=now_auth, reached_at=now_auth
        ) == (_PERSON_ALICE_REF, "req_f6_alice")

        # 3. Tampered signature on task_context -> refused (None, None).
        forged_token = alice_token.model_copy(update={"person": _PERSON_BOB_REF})
        forged_meta = MessageMeta(
            message_type=MessageMetaType.REQUEST,
            correlation_id="corr_forged",
            gateway_context=GatewayContext(task_context=forged_token),
        )
        assert verified_meta_team_view_scope(
            real_agent, forged_meta, valid_at=now_auth, reached_at=now_auth
        ) == (None, None)

        # 4. Valid scheduler-signed schedule_run.permit -> returns Alice's ref.
        permit = AuthorityTokenRecord.model_validate(
            schedule_permit_token(
                ts_identity,
                team=TEAM,
                schedule_id=schedule_id,
                person_ref=_PERSON_ALICE_REF,
                issued=now_auth,
                expires_at=now_auth + timedelta(days=1),
            )
        )
        sched_meta = MessageMeta(
            message_type=MessageMetaType.REQUEST,
            correlation_id="corr_sched",
            gateway_context=GatewayContext(
                schedule_run=ScheduleRunIdentityV1(
                    permit=permit,
                    context_id="schedule_run_f6_001",
                    started_at_utc=now_auth,
                )
            ),
        )
        assert verified_meta_team_view_scope(
            real_agent, sched_meta, valid_at=now_auth, reached_at=now_auth
        ) == (_PERSON_ALICE_REF, "schedule_run_f6_001")

    # 5. Force people_store.team_person to raise during person_ref resolution so schedule_run.permit fallback runs.
    class _FallbackPeopleStore:
        def team_person_by_ref(self, team_id: str, person_ref: str) -> Any:
            return access_repo.team_person_by_ref(team_id, person_ref)

        def team_person(self, team_id: str, person_id: str) -> Any:
            raise RuntimeError("transient people_store error")

        def people_synced_at(self, team_id: str) -> Any:
            return access_repo.people_synced_at(team_id)

    fallback_verifier = AuthorityTokenVerifier(trust, people=_FallbackPeopleStore(), clock=lambda: now_auth)
    with use_process_verifier(fallback_verifier):
        assert verified_meta_team_view_scope(
            real_agent, sched_meta, valid_at=now_auth, reached_at=now_auth
        ) == (_PERSON_ALICE_REF, "schedule_run_f6_001")


@pytest.mark.asyncio
async def test_c21_stateless_turns_parallel_lanes_and_overflow_retry_retain_team_view(
    tmp_path: Path,
) -> None:
    """C21: Consecutive stateless turns keep open work visible, parallel lanes isolate cursors,
    and provider-overflow retry re-assemblies preserve the initial turn digest."""

    from dataclasses import replace

    from custom_agents.context_engine.base import ContextAssemblyRequest
    from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
    from custom_agents.team_view_reader import TeamViewReader
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    team_agents: _FakeTeamAgents = env["team_agents"]

    team_agents.set_live(_make_agent("lead_1", agent_type="TeamLead", display_name="Lead", is_lead=True), notify=False)
    team_agents.set_live(_make_agent("dev_1", agent_type="Developer", display_name="Dev", state="busy"), notify=False)
    for idx, (task_id, req_id) in enumerate((("task_c21_1", "req_c21_1"), ("task_c21_2", "req_c21_2")), start=1):
        _st, rec, _ch = custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=task_id,
                root_task_id=task_id,
                parent_task_id=None,
                request_id=req_id,
                task_number=idx,
                origin="person_request",
                requester_id="gateway-1",
                requester_target="edge",
                target_kind="agent",
                target_id="lead_1",
                dispatch_message_id=f"01950000-0000-7000-8000-00000000210{idx}",
                authority_token=None,
                person_ref=_PERSON_ALICE_REF,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW,
            )
        )
        assert rec is not None
        worker_task_id = f"{task_id}_w"
        _st2, rec2, _ch2 = custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=worker_task_id,
                root_task_id=task_id,
                parent_task_id=task_id,
                request_id=req_id,
                task_number=idx + 1,
                origin="delegation",
                requester_id="lead_1",
                requester_target="agent",
                target_kind="agent",
                target_id="dev_1",
                dispatch_message_id=f"01950000-0000-7000-8000-00000000211{idx}",
                authority_token=None,
                person_ref=_PERSON_ALICE_REF,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW,
            )
        )
        assert rec2 is not None
        claim = custody_repo.process_claim(
            team_id=TEAM,
            task_id=worker_task_id,
            claimant_agent_id="dev_1",
            claimant_runtime_id="worker-host-1",
            claimant_agent_type="Developer",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Developer"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW + timedelta(seconds=1),
        )
        assert claim.record is not None
    await writer.reconcile_all(now=NOW)

    reader = TeamViewReader(
        TEAM,
        records_fn=lambda: env["records"],
        trust_fn=lambda: env["trust"],
        clock=env["clock"],
    )
    stop = asyncio.Event()
    watch_task = asyncio.create_task(reader.run(None, stop))
    try:
        await asyncio.wait_for(reader.ready.wait(), timeout=2.0)

        class _MinimalTaskManager:
            def render_earlier_turn_work_markdown(self, *_args: Any, **_kwargs: Any) -> str:
                return ""

            def render_execution_digest_markdown(self, *_args: Any, **_kwargs: Any) -> str:
                return ""

            def summarize_task_history_markdown(self, *_args: Any, **_kwargs: Any) -> str:
                return ""

            def get_task_info(self, *_args: Any, **_kwargs: Any) -> Any:
                return None

        class _FakeModel:
            def count_tokens(self, messages: Any, **_kwargs: Any) -> int:
                return max(1, len(str(messages)) // 4)

        worker_engine = DefaultContextEngine(
            agent_id="dev_1",
            logger=logging.getLogger("test.c21.worker"),
            task_manager=_MinimalTaskManager(),
            conversation_store=None,
            conversation_compactor=None,
            model=_FakeModel(),
            context_window_tokens=100_000,
            reserved_output_tokens=1024,
            is_team_lead=False,
            adapters=ContextEngineAdapters(
                build_request_time_context=lambda _m: "",
                build_request_conversation_context=lambda _m, _t: "",
                build_team_routing_prompt_context=lambda: "",
                verified_person_of=lambda _m: None,
                build_team_view_context=lambda _m: reader.build_turn_digest(
                    agent_id="dev_1",
                    is_team_lead=False,
                    person_ref=_PERSON_ALICE_REF,
                    request_id="req_c21_1",
                ),
            ),
        )

        # (1) Two consecutive real worker context assemblies with NO team-view change:
        # Turn 1 gets full current view; Turn 2 still contains the request, lead, task, and holder.
        req_turn1 = ContextAssemblyRequest(
            incoming_header=MessageHeader(sender_id="lead_1", receiver_id="dev_1"),
            incoming_meta=MessageMeta(message_type=MessageMetaType.REQUEST, correlation_id="corr_w_t1"),
            identity_meta=MessageMeta(message_type=MessageMetaType.REQUEST, correlation_id="corr_w_t1"),
            incoming_content=Task(task_id="task_c21_1", problem_statement="Step 1", task_type=MessageMetaType.REQUEST),
            execution_task_id="task_c21_1",
            incoming_message_json="{}",
        )
        turn1 = worker_engine.assemble(req_turn1)
        assert "Team View (current):" in turn1.prompt
        assert "req_c21_1" in turn1.prompt
        assert "lead=lead_1" in turn1.prompt
        assert "task_c21_1" in turn1.prompt
        assert "holder=dev_1" in turn1.prompt

        # (3) Provider-overflow retry (recovery_attempt=1) of Turn 1 replays the exact Turn 1 digest!
        retry_turn1 = worker_engine.assemble(replace(req_turn1, recovery_attempt=1))
        assert "Team View (current):" in retry_turn1.prompt
        assert "Dev" in retry_turn1.prompt
        assert "req_c21_1" in retry_turn1.prompt

        # Turn 2 (new correlation_id, recovery_attempt=0) with NO changes still retains request, task & holder.
        req_turn2 = ContextAssemblyRequest(
            incoming_header=MessageHeader(sender_id="lead_1", receiver_id="dev_1"),
            incoming_meta=MessageMeta(message_type=MessageMetaType.REQUEST, correlation_id="corr_w_t2"),
            identity_meta=MessageMeta(message_type=MessageMetaType.REQUEST, correlation_id="corr_w_t2"),
            incoming_content=Task(task_id="task_c21_1", problem_statement="Step 2", task_type=MessageMetaType.REQUEST),
            execution_task_id="task_c21_1",
            incoming_message_json="{}",
        )
        turn2 = worker_engine.assemble(req_turn2)
        assert "Team View (still open):" in turn2.prompt
        assert "req_c21_1" in turn2.prompt
        assert "lead=lead_1" in turn2.prompt
        assert "task_c21_1" in turn2.prompt
        assert "holder=dev_1" in turn2.prompt
        assert "topologies:" not in turn2.prompt  # unchanged roster/topologies omitted

        # (2) Lead parallel lanes for the same person isolate their cursors by request_id.
        lane1_first = reader.render_turn_digest(
            agent_id="lead_1",
            is_team_lead=True,
            person_ref=_PERSON_ALICE_REF,
            request_id="req_c21_1",
        )
        lane2_first = reader.render_turn_digest(
            agent_id="lead_1",
            is_team_lead=True,
            person_ref=_PERSON_ALICE_REF,
            request_id="req_c21_2",
        )
        assert "Team View (current):" in lane1_first
        assert "Team View (current):" in lane2_first
    finally:
        stop.set()
        await watch_task


@pytest.mark.asyncio
async def test_c22_live_watch_with_team_services_down_reports_writer_staleness_not_just_now(
    tmp_path: Path,
) -> None:
    """C22: When NATS stays up (live watch heartbeat) while team_services stopped 20 minutes ago,
    offline cached status reports 20m ago (team_services last confirmed time), NEVER 'just now'."""

    from assistant_gateway.application.team_commands import GatewayTeamCommandService
    from assistant_gateway.team_view_tasks import GatewayTeamViewTasks

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    team_agents: _FakeTeamAgents = env["team_agents"]
    clock: _FakeClock = env["clock"]

    team_agents.set_live(_make_agent("lead_1", agent_type="TeamLead", display_name="Lead", is_lead=True), notify=False)
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_c22_1",
            root_task_id="task_c22_1",
            parent_task_id=None,
            request_id="req_c22_1",
            task_number=1,
            origin="person_request",
            requester_id="gateway-1",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="01950000-0000-7000-8000-000000002201",
            authority_token=None,
            person_ref=_PERSON_ALICE_REF,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    await writer.reconcile_all(now=NOW)

    gw_cache = GatewayTeamViewTasks(
        TEAM,
        records_fn=lambda: env["records"],
        trust_fn=lambda: env["trust"],
        clock=clock,
        liveness_interval_seconds=0.05,
    )
    stop = asyncio.Event()
    watch_task = asyncio.create_task(gw_cache.run(None, stop))
    try:
        await asyncio.wait_for(gw_cache.ready.wait(), timeout=2.0)

        # Simulate one successful svc.team.* reply at NOW + 60s via GatewayTeamCommandService.on_reply.
        class _OkTeamServices:
            async def command(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                return {"ok": True}

        class _Refs:
            def person_ref(self, _pid: str) -> str:
                return _PERSON_ALICE_REF

        clock.advance(60)
        cmd_svc = GatewayTeamCommandService(
            team_services=_OkTeamServices(),
            references=_Refs(),
            request_ids=lambda: "req_cmd_c22",
            on_reply=gw_cache.record_team_services_seen,
        )
        await cmd_svc.request("tasks.progress", {}, person_id=_PERSON_ALICE_ID)
        last_confirmed = NOW + timedelta(minutes=1)
        assert gw_cache.team_services_last_seen_at == last_confirmed

        # Now team_services stops, while NATS watch stays LIVE for 20 minutes!
        clock.advance(20 * 60)
        await asyncio.sleep(0.08)
        assert gw_cache.last_watch_alive_at == NOW + timedelta(minutes=21)
        assert gw_cache.effective_as_of(writer_unreachable=True) == last_confirmed
        assert gw_cache.cache_age_seconds(writer_unreachable=True) == 20 * 60

        rendered = gw_cache.render_offline_task_progress(_PERSON_ALICE_REF)
        assert rendered is not None
        assert "just now" not in rendered.lower()
        assert "20m ago" in rendered
        assert "team services last confirmed at" in rendered.lower()
        assert format_timestamp(last_confirmed) in rendered
    finally:
        stop.set()
        await watch_task


@pytest.mark.asyncio
async def test_team_view_reader_retries_verify_when_concurrent_fetch_trust_returns_false(
    tmp_path: Path,
) -> None:
    """Concurrent watcher race: if another watcher adds the writer certificate while
    fetch_trust(raw) is in flight (so take_trust_record()/add() returns False),
    VerifiedTeamViewCache still retries trust_store.verify() and caches the valid entry;
    genuinely unknown keys remain refused."""

    from custom_agents.team_view_reader import TeamViewReader
    from custom_messages.wire.refusals import FrameRefused

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    objective_repo = env["objective_repo"]
    objective_repo.insert_objective(
        _make_objective("obj_race_1", owner_canonical_user_id=_PERSON_ALICE_ID)
    )
    await writer.reconcile_all(now=NOW)

    obj_key = team_view_objective_key(TEAM, "obj_race_1")
    _rev, raw_bytes = env["js"].buckets[env["bucket_name"]].entries[obj_key]
    real_trust = env["trust"]

    # Case 1: first verify raises unknown_key, fetch_trust returns False because a
    # sibling watcher already added the cert to trust_store while fetch was in flight.
    verify_calls = 0

    class _ConcurrentTrustStore:
        def verify(self, raw: bytes, *, record: str, now: datetime) -> Any:
            nonlocal verify_calls
            verify_calls += 1
            if verify_calls == 1:
                raise FrameRefused("unknown_key", "writer cert not yet loaded", at="/writer/key_id")
            return real_trust.verify(raw, record=record, now=now)

    async def _already_added_fetch(_raw: bytes) -> bool:
        return False

    reader = TeamViewReader(
        TEAM,
        trust_fn=lambda: _ConcurrentTrustStore(),
        fetch_trust_fn=_already_added_fetch,
        clock=lambda: NOW,
    )
    cached = await reader._verify_and_cache_raw(obj_key, raw_bytes)
    assert cached is not None
    assert verify_calls == 2
    assert "obj_race_1" in reader.snapshot().objectives

    # Case 2: genuinely unknown key still fails verify() after fetch_trust and is refused.
    class _AlwaysUnknownTrustStore:
        def verify(self, _raw: bytes, *, record: str, now: datetime) -> Any:
            _ = (record, now)
            raise FrameRefused("unknown_key", "genuinely missing cert", at="/writer/key_id")

    reader_refused = TeamViewReader(
        TEAM,
        trust_fn=lambda: _AlwaysUnknownTrustStore(),
        fetch_trust_fn=_already_added_fetch,
        clock=lambda: NOW,
    )
    assert await reader_refused._verify_and_cache_raw(obj_key, raw_bytes) is None
    assert reader_refused.snapshot().objectives == {}


@pytest.mark.asyncio
async def test_f4_reconcile_races_with_concurrent_live_mutations_preserve_newer_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F4: Concurrent live sync_roster_agent, sync_request, and sync_objective mutations
    occurring while reconcile_roster, reconcile_requests, and sync_objectives_from_repository
    are mid-sweep are never deleted or overwritten with stale sweep snapshots."""

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    objective_repo = env["objective_repo"]
    team_agents: _FakeTeamAgents = env["team_agents"]
    records = env["records"]

    # 1. Roster race: reconcile_roster snapshots live_map before dev_race joins/turns busy;
    # while records.keys() is awaiting, dev_race is added live and synced as busy.
    # Reconcile must NOT delete dev_race or overwrite busy back to available.
    dev_initial = _make_agent("dev_race", state="idle")
    team_agents.set_live(dev_initial, notify=False)
    await writer.sync_roster_changes(["dev_race"], now=NOW)

    real_keys = records.keys
    injected_roster = False

    async def _keys_with_roster_race(record: str, prefix: str = "", *, team: Optional[str] = None) -> list[str]:
        nonlocal injected_roster
        result = await real_keys(record, prefix, team=team)
        if not injected_roster and prefix == f"{TEAM}.roster.":
            injected_roster = True
            # Agent transitions to busy and a brand-new live agent dev_new joins mid-sweep.
            team_agents.set_live(_make_agent("dev_race", state="busy"), notify=False)
            team_agents.set_live(_make_agent("dev_new", state="idle"), notify=False)
            await writer.sync_roster_changes(["dev_race", "dev_new"], now=NOW + timedelta(seconds=1))
            # Pretend records.keys() already saw dev_new (which wasn't in live_map at sweep start!).
            new_key = team_view_roster_key(TEAM, "dev_new")
            if new_key not in result:
                result.append(new_key)
        return result

    monkeypatch.setattr(records, "keys", _keys_with_roster_race)
    await writer.reconcile_roster(now=NOW + timedelta(seconds=2))
    monkeypatch.setattr(records, "keys", real_keys)

    bodies = _verify_all_bucket_entries(env, now=NOW + timedelta(seconds=2))
    assert bodies[team_view_roster_key(TEAM, "dev_race")]["availability"] == "busy"
    assert team_view_roster_key(TEAM, "dev_new") in bodies

    # 2. Request race: while reconcile_requests is awaiting records.keys(), a brand-new
    # request req_race_new is opened and synced live. Reconcile must NOT delete it!
    injected_req = False

    async def _keys_with_request_race(record: str, prefix: str = "", *, team: Optional[str] = None) -> list[str]:
        nonlocal injected_req
        result = await real_keys(record, prefix, team=team)
        if not injected_req and prefix == f"{TEAM}.request.":
            injected_req = True
            _st, rec, _ch = custody_repo.record_task_request_copy(
                NewTaskCustodyRequest(
                    team_id=TEAM,
                    task_id="task_f4_req_new",
                    root_task_id="task_f4_req_new",
                    parent_task_id=None,
                    request_id="req_f4_new",
                    task_number=1,
                    origin="person_request",
                    requester_id="gateway-1",
                    requester_target="edge",
                    target_kind="agent",
                    target_id="dev_race",
                    dispatch_message_id="01950000-0000-7000-8000-000000000401",
                    authority_token=None,
                    person_ref=_PERSON_ALICE_REF,
                    schedule_id=None,
                    objective_id=None,
                    copy_expires_at=NOW + timedelta(hours=1),
                    now=NOW + timedelta(seconds=3),
                )
            )
            assert rec is not None
            await writer.sync_record(rec, now=NOW + timedelta(seconds=3))
            req_key = team_view_request_key(TEAM, "req_f4_new")
            if req_key not in result:
                result.append(req_key)
        return result

    monkeypatch.setattr(records, "keys", _keys_with_request_race)
    await writer.reconcile_requests(now=NOW + timedelta(seconds=4))
    monkeypatch.setattr(records, "keys", real_keys)

    bodies = _verify_all_bucket_entries(env, now=NOW + timedelta(seconds=4))
    assert team_view_request_key(TEAM, "req_f4_new") in bodies

    # 3. Objective race: while sync_objectives_from_repository is mid-sweep (after reading DB
    # with old title "Old Title"), a concurrent live sync_objective updates it to "New Title"
    # and creates obj_f4_new. Sweep must NOT delete obj_f4_new or overwrite "New Title"!
    obj_existing = _make_objective("obj_f4_exist", title="Old Title", owner_canonical_user_id=_PERSON_ALICE_ID)
    objective_repo.insert_objective(obj_existing)
    await writer.sync_objective(obj_existing, now=NOW + timedelta(seconds=5))

    injected_obj = False

    async def _keys_with_objective_race(record: str, prefix: str = "", *, team: Optional[str] = None) -> list[str]:
        nonlocal injected_obj
        result = await real_keys(record, prefix, team=team)
        if not injected_obj and prefix == f"{TEAM}.objective.":
            injected_obj = True
            updated = obj_existing.model_copy(
                update={"title": "New Live Title", "updated_at": format_timestamp(NOW + timedelta(seconds=6))}
            )
            objective_repo.change_objective(
                obj_existing.objective_id,
                owner_agent_id=obj_existing.owner_agent_id,
                change=lambda rec: (
                    setattr(rec, "title", "New Live Title"),
                    setattr(rec, "updated_at", format_timestamp(NOW + timedelta(seconds=6))),
                ) is not None,
            )
            await writer.sync_objective(updated, now=NOW + timedelta(seconds=6))
            brand_new = _make_objective("obj_f4_new", title="Brand New", owner_canonical_user_id=_PERSON_ALICE_ID)
            objective_repo.insert_objective(brand_new)
            await writer.sync_objective(brand_new, now=NOW + timedelta(seconds=6))
            new_key = team_view_objective_key(TEAM, "obj_f4_new")
            if new_key not in result:
                result.append(new_key)
        return result

    monkeypatch.setattr(records, "keys", _keys_with_objective_race)
    await writer.sync_objectives_from_repository(
        now=NOW + timedelta(seconds=7), delete_untracked_kv_keys=True, force=True
    )
    monkeypatch.setattr(records, "keys", real_keys)

    bodies = _verify_all_bucket_entries(env, now=NOW + timedelta(seconds=7))
    assert bodies[team_view_objective_key(TEAM, "obj_f4_exist")]["title"] == "New Live Title"
    assert bodies[team_view_objective_key(TEAM, "obj_f4_new")]["title"] == "Brand New"

    # C32: Steady-state mutation tracking maps are empty after scans finish, and periodic
    # reconcile_requests / sync_objectives_from_repository perform ZERO per-key DB reads!
    assert writer._request_mutated_at == {}
    assert writer._objective_mutated_at == {}
    per_request_calls = 0
    per_objective_calls = 0
    real_list_for_req = custody_repo.list_open_for_request
    real_get_obj = objective_repo.get_objective

    def _counting_list_for_req(*args: Any, **kwargs: Any) -> Any:
        nonlocal per_request_calls
        per_request_calls += 1
        return real_list_for_req(*args, **kwargs)

    def _counting_get_obj(*args: Any, **kwargs: Any) -> Any:
        nonlocal per_objective_calls
        per_objective_calls += 1
        return real_get_obj(*args, **kwargs)

    monkeypatch.setattr(custody_repo, "list_open_for_request", _counting_list_for_req)
    monkeypatch.setattr(objective_repo, "get_objective", _counting_get_obj)
    await writer.reconcile_requests(now=NOW + timedelta(seconds=8), force=True)
    await writer.sync_objectives_from_repository(
        now=NOW + timedelta(seconds=8), delete_untracked_kv_keys=True, force=True
    )
    assert per_request_calls == 0
    assert per_objective_calls == 0
    assert writer._request_mutated_at == {}
    assert writer._objective_mutated_at == {}


@pytest.mark.asyncio
async def test_f5_deleted_roster_sequences_bounded_lru_evicts_oldest_ephemeral_keys(
    tmp_path: Path,
) -> None:
    """F5: Deleted ephemeral roster keys live in bounded LRU _deleted_roster_sequences,
    preventing unbounded memory growth while keeping recent deleted keys monotonic."""

    env = _setup_writer_env(tmp_path)
    writer = TeamViewWriter(
        team_id=TEAM,
        records_fn=lambda: env["records"],
        repository=env["custody_repo"],
        team_agents=env["team_agents"],
        people=env["people"],
        clock=env["clock"],
    )
    writer._max_deleted_roster_sequences = 3

    for idx in range(6):
        aid = f"ephemeral_w_{idx}"
        env["team_agents"].set_live(_make_agent(aid, state="idle"), notify=False)
        await writer.sync_roster_changes([aid], now=NOW + timedelta(seconds=idx))
        await writer.delete_roster_agent(aid)

    assert writer._last_sequences == {}
    assert len(writer._deleted_roster_sequences) == 3
    assert list(writer._deleted_roster_sequences.keys()) == [
        team_view_roster_key(TEAM, "ephemeral_w_3"),
        team_view_roster_key(TEAM, "ephemeral_w_4"),
        team_view_roster_key(TEAM, "ephemeral_w_5"),
    ]


@pytest.mark.asyncio
async def test_f6_team_view_reader_rejects_bad_signature_wrong_issuer_rollback_and_tombstone_resurrection(
    tmp_path: Path,
) -> None:
    """F6: TeamViewReader refuses bad_signature, wrong_issuer (non-team_services host),
    sequence rollback, and deleted tombstone resurrection."""

    from custom_agents.team_view_reader import TeamViewReader
    from custom_transport.protocol1.state_records import StateRecords

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    trust = env["trust"]
    records = env["records"]

    # 1. Legitimate entry signed by team_services.
    obj = _make_objective("obj_sec_1", title="V1", owner_canonical_user_id=_PERSON_ALICE_ID)
    await writer.sync_objective(obj, now=NOW)
    obj_key = team_view_objective_key(TEAM, "obj_sec_1")
    _rev, valid_v1_bytes = env["js"].buckets[env["bucket_name"]].entries[obj_key]

    reader = TeamViewReader(
        TEAM,
        trust_fn=lambda: trust,
        clock=lambda: NOW,
    )

    # 1a. bad_signature (tamper title bytes in signed JSON) -> refused, not cached.
    tampered_doc = json.loads(valid_v1_bytes)
    tampered_doc["body"]["title"] = "Tampered!"
    tampered_bytes = json.dumps(tampered_doc).encode("utf-8")
    assert await reader._verify_and_cache_raw(obj_key, tampered_bytes) is None
    assert reader.snapshot().objectives == {}

    # 1b. wrong_issuer (valid host certificate for lead/worker host, NOT team_services) -> refused.
    _trust2, _gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(
        tmp_path / "wrong_issuer", _FakeClock(NOW), partition_count=8
    )
    lead_records = StateRecords(
        env["js"], lambda: lead_id, PersistentTrustStore(_trust2, tmp_path / "wrong-issuer-trust.json")
    )
    forged_issuer_doc = lead_records.signed(
        TEAM_VIEW_RECORD,
        obj_key,
        tampered_doc["body"],
        sequence=10,
        issued_at=NOW,
    )
    forged_issuer_bytes = json.dumps(forged_issuer_doc).encode("utf-8")
    wrong_issuer_reader = TeamViewReader(
        TEAM,
        trust_fn=lambda: _trust2,
        clock=lambda: NOW,
    )
    assert await wrong_issuer_reader._verify_and_cache_raw(obj_key, forged_issuer_bytes) is None
    assert wrong_issuer_reader.snapshot().objectives == {}

    # 2. Sequence rollback: cache V2 (higher sequence), then replay V1 (lower sequence) -> refused!
    obj_v2 = obj.model_copy(update={"title": "V2", "updated_at": format_timestamp(NOW + timedelta(seconds=5))})
    await writer.sync_objective(obj_v2, now=NOW + timedelta(seconds=5))
    _rev2, valid_v2_bytes = env["js"].buckets[env["bucket_name"]].entries[obj_key]
    assert await reader._verify_and_cache_raw(obj_key, valid_v2_bytes) is not None
    assert reader.snapshot().objectives["obj_sec_1"].title == "V2"
    # Replay older V1 -> refused, V2 stays intact!
    assert await reader._verify_and_cache_raw(obj_key, valid_v1_bytes) is None
    assert reader.snapshot().objectives["obj_sec_1"].title == "V2"

    # 3. Tombstone resurrection: delete key, then re-present the exact same V2 record -> refused!
    reader._delete_cached_key(obj_key)
    assert "obj_sec_1" not in reader.snapshot().objectives
    assert await reader._verify_and_cache_raw(obj_key, valid_v2_bytes) is None
    assert "obj_sec_1" not in reader.snapshot().objectives
    _ = records


@pytest.mark.asyncio
async def test_f7_gateway_offline_fallback_checks_active_person_and_handles_resolver_errors(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F7: Gateway offline fallback uses PeopleDirectory.active_person_ref (rejecting disabled/removed
    people) and offloads person_ref_resolver via asyncio.to_thread with exception containment."""

    from types import SimpleNamespace

    from assistant_gateway.application.local_responses import (
        GatewayLocalResponseFactory,
        GatewayLocalResponseSettings,
    )
    from assistant_gateway.application.operational_control import (
        GatewayOperationalControlApplication,
        GatewayOperationalControlSettings,
        GatewayStopControlRequest,
    )
    from assistant_gateway.application.task_progress import (
        GatewayTaskProgressRequest,
        GatewayTaskProgressService,
        GatewayTaskProgressSettings,
    )
    from assistant_gateway.application.team_commands import TeamServicesUnavailable
    from assistant_gateway.domain.sessions import SessionRecord
    from assistant_gateway.team_view_tasks import GatewayTeamViewTasks

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    people: PeopleDirectory = env["people"]
    access_repo: AccessRepository = env["access_repo"]
    objective_repo = env["objective_repo"]
    objective_repo.insert_objective(
        _make_objective("obj_f7_alice", title="Alice Goal", owner_canonical_user_id=_PERSON_ALICE_ID)
    )
    await writer.reconcile_all(now=NOW)

    # Mark Alice disabled in PeopleDirectory -> active_person_ref MUST return None!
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
                changed_at_utc=NOW + timedelta(seconds=1),
            ),
        ],
        at=NOW + timedelta(seconds=1),
    )
    assert people.person_ref(_PERSON_ALICE_ID) == _PERSON_ALICE_REF
    assert people.active_person_ref(_PERSON_ALICE_ID) is None

    gw_cache = GatewayTeamViewTasks(
        TEAM,
        records_fn=lambda: env["records"],
        trust_fn=lambda: env["trust"],
        clock=env["clock"],
    )
    stop = asyncio.Event()
    watch_task = asyncio.create_task(gw_cache.run(None, stop))
    try:
        await asyncio.wait_for(gw_cache.ready.wait(), timeout=2.0)

        class _OfflineCommands:
            async def request(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                raise TeamServicesUnavailable("team_services offline")

        class _Sessions:
            def resolve_session(self, **_kwargs: Any) -> SessionRecord:
                return SessionRecord(
                    session_key="web:alice",
                    session_alias="alice",
                    conversation_id="conv_alice",
                    last_task_id=None,
                    manager_agent_id="lead_1",
                    channel_name="website",
                    user_id="alice",
                    chat_id="chat_alice",
                    thread_id=None,
                    status="active",
                    created_at=format_timestamp(NOW),
                    updated_at=format_timestamp(NOW),
                    owner_canonical_user_id=_PERSON_ALICE_ID,
                )

        class _ReqCtx:
            users_enabled = True

            def canonical_user_id(self, _route: Any) -> str:
                return _PERSON_ALICE_ID

            def requester_presentation_for_session(self, _session: Any, _route: Any) -> Any:
                return SimpleNamespace(canonical_user_id=_PERSON_ALICE_ID)

            def manager_principal(self, _route: Any) -> Any:
                return SimpleNamespace(canonical_user_id=_PERSON_ALICE_ID)

        class _Ids:
            def new_correlation_id(self) -> str:
                return "corr_f7"

            def new_message_id(self) -> str:
                return "msg_f7"

        class _ReqStore:
            def record(self, **_kwargs: Any) -> None:
                pass

            def create_request(self, **_kwargs: Any) -> None:
                pass

            def update_status(self, *_args: Any, **_kwargs: Any) -> None:
                pass

        local_resp = GatewayLocalResponseFactory(
            settings=GatewayLocalResponseSettings(instance_name="gw-f7", response_route="resp"),
            id_generator=_Ids(),  # type: ignore[arg-type]
        )

        # 1. Disabled person via active_person_ref gets NO cached status!
        prog = GatewayTaskProgressService(
            settings=GatewayTaskProgressSettings(
                default_session_key="web:alice",
                default_owner_canonical_user_id=_PERSON_ALICE_ID,
            ),
            sessions=_Sessions(),  # type: ignore[arg-type]
            request_context=_ReqCtx(),  # type: ignore[arg-type]
            manager=SimpleNamespace(manager_id="lead_1"),  # type: ignore[arg-type]
            id_generator=_Ids(),  # type: ignore[arg-type]
            local_responses=local_resp,
            team_commands=_OfflineCommands(),  # type: ignore[arg-type]
            team_view_cache=gw_cache,
            person_ref_resolver=people.active_person_ref,
        )
        resp_disabled = await prog.request(GatewayTaskProgressRequest(conversation_id="conv_alice"))
        assert "cached status" not in resp_disabled.text.lower()
        assert "temporarily unavailable" in resp_disabled.text.lower()

        ops = GatewayOperationalControlApplication(
            settings=GatewayOperationalControlSettings(
                response_route="resp",
                default_session_key="web:alice",
                default_owner_canonical_user_id=_PERSON_ALICE_ID,
            ),
            sessions=_Sessions(),  # type: ignore[arg-type]
            request_context=_ReqCtx(),  # type: ignore[arg-type]
            requests=_ReqStore(),  # type: ignore[arg-type]
            manager=SimpleNamespace(manager_id="lead_1"),  # type: ignore[arg-type]
            id_generator=_Ids(),  # type: ignore[arg-type]
            team_commands=_OfflineCommands(),  # type: ignore[arg-type]
            local_responses=local_resp,
            team_view_cache=gw_cache,
            person_ref_resolver=people.active_person_ref,
        )
        ops_disabled = await ops.stop(
            GatewayStopControlRequest(action="list_objectives", conversation_id="conv_alice")
        )
        assert "cached objectives" not in ops_disabled.text.lower()
        assert "Alice Goal" not in ops_disabled.text

        # 2. Resolver raising DB exception is caught cleanly in both services (never propagates).
        def _boom(_pid: str) -> Optional[str]:
            raise RuntimeError("sqlite busy")

        prog._person_ref_resolver = _boom
        ops._person_ref_resolver = _boom
        with caplog.at_level(logging.WARNING):
            resp_err = await prog.request(GatewayTaskProgressRequest(conversation_id="conv_alice"))
            ops_err = await ops.stop(
                GatewayStopControlRequest(action="inventory", conversation_id="conv_alice")
            )
        assert "temporarily unavailable" in resp_err.text.lower()
        assert "cached status" not in ops_err.text.lower()
        assert "event=gateway_offline_task_progress_person_ref_failed" in caplog.text
        assert "event=gateway_offline_status_person_ref_failed" in caplog.text
    finally:
        stop.set()
        await watch_task


@pytest.mark.asyncio
async def test_f12_empty_cache_without_team_services_confirmation_returns_no_offline_snapshot(
    tmp_path: Path,
) -> None:
    """F12: When UA1_TEAM_VIEW_<team> is empty and team_services has never answered a command,
    effective_as_of(writer_unreachable=True) returns None instead of ticking 'just now'."""

    from assistant_gateway.team_view_tasks import GatewayTeamViewTasks

    env = _setup_writer_env(tmp_path)
    clock = env["clock"]
    gw_cache = GatewayTeamViewTasks(
        TEAM,
        records_fn=lambda: env["records"],
        trust_fn=lambda: env["trust"],
        clock=clock,
        liveness_interval_seconds=0.05,
    )
    stop = asyncio.Event()
    watch_task = asyncio.create_task(gw_cache.run(None, stop))
    try:
        await asyncio.wait_for(gw_cache.ready.wait(), timeout=2.0)
        assert gw_cache.last_watch_alive_at is not None
        assert gw_cache.team_services_last_seen_at is None

        # Watch is live, so normal effective_as_of() is populated; writer_unreachable=True returns None!
        assert gw_cache.effective_as_of(writer_unreachable=False) is not None
        assert gw_cache.effective_as_of(writer_unreachable=True) is None
        assert gw_cache.cache_age_seconds(writer_unreachable=True) is None
        assert gw_cache.offline_status_snapshot(person_ref=_PERSON_ALICE_REF) is None
        assert gw_cache.render_offline_task_progress(_PERSON_ALICE_REF) is None
    finally:
        stop.set()
        await watch_task


@pytest.mark.asyncio
async def test_c35_reconcile_requests_matches_sync_request_for_unknown_and_restored_person_refs(
    tmp_path: Path,
) -> None:
    """C35: reconcile_requests uses the exact same _person_ref_is_active rule as sync_request,
    so both an unknown person_ref (not yet in the people copy) and a restored person whose ref
    was previously marked departed survive reconcile_requests without flapping."""

    env = _setup_writer_env(tmp_path)
    writer: TeamViewWriter = env["writer"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    access_repo: AccessRepository = env["access_repo"]
    team_agents: _FakeTeamAgents = env["team_agents"]
    team_agents.set_live(_make_agent("lead_c35", is_lead=True, state="idle"), notify=False)

    unknown_ref = "p-unknownPersonRef000001"

    # 1. Request for an unknown person_ref (not present in access_repo people copy).
    _st1, rec_unknown, _ch1 = custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_c35_unknown",
            root_task_id="task_c35_unknown",
            parent_task_id=None,
            request_id="req_c35_unknown",
            task_number=1,
            origin="person_request",
            requester_id="gateway-1",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_c35",
            dispatch_message_id="01950000-0000-7000-8000-00000000c351",
            authority_token=None,
            person_ref=unknown_ref,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    assert rec_unknown is not None
    await writer.sync_record(rec_unknown, now=NOW)

    # 2. Request for Alice, who departs (marking _PERSON_ALICE_REF in _departed_person_refs)
    # and is then restored to ACTIVE before reconcile_requests runs (no sync_request after restore!).
    _st2, rec_alice, _ch2 = custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_c35_alice",
            root_task_id="task_c35_alice",
            parent_task_id=None,
            request_id="req_c35_alice",
            task_number=1,
            origin="person_request",
            requester_id="gateway-1",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_c35",
            dispatch_message_id="01950000-0000-7000-8000-00000000c352",
            authority_token=None,
            person_ref=_PERSON_ALICE_REF,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    assert rec_alice is not None
    await writer.sync_record(rec_alice, now=NOW)

    # Disable Alice and run depart_person_entries -> adds _PERSON_ALICE_REF to _departed_person_refs.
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
                changed_at_utc=NOW + timedelta(seconds=1),
            ),
        ],
        at=NOW + timedelta(seconds=1),
    )
    await writer.depart_person_entries(_PERSON_ALICE_REF, now=NOW + timedelta(seconds=1))
    assert _PERSON_ALICE_REF in writer._departed_person_refs

    # Restore Alice to ACTIVE without calling sync_request first.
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
                changed_at_utc=NOW + timedelta(seconds=2),
            ),
        ],
        at=NOW + timedelta(seconds=2),
    )

    # Run reconcile_requests directly: BOTH req_c35_unknown AND req_c35_alice must be present
    # (and _PERSON_ALICE_REF must be cleared from _departed_person_refs)!
    await writer.reconcile_requests(now=NOW + timedelta(seconds=3), force=True)
    bodies = _verify_all_bucket_entries(env, now=NOW + timedelta(seconds=3))
    assert team_view_request_key(TEAM, "req_c35_unknown") in bodies
    assert team_view_request_key(TEAM, "req_c35_alice") in bodies
    assert _PERSON_ALICE_REF not in writer._departed_person_refs








