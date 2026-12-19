"""Regression tests for scheduled worker per-run root_task tokens and UA1_TEAM_VIEW occurrence sync."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_control.people_directory import PeopleDirectory
from custom_agents.agent_runtime_state import AgentProtocol1Collaborators
from custom_agents.protocol1_routing import enforce_inbound_topology_on_gateway
from storage.protocol1_durable_types import DeliveryRefused
from custom_agents.schedule_store import ScheduleStore
from custom_agents.scheduled_runtime import _enqueue_owner_run
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType
from custom_messages.wire.frame import Receiver, verify_frame
from custom_transport.protocol1.trust_state import PersistentTrustStore
from protocol1_durable.durable_outbox import sign_durable_frame
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.schedule_worker_repository import ScheduleWorkerRepository
from storage.team_custody_fsm import EDGE_TERMINAL_VIEW_TTL_SECONDS
from storage.team_custody_repository import TeamCustodyRepository
from team_services.scheduler import SchedulerOperations
from team_services.team_view import TeamViewWriter, team_view_scheduled_occurrence_body
from custom_messages.team_view_keys import TEAM_VIEW_RECORD, team_view_task_key
from tests.test_phase4_team_view import (
    INSTALLATION,
    NOW,
    TEAM,
    _FakeClock,
    _team_view_schema_validator,
    _WatchableJetStream,
    _WatchableStateRecords,
)
from tests.test_phase4_topology_enforcement import _build_trust_identities


def _storage_for(tmp_path: Path, name: str = "state.db") -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))


def _make_occurrence(
    *,
    occurrence_id: str = "sched_occ_abc123",
    schedule_id: str = "sched_1",
    task_id: str = "task_sched_occ_abc123",
    agent_id: str = "worker_1",
    owner_id: str = "u_alice",
    state: str = "admitted",
    created_at: datetime = NOW,
    finished_at: datetime | None = None,
) -> ScheduleOccurrenceV1:
    return ScheduleOccurrenceV1(
        occurrence_id=occurrence_id,
        schedule_id=schedule_id,
        due_at=created_at.isoformat(),
        task_id=task_id,
        team_id=TEAM,
        owner_canonical_user_id=owner_id,
        named_agent_type="KnowledgeCuratorAgent",
        execution_digest="d" * 64,
        agent_id=agent_id,
        claim_token="claim_1",
        state=state,
        created_at_utc=created_at,
        admitted_at_utc=created_at,
        finished_at_utc=finished_at,
    )


def _insert_occurrence(repo: ScheduleWorkerRepository, occ: ScheduleOccurrenceV1) -> None:
    from storage.schedule_occurrences import occurrence_index_columns

    state, due_at, admitted_at, finished_at = occurrence_index_columns(occ)
    p = repo.dialect.bind
    with repo._connect() as conn:
        conn.execute(
            f"INSERT INTO schedule_occurrences "
            f"(occurrence_id, schedule_id, task_id, team_id, owner_id, agent_id, state, due_at, admitted_at, finished_at, payload_json) "
            f"VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})",
            (
                occ.occurrence_id,
                occ.schedule_id,
                occ.task_id,
                occ.team_id,
                occ.owner_canonical_user_id,
                occ.agent_id,
                state,
                due_at,
                admitted_at,
                finished_at,
                occ.model_dump_json(),
            ),
        )
        conn.commit()


def test_team_view_scheduled_occurrence_body_matches_schema() -> None:
    """Published scheduled-occurrence task entries validate against team_view.schema.json."""

    validator = _team_view_schema_validator()
    body = team_view_scheduled_occurrence_body(
        task_id="task_sched_occ_abc123",
        holder_agent_id="worker_1",
        state="in_progress",
        since=NOW,
    )
    validator.validate(body)
    assert body["entry"] == "task"
    assert body["task_id"] == "task_sched_occ_abc123"
    assert body["request_id"] == "task_sched_occ_abc123"
    assert body["number"] == 1
    assert body["requester"] == "scheduler"
    assert body["holder"] == "worker_1"
    assert body["state"] == "in_progress"


def test_schedule_worker_repository_recent_occurrences_filters_by_retention(tmp_path: Path) -> None:
    """recent_occurrences returns unfinished and recently-finished rows, excluding expired rows."""

    repo = ScheduleWorkerRepository(_storage_for(tmp_path, "sched.db"))
    cutoff = NOW - timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
    open_occ = _make_occurrence(
        occurrence_id="sched_occ_open",
        task_id="task_sched_occ_open",
        state="admitted",
        created_at=NOW - timedelta(days=10),
        finished_at=None,
    )
    recent_done = _make_occurrence(
        occurrence_id="sched_occ_recent",
        task_id="task_sched_occ_recent",
        state="finished",
        created_at=NOW - timedelta(hours=2),
        finished_at=NOW - timedelta(hours=1),
    )
    expired_done = _make_occurrence(
        occurrence_id="sched_occ_old",
        task_id="task_sched_occ_old",
        state="finished",
        created_at=cutoff - timedelta(days=2),
        finished_at=cutoff - timedelta(seconds=1),
    )
    for occ in (open_occ, recent_done, expired_done):
        _insert_occurrence(repo, occ)

    found = {occ.task_id for occ in repo.recent_occurrences(TEAM, finished_after=cutoff)}
    assert found == {"task_sched_occ_open", "task_sched_occ_recent"}


@pytest.mark.asyncio
async def test_worker_scheduled_run_prefers_wire_root_task_token_on_protocol1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Protocol 1 workers must set prefer_wire_token=True so scheduled runs get a per-run root_task token."""

    captured_runs: list[Any] = []

    async def _fake_sign_scheduled_run(_agent: Any, _meta: Any, run: Any) -> bool:
        captured_runs.append(run)
        return False  # Stop after capturing the signing request.

    monkeypatch.setattr("custom_agents.scheduled_runtime.sign_scheduled_run", _fake_sign_scheduled_run)
    monkeypatch.setattr(
        "custom_agents.scheduled_runtime._with_conversation",
        lambda _a, _sid, _t, _h, meta, **_kw: meta,
    )

    worker = SimpleNamespace(
        id="agent_worker_1",
        team_id=TEAM,
        is_team_lead=False,
        protocol1=AgentProtocol1Collaborators(work_bridge=object()),
        ensure_request_timezone=lambda m, **_kw: m,
        logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
    )
    task = Task(
        task_id="task_sched_occ_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Curate personal knowledge page",
    )
    header = MessageHeader(
        from_agent_id="scheduler",
        to_routing_path="agent_worker_1",
        response_routing_key="edge:gateway",
        agent_signature="",
    )
    meta = MessageMeta(
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id="Alexei", scheduled_job_id="sched_kb_1"),
    )
    sched = ScheduledMessage(
        schedule_id="sched_kb_1",
        team_id=TEAM,
        target_routing_path="agent_worker_1",
        payload=task,
        payload_header=header,
        payload_meta=meta,
        next_fire_at=NOW.isoformat(),
        owner_canonical_user_id="Alexei",
    )

    started = await _enqueue_owner_run(
        worker,
        "sched_kb_1",
        sched,
        owner=SimpleNamespace(person_id="Alexei"),
        is_aar_review_schedule=False,
        schedule_admission=None,
        claim_token="claim_tok_1",
        from_runtime_mailbox=False,
    )
    assert started is False
    assert len(captured_runs) == 1
    assert captured_runs[0].prefer_wire_token is True
    assert captured_runs[0].root_task_id == "task_sched_occ_1"


@pytest.mark.asyncio
async def test_team_view_mirrors_scheduled_occurrences_and_unblocks_gateway_layer3(tmp_path: Path) -> None:
    """Locally-claimed scheduled occurrences mirrored into UA1_TEAM_VIEW allow worker task.result
    on the gateway without gateway_topology_task_view_cold, while still refusing other workers."""

    clock = _FakeClock(NOW)
    storage = _storage_for(tmp_path)
    custody_repo = TeamCustodyRepository(storage)
    schedule_store = ScheduleStore(db_path=str(tmp_path / "state.db"))
    access_repo = AccessRepository(storage)
    people = PeopleDirectory(access_repo, TEAM)
    alice_ref = "p-aliceOpaqueRef00000001"
    access_repo.record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id="u_alice",
            person_ref=alice_ref,
            standing=PersonStanding.ACTIVE,
            roles=["user"],
            changed_at_utc=NOW,
        )
    )

    ids = _build_trust_identities(clock)
    trust = ids["trust"]
    team_id_host = ids["ts"]
    worker_id_host = ids["w1"]
    other_worker_host = ids["w2"]
    persistent_trust = PersistentTrustStore(trust, tmp_path / "ts-trust.json")
    js = _WatchableJetStream()
    records = _WatchableStateRecords(js, lambda: team_id_host, persistent_trust)
    writer = TeamViewWriter(
        team_id=TEAM,
        records_fn=lambda: records,
        repository=custody_repo,
        schedule_store=schedule_store,
        people=people,
        clock=clock,
    )

    # 1. Pre-admission run_context.sign mirror survives flush_dirty_and_expired before DB commit.
    task_id = "task_sched_occ_live1"
    mirrored = await writer.sync_scheduled_occurrence(
        task_id=task_id,
        holder_agent_id="worker_1",
        state="in_progress",
        since=clock.now,
        now=clock.now,
        from_run_sign=True,
    )
    assert mirrored is True
    key = team_view_task_key(TEAM, task_id)
    assert await records.raw(TEAM_VIEW_RECORD, key) is not None

    # Flushing before schedule_occurrences commit must NOT delete the grace-protected entry.
    await writer.flush_dirty_and_expired(now=clock.now + timedelta(seconds=1))
    assert await records.raw(TEAM_VIEW_RECORD, key) is not None

    # 2. Once committed to schedule_occurrences (including standing-permit runs), flush + startup reconcile keep it.
    occ = _make_occurrence(
        occurrence_id="sched_occ_live1",
        task_id=task_id,
        agent_id="worker_1",
        owner_id="u_alice",
        state="finished",
        created_at=clock.now,
        finished_at=clock.now + timedelta(seconds=5),
    )
    _insert_occurrence(schedule_store.worker_records, occ)
    await writer.flush_dirty_and_expired(now=clock.now + timedelta(seconds=6))

    raw_doc = await records.raw(TEAM_VIEW_RECORD, key)
    assert raw_doc is not None
    parsed = json.loads(raw_doc[1].decode("utf-8"))
    body = parsed["body"]
    _team_view_schema_validator().validate(body)
    tv_entry = SimpleNamespace(
        task_id=body["task_id"],
        request_id=body["request_id"],
        number=body["number"],
        requester=body["requester"],
        holder=body.get("holder"),
        state=body["state"],
        since=body["since"],
        custody_token=body.get("custody_token"),
        custody_window=body.get("custody_window"),
        objective_id=body.get("objective_id"),
        sequence=parsed["sequence"],
    )

    class _FakeTeamViewTasks:
        def lookup_task(self, tid: str, *, refresh: bool = False) -> Any:
            _ = refresh
            return tv_entry if tid == task_id else None

        def lookup_roster(self, agent_id: str, *, refresh: bool = False) -> Any:
            _ = refresh
            if agent_id in {"worker_1", "worker_2"}:
                return SimpleNamespace(role="worker")
            return None

    gw_receiver = Receiver(INSTALLATION, TEAM, "edge", "web", ids["gw"].runtime)

    def _verify(signed: Any) -> Any:
        return verify_frame(
            signed.frame_bytes,
            arrived_on=signed.subject,
            receiver=gw_receiver,
            trust=trust,
            now=clock.now,
            replay=lambda _k: None,
        )

    # Legitimate scheduled worker task.result -> ALLOWED (no DeferDelivery / cold-view loop!).
    valid_frame = sign_durable_frame(
        identity=worker_id_host,
        kind="task.result",
        team=TEAM,
        body={
            "task_id": task_id,
            "sequence": 1,
            "delivery_ref": "dr_sched_0123456789abcdef",
            "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Done"}},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="worker_1",
        issued_at=clock.now,
    )
    verified_ok = _verify(valid_frame)
    decision = await enforce_inbound_topology_on_gateway(
        verified=verified_ok,
        kind="task.result",
        task_id=task_id,
        team_view_tasks=_FakeTeamViewTasks(),
        is_registered_scheduled_target=lambda ref, _c: ref == "dr_sched_0123456789abcdef",
    )
    assert decision is not None and decision.given_by_person is True

    # Another worker forging the same scheduled task_id -> REFUSED (edge_not_allowed, F1 intact!).
    forged_frame = sign_durable_frame(
        identity=other_worker_host,
        kind="task.result",
        team=TEAM,
        body={
            "task_id": task_id,
            "sequence": 1,
            "delivery_ref": "dr_sched_0123456789abcdef",
            "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Spoof"}},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="worker_2",
        issued_at=clock.now,
    )
    verified_spoof = _verify(forged_frame)
    with pytest.raises(DeliveryRefused) as exc_info:
        await enforce_inbound_topology_on_gateway(
            verified=verified_spoof,
            kind="task.result",
            task_id=task_id,
            team_view_tasks=_FakeTeamViewTasks(),
            is_registered_scheduled_target=lambda ref, _c: ref == "dr_sched_0123456789abcdef",
        )
    assert exc_info.value.reason == "edge_not_allowed"

    # 3. Startup reconciliation keeps the recent scheduled occurrence entry.
    await writer.reconcile_startup(now=clock.now + timedelta(seconds=10))
    assert await records.raw(TEAM_VIEW_RECORD, key) is not None

    # 4. Person departure deletes the person's scheduled occurrence task entry and blocks re-sync.
    access_repo.record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id="u_alice",
            person_ref=alice_ref,
            standing=PersonStanding.REMOVED,
            roles=[],
            changed_at_utc=clock.now + timedelta(seconds=11),
        )
    )
    deleted = await writer.depart_person_entries(alice_ref, now=clock.now + timedelta(seconds=12))
    assert deleted >= 1
    assert await records.raw(TEAM_VIEW_RECORD, key) is None
    await writer.flush_dirty_and_expired(now=clock.now + timedelta(seconds=15))
    assert await records.raw(TEAM_VIEW_RECORD, key) is None


@pytest.mark.asyncio
async def test_scheduler_service_invokes_on_run_signed_before_returning() -> None:
    """SchedulerService.handle invokes on_run_signed for successful claim-bound run_context.sign."""

    called: list[tuple[str, str]] = []

    async def _on_signed(task_id: str, agent_id: str, _now: datetime) -> None:
        called.append((task_id, agent_id))

    svc = SchedulerOperations(
        store=SimpleNamespace(),  # type: ignore[arg-type]
        people=SimpleNamespace(),  # type: ignore[arg-type]
        team_id=TEAM,
        identity_fn=lambda: None,
        verifier_fn=lambda: None,
        heartbeat_store_fn=lambda: None,  # type: ignore[arg-type, return-value]
        clock=lambda: NOW,
        logger=SimpleNamespace(warning=lambda *a, **k: None),  # type: ignore[arg-type]
    )
    svc.set_on_run_signed(_on_signed)
    svc.answer = lambda _verified: {  # type: ignore[method-assign]
        "outcome": "ok",
        "system_work": False,
        "authority": {"bound_to": {"type": "root_task", "id": "task_sched_occ_99"}},
    }
    from tests.team_services_support import make_test_verified_frame

    verified = make_test_verified_frame(
        "run_context.sign",
        {
            "request_id": "req_sched_sign_99",
            "schedule_id": "sched_occ_99",
            "scheduled_job_id": "sched_occ_99",
            "conversation_id": "conv_sched_99",
            "claim_purpose": "claim",
        },
        frame=SimpleNamespace(kind="run_context.sign", issuer=SimpleNamespace(agent="worker_1")),
    )
    reply = await svc.handle(verified)  # type: ignore[arg-type]
    assert reply["outcome"] == "ok"
    assert called == [("task_sched_occ_99", "worker_1")]
