"""Focused regression tests for Phase 3 Step 7b Fix Round 1 (F1-F25, C51, C52, SEC-5, SEC-6, CON-9)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from access_control.people_directory import PeopleDirectory
from custom_agents import contract_drain, runtime_recovery
from custom_agents.contract_drain_state import ContractDrain
from custom_agents.protocol1_control_work import (
    Protocol1ControlCoordinator,
    _verified_sender_flags,
)
from custom_agents.protocol1_custody_runtime import (
    PendingCustodyTakeover,
    PerTaskLockRegistry,
    Protocol1CustodyCoordinator,
)
from custom_agents.stuck_tasks import StuckTaskSettings, StuckTasks
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.control_v1 import ControlInstruction, Instruction
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handback_v1 import (
    HANDBACK_INTERRUPTED,
    HANDBACK_NOT_STARTED,
    HandedBackTaskV1,
    WIND_DOWN_OTHER_CONTRACT,
    WIND_DOWN_PARTITION_HANDOVER,
    WorkerHandbackRecord,
    WorkerLeaseLossEvidenceV1,
)
from custom_messages.enums import ControlType, MessageMetaType
from custom_transport.base import TransportPublishOptions
from custom_transport.nats_adapter import NatsTransportAdapter, NatsTransportConfig
from custom_transport.protocol1.durable_receiver import DeferDelivery
from custom_transport.subjects import NatsSubjectMapper
from instance_upgrades.gateway_work import (
    GatewayWorkUpgradeIssue,
    _UpgradeContext,
    _convert_worker_task_handbacks,
    _load_pending_report,
    _write_pending_report,
)
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings, resolve_storage_settings
from storage.sql_dialect import SQLITE
from storage.team_custody_repository import (
    CommandOutcome,
    CustodySequenceChanged,
    LEGACY_MIGRATION_REQUESTER,
    NewTaskCustodyRequest,
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_HANDED_BACK,
    STATE_WITHDRAWN,
    ScheduleOccurrenceHandbackSeed,
    TeamCustodyRepository,
)
from storage.worker_handback_repository import (
    HANDBACK_STATUS_CLOSING_MISROUTED,
    HANDBACK_STATUS_INVALID_SETTLED,
    HANDBACK_STATUS_RECEIVED,
    HANDBACK_STATUS_REDISPATCHED,
    WorkerHandbackRepository,
)
from team_services.custody import TeamCustodyService, custody_window_open_until
from team_services.custody_operations import CustodyOperations
from custom_transport.protocol1.delivery_refs import DeliveryRefs

NOW = datetime(2026, 12, 3, 12, 0, 0, tzinfo=timezone.utc)


def _outcome(team_id: str, now: datetime = NOW) -> CommandOutcome:
    return CommandOutcome(
        team_id=team_id,
        retry_key=f"rk_{uuid4().hex}",
        person_id="p_admin",
        kind="custody.decide",
        body_digest="bd_1",
        now=now,
        reply_for=lambda r: r,
    )


def _sqlite(tmp_path: Path, name: str = "fix1.db") -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))


def _req(
    *,
    team_id: str,
    task_id: str,
    now: datetime = NOW,
    requester_id: str = "lead_1",
    requester_target: str = "agent",
    target_kind: str = "pool",
    target_id: str = "Researcher",
    origin: str = "delegation",
    parent_task_id: str | None = "root_1",
    root_task_id: str | None = None,
    person_ref: str | None = None,
    schedule_id: str | None = None,
) -> NewTaskCustodyRequest:
    return NewTaskCustodyRequest(
        team_id=team_id,
        task_id=task_id,
        root_task_id=root_task_id or task_id,
        parent_task_id=parent_task_id,
        request_id=f"req_{task_id}",
        task_number=1,
        origin=origin,
        requester_id=requester_id,
        requester_target=requester_target,
        target_kind=target_kind,
        target_id=target_id,
        dispatch_message_id=f"msg_{task_id}",
        authority_token=None,
        person_ref=person_ref,
        schedule_id=schedule_id,
        objective_id=None,
        copy_expires_at=now + timedelta(hours=2),
        now=now,
        sender_roles=frozenset({"lead_host"}),
        sender_agent_id=requester_id if requester_target == "agent" else None,
        sender_session_role="lead" if requester_target == "agent" else None,
    )


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres])])
def dual_storage(request: pytest.FixtureRequest, tmp_path: Path) -> StorageSettings:
    if request.param == "postgres":
        dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
        if not dsn:
            pytest.skip("LIVE_TEST_POSTGRES_DSN required")
        return resolve_storage_settings({"backend": "postgres", "postgres": {"dsn": dsn}})
    return _sqlite(tmp_path, "dual.db")


# ---------------------------------------------------------------------------
# F1 (GEN-1 / FA-2): Error response after fail_task preserves custody_token
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f1_error_response_preserves_custody_token_after_fail_task(tmp_path: Path) -> None:
    """fail_task removes TaskInfo; turn_failure_runtime & lease_loss_wind_down pass custody_token explicitly."""
    from custom_agents.turn_failure_runtime import fail_task_after_turn_error

    settings = _sqlite(tmp_path, "f1.db")
    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("worker_1", "W1", "team_f1", "Researcher")
    task = Task(task_id="t_tok2", parent_task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="work")
    hdr = MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1")
    meta = MessageMeta(from_agent_name="Lead")
    tm.add_task(task, hdr, meta, owner_person_id="alice", protocol1_custody=True, awaiting_custody=False)
    info = tm.get_task_info("t_tok2")
    assert info is not None
    info.custody_token = 2

    captured: list[int | None] = []

    async def _send_err(_t: Any, _h: Any, _m: Any, _msg: str, **kw: Any) -> None:
        captured.append(kw.get("custody_token"))

    agent = SimpleNamespace(
        id="worker_1",
        team_id="team_f1",
        named_agent_type="Researcher",
        task_manager=tm,
        _conversation_store=None,
        _conversation_compactor=None,
        _conversation_summary_generator=None,
        _conversation_artifact_offloader=None,
        _logger=logging.getLogger("test.f1"),
        _send_task_error_response=_send_err,
        _refresh_self_agent_state=AsyncMock(),
        _notify_context_after_turn=AsyncMock(),
    )
    await fail_task_after_turn_error(agent, "t_tok2", info, RuntimeError("boom"))
    assert captured == [2]

    # Defense in depth: Protocol1CustodyCoordinator caches confirmed token even after TaskInfo is removed.
    coord = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=tm,
        on_timeout_handback=AsyncMock(),
    )
    coord._record_last_custody_token("t_tok2", 3)
    assert coord.last_custody_token("t_tok2") == 3
    await coord.close()


# ---------------------------------------------------------------------------
# F4 (DI-1): Incremental adoption drops replacement's lost task (SQLite + PG)
# ---------------------------------------------------------------------------


def test_f4_incremental_adoption_drops_replacements_lost_task_instead_of_resurrecting(
    dual_storage: StorageSettings,
) -> None:
    team = f"team_f4_{uuid4().hex[:8]}"
    agent_a = f"agent_a_{uuid4().hex[:6]}"
    agent_b = f"agent_b_{uuid4().hex[:6]}"
    agent_c = f"agent_c_{uuid4().hex[:6]}"
    tm_a = TaskManager(storage_settings=dual_storage, db_path=dual_storage.sqlite_path or "unused.db")
    tm_a.set_owner_identity(agent_a, "A", team, "Researcher")
    tm_b = TaskManager(storage_settings=dual_storage, db_path=dual_storage.sqlite_path or "unused.db")
    tm_b.set_owner_identity(agent_b, "B", team, "Researcher")
    tm_c = TaskManager(storage_settings=dual_storage, db_path=dual_storage.sqlite_path or "unused.db")
    tm_c.set_owner_identity(agent_c, "C", team, "Researcher")
    try:
        custody = TeamCustodyRepository(dual_storage)
        for tid, owner, tm_obj in (("t_x", agent_a, tm_a), ("t_own1", agent_b, tm_b), ("t_own2", agent_b, tm_b)):
            custody.record_task_request_copy(_req(team_id=team, task_id=tid, target_id="Researcher"))
            custody.process_claim(
                team_id=team,
                task_id=tid,
                claimant_agent_id=owner,
                claimant_runtime_id=f"rt_{owner}",
                claimant_agent_type="Researcher",
                claimant_roles=frozenset({"worker_host"}),
                claimant_agent_types=frozenset({"Researcher"}),
                claimant_session_role="worker",
                custody_window={"renewed_by": "host_record", "seconds": 300},
                now=NOW + timedelta(seconds=1),
            )
            tm_obj.add_task(
                Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=tid),
                MessageHeader(from_agent_id="lead_1", to_routing_path=owner),
                MessageMeta(),
                owner_person_id="alice",
            )

        # Agent C takes over t_own1 from Agent B in both team_services and runtime snapshots.
        custody.decide_custody_reassign(
            team_id=team,
            task_id="t_own1",
            seen_custody_token=1,
            target_kind="agent",
            target_id=agent_c,
            new_holder_runtime_id=f"rt_{agent_c}",
            new_holder_agent_type="Researcher",
            new_holder_session_id="sess_c",
            new_custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW + timedelta(seconds=5),
            command_outcome=_outcome(team, NOW + timedelta(seconds=5)),
        )
        tm_c.runtime_snapshot_coordinator.adopt_tasks_from_owner(agent_b, ["t_own1"])

        # Agent B now adopts t_x from Agent A while still having stale t_own1 in memory.
        result = tm_b.runtime_snapshot_coordinator.adopt_tasks_from_owner(agent_a, ["t_x"])
        assert result is not None
        assert result["adopted_task_ids"] == ["t_x"]
        assert tm_b.get_task_info("t_own1") is None
        assert tm_b.get_task_info("t_own2") is not None
        assert tm_b.get_task_info("t_x") is not None

        b_rows = tm_b.runtime_state_store._repository.load_task_runtime_by_owner(agent_b)
        b_tasks = sorted(t["task_id"] for t in json.loads(b_rows[0].runtime_state_json)["tasks"])
        assert b_tasks == ["t_own2", "t_x"]
    finally:
        for owner_id, mgr in ((agent_a, tm_a), (agent_b, tm_b), (agent_c, tm_c)):
            mgr.runtime_state_store.clear_task_runtime(owner_id)


# ---------------------------------------------------------------------------
# F5 (DI-3): decide_custody_reassign updates target & allows recovered claim (SQLite + PG)
# ---------------------------------------------------------------------------


def test_f5_reassign_updates_target_and_allows_recovered_claim(dual_storage: StorageSettings) -> None:
    team = f"team_f5_{uuid4().hex[:8]}"
    tid = f"t_direct_{uuid4().hex[:8]}"
    repo = TeamCustodyRepository(dual_storage)
    repo.record_task_request_copy(
        _req(team_id=team, task_id=tid, target_kind="agent", target_id="worker_1")
    )
    repo.process_claim(
        team_id=team,
        task_id=tid,
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW,
    )
    decided = repo.decide_custody_reassign(
        team_id=team,
        task_id=tid,
        seen_custody_token=1,
        target_kind="agent",
        target_id="worker_2",
        new_holder_runtime_id="rt_2",
        new_holder_agent_type="Researcher",
        new_holder_session_id="sess_2",
        new_custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW + timedelta(seconds=120),
        command_outcome=_outcome(team, NOW + timedelta(seconds=120)),
    )
    assert decided.record is not None
    assert decided.record.target_kind == "agent"
    assert decided.record.target_id == "worker_2"
    assert decided.record.holder_agent_id == "worker_2"

    # Recovered task.claimed from worker_2 must succeed (already_holder), never invalid_claimant!
    claim = repo.process_claim(
        team_id=team,
        task_id=tid,
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="Researcher",
        claimant_session_id="sess_2",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW + timedelta(seconds=125),
    )
    assert claim.decision == "already_holder"


# ---------------------------------------------------------------------------
# F6 (DI-4) & F17 (FA-7 / DI-5): Invalid settled handbacks & pending report
# ---------------------------------------------------------------------------


def test_f6_f17_invalid_settled_handback_quarantined_unsettled_closing_raises_and_pending_report(
    tmp_path: Path,
) -> None:
    settings = _sqlite(tmp_path, "f6.db")
    repo = WorkerHandbackRepository(settings)
    db_path = Path(str(settings.sqlite_path))
    now_iso = NOW.isoformat()

    # 1. Corrupt settled row (status='redispatched') is quarantined to invalid_settled;
    #    WorkerHandbackRepository & StuckTasks.findings() never crash.
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO worker_task_handbacks(handback_id,team_id,task_id,worker_agent_id,"
            "disposition,status,received_at,updated_at,payload_json) VALUES (?,?,?,?,?,?,?,?,?)",
            ("hb_bad_settled", "team_f6", "t_bad", "worker_old", HANDBACK_INTERRUPTED, HANDBACK_STATUS_REDISPATCHED, now_iso, now_iso, json.dumps({"handback_id": "hb_bad_settled", "handed_back": {"task_id": "t_bad"}})),
        )
        conn.commit()
    ctx = _UpgradeContext(team_id="team_f6", now=NOW, delivery_refs=DeliveryRefs(team="team_f6", key=b"k" * 32))
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        _convert_worker_task_handbacks(conn, SQLITE, ctx)
        conn.commit()
        new_status = conn.execute(
            "SELECT status FROM worker_task_handbacks WHERE handback_id = 'hb_bad_settled'"
        ).fetchone()[0]
    assert new_status == HANDBACK_STATUS_INVALID_SETTLED
    assert any(i.category == "invalid_settled_handback" for i in ctx.issues)
    assert repo.list_redispatched("team_f6", updated_before=NOW + timedelta(hours=1)) == ()
    assert repo.list_for_task("team_f6", "t_bad") == ()
    assert repo.interruption_count("team_f6", "t_bad") == 0
    stuck_tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    stuck_tm.set_owner_identity("lead_1", "Lead", "team_f6", "TeamArchitect")
    stuck_agent = SimpleNamespace(
        id="lead_1",
        team_id="team_f6",
        task_manager=stuck_tm,
        _schedule_store=SimpleNamespace(all_rows=lambda: []),
        _logger=logging.getLogger("test.f6.stuck"),
    )
    stuck = StuckTasks(stuck_agent, StuckTaskSettings())
    assert stuck.findings(NOW) == []

    # 2. Corrupt unsettled closing_* row MUST raise RuntimeError during upgrade!
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO worker_task_handbacks(handback_id,team_id,task_id,worker_agent_id,"
            "disposition,status,received_at,updated_at,payload_json) VALUES (?,?,?,?,?,?,?,?,?)",
            ("hb_bad_closing", "team_f6", "t_bad2", "worker_old", HANDBACK_INTERRUPTED, HANDBACK_STATUS_CLOSING_MISROUTED, now_iso, now_iso, "{corrupt"),
        )
        conn.commit()
    ctx2 = _UpgradeContext(team_id="team_f6", now=NOW, delivery_refs=DeliveryRefs(team="team_f6", key=b"k" * 32))
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        with pytest.raises(RuntimeError, match="Unsettled handback row hb_bad_closing"):
            _convert_worker_task_handbacks(conn, SQLITE, ctx2)

    # 3. F17: _load_pending_report preserves invalid_settled_handback!
    report_path = tmp_path / "pending_report.json"
    _write_pending_report(
        report_path,
        team_id="team_f6",
        now=NOW,
        issues=[
            GatewayWorkUpgradeIssue(
                category="invalid_settled_handback",
                table="worker_task_handbacks",
                record_id="hb_bad_settled",
                reason="quarantined",
                detail="validation error",
            )
        ],
    )
    loaded = _load_pending_report(report_path, "team_f6")
    assert [i.category for i in loaded] == ["invalid_settled_handback"]


# ---------------------------------------------------------------------------
# F7 (FA-1 / DI-7): maintain() sweeps dead-holder stop_requested claimed rows
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f7_maintain_sweeps_dead_holder_stop_requested_claimed_row(tmp_path: Path) -> None:
    settings = _sqlite(tmp_path, "f7.db")
    repo = TeamCustodyRepository(settings)
    repo.record_task_request_copy(_req(team_id="team_f7", task_id="t_dead_stop", now=NOW))
    repo.process_claim(
        team_id="team_f7",
        task_id="t_dead_stop",
        claimant_agent_id="worker_dead",
        claimant_runtime_id="rt_dead",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"ends_at": (NOW + timedelta(seconds=60)).isoformat()},
        now=NOW,
    )
    stop_res = repo.record_task_stop_copy(
        team_id="team_f7",
        task_id="t_dead_stop",
        sender_agent_id="lead_1",
        sender_is_lead=True,
        sender_is_team_services=False,
        now=NOW + timedelta(seconds=5),
    )
    assert stop_res.action == "forwarded_to_holder"

    clock = {"now": NOW + timedelta(seconds=30)}
    svc = TeamCustodyService(
        team_id="team_f7",
        repository=repo,
        team_view=SimpleNamespace(
            startup_reconciled=True,
            reconcile_all=AsyncMock(),
            sync_pending=AsyncMock(),
            flush_dirty_and_expired=AsyncMock(),
        ),
        outbox_fn=lambda: None,
        installation_fn=lambda: "inst_f7",
        clock=lambda: clock["now"],
    )
    # Inside window -> stays CLAIMED.
    await svc.maintain()
    assert repo.get("team_f7", "t_dead_stop").state == STATE_CLAIMED

    # Past window (+ clock skew) -> maintain() sweeps it to STATE_CANCELLED!
    clock["now"] = NOW + timedelta(minutes=10)
    await svc.maintain()
    after = repo.get("team_f7", "t_dead_stop")
    assert after is not None and after.state == STATE_CANCELLED and after.holder_agent_id is None


# ---------------------------------------------------------------------------
# F8 (FA-3 / CON-5): Out-of-order task.stop before task.request copy
# ---------------------------------------------------------------------------


def test_f8_early_stop_before_request_copy_withdraws_delayed_request_for_lead_and_non_lead(
    tmp_path: Path,
) -> None:
    repo = TeamCustodyRepository(_sqlite(tmp_path, "f8.db"))
    # 1. Lead stops task-A before task.request copy arrives.
    res_lead = repo.record_task_stop_copy(
        team_id="team_f8",
        task_id="t_early_lead",
        sender_agent_id="lead_1",
        sender_is_lead=True,
        sender_is_team_services=False,
        now=NOW,
    )
    assert res_lead.action == "early_stop_recorded"
    _, row_a, created_a = repo.record_task_request_copy(
        _req(team_id="team_f8", task_id="t_early_lead", now=NOW + timedelta(seconds=1))
    )
    assert created_a is True and row_a is not None
    assert row_a.state == STATE_WITHDRAWN and row_a.stop_requested is True
    claim_a = repo.process_claim(
        team_id="team_f8",
        task_id="t_early_lead",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW + timedelta(seconds=2),
    )
    assert claim_a.decision == "withdrawn"

    # 2. Non-lead requester stops task-B before task.request copy arrives (never refused/dead-lettered!).
    res_nonlead = repo.record_task_stop_copy(
        team_id="team_f8",
        task_id="t_early_sub",
        sender_agent_id="specialist_1",
        sender_is_lead=False,
        sender_is_team_services=False,
        now=NOW,
    )
    assert res_nonlead.action == "early_stop_recorded"
    assert res_nonlead.refusal_code is None
    _, row_b, created_b = repo.record_task_request_copy(
        _req(
            team_id="team_f8",
            task_id="t_early_sub",
            requester_id="specialist_1",
            now=NOW + timedelta(seconds=1),
        )
    )
    assert created_b is True and row_b is not None and row_b.state == STATE_WITHDRAWN


# ---------------------------------------------------------------------------
# F9 (CON-1): _drop_adopted_task releases _task_lock before settlement callback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f9_drop_adopted_task_does_not_deadlock_settlement_callback(tmp_path: Path) -> None:
    tm = TaskManager(storage_settings=_sqlite(tmp_path, "f9.db"))
    tm.set_owner_identity("new_lead", "Lead", "team_f9", "TeamArchitect")
    tm.add_task(
        Task(task_id="t1", task_type=MessageMetaType.REQUEST, problem_statement="t1"),
        MessageHeader(from_agent_id="gw"),
        MessageMeta(),
        owner_person_id="alice",
        protocol1_custody=True,
        awaiting_custody=True,
    )
    lock_was_held: list[bool] = []
    settled = asyncio.Event()

    async def _on_settled(_tk: PendingCustodyTakeover, _reason: str) -> None:
        lock_was_held.append(coord._lock_registry._locks.get("t1").locked() if "t1" in coord._lock_registry._locks else False)
        # Re-entering _task_lock("t1") must succeed without deadlocking!
        async with coord._task_lock("t1"):
            settled.set()

    coord = Protocol1CustodyCoordinator(
        agent_id="new_lead",
        task_manager=tm,
        on_timeout_handback=AsyncMock(),
        on_takeover_settled=_on_settled,
    )
    coord._pending_takeovers["t1"] = PendingCustodyTakeover(
        task_id="t1",
        from_holder_agent_id="old_lead",
        seen_custody_token=1,
        source_owner_agent_id="old_lead",
    )
    await asyncio.wait_for(coord._drop_adopted_task("t1", reason="custody_lost"), timeout=2.0)
    await asyncio.wait_for(settled.wait(), timeout=2.0)
    assert lock_was_held == [False]
    assert tm.get_task_info("t1") is None
    await coord.close()


# ---------------------------------------------------------------------------
# F10 (CON-2 & CON-4): Shared per-task lock serializes steer/admit & stop/register
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f10_shared_task_lock_serializes_stop_and_register_awaiting(tmp_path: Path) -> None:
    tm = TaskManager(storage_settings=_sqlite(tmp_path, "f10.db"))
    tm.set_owner_identity("worker_1", "W1", "team_f10", "Researcher")
    tm.add_task(
        Task(task_id="t_race", parent_task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="race"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
        MessageMeta(),
        owner_person_id="alice",
        protocol1_custody=True,
        awaiting_custody=True,
    )
    shared_locks = PerTaskLockRegistry()
    stopped_flag = {"stopped": False}
    custody_coord = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=tm,
        on_timeout_handback=AsyncMock(),
        task_lock_registry=shared_locks,
        is_task_stopped=lambda tid: tid == "t_race" and stopped_flag["stopped"],
    )
    control_coord = Protocol1ControlCoordinator(
        agent_id="worker_1",
        task_lock_registry=shared_locks,
    )
    assert control_coord._shared_lock_registry is custody_coord.task_lock_registry

    # Once stop is recorded, register_awaiting_task must NOT arm a timer or clear _dropped_at!
    stopped_flag["stopped"] = True
    custody_coord.record_unconfirmed_stop("t_race", reply_target="agent", reply_id="lead_1")
    reg_outcome = await custody_coord.register_awaiting_task(
        "t_race", reply_target="agent", reply_id="lead_1", fresh_admission=True
    )
    assert reg_outcome == "dropped"
    assert "t_race" in custody_coord._dropped_at
    assert "t_race" not in custody_coord._awaiting_timers
    await custody_coord.close()


# ---------------------------------------------------------------------------
# F11 (CON-3 / FA-5): Startup worker contract drain re-arms late-admitted task
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f11_startup_worker_contract_drain_rearms_late_admitted_task(tmp_path: Path) -> None:
    tm = TaskManager(storage_settings=_sqlite(tmp_path, "f11.db"))
    tm.set_owner_identity("startup_w1", "SW1", "team_f11", "Researcher")
    handbacks_sent: list[str] = []

    async def _send_hb(**kw: Any) -> Any:
        handbacks_sent.append(kw["task_id"])
        return SimpleNamespace(published=True)

    bridge = SimpleNamespace(
        stop_pool_receiver=AsyncMock(return_value=True),
        send_task_handback=_send_hb,
        custody_coordinator=None,
        session_id="sess_1",
    )
    agent = SimpleNamespace(
        id="startup_w1",
        name="SW1",
        team_id="team_f11",
        named_agent_type="Researcher",
        is_team_lead=False,
        _worker_launch=None,
        _worker_ready=True,
        _should_exit=asyncio.Event(),
        _active_turn_registry=None,
        _active_tasks=set(),
        _owned_tasks=set(),
        _running_turns={},
        schedule_workers={},
        _execution_lanes=SimpleNamespace(held_lanes=lambda: ()),
        _protocol1_work_bridge=bridge,
        _protocol1_custody_coordinator=None,
        task_manager=tm,
        deferred_inbox=None,
        _logger=logging.getLogger("test.f11"),
        _ensure_nats_transport_adapter=lambda: SimpleNamespace(
            unsubscribe_consumer_role=AsyncMock(return_value=0)
        ),
    )
    await contract_drain.drain_agent(agent, "other contract", cause=WIND_DOWN_OTHER_CONTRACT)
    await asyncio.wait_for(agent._contract_drain.task, timeout=3.0)
    await asyncio.wait_for(agent._lease_loss_wind_down.task, timeout=3.0)

    # Late in-flight task arrives after first wind-down finished.
    tm.add_task(
        Task(task_id="t_late", parent_task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="late"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="startup_w1"),
        MessageMeta(),
        owner_person_id="alice",
        protocol1_custody=True,
        awaiting_custody=False,
    )
    assert await contract_drain.holds_work(agent) is True
    await asyncio.wait_for(agent._lease_loss_wind_down.task, timeout=3.0)
    assert handbacks_sent == ["t_late"]
    assert await contract_drain.holds_work(agent) is False


# ---------------------------------------------------------------------------
# F13 (GEN-3) & C52: Adopted task gone (lead edge-bound) & drain cause propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f13_c52_adopted_task_gone_edge_bound_and_draining_cause(tmp_path: Path) -> None:
    settings = _sqlite(tmp_path, "f13.db")
    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("lead_new", "Lead", "team_f13", "TeamArchitect")
    custody_repo = TeamCustodyRepository(settings)
    custody_repo.record_task_request_copy(
        replace(
            _req(
                team_id="team_f13",
                task_id="t_root_gone",
                requester_target="edge",
                requester_id="gw_1",
                origin="person_request",
                parent_task_id=None,
                target_kind="agent",
                target_id="lead_new",
            ),
            delivery_ref="dref_f13",
        )
    )
    custody_repo.process_claim(
        team_id="team_f13",
        task_id="t_root_gone",
        claimant_agent_id="lead_new",
        claimant_runtime_id="rt_lead",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset({"TeamArchitect"}),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=NOW,
    )
    custody_repo.record_task_request_copy(
        _req(
            team_id="team_f13",
            task_id="t_drain_deleg",
            requester_target="agent",
            requester_id="lead_1",
            origin="delegation",
            target_kind="agent",
            target_id="lead_new",
        )
    )
    custody_repo.process_claim(
        team_id="team_f13",
        task_id="t_drain_deleg",
        claimant_agent_id="lead_new",
        claimant_runtime_id="rt_lead",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset({"TeamArchitect"}),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=NOW,
    )
    sent_results: list[dict[str, Any]] = []
    sent_handbacks: list[dict[str, Any]] = []

    async def _send_res(**kw: Any) -> Any:
        sent_results.append(kw)
        return SimpleNamespace(published=True)

    async def _send_hb(**kw: Any) -> Any:
        sent_handbacks.append(kw)
        return SimpleNamespace(published=True)

    bridge = SimpleNamespace(
        send_task_result=_send_res,
        send_task_handback=_send_hb,
        custody_coordinator=None,
        session_id="sess_lead",
    )
    lead = SimpleNamespace(
        id="lead_new",
        team_id="team_f13",
        is_team_lead=True,
        task_manager=tm,
        _team_custody_repository=custody_repo,
        _protocol1_work_bridge=bridge,
        _contract_drain=ContractDrain(
            reason="handover", started_at=NOW, cause=WIND_DOWN_PARTITION_HANDOVER
        ),
        _logger=logging.getLogger("test.f13"),
    )
    tk_edge = PendingCustodyTakeover(task_id="t_root_gone", from_holder_agent_id="lead_old", seen_custody_token=1)
    await runtime_recovery.handle_adopted_task_gone(lead, tk_edge, 2)
    assert len(sent_results) == 1
    assert sent_results[0]["task"].task_id == "t_root_gone"
    assert sent_results[0]["task"].errors
    assert sent_results[0]["custody_version"] == 2

    # C52: handle_adopted_task_draining uses ContractDrain.cause (WIND_DOWN_PARTITION_HANDOVER)!
    tk_deleg = PendingCustodyTakeover(task_id="t_drain_deleg", from_holder_agent_id="worker_old", seen_custody_token=2)
    outcome = await runtime_recovery.handle_adopted_task_draining(lead, tk_deleg, 3)
    assert outcome == "handed_back"
    assert len(sent_handbacks) == 1
    assert WIND_DOWN_PARTITION_HANDOVER in str(sent_handbacks[0]["reason"])


# ---------------------------------------------------------------------------
# F15 (FA-4): Escalation closes STATE_HANDED_BACK via authorized task.stop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f15_escalation_cancels_custody_via_authorized_stop_not_task_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from custom_agents import protocol1_control_work as pcw
    from custom_agents import worker_interruption_escalation as esc

    settings = _sqlite(tmp_path, "f15.db")
    repo = TeamCustodyRepository(settings)
    repo.record_task_request_copy(
        _req(
            team_id="team_f15",
            task_id="t_esc_1",
            requester_target="edge",
            requester_id="gw_1",
            origin="schedule_run",
            parent_task_id=None,
            schedule_id="sched_1",
        )
    )
    repo.process_claim(
        team_id="team_f15",
        task_id="t_esc_1",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW,
    )
    hb_copy = repo.record_task_handback_copy(
        team_id="team_f15",
        task_id="t_esc_1",
        sender_agent_id="worker_1",
        handback_id="hb_esc_1",
        disposition=HANDBACK_INTERRUPTED,
        handback_custody_token=1,
        now=NOW + timedelta(seconds=5),
    )
    assert hb_copy.record is not None and hb_copy.record.state == STATE_HANDED_BACK

    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("lead_1", "Lead", "team_f15", "TeamArchitect")
    sent_notices: list[MessageEnvelope] = []

    async def _fake_stop(_ag: Any, *, task_id: str, stop_id: str, reason: str, cascade_to_subtasks: bool) -> bool:
        stop_res = repo.record_task_stop_copy(
            team_id="team_f15",
            task_id=task_id,
            sender_agent_id="lead_1",
            sender_is_lead=True,
            sender_is_team_services=False,
            now=NOW + timedelta(seconds=6),
        )
        assert stop_res.action == "withdrawn"
        return True

    async def _fake_outbound(_ag: Any, *, message: MessageEnvelope, routing_key: str) -> None:
        sent_notices.append(message)

    monkeypatch.setattr(pcw, "can_send_team_stop", lambda _ag: True)
    monkeypatch.setattr(pcw, "send_protocol1_task_stop", _fake_stop)
    from custom_agents import protocol1_work as p1w

    monkeypatch.setattr(p1w, "send_agent_outbound", _fake_outbound)

    lead = SimpleNamespace(
        id="lead_1",
        name="Lead",
        team_id="team_f15",
        is_team_lead=True,
        task_manager=tm,
        _logger=logging.getLogger("test.f15"),
    )
    hb_rec = WorkerHandbackRecord(
        handback_id="hb_esc_1",
        team_id="team_f15",
        worker_agent_id="worker_1",
        worker_named_agent_type="Researcher",
        evidence=WorkerLeaseLossEvidenceV1(launch_id="l1", lease_lost_at_utc=NOW, reason="lease lost"),
        handed_back=HandedBackTaskV1(
            task_id="t_esc_1",
            disposition=HANDBACK_INTERRUPTED,
            prior_state="in_progress",
            task=Task(task_id="t_esc_1", task_type=MessageMetaType.REQUEST, problem_statement="run"),
            header=MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
            meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="alice", scheduled_job_id="sched_1")),
        ),
    )
    await esc._cancel_task(lead, hb_rec, "Stopped after 3 interruptions.")
    assert repo.get("team_f15", "t_esc_1").state == STATE_WITHDRAWN
    assert len(sent_notices) == 1
    assert isinstance(sent_notices[0].msg_content, UserNotification)


# ---------------------------------------------------------------------------
# F18 (SEC-1 / DI-6): Legacy migrated row enforces window after first takeover
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f18_legacy_migrated_row_enforces_custody_window_after_first_010_takeover(
    tmp_path: Path,
) -> None:
    settings = _sqlite(tmp_path, "f18.db")
    with sqlite3.connect(str(settings.sqlite_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS runtime_task_custody ("
            "team_id TEXT NOT NULL, task_id TEXT NOT NULL, holder_agent_id TEXT NOT NULL, "
            "holder_named_agent_type TEXT, claimed_at TEXT NOT NULL, PRIMARY KEY (team_id, task_id))"
        )
        conn.execute(
            "INSERT INTO runtime_task_custody VALUES (?, ?, ?, ?, ?)",
            ("team_f18", "t_mig", "worker_09", "Researcher", NOW.isoformat()),
        )
        conn.commit()
    repo = TeamCustodyRepository(settings)
    row_before = repo.get("team_f18", "t_mig")
    assert row_before is not None and row_before.requester_id == LEGACY_MIGRATION_REQUESTER
    # Before first 0.10 takeover: window is None so takeover is allowed.
    win_before = await custody_window_open_until(
        row_before,
        team_id="team_f18",
        installation=None,
        records=None,
        trust=None,
        now=NOW + timedelta(seconds=1),
        latest_host_issued_at=lambda _rt, fallback: fallback,
    )
    assert win_before is None

    # After 0.10 host takes over (holder_runtime_id set, custody_token=2): window MUST be enforced!
    decided = repo.decide_custody_reassign(
        team_id="team_f18",
        task_id="t_mig",
        seen_custody_token=1,
        target_kind="agent",
        target_id="worker_010",
        new_holder_runtime_id="rt_010",
        new_holder_agent_type="Researcher",
        new_holder_session_id="sess_010",
        new_custody_window={"renewed_by": "host_record", "seconds": 300},
        now=NOW + timedelta(seconds=2),
        command_outcome=_outcome("team_f18", NOW + timedelta(seconds=2)),
    )
    assert decided.record is not None
    win_after = await custody_window_open_until(
        decided.record,
        team_id="team_f18",
        installation=None,
        records=None,
        trust=None,
        now=NOW + timedelta(seconds=5),
        latest_host_issued_at=lambda _rt, fallback: fallback,
    )
    assert win_after is not None and win_after > NOW + timedelta(seconds=5)


# ---------------------------------------------------------------------------
# F19 (SEC-2): custody.decide refuses departed person's task
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f19_custody_decide_refuses_departed_person_task(tmp_path: Path) -> None:
    settings = _sqlite(tmp_path, "f19.db")
    access_repo = AccessRepository(settings)
    alice_ref = "p-" + "A" * 22
    access_repo.record_person(
        TeamPersonV1(
            team_id="team_f19",
            person_id="usr_alice",
            display_name="Alice",
            person_ref=alice_ref,
            standing=PersonStanding.DISABLED,
            changed_at_utc=NOW,
        )
    )
    people = PeopleDirectory(access_repo, team_id="team_f19")
    repo = TeamCustodyRepository(settings)
    repo.record_task_request_copy(_req(team_id="team_f19", task_id="t_dep", person_ref=alice_ref))
    repo.process_claim(
        team_id="team_f19",
        task_id="t_dep",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"ends_at": (NOW + timedelta(seconds=10)).isoformat()},
        now=NOW,
    )
    svc = TeamCustodyService(
        team_id="team_f19",
        repository=repo,
        team_view=None,
        outbox_fn=lambda: SimpleNamespace(),
        installation_fn=lambda: "inst_f19",
        people=people,
        clock=lambda: NOW + timedelta(minutes=5),
    )
    ops = CustodyOperations(
        team_id="team_f19",
        custody_service=svc,
        people=people,
        records_fn=lambda: None,
        trust_fn=lambda: None,
        clock=lambda: NOW + timedelta(minutes=5),
    )
    decide_body = {
        "task_id": "t_dep",
        "request_id": "req_dec_f19",
        "seen_custody_token": 1,
        "decision": {
            "type": "reassign",
            "to": {"target": "agent", "agent": "worker_2"},
        },
    }
    verified = SimpleNamespace(
        frame=SimpleNamespace(
            kind="custody.decide",
            body=decide_body,
            issuer=SimpleNamespace(agent="worker_2", runtime="rt_2", session="sess_2"),
            message_id="msg_dec_f19",
        ),
        raw={"body": decide_body, "idempotency_key": "idem_dec_f19", "body_digest": "bd_f19"},
        certificate=SimpleNamespace(roles=("worker_host",), agent_types=("Researcher",), runtime="rt_2"),
        session=SimpleNamespace(agent="worker_2", agent_id="worker_2", agent_type="Researcher", role="worker", session_id="sess_2"),
        authority=None,
    )
    reply = await ops.handle(verified)
    assert reply["outcome"] == "request_closed"
    assert repo.get("team_f19", "t_dep").holder_agent_id == "worker_1"


# ---------------------------------------------------------------------------
# F20 (SEC-3): publish_subject & operational=True refuse moved classes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f20_publish_subject_and_operational_gate_enforce_moved_boundaries() -> None:
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(name="sec3", jetstream_enabled=False),
        mapper=NatsSubjectMapper(team_id="team_sec3"),
    )
    adapter._nc = SimpleNamespace(is_connected=True)
    task_env = MessageEnvelope(
        msg_header=MessageHeader(from_agent_id="w1", to_routing_path="w2"),
        msg_meta=MessageMeta(),
        msg_content=Task(task_type=MessageMetaType.REQUEST, problem_statement="moved"),
    )
    ctrl_env = MessageEnvelope(
        msg_header=MessageHeader(from_agent_id="w1", to_routing_path="w2"),
        msg_meta=MessageMeta(),
        msg_content=ControlInstruction(
            type=ControlType.CONTROL_MSG,
            instruction=Instruction(instruction="stop"),
            target_task_id="t1",
        ),
    )
    with pytest.raises(RuntimeError, match="moved to protocol 1"):
        await adapter.publish_subject(subject="team_sec3.agent.w2.work", envelope=task_env)
    with pytest.raises(RuntimeError, match="cannot be published to the legacy operational subject"):
        await adapter.publish(
            envelope=task_env, routing_key="w2", options=TransportPublishOptions(operational=True)
        )
    with pytest.raises(RuntimeError, match="cannot be published to the legacy operational subject"):
        await adapter.publish_subject(
            subject="team_sec3.operational",
            envelope=ctrl_env,
            options=TransportPublishOptions(operational=True),
        )


# ---------------------------------------------------------------------------
# F21 (SEC-4a/4b) & CON-9: Seeded schedule handback validation & conflict safety
# ---------------------------------------------------------------------------


def test_f21_con9_seeded_schedule_handback_rejects_overflow_token_and_handles_conflict(
    tmp_path: Path,
) -> None:
    repo = TeamCustodyRepository(_sqlite(tmp_path, "f21.db"))
    seed = ScheduleOccurrenceHandbackSeed(
        schedule_id="sched_1",
        origin="schedule_run",
        target_id="Researcher",
        person_ref="p_alice",
        created_at=NOW,
    )
    # SEC-4a: Caller-supplied overflow custody_token=2^53-1 MUST be refused!
    overflow = repo.record_task_handback_copy(
        team_id="team_f21",
        task_id="t_sched_overflow",
        sender_agent_id="worker_1",
        handback_id="hb_ovf_1",
        disposition=HANDBACK_INTERRUPTED,
        handback_custody_token=9007199254740991,
        now=NOW,
        schedule_occurrence_seed=seed,
    )
    assert overflow.refusal_code == "stale_custody"
    assert repo.get("team_f21", "t_sched_overflow") is None

    # Valid token=1 seeds cleanly at custody_token=1!
    ok = repo.record_task_handback_copy(
        team_id="team_f21",
        task_id="t_sched_ok",
        sender_agent_id="worker_1",
        handback_id="hb_ok_1",
        disposition=HANDBACK_INTERRUPTED,
        handback_custody_token=1,
        now=NOW,
        schedule_occurrence_seed=seed,
    )
    assert ok.refusal_code is None
    assert ok.record is not None and ok.record.state == STATE_HANDED_BACK and ok.record.custody_token == 1


# ---------------------------------------------------------------------------
# F22 (CON-6): Same-holder reclaim bumps custody_sequence and rejects stale decide
# ---------------------------------------------------------------------------


def test_f22_expected_custody_sequence_blocks_same_holder_reclaim_toctou(tmp_path: Path) -> None:
    repo = TeamCustodyRepository(_sqlite(tmp_path, "f22.db"))
    repo.record_task_request_copy(_req(team_id="team_f22", task_id="t_toctou"))
    repo.process_claim(
        team_id="team_f22",
        task_id="t_toctou",
        claimant_agent_id="worker_a",
        claimant_runtime_id="rt_a1",
        claimant_agent_type="Researcher",
        claimant_session_id="sess_old",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW,
    )
    row_before = repo.get("team_f22", "t_toctou")
    assert row_before is not None

    # Same holder re-claims -> token stays 1, custody_sequence bumps 1 -> 2!
    repo.process_claim(
        team_id="team_f22",
        task_id="t_toctou",
        claimant_agent_id="worker_a",
        claimant_runtime_id="rt_a2",
        claimant_agent_type="Researcher",
        claimant_session_id="sess_new",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW + timedelta(seconds=120),
    )
    with pytest.raises(CustodySequenceChanged):
        repo.decide_custody_reassign(
            team_id="team_f22",
            task_id="t_toctou",
            seen_custody_token=row_before.custody_token,
            expected_custody_sequence=row_before.custody_sequence,
            target_kind="agent",
            target_id="worker_b",
            new_holder_runtime_id="rt_b",
            new_holder_agent_type="Researcher",
            new_holder_session_id="sess_b",
            new_custody_window={"renewed_by": "host_record", "seconds": 60},
            now=NOW + timedelta(seconds=120),
            command_outcome=_outcome("team_f22", NOW + timedelta(seconds=120)),
        )
    assert repo.get("team_f22", "t_toctou").holder_agent_id == "worker_a"


# ---------------------------------------------------------------------------
# F23 (CON-7): Conditional set_status prevents duplicate settlement
# ---------------------------------------------------------------------------


def test_f23_conditional_handback_set_status_only_succeeds_once(tmp_path: Path) -> None:
    repo = WorkerHandbackRepository(_sqlite(tmp_path, "f23.db"))
    hb = WorkerHandbackRecord(
        handback_id="hb_cond_1",
        team_id="team_f23",
        worker_agent_id="worker_1",
        worker_named_agent_type="Researcher",
        evidence=WorkerLeaseLossEvidenceV1(launch_id="l1", lease_lost_at_utc=NOW, reason="lease lost"),
        handed_back=HandedBackTaskV1(
            task_id="t_cond",
            disposition=HANDBACK_NOT_STARTED,
            prior_state="accepted",
            task=Task(task_id="t_cond", task_type=MessageMetaType.REQUEST, problem_statement="work"),
            header=MessageHeader(from_agent_id="lead_1"),
            meta=MessageMeta(),
        ),
    )
    assert repo.record(hb) is True
    assert (
        repo.set_status(
            "hb_cond_1",
            "team_f23",
            HANDBACK_STATUS_REDISPATCHED,
            expected_status=HANDBACK_STATUS_RECEIVED,
        )
        is True
    )
    assert (
        repo.set_status(
            "hb_cond_1",
            "team_f23",
            HANDBACK_STATUS_REDISPATCHED,
            expected_status=HANDBACK_STATUS_RECEIVED,
        )
        is False
    )


# ---------------------------------------------------------------------------
# C51: Lost custody.decide answer survives cancel_pending_takeovers during drain
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c51_uncertain_decide_protected_from_drain_cancel_and_wakes_immediately(
    tmp_path: Path,
) -> None:
    tm = TaskManager(storage_settings=_sqlite(tmp_path, "c51.db"))
    tm.set_owner_identity("worker_2", "W2", "team_c51", "Researcher")
    draining = {"flag": False}
    coord = Protocol1CustodyCoordinator(
        agent_id="worker_2",
        task_manager=tm,
        on_timeout_handback=AsyncMock(),
        is_draining=lambda: draining["flag"],
    )
    tid = "t_c51"
    tk = PendingCustodyTakeover(task_id=tid, from_holder_agent_id="worker_1", seen_custody_token=1)
    coord._pending_takeovers[tid] = tk
    coord._uncertain_decide_task_ids.add(tid)
    wake = asyncio.Event()
    coord._uncertain_wake_events[tid] = wake

    blocker = asyncio.Event()

    async def _stay_alive() -> None:
        await blocker.wait()

    task = asyncio.create_task(_stay_alive())
    coord._takeover_tasks[tid] = task
    try:
        assert coord.has_in_flight_takeovers() is True
        draining["flag"] = True
        cancelled = coord.cancel_pending_takeovers(reason="contract_drain")
        assert cancelled == 0
        assert not task.cancelled()
        assert wake.is_set() is True
    finally:
        blocker.set()
        await task
        await coord.close()


# ---------------------------------------------------------------------------
# SEC-5 & SEC-6: Colocated team_services flag, system_work requeue, stop root binding
# ---------------------------------------------------------------------------


def test_sec5_sec6_hardening_invariants(tmp_path: Path) -> None:
    # SEC-5: agent session on colocated cert with team_services role is NOT team_services!
    colocated_verified = SimpleNamespace(
        frame=SimpleNamespace(issuer=SimpleNamespace(agent="rogue_worker", runtime="rt_coloc")),
        certificate=SimpleNamespace(roles=("team_services", "worker_host")),
        session=SimpleNamespace(agent_id="rogue_worker", role="worker"),
    )
    sender_agent, _rt, is_ts, is_lead = _verified_sender_flags(colocated_verified)
    assert sender_agent == "rogue_worker"
    assert is_ts is False
    assert is_lead is False

    # Pure team_services (no agent, no session) IS team_services!
    pure_ts = SimpleNamespace(
        frame=SimpleNamespace(issuer=SimpleNamespace(agent=None, runtime="rt_ts")),
        certificate=SimpleNamespace(roles=("team_services",)),
        session=None,
    )
    assert _verified_sender_flags(pure_ts)[2] is True

    # SEC-6(1): system_work seeded handback rejects non-None person_ref on requeue!
    repo = TeamCustodyRepository(_sqlite(tmp_path, "sec6.db"))
    sys_seed = ScheduleOccurrenceHandbackSeed(
        schedule_id="sched_sys",
        origin="system_work",
        target_id="Researcher",
        person_ref=None,
        created_at=NOW,
    )
    hb = repo.record_task_handback_copy(
        team_id="team_sec6",
        task_id="t_sys",
        sender_agent_id="worker_1",
        handback_id="hb_sys_1",
        disposition=HANDBACK_INTERRUPTED,
        handback_custody_token=1,
        now=NOW,
        schedule_occurrence_seed=sys_seed,
    )
    assert hb.record is not None and hb.record.state == STATE_HANDED_BACK
    from storage.team_custody_repository import CustodyRequestRefused

    with pytest.raises(CustodyRequestRefused):
        repo.record_task_request_copy(
            replace(
                _req(
                    team_id="team_sec6",
                    task_id="t_sys",
                    origin="system_work",
                    person_ref="p_injected",
                    schedule_id="sched_sys",
                    parent_task_id=None,
                    now=NOW + timedelta(seconds=2),
                ),
                has_reassignment=True,
                reassignment_prior_holder="worker_1",
            )
        )

    # SEC-6(2): record_task_stop_copy rejects mismatched authority_root_task_id!
    repo.record_task_request_copy(
        _req(team_id="team_sec6", task_id="t_bind", root_task_id="root_real")
    )
    bad_stop = repo.record_task_stop_copy(
        team_id="team_sec6",
        task_id="t_bind",
        sender_agent_id="lead_1",
        sender_is_lead=True,
        sender_is_team_services=False,
        now=NOW + timedelta(seconds=1),
        authority_root_task_id="root_wrong",
    )
    assert bad_stop.action == "refused" and bad_stop.refusal_code == "not_holder"


# ---------------------------------------------------------------------------
# F12 (GEN-2): _handle_task_handback defers while pre-adoption takeover pending
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f12_handle_task_handback_defers_when_pre_adoption_takeover_pending(
    tmp_path: Path,
) -> None:
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge

    settings = _sqlite(tmp_path, "f12.db")
    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("lead_new", "Lead", "team_f12", "TeamArchitect")
    lead_agent = SimpleNamespace(
        id="lead_new",
        name="Lead",
        team_id="team_f12",
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        task_manager=tm,
        _logger=logging.getLogger("test.f12"),
    )
    host_stub = SimpleNamespace(
        team="team_f12",
        host=SimpleNamespace(identity=SimpleNamespace(), nc=SimpleNamespace(jetstream=lambda: SimpleNamespace()), js=SimpleNamespace()),
        profile=SimpleNamespace(runtime="rt_lead"),
        js=SimpleNamespace(),
    )
    bridge = build_agent_protocol1_work_bridge(
        lead_agent,
        host_stub,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )
    assert bridge.custody_coordinator is not None
    bridge.custody_coordinator._pending_takeovers["sub_1"] = PendingCustodyTakeover(
        task_id="sub_1",
        from_holder_agent_id="lead_old",
        seen_custody_token=1,
        source_owner_agent_id="lead_old",
    )
    hb_body = {
        "task_id": "sub_1",
        "handback_id": "hb_f12",
        "launch_id": "launch_f12",
        "disposition": "not_started",
        "reason": "lease_lost",
        "actions": [],
    }
    verified = SimpleNamespace(
        frame=SimpleNamespace(
            kind="task.handback",
            message_id="msg_hb_f12",
            body=hb_body,
            issuer=SimpleNamespace(agent="worker_1", runtime="rt_w1", session="sess_w1"),
        ),
        raw={"body": hb_body},
        certificate=SimpleNamespace(roles=("worker_host",)),
        session=SimpleNamespace(agent_id="worker_1", agent_type="Researcher", role="worker"),
    )
    delivery = SimpleNamespace(verified=verified, admission=SimpleNamespace())
    with pytest.raises(DeferDelivery):
        await bridge.handle_control_delivery(delivery)
    await bridge.custody_coordinator.close()


# ---------------------------------------------------------------------------
# F16 (FA-6): Deferred scheduled occurrence takeover until custody.confirmed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f16_scheduled_redispatch_defers_occurrence_takeover_until_confirmed(
    tmp_path: Path,
) -> None:
    from custom_agents.schedule_store import ScheduleStore
    from custom_agents.worker_handback_runtime import (
        apply_confirmed_redispatch_takeover,
        apply_redispatch_notice,
    )
    from custom_messages.contracts.routing_v1 import TaskRedispatchNoticeV1
    from storage.schedule_occurrences import ScheduleOccurrenceV1, ensure_occurrence_schema

    settings = _sqlite(tmp_path, "f16.db")
    store = ScheduleStore(storage_settings=settings)
    with store.worker_records._connect() as conn:
        ensure_occurrence_schema(conn)
        conn.commit()
    occ = ScheduleOccurrenceV1(
        occurrence_id="occ_f16_1",
        team_id="team_f16",
        schedule_id="sched_f16",
        due_at=NOW.isoformat(),
        task_id="t_sched_f16",
        agent_id="worker_1",
        named_agent_type="Researcher",
        owner_canonical_user_id="alice",
        execution_digest="d" * 64,
        claim_token="ct_f16_1",
        created_at_utc=NOW,
    )
    from storage.schedule_occurrences import occurrence_index_columns

    state_col, due_col, admitted_col, finished_col = occurrence_index_columns(occ)
    with store.worker_records._connect() as conn:
        conn.execute(
            "INSERT INTO schedule_occurrences ("
            "occurrence_id, schedule_id, task_id, team_id, owner_id, agent_id, "
            "state, due_at, admitted_at, finished_at, payload_json"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                occ.occurrence_id,
                occ.schedule_id,
                occ.task_id,
                occ.team_id,
                occ.owner_canonical_user_id or "alice",
                occ.agent_id,
                state_col,
                due_col,
                admitted_col,
                finished_col,
                occ.model_dump_json(),
            ),
        )
        conn.commit()

    tm_loser = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm_loser.set_owner_identity("worker_loser", "Loser", "team_f16", "Researcher")
    tm_winner = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm_winner.set_owner_identity("worker_winner", "Winner", "team_f16", "Researcher")
    notice = TaskRedispatchNoticeV1(
        handback_id="hb_f16_1",
        prior_worker_agent_id="worker_1",
        prior_disposition=HANDBACK_INTERRUPTED,
        interrupted_at_utc=NOW,
        interruption_count=1,
    )
    meta = MessageMeta(redispatch_notice=notice)
    task = Task(task_id="t_sched_f16", task_type=MessageMetaType.REQUEST, problem_statement="run")
    hdr = MessageHeader(from_agent_id="lead_1", to_routing_path="team_f16_Researcher")

    loser = SimpleNamespace(
        id="worker_loser",
        team_id="team_f16",
        task_manager=tm_loser,
        _schedule_store=store,
        _worker_launch=None,
        _logger=logging.getLogger("test.f16.loser"),
    )
    winner = SimpleNamespace(
        id="worker_winner",
        team_id="team_f16",
        task_manager=tm_winner,
        _schedule_store=store,
        _worker_launch=None,
        _logger=logging.getLogger("test.f16.winner"),
    )

    # Both loser and winner admit with defer_scheduled_takeover=True -> occurrence still owned by worker_1!
    assert await apply_redispatch_notice(loser, task.task_id, meta, defer_scheduled_takeover=True) is True
    assert await apply_redispatch_notice(winner, task.task_id, meta, defer_scheduled_takeover=True) is True
    assert store.worker_records.for_task("t_sched_f16", "team_f16").agent_id == "worker_1"

    # Winner receives custody.confirmed -> apply_confirmed_redispatch_takeover moves occurrence to worker_winner!
    tm_winner.add_task(task, hdr, meta, owner_person_id="alice", protocol1_custody=True, awaiting_custody=True)
    assert await apply_confirmed_redispatch_takeover(winner, "t_sched_f16") is True
    assert store.worker_records.for_task("t_sched_f16", "team_f16").agent_id == "worker_winner"

