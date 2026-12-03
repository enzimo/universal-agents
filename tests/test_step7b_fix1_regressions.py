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
from typing import Any, Optional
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
from custom_messages.enums import ControlType, MessageMetaType, ProgressState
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
from storage.protocol1_replay_ledger import ReplayStatus
from storage.sql_dialect import SQLITE
from storage.team_custody_repository import (
    CommandOutcome,
    CustodySequenceChanged,
    LEGACY_MIGRATION_REQUESTER,
    NewTaskCustodyRequest,
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_HANDED_BACK,
    STATE_QUEUED,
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
    dual_storage: StorageSettings,
) -> None:
    from custom_messages.wire.kinds import KINDS
    from storage.team_custody_repository import EARLY_STOP_TTL_SECONDS

    assert EARLY_STOP_TTL_SECONDS == int(KINDS["task.request"].expiry_seconds or 0)
    assert EARLY_STOP_TTL_SECONDS >= 24 * 60 * 60

    suffix = uuid4().hex[:8]
    team_id = f"team_f8_{suffix}"
    repo = TeamCustodyRepository(dual_storage)
    # 1. Lead stops task-A before task.request copy arrives.
    t_lead = f"t_early_lead_{suffix}"
    res_lead = repo.record_task_stop_copy(
        team_id=team_id,
        task_id=t_lead,
        sender_agent_id="lead_1",
        sender_is_lead=True,
        sender_is_team_services=False,
        now=NOW,
    )
    assert res_lead.action == "early_stop_recorded"
    _, row_a, created_a = repo.record_task_request_copy(
        _req(team_id=team_id, task_id=t_lead, now=NOW + timedelta(seconds=1))
    )
    assert created_a is True and row_a is not None
    assert row_a.state == STATE_WITHDRAWN and row_a.stop_requested is True
    claim_a = repo.process_claim(
        team_id=team_id,
        task_id=t_lead,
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
    t_sub = f"t_early_sub_{suffix}"
    res_nonlead = repo.record_task_stop_copy(
        team_id=team_id,
        task_id=t_sub,
        sender_agent_id="specialist_1",
        sender_is_lead=False,
        sender_is_team_services=False,
        now=NOW,
    )
    assert res_nonlead.action == "early_stop_recorded"
    assert res_nonlead.refusal_code is None
    _, row_b, created_b = repo.record_task_request_copy(
        _req(
            team_id=team_id,
            task_id=t_sub,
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
    sent_notices: list[tuple[MessageEnvelope, str]] = []
    stop_calls: list[dict[str, Any]] = []

    async def _fake_stop(
        _ag: Any,
        *,
        task_id: str,
        stop_id: str,
        reason: str,
        cascade_to_subtasks: bool,
        holder_agent_id: Any = None,
    ) -> bool:
        stop_calls.append({"task_id": task_id, "stop_id": stop_id, "reason": reason})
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
        sent_notices.append((message, routing_key))

    monkeypatch.setattr(pcw, "can_send_team_stop", lambda _ag: True)
    monkeypatch.setattr(pcw, "send_protocol1_task_stop", _fake_stop)
    from custom_agents import protocol1_work as p1w
    from custom_agents import worker_handback_runtime as whr
    from storage.worker_handback_repository import HANDBACK_STATUS_ESCALATED

    monkeypatch.setattr(p1w, "send_agent_outbound", _fake_outbound)

    lead = SimpleNamespace(
        id="lead_1",
        name="Lead",
        team_id="team_f15",
        is_team_lead=True,
        task_manager=tm,
        _logger=logging.getLogger("test.f15"),
    )
    hb_repo = WorkerHandbackRepository(settings)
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
            # Deliberately put an agent id in header so C59(2) proves custody requester_target="edge" wins!
            header=MessageHeader(from_agent_id="agent_internal", response_routing_key="agent_internal"),
            meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="alice", scheduled_job_id="sched_1")),
        ),
    )
    hb_repo.record(hb_rec)
    await esc._cancel_task(lead, hb_rec, "Stopped after 3 interruptions.")
    # _cancel_task does NOT emit a duplicate task.stop; _settle emits the single authoritative stop (C59).
    assert stop_calls == []
    await whr._settle(
        lead, hb_repo, hb_rec, HANDBACK_STATUS_ESCALATED, close_reason="Stopped after 3 interruptions."
    )
    assert len(stop_calls) == 1
    assert repo.get("team_f15", "t_esc_1").state == STATE_WITHDRAWN
    assert len(sent_notices) == 1
    assert isinstance(sent_notices[0][0].msg_content, UserNotification)
    assert sent_notices[0][1] == "edge:gw_1"

    # Also verify C59(2): an agent-only task with no person/edge route does NOT send UserNotification to an agent id.
    repo.record_task_request_copy(
        _req(
            team_id="team_f15",
            task_id="t_esc_agent_only",
            requester_target="agent",
            requester_id="lead_1",
            origin="system_work",
            person_ref=None,
        )
    )
    hb_agent_only = WorkerHandbackRecord(
        handback_id="hb_esc_agent_only",
        team_id="team_f15",
        worker_agent_id="worker_1",
        worker_named_agent_type="Researcher",
        evidence=WorkerLeaseLossEvidenceV1(launch_id="l1", lease_lost_at_utc=NOW, reason="lease lost"),
        handed_back=HandedBackTaskV1(
            task_id="t_esc_agent_only",
            disposition=HANDBACK_INTERRUPTED,
            prior_state="in_progress",
            task=Task(task_id="t_esc_agent_only", task_type=MessageMetaType.REQUEST, problem_statement="run"),
            header=MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1"),
            meta=MessageMeta(),
        ),
    )
    await esc.notify_requester_of_escalation(lead, hb_agent_only, "Stopped.")
    assert len(sent_notices) == 1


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


# ===========================================================================
# Fix Round 2 regressions (C54-C59)
# ===========================================================================


# ---------------------------------------------------------------------------
# C54: Overtaken scheduled rerun closes claimed team_services custody cleanly
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c54_overtaken_scheduled_rerun_closes_claimed_custody_terminal(
    tmp_path: Path,
) -> None:
    """Confirming a redispatched scheduled rerun whose schedule ran again closes custody to STATE_CANCELLED."""
    from custom_agents.schedule_store import ScheduleStore
    from custom_agents.worker_handback_runtime import apply_confirmed_redispatch_takeover
    from custom_messages.contracts.routing_v1 import TaskRedispatchNoticeV1

    settings = _sqlite(tmp_path, "c54.db")
    repo = TeamCustodyRepository(settings)
    repo.record_task_request_copy(
        _req(
            team_id="team_c54",
            task_id="t_sched_overtaken",
            requester_target="agent",
            requester_id="lead_1",
            origin="schedule_run",
            parent_task_id=None,
            schedule_id="sched_c54",
        )
    )
    claim = repo.process_claim(
        team_id="team_c54",
        task_id="t_sched_overtaken",
        claimant_agent_id="worker_winner",
        claimant_runtime_id="rt_w",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW,
    )
    assert claim.decision == "confirmed"
    assert repo.get("team_c54", "t_sched_overtaken").state == STATE_CLAIMED

    from storage.schedule_occurrences import (
        ScheduleOccurrenceV1,
        ensure_occurrence_schema,
        occurrence_index_columns,
    )

    def _insert_occ(store_obj: Any, occ_obj: ScheduleOccurrenceV1) -> None:
        state_col, due_col, admitted_col, finished_col = occurrence_index_columns(occ_obj)
        with store_obj.worker_records._connect() as conn:
            ensure_occurrence_schema(conn)
            conn.execute(
                "INSERT INTO schedule_occurrences ("
                "occurrence_id, schedule_id, task_id, team_id, owner_id, agent_id, "
                "state, due_at, admitted_at, finished_at, payload_json"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    occ_obj.occurrence_id,
                    occ_obj.schedule_id,
                    occ_obj.task_id,
                    occ_obj.team_id,
                    occ_obj.owner_canonical_user_id or "",
                    occ_obj.agent_id,
                    state_col,
                    due_col,
                    admitted_col,
                    finished_col,
                    occ_obj.model_dump_json(),
                ),
            )
            conn.commit()

    store = ScheduleStore(storage_settings=settings)
    _insert_occ(
        store,
        ScheduleOccurrenceV1(
            occurrence_id="occ_1",
            team_id="team_c54",
            schedule_id="sched_c54",
            due_at=(NOW - timedelta(minutes=10)).isoformat(),
            task_id="t_sched_overtaken",
            agent_id="worker_1",
            named_agent_type="Researcher",
            owner_canonical_user_id="alice",
            execution_digest="a" * 64,
            claim_token="ct_c54_1",
            created_at_utc=NOW - timedelta(minutes=10),
        ),
    )
    # Newer occurrence proves the schedule already ran again!
    _insert_occ(
        store,
        ScheduleOccurrenceV1(
            occurrence_id="occ_2",
            team_id="team_c54",
            schedule_id="sched_c54",
            due_at=(NOW - timedelta(minutes=1)).isoformat(),
            task_id="t_sched_newer",
            agent_id="worker_2",
            named_agent_type="Researcher",
            owner_canonical_user_id="alice",
            execution_digest="b" * 64,
            claim_token="ct_c54_2",
            state="admitted",
            created_at_utc=NOW - timedelta(minutes=1),
            admitted_at_utc=NOW - timedelta(minutes=1),
        ),
    )

    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("worker_winner", "Winner", "team_c54", "Researcher")
    notice = TaskRedispatchNoticeV1(
        handback_id="hb_c54",
        prior_worker_agent_id="worker_1",
        prior_disposition=HANDBACK_INTERRUPTED,
        interrupted_at_utc=NOW - timedelta(minutes=5),
        interruption_count=1,
    )
    task = Task(task_id="t_sched_overtaken", task_type=MessageMetaType.REQUEST, problem_statement="run")
    hdr = MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1", to_routing_path="team_c54_Researcher")
    meta = MessageMeta(redispatch_notice=notice)
    tm.add_task(task, hdr, meta, owner_person_id="alice", protocol1_custody=True, awaiting_custody=True)

    closed_tokens: list[int] = []

    async def _send_delegated_result(
        *,
        task: Task,
        requester_agent_id: str,
        conversation_id: Any = None,
        custody_version: int = 1,
        cancel_reason: str = "stopped",
        **_kwargs: Any,
    ) -> None:
        closed_tokens.append(custody_version)
        res = repo.record_task_result_copy(
            team_id="team_c54",
            task_id=task.task_id,
            sender_agent_id="worker_winner",
            sender_is_team_services=False,
            outcome_state="cancelled",
            outcome_custody_token=custody_version,
            now=NOW + timedelta(seconds=5),
        )
        assert res.refusal_code is None

    closed_locally: list[str] = []
    fake_coord = SimpleNamespace(
        _awaiting_meta={},
        record_task_closed=lambda tid: closed_locally.append(tid),
    )
    fake_bridge = SimpleNamespace(
        send_delegated_task_result=_send_delegated_result,
        custody_coordinator=fake_coord,
    )
    worker = SimpleNamespace(
        id="worker_winner",
        team_id="team_c54",
        task_manager=tm,
        _schedule_store=store,
        _worker_launch=None,
        _protocol1_work_bridge=fake_bridge,
        _protocol1_custody_coordinator=fake_coord,
        _logger=logging.getLogger("test.c54"),
    )

    coord = Protocol1CustodyCoordinator(
        task_manager=tm,
        agent_id="worker_winner",
        on_timeout_handback=AsyncMock(),
        on_before_confirm=lambda tid: apply_confirmed_redispatch_takeover(worker, tid),
    )
    from custom_agents.protocol1_delegation import DecodedCustodyConfirmed

    await coord.register_awaiting_task(
        task_id="t_sched_overtaken",
        reply_target="agent",
        reply_id="lead_1",
        origin="system_work",
    )
    decoded_confirmed = DecodedCustodyConfirmed(
        task_id="t_sched_overtaken",
        custody_token=int(claim.record.custody_token),
        sequence=int(claim.record.custody_sequence),
        reason="claimed",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        authority_token=None,
        authority_token_record=None,
        authority_person_ref=None,
        authority_root_task_id=None,
        access_list=None,
    )
    verified_confirmed = SimpleNamespace(
        frame=SimpleNamespace(kind="custody.confirmed", message_id="msg_conf_c54"),
        authority=None,
    )
    outcome = await coord.handle_custody_confirmed(
        decoded_confirmed,
        verified_confirmed,  # type: ignore[arg-type]
        host_connection_class="connected",
    )
    await coord.close()

    assert outcome == "dropped"
    assert closed_tokens == [int(claim.record.custody_token)]
    assert closed_locally == ["t_sched_overtaken"]
    assert tm.get_task_info("t_sched_overtaken") is None
    final_row = repo.get("team_c54", "t_sched_overtaken")
    assert final_row is not None
    assert final_row.state == STATE_CANCELLED
    assert final_row.is_terminal is True
    occ = store.worker_records.for_task("t_sched_overtaken", "team_c54")
    assert occ is not None and occ.outcome == "superseded" and occ.finished_at_utc is not None


# ---------------------------------------------------------------------------
# C55 / C60: Deferred non-request preservation & slow backoff retry for failed deferred requests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c55_holds_work_does_not_restart_wind_down_for_deferred_result_or_failed_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Deferred non-REQUEST results stay while their local parent is held, drop once unneeded, and
    failed deferred Task REQUESTs retry on slow bounded backoff without hot-looping (C55/C60)."""
    from custom_agents import contract_drain, lease_loss_wind_down

    settings = _sqlite(tmp_path, "c55.db")
    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("startup_c55", "SW", "team_c55", "Researcher")

    class _StubInbox:
        def __init__(self, initial: list[MessageEnvelope]) -> None:
            self.messages = list(initial)

        async def remove_messages(self, ids: set[str]) -> None:
            self.messages = [m for m in self.messages if m.msg_header.message_id not in ids]

    # (a) Deferred non-REQUEST subtask result (task_id=subtask, parent_task_id=local parent) MUST be
    # preserved while the local parent task is still held, and dropped once no parent needs it.
    parent_task = Task(
        task_id="t_parent_held",
        task_type=MessageMetaType.REQUEST,
        problem_statement="parent",
    )
    tm.add_task(
        parent_task,
        MessageHeader(from_agent_id="lead_1", to_routing_path="startup_c55"),
        MessageMeta(),
        owner_person_id=None,
    )
    tm.update_main_task_state("t_parent_held", ProgressState.IN_PROGRESS, NOW.isoformat())
    tm.update_main_task_state("t_parent_held", ProgressState.WAITING, NOW.isoformat())

    subtask_result_for_held_parent = MessageEnvelope(
        msg_content=Task(
            task_id="t_sub_1",
            parent_task_id="t_parent_held",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="subtask done",
            answer="subtask ok",
        ),
        msg_header=MessageHeader(
            message_id="msg_deferred_subtask_result",
            from_agent_id="worker_sub",
            to_routing_path="startup_c55",
        ),
        msg_meta=MessageMeta(),
    )
    stale_orphan_result = MessageEnvelope(
        msg_content=Task(
            task_id="t_res_1",
            parent_task_id="root_gone",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="done",
            answer="ok",
        ),
        msg_header=MessageHeader(
            message_id="msg_deferred_result_1",
            from_agent_id="worker_other",
            to_routing_path="startup_c55",
        ),
        msg_meta=MessageMeta(),
    )

    inbox = _StubInbox([subtask_result_for_held_parent, stale_orphan_result])
    start_calls = 0
    real_start = lease_loss_wind_down.start_lease_loss_wind_down

    def _counting_start(*args: Any, **kwargs: Any) -> Any:
        nonlocal start_calls
        start_calls += 1
        return real_start(*args, **kwargs)

    monkeypatch.setattr(lease_loss_wind_down, "start_lease_loss_wind_down", _counting_start)

    bridge = SimpleNamespace(
        stop_pool_receiver=AsyncMock(return_value=True),
        send_task_handback=AsyncMock(return_value=SimpleNamespace(published=True)),
    )
    agent = SimpleNamespace(
        id="startup_c55",
        name="SW",
        team_id="team_c55",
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
        deferred_inbox=inbox,
        _logger=logging.getLogger("test.c55"),
        _ensure_nats_transport_adapter=lambda: SimpleNamespace(
            unsubscribe_consumer_role=AsyncMock(return_value=0)
        ),
    )

    dummy_state = lease_loss_wind_down.LeaseLossWindDown(
        evidence=WorkerLeaseLossEvidenceV1(
            launch_id=None,
            lease_lost_at_utc=NOW,
            reason="other contract",
            cause=WIND_DOWN_OTHER_CONTRACT,
        ),
        deadline=NOW + timedelta(seconds=60),
        exit_on_complete=False,
    )
    await lease_loss_wind_down._drop_stale_deferred_non_requests(agent, dummy_state)
    # The subtask result for the still-held local parent stays; the orphan result is dropped.
    assert [m.msg_header.message_id for m in inbox.messages] == ["msg_deferred_subtask_result"]

    # Once the local parent completes (no longer held), draining wind-down drops the remaining non-request.
    tm.complete_task("t_parent_held", NOW.isoformat())
    await contract_drain.drain_agent(agent, "other contract", cause=WIND_DOWN_OTHER_CONTRACT)
    await asyncio.wait_for(agent._contract_drain.task, timeout=3.0)
    await asyncio.wait_for(agent._lease_loss_wind_down.task, timeout=3.0)
    assert start_calls == 1
    assert inbox.messages == []

    # Even if another deferred result arrives after wind-down finished, repeated holds_work polls
    # MUST NOT restart start_lease_loss_wind_down and drain completes cleanly (returns False).
    late_result = MessageEnvelope(
        msg_content=Task(
            task_id="t_res_2",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="late",
            answer="ok",
        ),
        msg_header=MessageHeader(
            message_id="msg_deferred_result_2",
            from_agent_id="worker_other",
            to_routing_path="startup_c55",
        ),
        msg_meta=MessageMeta(),
    )
    inbox.messages.append(late_result)
    for _ in range(5):
        assert await contract_drain.holds_work(agent) is False
    assert start_calls == 1

    # (b)/(c)/(d) Failed deferred Task REQUEST: logs worker_wind_down_incomplete naming the deferred
    # request message ID, does NOT log worker_wind_down_drained, does NOT hot-loop on immediate polls,
    # and once the backoff interval passes and NATS recovers, re-arms, drains cleanly, and holds_work
    # becomes False.
    monkeypatch.setattr(lease_loss_wind_down, "HANDBACK_PUBLISH_RETRY_SECONDS", 0.01)
    monkeypatch.setattr(
        lease_loss_wind_down,
        "_worker_limits",
        lambda _ag: SimpleNamespace(lease_loss_wait_timeout_seconds=0.05),
    )
    bridge.send_task_handback = AsyncMock(side_effect=RuntimeError("nats down"))
    failed_req = MessageEnvelope(
        msg_content=Task(
            task_id="t_req_fail",
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="req",
        ),
        msg_header=MessageHeader(
            message_id="msg_deferred_req_fail",
            from_agent_id="lead_1",
            to_routing_path="startup_c55",
        ),
        msg_meta=MessageMeta(),
    )
    inbox.messages = [failed_req]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="test.c55"):
        assert await contract_drain.holds_work(agent) is True
        await asyncio.wait_for(agent._lease_loss_wind_down.task, timeout=3.0)
    assert start_calls == 2
    assert any(
        "event=worker_wind_down_incomplete" in rec.getMessage()
        and "msg_deferred_req_fail" in rec.getMessage()
        for rec in caplog.records
    )
    assert not any("event=worker_wind_down_drained" in rec.getMessage() for rec in caplog.records)

    # Immediate polls MUST NOT hot-loop start_lease_loss_wind_down.
    for _ in range(5):
        assert await contract_drain.holds_work(agent) is True
    assert start_calls == 2

    # Backoff helper grows exponentially and caps at DEFERRED_HANDBACK_RETRY_MAX_SECONDS.
    assert contract_drain._deferred_handback_retry_delay_seconds(0) == contract_drain.DEFERRED_HANDBACK_RETRY_BASE_SECONDS
    assert (
        contract_drain._deferred_handback_retry_delay_seconds(1)
        == min(contract_drain.DEFERRED_HANDBACK_RETRY_MAX_SECONDS, contract_drain.DEFERRED_HANDBACK_RETRY_BASE_SECONDS * 2)
    )
    assert contract_drain._deferred_handback_retry_delay_seconds(20) == contract_drain.DEFERRED_HANDBACK_RETRY_MAX_SECONDS

    # Advance past the first retry backoff while NATS is still down -> retries once and bumps retry_attempt.
    agent._lease_loss_wind_down.finished_at_monotonic -= (
        contract_drain.DEFERRED_HANDBACK_RETRY_BASE_SECONDS + 1.0
    )
    assert await contract_drain.holds_work(agent) is True
    await asyncio.wait_for(agent._lease_loss_wind_down.task, timeout=3.0)
    assert start_calls == 3
    assert agent._lease_loss_wind_down.retry_attempt == 1
    # Still within 2x backoff window -> immediate polls do not re-arm.
    for _ in range(3):
        assert await contract_drain.holds_work(agent) is True
    assert start_calls == 3

    # NATS recovers and the next retry backoff elapses -> re-arms, publishes handback, logs drained,
    # and holds_work becomes False!
    bridge.send_task_handback = AsyncMock(return_value=SimpleNamespace(published=True))
    agent._lease_loss_wind_down.finished_at_monotonic -= (
        contract_drain._deferred_handback_retry_delay_seconds(1) + 1.0
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="test.c55"):
        assert await contract_drain.holds_work(agent) is True
        await asyncio.wait_for(agent._lease_loss_wind_down.task, timeout=3.0)
    assert start_calls == 4
    assert inbox.messages == []
    assert await contract_drain.holds_work(agent) is False
    assert any("event=worker_wind_down_drained" in rec.getMessage() for rec in caplog.records)


# ---------------------------------------------------------------------------
# C56: Dead-holder sweep row isolation, paging, and maintain() step isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c56_dead_holder_sweep_isolates_row_errors_pages_and_keeps_maintain_running(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """One failing row in sweep_dead_holder_stop_requested never skips other rows, paging, or team_view/pruning."""
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger
    from team_services.work_inbox import TeamWorkInbox

    settings = _sqlite(tmp_path, "c56.db")
    repo = TeamCustodyRepository(settings)
    # Seed 4 claimed stop_requested rows in stop_requested_at order:
    # row 0: live holder (page 1)
    # row 1: checker raises RuntimeError (page 1)
    # row 2: live holder (page 2)
    # row 3: dead holder (page 2 -> proves paging advances past live/failing rows!)
    specs = [
        ("t_live_1", "w_live_1", NOW),
        ("t_err_2", "w_err_2", NOW + timedelta(seconds=1)),
        ("t_live_3", "w_live_3", NOW + timedelta(seconds=2)),
        ("t_dead_4", "w_dead_4", NOW + timedelta(seconds=3)),
    ]
    for tid, holder, stop_ts in specs:
        repo.record_task_request_copy(_req(team_id="team_c56", task_id=tid, now=NOW))
        repo.process_claim(
            team_id="team_c56",
            task_id=tid,
            claimant_agent_id=holder,
            claimant_runtime_id=f"rt_{holder}",
            claimant_agent_type="Researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 60},
            now=NOW,
        )
        repo.record_task_stop_copy(
            team_id="team_c56",
            task_id=tid,
            sender_agent_id="lead_1",
            sender_is_lead=True,
            sender_is_team_services=False,
            now=stop_ts,
        )

    async def _window_checker(row: Any, now: datetime) -> Optional[datetime]:
        if row.task_id == "t_err_2":
            raise RuntimeError("transient NATS KV read error")
        if row.task_id in ("t_live_1", "t_live_3"):
            return now + timedelta(seconds=60)
        return None

    view_syncs: list[str] = []

    class _FakeViewWriter:
        startup_reconciled = True

        async def write_task(self, rec: Any, *, now: datetime) -> None:
            view_syncs.append(f"write:{rec.task_id}")

        async def delete_task(self, task_id: str) -> None:
            view_syncs.append(f"delete:{task_id}")

        async def sync_record(self, rec: Any, *, now: datetime) -> bool:
            view_syncs.append(f"sync:{rec.task_id}")
            return True

        async def reconcile_startup(self, *, now: datetime) -> None:
            self.startup_reconciled = True
            view_syncs.append("reconcile_startup")

        async def flush_dirty_and_expired(self, *, now: datetime) -> None:
            view_syncs.append("flush_dirty_and_expired")

    svc = TeamCustodyService(
        team_id="team_c56",
        repository=repo,
        team_view=_FakeViewWriter(),  # type: ignore[arg-type]
        outbox_fn=lambda: None,
        installation_fn=lambda: "inst_1",
        clock=lambda: NOW + timedelta(seconds=10),
    )
    svc.set_holder_window_checker(_window_checker)

    with caplog.at_level(logging.WARNING):
        closed = await svc.sweep_dead_holder_stop_requested(page_size=2)

    assert [r.task_id for r in closed] == ["t_dead_4"]
    assert repo.get("team_c56", "t_dead_4").state == STATE_CANCELLED
    assert repo.get("team_c56", "t_live_1").state == STATE_CLAIMED
    assert repo.get("team_c56", "t_err_2").state == STATE_CLAIMED
    assert any(
        "event=team_custody_dead_holder_stop_row_failed" in rec.getMessage()
        and "team_id=team_c56" in rec.getMessage()
        and "task_id=t_err_2" in rec.getMessage()
        and "holder_agent_id=w_err_2" in rec.getMessage()
        for rec in caplog.records
    )

    # Verify TeamCustodyService.maintain() isolates step failures so team_view sync still runs,
    # and TeamWorkInbox.maintain() still runs outbox + replay-ledger pruning.
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope="team_services:team_c56")
    outbox_prune_called = False
    replay_prune_called = False
    orig_outbox_prune = outbox_repo.prune_completed
    orig_replay_prune = replay_ledger.prune

    def _spy_outbox_prune(*args: Any, **kwargs: Any) -> Any:
        nonlocal outbox_prune_called
        outbox_prune_called = True
        return orig_outbox_prune(*args, **kwargs)

    def _spy_replay_prune(*args: Any, **kwargs: Any) -> Any:
        nonlocal replay_prune_called
        replay_prune_called = True
        return orig_replay_prune(*args, **kwargs)

    outbox_repo.prune_completed = _spy_outbox_prune  # type: ignore[method-assign]
    replay_ledger.prune = _spy_replay_prune  # type: ignore[method-assign]

    async def _boom_expire(*, now: Optional[datetime] = None) -> list[Any]:
        raise RuntimeError("expire boom")

    svc.expire_unsent_copies = _boom_expire  # type: ignore[method-assign]
    view_syncs.clear()
    inbox = TeamWorkInbox(
        team_id="team_c56",
        live_fn=lambda: None,
        conversations=SimpleNamespace(),
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        custody=svc,
        clock=lambda: NOW + timedelta(seconds=20),
    )
    await inbox.maintain()
    assert outbox_prune_called is True
    assert replay_prune_called is True
    assert "flush_dirty_and_expired" in view_syncs


# ---------------------------------------------------------------------------
# C57(1): CON-2 real asyncio.Event interleaved steer vs _admit_request
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c57_con2_interleaved_task_steer_during_admit_request_is_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real build_agent_protocol1_work_bridge, a steer racing _admit_request is serialized and applied."""
    from custom_agents import protocol1_control_work as pcw
    from custom_agents.protocol1_work import DecodedProtocol1TaskRequest, build_agent_protocol1_work_bridge
    from storage.protocol1_replay_ledger import ReplayAdmission

    settings = _sqlite(tmp_path, "c57_con2.db")
    repo = TeamCustodyRepository(settings)
    repo.record_task_request_copy(
        _req(team_id="team_con2", task_id="t_con2", requester_target="agent", requester_id="lead_1")
    )
    repo.process_claim(
        team_id="team_con2",
        task_id="t_con2",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_w1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW,
    )

    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("worker_1", "W1", "team_con2", "Researcher")

    admit_entered = asyncio.Event()
    release_admit = asyncio.Event()
    applied_steers: list[str] = []

    async def _slow_handle_request(
        *,
        task_request: Task,
        msg_header: MessageHeader,
        msg_meta: MessageMeta,
        owner_person_id: Optional[str] = None,
        protocol1_custody: bool = False,
        awaiting_custody: bool = False,
        **_kwargs: Any,
    ) -> ReplayStatus:
        admit_entered.set()
        await release_admit.wait()
        tm.add_task(
            task_request,
            msg_header,
            msg_meta,
            owner_person_id=owner_person_id,
            protocol1_custody=protocol1_custody,
            awaiting_custody=awaiting_custody,
        )
        return ReplayStatus.NEW

    async def _fake_apply_steer(agent: Any, *, task_info: Any, decoded: Any, **_kwargs: Any) -> str:
        applied_steers.append(f"{task_info.task.task_id}:{decoded.steer_id}:{decoded.action_type}")
        return "applied"

    monkeypatch.setattr(pcw, "apply_protocol1_task_steer", _fake_apply_steer)

    worker = SimpleNamespace(
        id="worker_1",
        name="W1",
        team_id="team_con2",
        is_team_lead=False,
        named_agent_type="Researcher",
        task_manager=tm,
        _handle_task_request=_slow_handle_request,
        _logger=logging.getLogger("test.c57.con2"),
    )
    host_stub = SimpleNamespace(
        team="team_con2",
        host=SimpleNamespace(identity=SimpleNamespace(), nc=SimpleNamespace(jetstream=lambda: SimpleNamespace()), js=SimpleNamespace()),
        profile=SimpleNamespace(runtime="rt_w1"),
        js=SimpleNamespace(),
    )
    bridge = build_agent_protocol1_work_bridge(
        worker,
        host_stub,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )
    worker._protocol1_work_bridge = bridge

    req_env = MessageEnvelope(
        msg_content=Task(
            task_id="t_con2",
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="do work",
        ),
        msg_header=MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1"),
        msg_meta=MessageMeta(),
    )
    decoded_req = DecodedProtocol1TaskRequest(
        envelope=req_env,
        task_id="t_con2",
        root_task_id="root_1",
        origin="delegation",
        reply_target="agent",
        reply_id="lead_1",
        delivery_ref=None,
        delivery_mode="direct",
        conversation_id=None,
        parallel_thread=False,
        person_ref=None,
        canonical_user_id="alice",
        parent_task_id="root_1",
        from_pool=False,
    )
    req_adm = ReplayAdmission(
        receiver_scope="agent:team_con2:worker_1",
        installation="inst_1",
        runtime="rt_lead",
        membership_epoch=1,
        message_id="msg_req_con2",
        kind="task.request",
        frame_digest="d_req_con2",
        idempotency_key="idem_req_con2",
        admitted_at_utc=NOW,
        keep_until_utc=NOW + timedelta(hours=1),
    )

    steer_body = {
        "task_id": "t_con2",
        "steer_id": "steer_con2_1",
        "action": {"type": "hold", "reason": "wait"},
    }
    steer_verified = SimpleNamespace(
        frame=SimpleNamespace(
            kind="task.steer",
            message_id="msg_steer_con2",
            body=steer_body,
            issuer=SimpleNamespace(agent="lead_1", runtime="rt_lead", session="sess_lead"),
            expires_at=(NOW + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        ),
        raw={"body": steer_body},
        certificate=SimpleNamespace(roles=("lead_host",)),
        session=SimpleNamespace(agent="lead_1", agent_type="TeamArchitect", role="lead", agent_role="lead"),
        authority=None,
    )
    steer_adm = ReplayAdmission(
        receiver_scope="agent:team_con2:worker_1",
        installation="inst_1",
        runtime="rt_lead",
        membership_epoch=1,
        message_id="msg_steer_con2",
        kind="task.steer",
        frame_digest="d_steer_con2",
        idempotency_key="idem_steer_con2",
        admitted_at_utc=NOW,
        keep_until_utc=NOW + timedelta(hours=1),
    )
    steer_delivery = SimpleNamespace(verified=steer_verified, admission=steer_adm)

    admit_task = asyncio.create_task(bridge._on_task_request(decoded_req, req_adm))
    await asyncio.wait_for(admit_entered.wait(), timeout=2.0)

    # Launch task.steer while _admit_request is parked mid-commit; shared lock serializes them!
    steer_task = asyncio.create_task(bridge.handle_control_delivery(steer_delivery))
    await asyncio.sleep(0.05)
    assert not steer_task.done()

    release_admit.set()
    await asyncio.wait_for(admit_task, timeout=2.0)
    await asyncio.wait_for(steer_task, timeout=2.0)
    await bridge.custody_coordinator.close()

    assert applied_steers == ["t_con2:steer_con2_1:hold"]


# ---------------------------------------------------------------------------
# C57(2): CON-4 real asyncio.Event interleaved handle_task_stop vs register_awaiting_task
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c57_con4_interleaved_task_stop_races_register_awaiting_no_claim_sent(
    tmp_path: Path,
) -> None:
    """Interleaving handle_task_stop against register_awaiting_task under shared lock prevents claim emission."""
    from custom_agents.control_runtime import register_protocol1_stop_executor_hook
    from custom_agents.protocol1_control_work import DecodedTaskStop, Protocol1ControlCoordinator

    register_protocol1_stop_executor_hook()

    settings = _sqlite(tmp_path, "c57_con4.db")
    repo = TeamCustodyRepository(settings)
    repo.record_task_request_copy(
        _req(team_id="team_con4", task_id="t_con4", requester_target="agent", requester_id="lead_1")
    )
    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("worker_1", "W1", "team_con4", "Researcher")
    locks = PerTaskLockRegistry()

    control = Protocol1ControlCoordinator(
        agent_id="worker_1",
        task_lock_registry=locks,
    )
    custody = Protocol1CustodyCoordinator(
        task_manager=tm,
        agent_id="worker_1",
        on_timeout_handback=AsyncMock(),
        is_task_stopped=control.is_task_stopped,
        task_lock_registry=locks,
    )

    stop_entered = asyncio.Event()
    release_stop = asyncio.Event()

    async def _slow_lookup_get(team: str, tid: str) -> Any:
        stop_entered.set()
        await release_stop.wait()
        return repo.get(team, tid)

    # Park handle_task_stop while it holds the shared per-task lock, then race register_awaiting_task!
    orig_get = repo.get
    entered_flag = False

    def _blocking_get(team: str, tid: str) -> Any:
        nonlocal entered_flag
        if not entered_flag:
            entered_flag = True
            stop_entered.set()
            import time

            deadline = time.monotonic() + 2.0
            while not release_stop.is_set() and time.monotonic() < deadline:
                time.sleep(0.005)
        return orig_get(team, tid)

    repo.get = _blocking_get  # type: ignore[method-assign]
    agent = SimpleNamespace(
        id="worker_1",
        team_id="team_con4",
        task_manager=tm,
        _protocol1_work_bridge=None,
        _protocol1_custody_coordinator=custody,
        _logger=logging.getLogger("test.c57.con4"),
    )
    decoded_stop = DecodedTaskStop(
        task_id="t_con4",
        stop_id="stop_con4_1",
        reason="user cancelled",
        cascade_to_subtasks=True,
        sender_agent_id="lead_1",
        sender_runtime="rt_lead",
        sender_is_lead=True,
        sender_is_team_services=False,
        expires_at=NOW + timedelta(hours=1),
    )
    stop_verified = SimpleNamespace(
        frame=SimpleNamespace(
            kind="task.stop",
            message_id="msg_stop_con4",
            issuer=SimpleNamespace(agent="lead_1", runtime="rt_lead", session="sess_lead"),
            expires_at=NOW + timedelta(hours=1),
        ),
        certificate=SimpleNamespace(roles=("lead_host",)),
        session=SimpleNamespace(agent="lead_1", role="lead", agent_role="lead"),
        authority=None,
    )

    stop_task = asyncio.create_task(
        control.handle_task_stop(
            decoded_stop,
            stop_verified,
            agent=agent,
            team_custody_repo=repo,
            team_id="team_con4",
        )
    )
    await asyncio.wait_for(stop_entered.wait(), timeout=2.0)

    # Race admission's register_awaiting_task under the same shared lock!
    claim_sent = False

    async def _register_under_lock() -> str:
        nonlocal claim_sent
        outcome = await custody.register_awaiting_task(
            task_id="t_con4",
            reply_target="agent",
            reply_id="lead_1",
            origin="delegation",
        )
        if outcome == "awaiting":
            claim_sent = True
        return outcome

    register_task = asyncio.create_task(_register_under_lock())
    await asyncio.sleep(0.05)
    assert not register_task.done()

    release_stop.set()
    await asyncio.wait_for(stop_task, timeout=2.0)
    registered = await asyncio.wait_for(register_task, timeout=2.0)
    await custody.close()

    assert registered == "dropped"
    assert claim_sent is False
    assert "t_con4" not in custody._awaiting_meta


# ---------------------------------------------------------------------------
# C57(3): F11 task.request while is_winding_down raises DeferDelivery & inbox_ready False
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c57_f11_task_request_while_winding_down_defers_and_inbox_ready_false(
    tmp_path: Path,
) -> None:
    """While is_winding_down is True, _admit_request raises DeferDelivery and inbox_ready is False."""
    from custom_agents.lease_loss_wind_down import LeaseLossWindDown, is_winding_down
    from custom_agents.protocol1_work import DecodedProtocol1TaskRequest, build_agent_protocol1_work_bridge
    from storage.protocol1_replay_ledger import ReplayAdmission

    settings = _sqlite(tmp_path, "c57_f11.db")
    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("worker_wd", "W", "team_f11_wd", "Researcher")

    worker = SimpleNamespace(
        id="worker_wd",
        name="W",
        team_id="team_f11_wd",
        is_team_lead=False,
        named_agent_type="Researcher",
        task_manager=tm,
        deferred_inbox=SimpleNamespace(messages=[]),
        _handle_task_request=AsyncMock(),
        _lease_loss_wind_down=LeaseLossWindDown(
            evidence=WorkerLeaseLossEvidenceV1(launch_id="l1", lease_lost_at_utc=NOW, reason="draining"),
            deadline=NOW + timedelta(minutes=30),
            exit_on_complete=False,
        ),
        _logger=logging.getLogger("test.c57.f11"),
    )
    assert is_winding_down(worker) is True

    # Mirror attach_agent's exact inbox_ready gate.
    from custom_agents.contract_drain_state import is_contract_draining

    def inbox_ready() -> bool:
        return not is_contract_draining(worker) and not is_winding_down(worker)
    assert inbox_ready() is False

    host_stub = SimpleNamespace(
        team="team_f11_wd",
        host=SimpleNamespace(identity=SimpleNamespace(), nc=SimpleNamespace(jetstream=lambda: SimpleNamespace()), js=SimpleNamespace()),
        profile=SimpleNamespace(runtime="rt_wd"),
        js=SimpleNamespace(),
    )
    bridge = build_agent_protocol1_work_bridge(
        worker,
        host_stub,
        inbox_ready=inbox_ready,
        on_admitted=lambda: None,
    )
    assert await bridge._check_inbox_ready() is False

    decoded_req = DecodedProtocol1TaskRequest(
        envelope=MessageEnvelope(
            msg_content=Task(
                task_id="t_wd_reject",
                parent_task_id="root_1",
                task_type=MessageMetaType.REQUEST,
                problem_statement="new work",
            ),
            msg_header=MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1"),
            msg_meta=MessageMeta(),
        ),
        task_id="t_wd_reject",
        root_task_id="root_1",
        origin="delegation",
        reply_target="agent",
        reply_id="lead_1",
        delivery_ref=None,
        delivery_mode="direct",
        conversation_id=None,
        parallel_thread=False,
        person_ref=None,
        canonical_user_id="alice",
        parent_task_id="root_1",
        from_pool=False,
    )
    adm = ReplayAdmission(
        receiver_scope="agent:team_f11_wd:worker_wd",
        installation="inst_1",
        runtime="rt_lead",
        membership_epoch=1,
        message_id="msg_wd_1",
        kind="task.request",
        frame_digest="d_wd_1",
        idempotency_key="idem_wd_1",
        admitted_at_utc=NOW,
        keep_until_utc=NOW + timedelta(hours=1),
    )

    with pytest.raises(DeferDelivery) as exc_info:
        await bridge._on_task_request(decoded_req, adm)
    assert exc_info.value.reason == "agent_draining_or_winding_down"
    assert tm.get_task_info("t_wd_reject") is None
    worker._handle_task_request.assert_not_awaited()
    await bridge.custody_coordinator.close()


# ---------------------------------------------------------------------------
# C57(4): F1 custody_token=2 across lease_loss_wind_down, subtask_watchdog_runtime, runtime_recovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c57_f1_all_failure_paths_preserve_custody_token_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """lease_loss_wind_down, subtask_watchdog_runtime (both sites), and runtime_recovery preserve custody_token=2."""
    from custom_agents import subtask_watchdog_runtime
    from custom_agents.lease_loss_wind_down import LeaseLossWindDown, _send_wind_down_error_response
    from custom_agents.runtime_recovery import discard_runtime_state_for_team_change
    from custom_agents.subtask_watchdog_runtime import (
        _fail_subtask_and_reconcile_parent,
        _recover_stalled_subtasks,
    )

    monkeypatch.setattr(subtask_watchdog_runtime, "schedule_pending_work", lambda _ag: None)
    from custom_messages.contracts.task_v1 import TaskQuery
    from custom_messages.enums import ProgressState, TaskHistoryImportance, TaskHistoryType

    # 1. lease_loss_wind_down._send_wind_down_error_response with custody_token=2
    settings = _sqlite(tmp_path, "c57_f1.db")
    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("w1", "W1", "team_f1", "Researcher")
    task1 = Task(task_id="t_wd_f1", parent_task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="w")
    tm.add_task(
        task1,
        MessageHeader(from_agent_id="lead_1"),
        MessageMeta(),
        owner_person_id="alice",
        protocol1_custody=True,
    )
    tm.get_task_info("t_wd_f1").custody_token = 2
    info1 = tm.get_task_info("t_wd_f1")
    wd_tokens: list[Optional[int]] = []

    async def _cap_wd(_t: Any, _h: Any, _m: Any, _msg: str, *, custody_token: Optional[int] = None) -> None:
        wd_tokens.append(custody_token)

    wd_agent = SimpleNamespace(
        id="w1",
        _logger=logging.getLogger("test.c57.f1.wd"),
        _send_task_error_response=_cap_wd,
    )
    wd_state = LeaseLossWindDown(
        evidence=WorkerLeaseLossEvidenceV1(launch_id="l1", lease_lost_at_utc=NOW, reason="lost"),
        deadline=NOW + timedelta(minutes=1),
    )
    tm.fail_task("t_wd_f1", "deadline", NOW.isoformat())
    assert tm.get_task_info("t_wd_f1") is None
    await _send_wind_down_error_response(wd_agent, wd_state, info1, "deadline", custody_token=info1.custody_token)
    assert wd_tokens == [2]

    # 2. subtask_watchdog_runtime._fail_subtask_and_reconcile_parent (site 1) with custody_token=2
    task2 = Task(task_id="t_parent_f1", task_type=MessageMetaType.REQUEST, problem_statement="parent")
    tm.add_task(
        task2,
        MessageHeader(from_agent_id="gw_1"),
        MessageMeta(),
        owner_person_id="alice",
        protocol1_custody=True,
    )
    tm.get_task_info("t_parent_f1").custody_token = 2
    sub2 = Task(
        task_id="t_sub_f1",
        parent_task_id="t_parent_f1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="sub",
    )
    tm.add_task(
        sub2,
        MessageHeader(from_agent_id="w1"),
        MessageMeta(),
        owner_person_id="alice",
        protocol1_custody=True,
    )
    sub_info2 = tm.get_task_info("t_sub_f1")
    wdog_tokens: list[Optional[int]] = []

    async def _cap_wdog(_t: Any, _h: Any, _m: Any, _msg: str, *, custody_token: Optional[int] = None) -> None:
        wdog_tokens.append(custody_token)

    wdog_agent = SimpleNamespace(
        id="w1",
        name="W1",
        team_id="team_f1",
        named_agent_type="Researcher",
        task_manager=tm,
        _logger=logging.getLogger("test.c57.f1.wdog"),
        _conversation_summary_generator=None,
        _conversation_compactor=None,
        _conversation_artifact_offloader=None,
        _notify_context_after_turn=AsyncMock(),
        _send_task_error_response=_cap_wdog,
        _finalize_conversation_turn=AsyncMock(),
        _conversation_store=None,
    )
    await _fail_subtask_and_reconcile_parent(
        wdog_agent,
        parent_task_id="t_parent_f1",
        subtask_info=sub_info2,
        error_message="subtask timed out",
        resume_parent=False,
        from_runtime_mailbox=True,
    )
    assert wdog_tokens == [2]

    # 3. subtask_watchdog_runtime._recover_stalled_subtasks (site 2, overdue TaskQuery) with custody_token=2
    task3 = Task(task_id="t_stale_query_f1", task_type=MessageMetaType.REQUEST, problem_statement="stale")
    tm.add_task(
        task3,
        MessageHeader(from_agent_id="gw_1"),
        MessageMeta(),
        owner_person_id="alice",
        protocol1_custody=True,
    )
    info3 = tm.get_task_info("t_stale_query_f1")
    info3.custody_token = 2
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
    tm.update_main_task_state("t_stale_query_f1", ProgressState.WAITING, old_ts)
    query3 = TaskQuery(
        task_query_id="tq_stale_f1",
        parent_task_id="t_stale_query_f1",
        query_type=MessageMetaType.REQUEST,
        query="Need clarification?",
    )
    tm.task_state.task_to_taskquery_list["t_stale_query_f1"] = [query3]
    tm.append_history_entry(
        "t_stale_query_f1",
        "Asked user",
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.NORMAL,
        timestamp=old_ts,
        related_task_id="tq_stale_f1",
        details={"query_type": MessageMetaType.REQUEST.value},
    )
    wdog_agent.paused = False
    wdog_agent.subtask_timeout_seconds = 60.0
    wdog_agent.task_query_timeout_seconds = 60.0
    wdog_agent._task_query_timeout_seconds = 60.0
    wdog_agent.delegated_subtask_timeout_seconds = 60.0
    wdog_agent._parse_iso_timestamp = lambda raw: (
        datetime.fromisoformat(str(raw).replace("Z", "+00:00")) if raw else None
    )
    wdog_agent._active_tasks = set()
    wdog_agent._owned_tasks = set()
    wdog_agent._running_turns = {}
    wdog_agent._active_turn_registry = None
    wdog_agent._execution_lanes = SimpleNamespace(held_lanes=lambda: ())
    wdog_agent.schedule_workers = {}
    wdog_agent._should_exit = asyncio.Event()
    wdog_agent._pending_work_task = None
    wdog_agent._pending_work_needed = False
    wdog_agent._process_pending_work_loop = AsyncMock()
    wdog_tokens.clear()
    await _recover_stalled_subtasks(wdog_agent)
    assert wdog_tokens == [2]

    # 4. runtime_recovery._discard_tasks_from_previous_team with custody_token=2
    task4 = Task(task_id="t_team_chg_f1", task_type=MessageMetaType.REQUEST, problem_statement="old team")
    tm.add_task(
        task4,
        MessageHeader(from_agent_id="gw_1"),
        MessageMeta(),
        owner_person_id="alice",
        protocol1_custody=True,
    )
    tm.get_task_info("t_team_chg_f1").custody_token = 2
    rec_tokens: list[Optional[int]] = []

    async def _cap_rec(_t: Any, _h: Any, _m: Any, _msg: str, *, custody_token: Optional[int] = None) -> None:
        rec_tokens.append(custody_token)

    rec_agent = SimpleNamespace(
        id="w1",
        team_id="team_new",
        task_manager=tm,
        _logger=logging.getLogger("test.c57.f1.rec"),
        _finalize_conversation_turn=AsyncMock(),
        _send_task_error_response=_cap_rec,
        _protocol1_work_bridge=None,
    )
    await discard_runtime_state_for_team_change(rec_agent, previous_team_id="team_old")
    assert rec_tokens == [2]


# ---------------------------------------------------------------------------
# C57(5): F12 parent-pending takeover defers child task.handback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c57_f12_handle_task_handback_defers_when_parent_takeover_pending(
    tmp_path: Path,
) -> None:
    """A child task.handback defers when its parent task has a pending pre-adoption takeover."""
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge

    settings = _sqlite(tmp_path, "c57_f12_parent.db")
    repo = TeamCustodyRepository(settings)
    repo.record_task_request_copy(
        _req(
            team_id="team_f12p",
            task_id="sub_child_1",
            parent_task_id="parent_root_1",
            root_task_id="parent_root_1",
            requester_target="agent",
            requester_id="lead_old",
        )
    )
    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("lead_new", "Lead", "team_f12p", "TeamArchitect")
    lead_agent = SimpleNamespace(
        id="lead_new",
        name="Lead",
        team_id="team_f12p",
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        task_manager=tm,
        _logger=logging.getLogger("test.c57.f12p"),
    )
    host_stub = SimpleNamespace(
        team="team_f12p",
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
    # Pending takeover is on the PARENT task, NOT directly on sub_child_1!
    bridge.custody_coordinator._pending_takeovers["parent_root_1"] = PendingCustodyTakeover(
        task_id="parent_root_1",
        from_holder_agent_id="lead_old",
        seen_custody_token=1,
        source_owner_agent_id="lead_old",
    )
    hb_body = {
        "task_id": "sub_child_1",
        "handback_id": "hb_f12_parent",
        "launch_id": "launch_f12p",
        "disposition": "not_started",
        "reason": "lease_lost",
        "actions": [],
    }
    verified = SimpleNamespace(
        frame=SimpleNamespace(
            kind="task.handback",
            message_id="msg_hb_f12p",
            body=hb_body,
            issuer=SimpleNamespace(agent="worker_1", runtime="rt_w1", session="sess_w1"),
        ),
        raw={"body": hb_body},
        certificate=SimpleNamespace(roles=("worker_host",)),
        session=SimpleNamespace(agent_id="worker_1", agent_type="Researcher", role="worker"),
    )
    delivery = SimpleNamespace(verified=verified, admission=SimpleNamespace())
    with pytest.raises(DeferDelivery) as exc_info:
        await bridge.handle_control_delivery(delivery)
    assert exc_info.value.reason == "pending_custody_takeover"
    await bridge.custody_coordinator.close()


# ---------------------------------------------------------------------------
# C57(6): Production F7 window checker, F16 restarted-lead scheduler branch,
#         F23 runtime lock overlap, and F6 on PostgreSQL
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c57_f7_sweep_with_real_production_custody_window_open_until(
    tmp_path: Path,
) -> None:
    """Exercise TeamCustodyService.sweep_dead_holder_stop_requested with the real custody_window_open_until."""
    from team_services.custody import custody_window_open_until

    settings = _sqlite(tmp_path, "c57_f7_prod.db")
    repo = TeamCustodyRepository(settings)

    # Row 1: active holder with fresh host report -> window open -> must stay STATE_CLAIMED.
    # Row 2: dead holder with expired host report -> window expired -> must close to STATE_CANCELLED.
    for tid, holder, rt in (("t_prod_live", "w_live", "rt_live"), ("t_prod_dead", "w_dead", "rt_dead")):
        repo.record_task_request_copy(_req(team_id="team_f7p", task_id=tid, now=NOW))
        repo.process_claim(
            team_id="team_f7p",
            task_id=tid,
            claimant_agent_id=holder,
            claimant_runtime_id=rt,
            claimant_agent_type="Researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 60},
            now=NOW,
        )
        repo.record_task_stop_copy(
            team_id="team_f7p",
            task_id=tid,
            sender_agent_id="lead_1",
            sender_is_lead=True,
            sender_is_team_services=False,
            now=NOW + timedelta(seconds=1),
        )

    sweep_now = NOW + timedelta(minutes=5)

    class _FakeRecords:
        async def read_report(self, kind: str, key: str, *, now: datetime) -> Any:
            if kind == "host" and key == "rt_live":
                return SimpleNamespace(
                    record=SimpleNamespace(
                        document=SimpleNamespace(issued_at=(sweep_now - timedelta(seconds=5)).isoformat())
                    )
                )
            return None

    observed_hosts: dict[str, datetime] = {}

    def _observe(rt: str, issued: datetime) -> None:
        prev = observed_hosts.get(rt)
        if prev is None or issued > prev:
            observed_hosts[rt] = issued

    async def _prod_window_checker(row: Any, now: datetime) -> Optional[datetime]:
        return await custody_window_open_until(
            row,
            team_id="team_f7p",
            installation="inst_1",
            records=_FakeRecords(),  # type: ignore[arg-type]
            trust=None,
            now=now,
            latest_host_issued_at=lambda rt, claimed_at: max(
                claimed_at, observed_hosts.get(rt or "", claimed_at)
            ),
            observe_host_issued_at=_observe,
        )

    svc = TeamCustodyService(
        team_id="team_f7p",
        repository=repo,
        team_view=SimpleNamespace(sync_record=AsyncMock(return_value=True)),  # type: ignore[arg-type]
        outbox_fn=lambda: None,
        installation_fn=lambda: "inst_1",
        clock=lambda: sweep_now,
    )
    svc.set_holder_window_checker(_prod_window_checker)
    closed = await svc.sweep_dead_holder_stop_requested()
    assert [r.task_id for r in closed] == ["t_prod_dead"]
    assert repo.get("team_f7p", "t_prod_dead").state == STATE_CANCELLED
    assert repo.get("team_f7p", "t_prod_live").state == STATE_CLAIMED


def test_c57_f16_scheduler_restarted_lead_accepts_token_ge_2_when_occurrence_agent_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """team_services/scheduler.py accepts lead_handback_redispatch when custody_token >= 2 even if occurrence.agent_id still names worker_1."""
    from custom_agents.schedule_store import ScheduleStore
    from custom_messages.contracts.routing_v1 import GatewayContext
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from storage.schedule_occurrences import (
        ScheduleOccurrenceV1,
        ensure_occurrence_schema,
        occurrence_index_columns,
    )
    from team_services.scheduler import SchedulerOperations

    settings = _sqlite(tmp_path, "c57_sched_f16.db")
    store = ScheduleStore(storage_settings=settings)
    schedule = ScheduledMessage(
        schedule_id="sched_restarted",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="run"),
        payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="alice")),
        interval_ms=3_600_000,
        next_fire_at=(NOW + timedelta(hours=1)).isoformat(),
        claim_team_id="team_f16s",
    )
    store.add(schedule)
    occ = ScheduleOccurrenceV1(
        occurrence_id="occ_restarted",
        team_id="team_f16s",
        schedule_id="sched_restarted",
        due_at=NOW.isoformat(),
        task_id="t_restarted_1",
        agent_id="worker_1",
        named_agent_type="Researcher",
        owner_canonical_user_id="alice",
        execution_digest="c" * 64,
        claim_token="ct_restarted",
        created_at_utc=NOW,
    )
    state_col, due_col, admitted_col, finished_col = occurrence_index_columns(occ)
    with store.worker_records._connect() as conn:
        ensure_occurrence_schema(conn)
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
                occ.owner_canonical_user_id or "",
                occ.agent_id,
                state_col,
                due_col,
                admitted_col,
                finished_col,
                occ.model_dump_json(),
            ),
        )
        conn.commit()

    repo = TeamCustodyRepository(settings)
    repo.record_task_request_copy(
        _req(
            team_id="team_f16s",
            task_id="t_restarted_1",
            root_task_id="t_restarted_1",
            requester_target="agent",
            requester_id="lead_1",
            origin="schedule_run",
            person_ref="person_alice",
            schedule_id="sched_restarted",
        )
    )
    # Attempt 1 by worker_1 -> token 1 -> handed back -> redispatched -> Attempt 2 by worker_2 -> token 2 -> handed back!
    repo.process_claim(
        team_id="team_f16s",
        task_id="t_restarted_1",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW,
    )
    repo.record_task_handback_copy(
        team_id="team_f16s",
        task_id="t_restarted_1",
        sender_agent_id="worker_1",
        handback_id="hb_1",
        disposition=HANDBACK_INTERRUPTED,
        handback_custody_token=1,
        now=NOW + timedelta(seconds=1),
    )
    repo.record_task_request_copy(
        replace(
            _req(
                team_id="team_f16s",
                task_id="t_restarted_1",
                root_task_id="t_restarted_1",
                requester_target="agent",
                requester_id="lead_1",
                origin="schedule_run",
                person_ref="person_alice",
                schedule_id="sched_restarted",
                now=NOW + timedelta(seconds=2),
            ),
            dispatch_message_id="msg_redispatch_2",
            has_reassignment=True,
            reassignment_prior_holder="worker_1",
            reassignment_handback_id="hb_1",
        )
    )
    claim2 = repo.process_claim(
        team_id="team_f16s",
        task_id="t_restarted_1",
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW + timedelta(seconds=3),
    )
    assert claim2.record is not None and claim2.record.custody_token == 2
    repo.record_task_handback_copy(
        team_id="team_f16s",
        task_id="t_restarted_1",
        sender_agent_id="worker_2",
        handback_id="hb_2",
        disposition=HANDBACK_INTERRUPTED,
        handback_custody_token=2,
        now=NOW + timedelta(seconds=4),
    )
    # Occurrence still says agent_id="worker_1", while custody says prior_holder="worker_2", custody_token=2!
    from access_control.people import PersonStanding
    from team_services import scheduler as sched_mod

    monkeypatch.setattr(sched_mod, "is_schedule_vouched", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        sched_mod,
        "root_task_token",
        lambda *_a, **kw: {"signed": True, "root_task_id": kw["root_task_id"]},
    )
    fake_identity = SimpleNamespace(certificate=SimpleNamespace(roles=("scheduler",)))
    fake_people = SimpleNamespace(
        team_id="team_f16s",
        person=lambda pid: SimpleNamespace(
            id=pid, active=True, standing=PersonStanding.ACTIVE, roles=("member",)
        ),
        store=SimpleNamespace(
            team_person=lambda _team, _pid: SimpleNamespace(person_ref="person_alice")
        ),
    )
    ops = SchedulerOperations(
        store=store,
        people=fake_people,  # type: ignore[arg-type]
        team_id="team_f16s",
        identity_fn=lambda: fake_identity,  # type: ignore[arg-type]
        verifier_fn=lambda: None,
        heartbeat_store_fn=lambda: SimpleNamespace(),  # type: ignore[arg-type]
        clock=lambda: NOW + timedelta(seconds=5),
        logger=logging.getLogger("test.c57.f16s"),
        custody_repository=repo,
    )
    verified = SimpleNamespace(
        frame=SimpleNamespace(
            issuer=SimpleNamespace(agent="lead_2", runtime="rt_lead_2", session="sess_lead_2"),
        ),
        certificate=SimpleNamespace(roles=("lead_host",)),
        session=SimpleNamespace(agent="lead_2", agent_role="lead"),
        raw={
            "body": {
                "request_id": "req_sched_restarted",
                "schedule_id": "sched_restarted",
                "scheduled_job_id": "sched_restarted",
                "claim_purpose": "lead_handback_redispatch",
                "root_task_id": "t_restarted_1",
            }
        },
    )
    reply = ops.answer(verified)
    assert reply["outcome"] == "ok"


@pytest.mark.asyncio
async def test_c57_f23_runtime_handback_lock_serializes_concurrent_processing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two concurrent _process_safely calls for the same handback_id serialize on _handback_lock and publish only once."""
    from custom_agents import worker_handback_runtime as whr

    settings = _sqlite(tmp_path, "c57_f23_lock.db")
    tm = TaskManager(storage_settings=settings, db_path=str(settings.sqlite_path))
    tm.set_owner_identity("lead_1", "Lead", "team_f23_lock", "TeamArchitect")
    repo = WorkerHandbackRepository(settings)
    hb = WorkerHandbackRecord(
        handback_id="hb_lock_overlap",
        team_id="team_f23_lock",
        worker_agent_id="worker_1",
        worker_named_agent_type="Researcher",
        evidence=WorkerLeaseLossEvidenceV1(launch_id="l1", lease_lost_at_utc=NOW, reason="lease lost"),
        handed_back=HandedBackTaskV1(
            task_id="t_lock_1",
            disposition=HANDBACK_NOT_STARTED,
            prior_state="accepted",
            task=Task(task_id="t_lock_1", task_type=MessageMetaType.REQUEST, problem_statement="work"),
            header=MessageHeader(from_agent_id="lead_1"),
            meta=MessageMeta(),
        ),
    )
    repo.record(hb)

    entered = asyncio.Event()
    release = asyncio.Event()
    publish_count = 0

    async def _slow_publish(_agent: Any, _hb: Any, _interruptions: int) -> int:
        nonlocal publish_count
        publish_count += 1
        entered.set()
        await release.wait()
        return 1

    monkeypatch.setattr(whr, "_publish_redispatch", _slow_publish)
    lead = SimpleNamespace(
        id="lead_1",
        team_id="team_f23_lock",
        is_team_lead=True,
        task_manager=tm,
        _schedule_store=None,
        _logger=logging.getLogger("test.c57.f23"),
    )

    t1 = asyncio.create_task(whr._process_safely(lead, repo, hb))
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    t2 = asyncio.create_task(whr._process_safely(lead, repo, hb))
    await asyncio.sleep(0.05)
    assert not t2.done()
    release.set()
    await asyncio.gather(t1, t2)
    assert publish_count == 1
    assert repo.status("hb_lock_overlap", "team_f23_lock") == HANDBACK_STATUS_REDISPATCHED


def test_c57_f6_invalid_settled_handback_quarantine_and_retention_dual_storage(
    dual_storage: StorageSettings,
) -> None:
    """F6 quarantine works identically on SQLite and PostgreSQL, and invalid_settled is included in retention (C59(5))."""
    from storage.manager_retention import TERMINAL_HANDBACK_STATUSES
    from storage.sql_dialect import POSTGRES

    assert HANDBACK_STATUS_INVALID_SETTLED in TERMINAL_HANDBACK_STATUSES

    suffix = uuid4().hex[:8]
    team_id = f"team_f6_dual_{suffix}"
    hb_id = f"hb_bad_dual_{suffix}"
    repo = WorkerHandbackRepository(dual_storage)
    dialect = POSTGRES if dual_storage.backend == "postgres" else SQLITE
    p = dialect.bind
    now_iso = NOW.isoformat()
    with repo._connect() as conn:
        conn.execute(
            f"INSERT INTO worker_task_handbacks(handback_id,team_id,task_id,worker_agent_id,"
            f"disposition,status,received_at,updated_at,payload_json) VALUES ({','.join([p]*9)})",
            (
                hb_id,
                team_id,
                f"t_bad_{suffix}",
                "worker_old",
                HANDBACK_INTERRUPTED,
                HANDBACK_STATUS_REDISPATCHED,
                now_iso,
                now_iso,
                json.dumps({"handback_id": hb_id, "handed_back": {"task_id": f"t_bad_{suffix}"}}),
            ),
        )
        conn.commit()
    ctx = _UpgradeContext(team_id=team_id, now=NOW, delivery_refs=DeliveryRefs(team=team_id, key=b"k" * 32))
    with repo._connect() as conn:
        _convert_worker_task_handbacks(conn, dialect, ctx)
        conn.commit()
    assert repo.status(hb_id, team_id) == HANDBACK_STATUS_INVALID_SETTLED
    assert any(i.category == "invalid_settled_handback" for i in ctx.issues)
    assert repo.list_redispatched(team_id, updated_before=NOW + timedelta(hours=1)) == ()


# ---------------------------------------------------------------------------
# C58: All legacy_migration shortcuts gated on is_untransferred_legacy_migration
# ---------------------------------------------------------------------------


def test_c58_legacy_migration_shortcuts_disabled_after_010_takeover(tmp_path: Path) -> None:
    """After a migrated row is taken over in 0.10 (custody_token>=2), view, archive-close, and requeue shortcuts stop."""
    from storage.team_custody_repository import (
        CustodyRequestRefused,
        is_untransferred_legacy_migration,
    )

    settings = _sqlite(tmp_path, "c58.db")
    with sqlite3.connect(str(settings.sqlite_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS runtime_task_custody ("
            "team_id TEXT NOT NULL, task_id TEXT NOT NULL, holder_agent_id TEXT NOT NULL, "
            "holder_named_agent_type TEXT, claimed_at TEXT NOT NULL, PRIMARY KEY (team_id, task_id))"
        )
        conn.execute(
            "INSERT INTO runtime_task_custody VALUES (?, ?, ?, ?, ?)",
            ("team_c58", "t_mig_c58", "worker_09", "Researcher", NOW.isoformat()),
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS completed_tasks (team_id TEXT NOT NULL, task_id TEXT NOT NULL, status TEXT)"
        )
        conn.execute(
            "INSERT INTO completed_tasks VALUES (?, ?, ?)",
            ("team_c58", "t_mig_c58", "completed"),
        )
        conn.commit()

    repo = TeamCustodyRepository(settings)
    before = repo.get("team_c58", "t_mig_c58")
    assert before is not None
    assert is_untransferred_legacy_migration(before) is True
    assert before.should_delete_team_view(NOW) is True

    # Take over the migrated row in 0.10 -> custody_token=2, holder_runtime_id & holder_session_id set!
    from storage.operation_outcomes import CommandOutcome

    outcome_c58 = CommandOutcome(
        team_id="team_c58",
        retry_key="idem_c58",
        person_id="admin",
        kind="custody.decide",
        body_digest="digest_c58",
        now=NOW + timedelta(seconds=10),
        reply_for=lambda body: body,
        logger=logging.getLogger("test.c58"),
    )
    res = repo.decide_custody_reassign(
        team_id="team_c58",
        task_id="t_mig_c58",
        seen_custody_token=1,
        target_kind="agent",
        target_id="worker_10",
        new_holder_runtime_id="rt_10",
        new_holder_agent_type="Researcher",
        new_holder_session_id="sess_10",
        new_custody_window={"renewed_by": "host_record", "seconds": 300},
        now=NOW + timedelta(seconds=10),
        command_outcome=outcome_c58,
    )
    after = res.record
    assert after is not None
    assert after.custody_token == 2
    assert is_untransferred_legacy_migration(after) is False
    # 1. should_delete_team_view keeps open 0.10 taken-over row visible!
    assert after.should_delete_team_view(NOW + timedelta(seconds=11)) is False
    # 2. close_finished_legacy_migrated_rows must NOT close the 0.10 taken-over row from archive!
    assert repo.close_finished_legacy_migrated_rows("team_c58", now=NOW + timedelta(seconds=12)) == []
    assert repo.get("team_c58", "t_mig_c58").state == STATE_CLAIMED

    # 3. Hand back the taken-over row, then verify _authorize_requeue enforces handback_id + lead/gateway role!
    hb = repo.record_task_handback_copy(
        team_id="team_c58",
        task_id="t_mig_c58",
        sender_agent_id="worker_10",
        handback_id="hb_c58_real",
        disposition=HANDBACK_INTERRUPTED,
        handback_custody_token=2,
        now=NOW + timedelta(seconds=13),
    )
    assert hb.record is not None and hb.record.state == STATE_HANDED_BACK

    # Wrong handback_id MUST be refused!
    with pytest.raises(CustodyRequestRefused) as exc_hb:
        repo.record_task_request_copy(
            replace(
                _req(team_id="team_c58", task_id="t_mig_c58", now=NOW + timedelta(seconds=14)),
                dispatch_message_id="msg_bad_hb",
                has_reassignment=True,
                reassignment_prior_holder="worker_10",
                reassignment_handback_id="hb_wrong",
            )
        )
    assert exc_hb.value.code == "not_holder"

    # Unauthorized worker_host sender (even with right handback_id) MUST be refused!
    with pytest.raises(CustodyRequestRefused) as exc_role:
        repo.record_task_request_copy(
            replace(
                _req(team_id="team_c58", task_id="t_mig_c58", now=NOW + timedelta(seconds=15)),
                dispatch_message_id="msg_bad_role",
                has_reassignment=True,
                reassignment_prior_holder="worker_10",
                reassignment_handback_id="hb_c58_real",
                sender_roles=frozenset({"worker_host"}),
                sender_agent_id="worker_rogue",
                sender_session_role="worker",
                requester_id="worker_rogue",
            )
        )
    assert exc_role.value.code == "edge_not_allowed"

    # Authorized lead_host + lead session with matching handback_id succeeds!
    _, requeued, _ = repo.record_task_request_copy(
        replace(
            _req(team_id="team_c58", task_id="t_mig_c58", now=NOW + timedelta(seconds=16)),
            dispatch_message_id="msg_good_lead",
            has_reassignment=True,
            reassignment_prior_holder="worker_10",
            reassignment_handback_id="hb_c58_real",
        )
    )
    assert requeued is not None and requeued.state == STATE_QUEUED


# ---------------------------------------------------------------------------
# C59(4) & C59(6): F21 lost seed race + finished/inactive refusals, and F19 warning log
# ---------------------------------------------------------------------------


def test_c59_f21_lost_seed_insert_race_returns_duplicate_not_not_holder(
    dual_storage: StorageSettings,
) -> None:
    """When two concurrent handbacks race to seed a scheduled occurrence, the loser returns DUPLICATE (not not_holder)."""
    suffix = uuid4().hex[:8]
    team_id = f"team_f21_race_{suffix}"
    task_id = f"t_sched_race_{suffix}"
    repo = TeamCustodyRepository(dual_storage)
    seed = ScheduleOccurrenceHandbackSeed(
        schedule_id="sched_race",
        origin="schedule_run",
        target_id="Researcher",
        person_ref="person_alice",
        created_at=NOW,
    )
    first = repo.record_task_handback_copy(
        team_id=team_id,
        task_id=task_id,
        sender_agent_id="worker_1",
        handback_id="hb_race_1",
        disposition=HANDBACK_INTERRUPTED,
        handback_custody_token=1,
        now=NOW,
        schedule_occurrence_seed=seed,
    )
    assert first.applied is True
    assert first.record is not None and first.record.state == STATE_HANDED_BACK

    # Simulate a concurrent loser whose initial _select_one saw None and whose INSERT hit ON CONFLICT DO NOTHING!
    orig_select = repo._select_one
    calls = 0

    def _race_select(conn: Any, t_id: str, tk_id: str, *, for_update: bool = False) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            return None
        return orig_select(conn, t_id, tk_id, for_update=for_update)

    repo._select_one = _race_select  # type: ignore[method-assign]
    loser = repo.record_task_handback_copy(
        team_id=team_id,
        task_id=task_id,
        sender_agent_id="worker_1",
        handback_id="hb_race_1",
        disposition=HANDBACK_INTERRUPTED,
        handback_custody_token=1,
        now=NOW + timedelta(seconds=1),
        schedule_occurrence_seed=seed,
    )
    assert loser.refusal_code is None
    assert loser.applied is False
    assert loser.replay_status is ReplayStatus.DUPLICATE


@pytest.mark.asyncio
async def test_c59_f21_finished_occurrence_and_inactive_owner_seed_refusals(
    tmp_path: Path,
) -> None:
    """TeamCustodyService refuses seeding a scheduled handback when the occurrence is finished or its owner is inactive."""
    from custom_agents.schedule_store import ScheduleStore
    from storage.schedule_occurrences import (
        ScheduleOccurrenceV1,
        ensure_occurrence_schema,
        occurrence_index_columns,
    )

    settings = _sqlite(tmp_path, "c59_f21_refuse.db")
    store = ScheduleStore(storage_settings=settings)
    for occ in (
        ScheduleOccurrenceV1(
            occurrence_id="occ_fin",
            team_id="team_f21r",
            schedule_id="sched_fin",
            due_at=NOW.isoformat(),
            task_id="t_finished_occ",
            agent_id="worker_1",
            named_agent_type="Researcher",
            owner_canonical_user_id="alice",
            execution_digest="d" * 64,
            claim_token="ct_fin",
            created_at_utc=NOW,
            finished_at_utc=NOW + timedelta(seconds=5),
            outcome="completed",
        ),
        ScheduleOccurrenceV1(
            occurrence_id="occ_inact",
            team_id="team_f21r",
            schedule_id="sched_inact",
            due_at=NOW.isoformat(),
            task_id="t_inactive_owner",
            agent_id="worker_1",
            named_agent_type="Researcher",
            owner_canonical_user_id="bob_departed",
            execution_digest="e" * 64,
            claim_token="ct_inact",
            created_at_utc=NOW,
        ),
    ):
        state_col, due_col, admitted_col, finished_col = occurrence_index_columns(occ)
        with store.worker_records._connect() as conn:
            ensure_occurrence_schema(conn)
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
                    occ.owner_canonical_user_id or "",
                    occ.agent_id,
                    state_col,
                    due_col,
                    admitted_col,
                    finished_col,
                    occ.model_dump_json(),
                ),
            )
            conn.commit()
    from custom_messages.contracts.schedule_v1 import ScheduledMessage

    store.add(
        ScheduledMessage(
            schedule_id="sched_inact",
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="run"),
            payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="bob_departed")),
            interval_ms=3_600_000,
            next_fire_at=(NOW + timedelta(hours=1)).isoformat(),
            claim_team_id="team_f21r",
        )
    )

    from access_control.people import PersonStanding

    repo = TeamCustodyRepository(settings)
    people_stub = SimpleNamespace(
        person=lambda pid: SimpleNamespace(
            id=pid, active=False, standing=PersonStanding.DISABLED, person_ref="p_bob"
        )
        if pid == "bob_departed"
        else None,
        person_by_id=lambda pid: SimpleNamespace(active=False, person_ref="p_bob") if pid == "bob_departed" else None,
        person_by_ref=lambda pref: SimpleNamespace(active=False, person_ref="p_bob") if pref == "p_bob" else None,
        store=SimpleNamespace(
            team_person=lambda _team, pid: SimpleNamespace(
                active=False, standing=PersonStanding.DISABLED, person_ref="p_bob"
            )
            if pid == "bob_departed"
            else None
        ),
    )
    svc = TeamCustodyService(
        team_id="team_f21r",
        repository=repo,
        team_view=SimpleNamespace(sync_record=AsyncMock(return_value=True)),  # type: ignore[arg-type]
        outbox_fn=lambda: None,
        installation_fn=lambda: "inst_1",
        schedule_store=store,
        people=people_stub,
        clock=lambda: NOW + timedelta(seconds=10),
    )

    assert svc._schedule_occurrence_handback_seed("t_finished_occ", "worker_1") is None
    assert svc._schedule_occurrence_handback_seed("t_inactive_owner", "worker_1") is None


@pytest.mark.asyncio
async def test_c59_f19_inactive_person_custody_decide_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """CustodyOperations.handle emits a structured WARNING when refusing custody.decide for an inactive person."""
    from team_services.custody_operations import CustodyOperations

    settings = _sqlite(tmp_path, "c59_f19_log.db")
    repo = TeamCustodyRepository(settings)
    repo.record_task_request_copy(
        _req(
            team_id="team_f19l",
            task_id="t_inact_log",
            person_ref="p_gone",
        )
    )
    repo.process_claim(
        team_id="team_f19l",
        task_id="t_inact_log",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 60},
        now=NOW,
    )
    svc = TeamCustodyService(
        team_id="team_f19l",
        repository=repo,
        team_view=SimpleNamespace(sync_record=AsyncMock(return_value=True)),  # type: ignore[arg-type]
        outbox_fn=lambda: SimpleNamespace(),
        installation_fn=lambda: "inst_1",
        clock=lambda: NOW + timedelta(minutes=10),
    )
    people_stub = SimpleNamespace(
        person_by_ref=lambda pref: SimpleNamespace(active=False, id="bob", person_id="bob", person_ref=pref)
    )
    ops = CustodyOperations(
        team_id="team_f19l",
        custody_service=svc,
        records_fn=lambda: None,
        trust_fn=lambda: None,
        people=people_stub,
        clock=lambda: NOW + timedelta(minutes=10),
    )
    verified = SimpleNamespace(
        frame=SimpleNamespace(
            issuer=SimpleNamespace(agent="lead_1", runtime="rt_lead", session="sess_lead"),
        ),
        certificate=SimpleNamespace(roles=("lead_host",)),
        session=SimpleNamespace(agent="lead_1", role="lead", agent_role="lead"),
        authority=None,
        raw={
            "idempotency_key": "idem_f19_log",
            "body_digest": "digest_f19_log",
            "body": {
                "task_id": "t_inact_log",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "pool", "agent_type": "Researcher"}},
            },
        },
    )
    with caplog.at_level(logging.WARNING):
        reply = await ops.handle(verified)
    assert reply["outcome"] == "request_closed"
    assert any(
        "event=custody_decide_owner_inactive" in rec.getMessage()
        and "team_id=team_f19l" in rec.getMessage()
        and "task_id=t_inact_log" in rec.getMessage()
        and "person_ref=p_gone" in rec.getMessage()
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# C61: Escalation notify target reuses cached TeamCustodyRepository off the event loop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c61_escalation_notify_target_reuses_custody_repo_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_resolve_escalation_notify_target reuses get_team_custody_repository and runs .get() in a worker thread."""
    import threading

    from custom_agents import worker_interruption_escalation as esc

    settings = _sqlite(tmp_path, "c61.db")
    repo = TeamCustodyRepository(settings)
    repo.record_task_request_copy(
        replace(
            _req(
                team_id="team_c61",
                task_id="t_c61",
                requester_target="edge",
                requester_id="gw_c61",
                person_ref="alice",
            ),
            delivery_ref="deliv_c61",
        )
    )

    loop_thread_id = threading.get_ident()
    get_thread_ids: list[int] = []
    real_get = repo.get

    def _spy_get(team_id: str, task_id: str) -> Any:
        get_thread_ids.append(threading.get_ident())
        return real_get(team_id, task_id)

    monkeypatch.setattr(repo, "get", _spy_get)
    # Fail loudly if _resolve_escalation_notify_target tries to construct a fresh repository!
    def _forbid_init(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("must reuse cached custody repo")

    monkeypatch.setattr(TeamCustodyRepository, "__init__", _forbid_init)

    lead = SimpleNamespace(
        id="lead_c61",
        name="Lead",
        team_id="team_c61",
        is_team_lead=True,
        _protocol1_work_bridge=SimpleNamespace(team_custody_repo=repo),
        task_manager=SimpleNamespace(storage_settings=settings),
        _logger=logging.getLogger("test.c61"),
    )
    hb_rec = WorkerHandbackRecord(
        handback_id="hb_c61",
        team_id="team_c61",
        worker_agent_id="worker_1",
        worker_named_agent_type="Researcher",
        evidence=WorkerLeaseLossEvidenceV1(launch_id="l1", lease_lost_at_utc=NOW, reason="lease lost"),
        handed_back=HandedBackTaskV1(
            task_id="t_c61",
            disposition=HANDBACK_INTERRUPTED,
            prior_state="in_progress",
            task=Task(task_id="t_c61", task_type=MessageMetaType.REQUEST, problem_statement="run"),
            header=MessageHeader(from_agent_id="agent_internal", response_routing_key="agent_internal"),
            meta=MessageMeta(),
        ),
    )

    route, delivery_ref = await esc._resolve_escalation_notify_target(lead, hb_rec)
    assert route == "edge:gw_c61"
    assert delivery_ref == "deliv_c61"
    assert len(get_thread_ids) == 1
    assert get_thread_ids[0] != loop_thread_id
