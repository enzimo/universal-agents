"""Deterministic tests for Phase 4 Step 1: stable agent IDs, restart recovery, and B7 retry continuity."""
# ruff: noqa: F811 -- imported pytest fixture is injected by name

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from custom_agents.agent_host import LEAD_HOST_RUNTIME, agent_host_runtime
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.orphaned_work_takeover import take_over_orphaned_work
from custom_agents.runtime_recovery import _restore_saved_tasks
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.schedule_store import ScheduleStore, schedule_claim_scope_for_agent
from custom_agents.stable_agent_identity import (
    ROLE_LEAD,
    ROLE_WORKER,
    lead_identity_slot,
    lookup_persisted_stable_agent_id,
    resolve_stable_agent_id,
    retire_removed_configured_slots,
    stable_identity_slot,
    worker_identity_slot,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import (
    RuntimeSnapshotV3,
    TaskSnapshotRecord,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    ScheduleManagementClass,
)
from custom_messages.wire.partitions import OWNED, RELEASED, agent_partition
from custom_transport.protocol1.host_partitions import OwnedPartition, draw_agent_id
from storage.config import SqliteStorageSettings, StorageSettings
from storage.runtime_state_repository import (
    STABLE_IDENTITY_ACTIVE,
    STABLE_IDENTITY_RETIRED,
)
from tests.change_approval_support import use_signed_contexts
from tests.test_orphaned_work_takeover import held_work
from tests.test_schedule_worker_service import lead  # noqa: F401

TEAM = "team_phase4"
NOW = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)


def _owned_part(
    partition: int,
    host: str,
    *,
    state: str = OWNED,
    reason: str = "initial",
    sequence: int = 1,
) -> OwnedPartition:
    return OwnedPartition(
        partition=partition,
        host=host,
        host_epoch=1,
        state=state,
        assigned_at=NOW,
        reason=reason,
        sequence=sequence,
        issued_at=NOW,
        digest=f"digest-{partition}-{sequence}",
    )


class _FakePartitionTracker:
    """Minimal deterministic stand-in for HostPartitionTracker supporting C01 state transitions."""

    def __init__(
        self,
        team: str,
        runtime: str,
        *,
        usable: set[int],
        records: Optional[dict[int, OwnedPartition]] = None,
        partition_count: int = 8,
    ) -> None:
        self.team = team
        self.runtime = runtime
        self._usable = set(usable)
        self._records: dict[int, OwnedPartition] = dict(records or {})
        for p in usable:
            self._records.setdefault(p, _owned_part(p, runtime))
        self.partition_count_snapshot = partition_count

    @property
    def usable_partitions(self) -> frozenset[int]:
        return frozenset(self._usable)

    def partition_record(self, partition: int) -> Optional[OwnedPartition]:
        return self._records.get(int(partition))

    def set_usable(self, partitions: set[int]) -> None:
        self._usable = set(partitions)

    def set_record(self, partition: int, record: Optional[OwnedPartition]) -> None:
        if record is None:
            self._records.pop(partition, None)
        else:
            self._records[partition] = record

    def draw_agent_id(
        self,
        *,
        prefix: str = "agent",
        exclude_ids: set[str] | tuple[str, ...] = (),
        **_kwargs: Any,
    ) -> str:
        return draw_agent_id(
            self.team,
            self._usable,
            self.partition_count_snapshot,
            prefix=prefix,
            exclude_ids=exclude_ids,
        )


class _FakeHost:
    def __init__(
        self,
        team: str,
        runtime: str,
        tracker: _FakePartitionTracker,
        *,
        partition_wait_seconds: float = 0.2,
    ) -> None:
        self.team = team
        self.profile = SimpleNamespace(runtime=runtime)
        self.partitions = tracker
        self.partition_wait_seconds = partition_wait_seconds
        self.logger = logging.getLogger("test.stable_agent_ids")

    def draw_agent_id(self, *, prefix: str = "agent") -> str:
        return self.partitions.draw_agent_id(prefix=prefix)


def _make_agent(
    store: RuntimeStateStore,
    *,
    team_id: str = TEAM,
    agent_type: str = "TeamLead",
    is_team_lead: bool = True,
    initial_id: str = "agent_init_0001",
    explicit_id: bool = False,
    worker_launch: Any = None,
) -> Any:
    from custom_agents.agent_runtime_state import AgentStoreRegistry

    fields_set = {"id"} if explicit_id else set()
    tm = SimpleNamespace(runtime_state_store=store)
    return SimpleNamespace(
        id=initial_id,
        team_id=team_id,
        named_agent_type=agent_type,
        is_team_lead=is_team_lead,
        model_fields_set=fields_set,
        should_exit=asyncio.Event(),
        started_at=datetime.now(timezone.utc),
        stores=AgentStoreRegistry(),
        protocol1=AgentProtocol1Collaborators(worker_launch=worker_launch),
        _recovered_previous_agent_ids=(),
        task_manager=tm,
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )


def _storage_settings(tmp_path: Path, name: str = "stable_ids.db") -> StorageSettings:
    return StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / name)),
    )


def _save_snapshot(
    store: RuntimeStateStore,
    *,
    owner_agent_id: str,
    agent_type: str,
    task_id: str,
    team_id: str = TEAM,
) -> None:
    now_iso = NOW.isoformat()
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Work in progress",
        task_state=[(ProgressState.IN_PROGRESS, now_iso)],
    )
    snap = RuntimeSnapshotV3(
        schema_version=3,
        tasks=[
            TaskSnapshotRecord(
                task_id=task_id,
                task=task,
                header=MessageHeader(from_agent_id="gateway", to_agent_id=owner_agent_id),
                meta=MessageMeta(msg_type=MessageMetaType.REQUEST),
                state=ProgressState.IN_PROGRESS,
                owner_person_id=None,
            )
        ],
    )
    store.save_task_runtime(
        owner_agent_id=owner_agent_id,
        owner_agent_name=f"{agent_type}-{owner_agent_id[-4:]}",
        team_id=team_id,
        owner_named_agent_type=agent_type,
        runtime_state_json=snap.model_dump_json(),
        expect_existing=False,
    )


def test_stable_agent_id_persists_across_restarts_for_lead_and_configured_workers(tmp_path: Path) -> None:
    """A1: First run assigns one partition-valid ID; restarts reuse exact same ID; siblings stay distinct."""

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path))

    lead_tracker = _FakePartitionTracker(TEAM, LEAD_HOST_RUNTIME, usable={0, 1, 2, 3})
    lead_host = _FakeHost(TEAM, LEAD_HOST_RUNTIME, lead_tracker)

    # First start: no persisted ID yet -> one-time assignment inside owned partition.
    lead_1 = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_random_1")
    res_1 = asyncio.run(resolve_stable_agent_id(lead_1, lead_host))
    assert res_1 is not None
    assert res_1.action == "assigned"
    assert res_1.role == ROLE_LEAD
    assert agent_partition(TEAM, res_1.agent_id, 8) in lead_tracker.usable_partitions

    # Second start (restart): exact same persisted ID is reused.
    lead_2 = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_random_2")
    res_2 = asyncio.run(resolve_stable_agent_id(lead_2, lead_host))
    assert res_2 is not None
    assert res_2.action == "reused"
    assert res_2.agent_id == res_1.agent_id

    # Two configured sibling workers of the same type get distinct stable IDs and keep them on restart.
    w1_runtime = agent_host_runtime("Researcher#1")
    w2_runtime = agent_host_runtime("Researcher#2")
    w1_host = _FakeHost(TEAM, w1_runtime, _FakePartitionTracker(TEAM, w1_runtime, usable={4, 5}))
    w2_host = _FakeHost(TEAM, w2_runtime, _FakePartitionTracker(TEAM, w2_runtime, usable={6, 7}))

    worker1_a = _make_agent(store, agent_type="Researcher", is_team_lead=False, initial_id="agent_w1a")
    worker2_a = _make_agent(store, agent_type="Researcher", is_team_lead=False, initial_id="agent_w2a")
    r_w1a = asyncio.run(resolve_stable_agent_id(worker1_a, w1_host))
    r_w2a = asyncio.run(resolve_stable_agent_id(worker2_a, w2_host))
    assert r_w1a is not None and r_w2a is not None
    assert r_w1a.role == ROLE_WORKER and r_w2a.role == ROLE_WORKER
    assert r_w1a.agent_id != r_w2a.agent_id
    assert agent_partition(TEAM, r_w1a.agent_id, 8) in {4, 5}
    assert agent_partition(TEAM, r_w2a.agent_id, 8) in {6, 7}

    # Restart both workers -> each keeps its own exact persisted ID.
    worker1_b = _make_agent(store, agent_type="Researcher", is_team_lead=False, initial_id="agent_w1b")
    worker2_b = _make_agent(store, agent_type="Researcher", is_team_lead=False, initial_id="agent_w2b")
    r_w1b = asyncio.run(resolve_stable_agent_id(worker1_b, w1_host))
    r_w2b = asyncio.run(resolve_stable_agent_id(worker2_b, w2_host))
    assert r_w1b is not None and r_w1b.agent_id == r_w1a.agent_id and r_w1b.action == "reused"
    assert r_w2b is not None and r_w2b.agent_id == r_w2a.agent_id and r_w2b.action == "reused"

    # Synchronous lookup matches persisted ID.
    assert (
        lookup_persisted_stable_agent_id(
            store=store,
            team_id=TEAM,
            host_runtime=LEAD_HOST_RUNTIME,
            named_agent_type="TeamLead",
            is_team_lead=True,
            usable_partitions={0, 1, 2, 3},
            partition_count=8,
        )
        == res_1.agent_id
    )

    # Explicit operator-pinned IDs and ephemeral worker launches bypass configured-slot persistence.
    pinned = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="lead_pinned", explicit_id=True)
    ephemeral = _make_agent(store, agent_type="Researcher", is_team_lead=False, worker_launch=object())
    assert stable_identity_slot(pinned, host_runtime=LEAD_HOST_RUNTIME) is None
    assert stable_identity_slot(ephemeral, host_runtime=w1_runtime) is None


def test_one_time_upgrade_seeds_valid_prior_id_or_assigns_once(tmp_path: Path) -> None:
    """A1 + C10: Existing instance with valid prior ID in an owned partition seeds it once and reuses it."""

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path))
    tracker = _FakePartitionTracker(TEAM, LEAD_HOST_RUNTIME, usable={0, 1, 2, 3})
    host = _FakeHost(TEAM, LEAD_HOST_RUNTIME, tracker)

    prior_id = draw_agent_id(TEAM, {0, 1, 2, 3}, 8, prefix="lead")
    _save_snapshot(store, owner_agent_id=prior_id, agent_type="TeamLead", task_id="task_legacy_1")

    lead_upgrade = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_fresh")
    res = asyncio.run(resolve_stable_agent_id(lead_upgrade, host))
    assert res is not None
    assert res.agent_id == prior_id
    assert res.action == "assigned"

    # Subsequent restart reuses the exact seeded ID.
    lead_next = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_other")
    res_next = asyncio.run(resolve_stable_agent_id(lead_next, host))
    assert res_next is not None
    assert res_next.agent_id == prior_id
    assert res_next.action == "reused"


def test_delayed_partition_usability_keeps_stable_id(tmp_path: Path) -> None:
    """C01: Partition owned by this host (not yet usable) or unowned/released waits and keeps the ID."""

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path))
    tracker = _FakePartitionTracker(TEAM, LEAD_HOST_RUNTIME, usable={2, 3})
    host = _FakeHost(TEAM, LEAD_HOST_RUNTIME, tracker, partition_wait_seconds=0.5)

    # First run persists an ID in partition 2.
    persisted_id = draw_agent_id(TEAM, {2}, 8, prefix="lead")
    store.claim_or_get_stable_agent_identity(
        team_id=TEAM,
        identity_slot=lead_identity_slot(LEAD_HOST_RUNTIME),
        host_runtime=LEAD_HOST_RUNTIME,
        named_agent_type="TeamLead",
        role=ROLE_LEAD,
        candidate_agent_id=persisted_id,
    )

    # Simulate restart where partition 3 is usable right away, while partition 2 is owned by us
    # but awaiting NATS credential renewal (becomes usable after 60ms).
    tracker.set_usable({3})
    tracker.set_record(2, _owned_part(2, LEAD_HOST_RUNTIME, state=OWNED, sequence=2))

    async def _run() -> Any:
        async def _grant_later() -> None:
            await asyncio.sleep(0.06)
            tracker.set_usable({2, 3})

        grant_task = asyncio.create_task(_grant_later())
        try:
            lead = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_tmp")
            return await resolve_stable_agent_id(lead, host, wait_timeout=0.5, poll_interval=0.01)
        finally:
            await grant_task

    res = asyncio.run(_run())
    assert res is not None
    assert res.agent_id == persisted_id
    assert res.action == "reused"

    # Also verify that if partition 2 stays released/unowned past the bounded wait (never owned by another host),
    # the host STILL keeps the persisted ID so sessions.open retries rather than minting a new ID.
    tracker.set_usable({3})
    tracker.set_record(2, _owned_part(2, LEAD_HOST_RUNTIME, state=RELEASED, reason="rebalanced", sequence=3))
    lead_pending = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_tmp2")
    res_pending = asyncio.run(
        resolve_stable_agent_id(lead_pending, host, wait_timeout=0.04, poll_interval=0.01)
    )
    assert res_pending is not None
    assert res_pending.agent_id == persisted_id
    assert res_pending.action == "kept_pending_partition"


def test_partition_owned_by_another_live_host_reassigns_retires_and_tracks_old_id(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C01: When another live host owns the persisted partition, atomically retire old ID, draw new ID, and record previous ID."""

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path))
    persisted_id = draw_agent_id(TEAM, {1}, 8, prefix="lead")
    slot = lead_identity_slot(LEAD_HOST_RUNTIME)
    store.claim_or_get_stable_agent_identity(
        team_id=TEAM,
        identity_slot=slot,
        host_runtime=LEAD_HOST_RUNTIME,
        named_agent_type="TeamLead",
        role=ROLE_LEAD,
        candidate_agent_id=persisted_id,
    )
    _save_snapshot(store, owner_agent_id=persisted_id, agent_type="TeamLead", task_id="task_moved_part")

    # Partition 1 is now owned by another live host; this host owns partition 4.
    tracker = _FakePartitionTracker(TEAM, LEAD_HOST_RUNTIME, usable={4})
    tracker.set_record(1, _owned_part(1, "worker-host-2", state=OWNED, reason="rebalanced", sequence=5))
    host = _FakeHost(TEAM, LEAD_HOST_RUNTIME, tracker)
    lead_agent = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_boot")

    with caplog.at_level(logging.WARNING):
        res = asyncio.run(resolve_stable_agent_id(lead_agent, host, wait_timeout=0.05))

    assert res is not None
    assert res.action == "reassigned"
    assert res.previous_agent_id == persisted_id
    assert res.agent_id != persisted_id
    assert agent_partition(TEAM, res.agent_id, 8) == 4
    assert persisted_id in lead_agent._recovered_previous_agent_ids
    assert "event=stable_agent_id_reassigned" in caplog.text

    old_row = store.get_stable_agent_identity_by_agent_id(team_id=TEAM, agent_id=persisted_id)
    new_row = store.get_stable_agent_identity(team_id=TEAM, identity_slot=slot)
    assert old_row is not None and old_row.status == STABLE_IDENTITY_RETIRED and old_row.retired_at is not None
    assert new_row is not None and new_row.status == STABLE_IDENTITY_ACTIVE and new_row.agent_id == res.agent_id


def test_restore_saved_tasks_restores_own_work_first_without_adopting_gone_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C08 Option (a): Restarted worker restores its own snapshot first and leaves gone sibling's work untouched."""

    calls: list[str] = []

    class _OpsRuntime:
        async def run(self, fn: Any, *args: Any) -> Any:
            return fn(*args)

    def _restore_own() -> dict[str, Any]:
        calls.append("restore_own")
        return {"task_count": 1, "top_level_task_ids": ["task_own"], "source_owner_agent_ids": ["worker_stable_1"]}

    async def _unexpected_takeover(*_args: Any, **_kwargs: Any) -> Any:
        calls.append("takeover")
        raise AssertionError("Gone sibling takeover must not run when own saved work was restored.")

    monkeypatch.setattr("custom_agents.runtime_recovery._take_over_saved_tasks", _unexpected_takeover)
    agent = SimpleNamespace(
        id="worker_stable_1",
        team_id=TEAM,
        named_agent_type="Researcher",
        logger=logging.getLogger("test.restore"),
        task_manager=SimpleNamespace(operations_runtime=_OpsRuntime(), runtime_snapshot_coordinator=SimpleNamespace(restore_runtime_state=_restore_own)),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    restored = asyncio.run(_restore_saved_tasks(agent, same_role_takeover_enabled=True))
    assert restored is not None
    assert restored["top_level_task_ids"] == ["task_own"]
    assert calls == ["restore_own"]

    # When an agent has NO own saved work (e.g. replacement worker or reassignment), takeover runs.
    takeover_called = False

    async def _takeover(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal takeover_called
        takeover_called = True
        return {"task_count": 1, "top_level_task_ids": ["task_sibling"]}

    monkeypatch.setattr("custom_agents.runtime_recovery._take_over_saved_tasks", _takeover)
    monkeypatch.setattr(agent.task_manager.runtime_snapshot_coordinator, "restore_runtime_state", lambda: None)
    restored_sibling = asyncio.run(_restore_saved_tasks(agent, same_role_takeover_enabled=True))
    assert takeover_called is True
    assert restored_sibling is not None and restored_sibling["top_level_task_ids"] == ["task_sibling"]


def test_orphaned_work_takeover_defers_active_stable_agent_and_takes_over_retired(
    lead: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A1 + C10: Active restarting configured worker is deferred; retired worker slot is taken over immediately."""

    use_signed_contexts(monkeypatch)
    lead.is_team_lead = True
    lead.schedule_maintenance = {}
    store = lead.task_manager.runtime_state_store
    w_runtime = agent_host_runtime("Worker")
    slot = worker_identity_slot(w_runtime, "Worker")
    stable_worker_id = "worker_stable_res_1"

    save_now = datetime.now(timezone.utc)
    store.claim_or_get_stable_agent_identity(
        team_id=lead.team_id,
        identity_slot=slot,
        host_runtime=w_runtime,
        named_agent_type="Worker",
        role=ROLE_WORKER,
        candidate_agent_id=stable_worker_id,
        now=save_now.isoformat(),
    )
    # Save unfinished work owned by the active configured stable worker (freshly updated, within grace).
    held_work(lead, owner=stable_worker_id, signed=True, task_id="task_in_restart")

    with caplog.at_level(logging.INFO):
        started = asyncio.run(take_over_orphaned_work(lead, now=save_now + timedelta(seconds=30), clock=1.0))
    assert started == 0
    assert "event=orphaned_work_takeover_deferred_stable_agent" in caplog.text

    # Retiring the removed configured slot immediately makes it eligible for orphaned_work_takeover.
    retired = retire_removed_configured_slots(
        lead,
        active_slots=[],
        now=(save_now + timedelta(seconds=35)).isoformat(),
    )
    assert len(retired) == 1
    assert retired[0].agent_id == stable_worker_id
    assert retired[0].status == STABLE_IDENTITY_RETIRED

    started_after_retire = asyncio.run(
        take_over_orphaned_work(lead, now=save_now + timedelta(seconds=40), clock=100.0)
    )
    assert started_after_retire == 1


def test_b7_restarted_worker_with_stable_id_claims_own_retry_while_sibling_cannot(tmp_path: Path) -> None:
    """A1 + B7: Restarted configured worker keeps stable agent_id and claims its own provider-overload retry; sibling cannot."""

    settings = _storage_settings(tmp_path, "b7_retry.db")
    runtime_store = RuntimeStateStore(storage_settings=settings)
    schedule_store = ScheduleStore(
        db_path=str(tmp_path / "b7_retry.db"),
        storage_settings=settings,
    )

    w1_runtime = agent_host_runtime("Researcher#1")
    w2_runtime = agent_host_runtime("Researcher#2")
    w1_host = _FakeHost(TEAM, w1_runtime, _FakePartitionTracker(TEAM, w1_runtime, usable={0, 1}))
    w2_host = _FakeHost(TEAM, w2_runtime, _FakePartitionTracker(TEAM, w2_runtime, usable={2, 3}))

    worker1 = _make_agent(runtime_store, agent_type="Researcher", is_team_lead=False, initial_id="w1_init")
    worker2 = _make_agent(runtime_store, agent_type="Researcher", is_team_lead=False, initial_id="w2_init")
    res1 = asyncio.run(resolve_stable_agent_id(worker1, w1_host))
    res2 = asyncio.run(resolve_stable_agent_id(worker2, w2_host))
    assert res1 is not None and res2 is not None
    worker1.id = res1.agent_id
    worker2.id = res2.agent_id
    assert worker1.id != worker2.id

    # Worker 1 schedules a task_local provider-overload retry bound to claim_agent_id=worker1.id.
    scope = schedule_claim_scope_for_agent(worker1, task_local=True)
    assert scope["claim_agent_id"] == worker1.id
    due_at = datetime.now(timezone.utc) - timedelta(seconds=5)
    retry_msg = ScheduledMessage(
        schedule_id="retry_overload_task_1",
        payload=Task(
            task_id="task_retry_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Retry after provider overload",
        ),
        payload_header=MessageHeader(from_agent_id=worker1.id, to_agent_id=worker1.id),
        payload_meta=MessageMeta(msg_type=MessageMetaType.REQUEST),
        repeat_count=1,
        next_fire_at=due_at.isoformat(),
        management_class=ScheduleManagementClass.SYSTEM,
        claim_team_id=scope["claim_team_id"],
        claim_named_agent_type=scope["claim_named_agent_type"],
        claim_agent_id=scope["claim_agent_id"],
    )
    schedule_store.add(
        retry_msg,
        claim_team_id=scope["claim_team_id"],
        claim_named_agent_type=scope["claim_named_agent_type"],
        claim_agent_id=scope["claim_agent_id"],
    )

    # Sibling worker 2 (same named_agent_type, different stable agent_id) MUST NOT claim worker 1's retry.
    sibling_claim = schedule_store.claim_next_due(
        claimer_agent_id=worker2.id,
        claimer_named_agent_type="Researcher",
        claimer_team_id=TEAM,
    )
    assert sibling_claim is None

    # Worker 1 restarts on its host -> keeps the exact same stable agent_id -> claims its own retry!
    worker1_restarted = _make_agent(
        runtime_store,
        agent_type="Researcher",
        is_team_lead=False,
        initial_id="w1_restarted_tmp",
    )
    res1_restarted = asyncio.run(resolve_stable_agent_id(worker1_restarted, w1_host))
    assert res1_restarted is not None
    assert res1_restarted.agent_id == worker1.id
    worker1_restarted.id = res1_restarted.agent_id

    restarted_claim = schedule_store.claim_next_due(
        claimer_agent_id=worker1_restarted.id,
        claimer_named_agent_type="Researcher",
        claimer_team_id=TEAM,
    )
    assert restarted_claim is not None
    assert restarted_claim["schedule_id"] == "retry_overload_task_1"
    assert restarted_claim["claim_agent_id"] == worker1.id


def test_restart_with_same_stable_agent_id_mints_fresh_session_id(tmp_path: Path) -> None:
    """A1: Reopening sessions.open across restarts keeps agent_id identical and mints a fresh session_id."""

    from tests.test_team_services_sessions import _open, _Records, _service

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path, "sessions.db"))
    tracker = _FakePartitionTracker(TEAM, "lead-host", usable={0, 1, 2, 3})
    host = _FakeHost(TEAM, "lead-host", tracker)

    worker_run1 = _make_agent(store, agent_type="researcher", is_team_lead=False, initial_id="w_run1")
    r1 = asyncio.run(resolve_stable_agent_id(worker_run1, host))
    assert r1 is not None

    records = _Records([], default_owner="lead-host")
    sessions = _service(records)
    open1 = asyncio.run(sessions.open(_open(r1.agent_id, "researcher", team=TEAM)))
    assert open1["outcome"] == "ok"
    session1 = open1["session"]["body"]["session"]

    # Restart worker -> keeps exact same agent_id, receives fresh session_id.
    worker_run2 = _make_agent(store, agent_type="researcher", is_team_lead=False, initial_id="w_run2")
    r2 = asyncio.run(resolve_stable_agent_id(worker_run2, host))
    assert r2 is not None
    assert r2.agent_id == r1.agent_id

    open2 = asyncio.run(sessions.open(_open(r2.agent_id, "researcher", team=TEAM)))
    assert open2["outcome"] == "ok"
    session2 = open2["session"]["body"]["session"]
    assert session2 != session1
    assert open2["session"]["body"]["agent"] == r1.agent_id


def test_c12_assign_partition_agent_id_keeps_persisted_id_when_usable_partitions_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C12: assign_partition_agent_id adopts persisted ID even when wait_for_usable_partition returns empty."""

    from custom_agents.agent_host import AgentProcessHost, assign_partition_agent_id
    from custom_transport.protocol1.host_runtime import HostProfile
    from ua_kernel.instance_layout import InstanceLayout

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path, "c12.db"))
    persisted_id = "lead_persisted_c12"
    slot = lead_identity_slot(LEAD_HOST_RUNTIME)
    store.claim_or_get_stable_agent_identity(
        team_id=TEAM,
        identity_slot=slot,
        host_runtime=LEAD_HOST_RUNTIME,
        named_agent_type="TeamLead",
        role=ROLE_LEAD,
        candidate_agent_id=persisted_id,
    )

    host = AgentProcessHost(
        InstanceLayout(tmp_path / "inst"),
        HostProfile(LEAD_HOST_RUNTIME, (TEAM,), ("lead_host",), agent_types=("TeamLead",), session_limit=4),
        TEAM,
    )
    host.ensure_started = lambda *_args, **_kwargs: None  # type: ignore[method-assign]

    async def _empty_usable(*_args: Any, **_kwargs: Any) -> frozenset[int]:
        return frozenset()

    host.wait_for_usable_partition = _empty_usable  # type: ignore[method-assign]
    monkeypatch.setattr("custom_agents.agent_host.process_host", lambda: host)

    adopted: list[str] = []
    lead_agent = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_random_boot")

    def _adopt(new_id: str) -> None:
        adopted.append(new_id)
        lead_agent.id = new_id

    lead_agent.adopt_agent_id = _adopt
    fake_adapter = SimpleNamespace(nats_connection=None)
    asyncio.run(assign_partition_agent_id(lead_agent, fake_adapter))

    assert adopted == [persisted_id]
    assert lead_agent.id == persisted_id

    # If resolution raises when a persisted row exists, assign_partition_agent_id must NOT fall back to a random ID.
    host.partitions = _FakePartitionTracker(TEAM, LEAD_HOST_RUNTIME, usable={0})  # type: ignore[assignment]

    async def _non_empty_usable(*_args: Any, **_kwargs: Any) -> frozenset[int]:
        return frozenset({0})

    host.wait_for_usable_partition = _non_empty_usable  # type: ignore[method-assign]

    async def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("transient store error")

    monkeypatch.setattr("custom_agents.stable_agent_identity.resolve_stable_agent_id", _boom)
    lead_err = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_random_err")
    with pytest.raises(RuntimeError, match="transient store error"):
        asyncio.run(assign_partition_agent_id(lead_err, fake_adapter))


def test_c13_idle_sibling_startup_takeover_defers_to_restarting_stable_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C13: Idle sibling running startup recovery does not steal a restarting configured worker's saved tasks or deferred messages."""

    from custom_agents.agent_state_store import AgentStateStore
    from custom_agents.runtime_recovery import _take_over_deferred_messages
    from custom_messages.contracts.control_v1 import AgentStatus

    settings = _storage_settings(tmp_path, "c13.db")
    store = RuntimeStateStore(storage_settings=settings)
    state_store = AgentStateStore(storage_settings=settings)

    w1_runtime = agent_host_runtime("Researcher#1")
    w2_runtime = agent_host_runtime("Researcher#2")
    w1_id = "worker_res_stable_1"
    w2_id = "worker_res_stable_2"
    now_utc = datetime.now(timezone.utc)
    store.claim_or_get_stable_agent_identity(
        team_id=TEAM,
        identity_slot=worker_identity_slot(w1_runtime, "Researcher"),
        host_runtime=w1_runtime,
        named_agent_type="Researcher",
        role=ROLE_WORKER,
        candidate_agent_id=w1_id,
        now=now_utc.isoformat(),
    )
    store.claim_or_get_stable_agent_identity(
        team_id=TEAM,
        identity_slot=worker_identity_slot(w2_runtime, "Researcher"),
        host_runtime=w2_runtime,
        named_agent_type="Researcher",
        role=ROLE_WORKER,
        candidate_agent_id=w2_id,
        now=now_utc.isoformat(),
    )
    # Worker 2 holds an active saved task and a recent heartbeat, but its old process is gone.
    _save_snapshot(store, owner_agent_id=w2_id, agent_type="Researcher", task_id="task_w2_inflight")
    state_store.upsert(
        AgentStatus(
            self_id=w2_id,
            team_id=TEAM,
            name="Researcher-ble2",
            named_agent_type="Researcher",
            agent_role="worker",
            is_paused=False,
            status_type=MessageMetaType.RESPONSE,
            last_seen_at=now_utc.isoformat(),
            process_identity="host:oldrun:999999:1",
        )
    )
    # Force owner_liveness to report w2_id as gone (simulating PROCESS_GONE across a restart).
    monkeypatch.setattr(
        "custom_agents.runtime_recovery.gone_owner_ids",
        lambda _agent, owner_ids, **_kwargs: asyncio.sleep(0, result=[o for o in owner_ids if o != w1_id]),
    )

    class _OpsRuntime:
        async def run(self, fn: Any, *args: Any) -> Any:
            return fn(*args)

    adopted_owners: list[list[str]] = []
    deferred_filtered: list[list[str]] = []

    class _FakeDeferredInbox:
        async def restore_role(self, *, stale_owner_filter: Any) -> bool:
            eligible = await stale_owner_filter([w2_id])
            deferred_filtered.append(list(eligible))
            return bool(eligible)

    sibling_w1 = SimpleNamespace(
        id=w1_id,
        team_id=TEAM,
        named_agent_type="Researcher",
        schedule_maintenance={},
        _recovered_previous_agent_ids=(),
        logger=logging.getLogger("test.c13"),
        started_at=now_utc,
        should_exit=asyncio.Event(),
        deferred_inbox=_FakeDeferredInbox(),
        task_manager=SimpleNamespace(operations_runtime=_OpsRuntime(), runtime_state_store=store, storage_settings=settings, runtime_snapshot_coordinator=SimpleNamespace(restore_runtime_state=lambda: None, restore_runtime_state_for_owner_ids=lambda ids: adopted_owners.append(list(ids)) or {"task_count": 1})),
        stores=AgentStoreRegistry(agent_state_store=state_store),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    with caplog.at_level(logging.INFO):
        restored_by_sibling = asyncio.run(_restore_saved_tasks(sibling_w1, same_role_takeover_enabled=True))
        deferred_by_sibling = asyncio.run(_take_over_deferred_messages(sibling_w1))

    assert restored_by_sibling is None
    assert adopted_owners == []
    assert deferred_by_sibling is False
    assert deferred_filtered == [[]]
    assert "event=startup_takeover_deferred_stable_agent" in caplog.text
    assert "event=deferred_takeover_deferred_stable_agent" in caplog.text

    # Worker 2 now restarts with its stable ID and restores its own saved task intact.
    own_rows = store.load_task_runtime_by_owner(w2_id)
    assert len(own_rows) == 1
    assert own_rows[0].owner_agent_id == w2_id


def test_c14_pending_partition_that_later_moves_to_another_host_reassigns_without_refusal_loop(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C14: Released partition that waits past log_interval and later becomes owned elsewhere reassigns cleanly."""

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path, "c14.db"))
    persisted_id = draw_agent_id(TEAM, {1}, 8, prefix="lead")
    slot = lead_identity_slot(LEAD_HOST_RUNTIME)
    store.claim_or_get_stable_agent_identity(
        team_id=TEAM,
        identity_slot=slot,
        host_runtime=LEAD_HOST_RUNTIME,
        named_agent_type="TeamLead",
        role=ROLE_LEAD,
        candidate_agent_id=persisted_id,
    )

    # Start with partition 1 RELEASED and partition 4 usable on this host.
    tracker = _FakePartitionTracker(TEAM, LEAD_HOST_RUNTIME, usable={4})
    tracker.set_record(1, _owned_part(1, LEAD_HOST_RUNTIME, state=RELEASED, reason="host_lost", sequence=2))
    host = _FakeHost(TEAM, LEAD_HOST_RUNTIME, tracker, partition_wait_seconds=0.05)
    lead_agent = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_boot_c14")

    async def _run() -> Any:
        async def _rebalance_later() -> None:
            # Wait longer than log_interval (0.05s) while partition 1 is still RELEASED,
            # then assign partition 1 to another live host.
            await asyncio.sleep(0.12)
            tracker.set_record(1, _owned_part(1, "worker-host-2", state=OWNED, reason="rebalanced", sequence=3))

        rebalance_task = asyncio.create_task(_rebalance_later())
        try:
            return await resolve_stable_agent_id(
                lead_agent,
                host,
                wait_timeout=None,
                log_interval=0.05,
                poll_interval=0.01,
            )
        finally:
            await rebalance_task

    with caplog.at_level(logging.INFO):
        res = asyncio.run(_run())

    assert res is not None
    assert res.action == "reassigned"
    assert res.previous_agent_id == persisted_id
    assert res.agent_id != persisted_id
    assert agent_partition(TEAM, res.agent_id, 8) == 4
    assert persisted_id in lead_agent._recovered_previous_agent_ids
    old_row = store.get_stable_agent_identity_by_agent_id(team_id=TEAM, agent_id=persisted_id)
    assert old_row is not None and old_row.status == STABLE_IDENTITY_RETIRED


def test_c15_configured_startup_worker_slots_matches_launcher_including_replace_mode_required_agent(
    tmp_path: Path,
) -> None:
    """C15: configured_startup_worker_slots uses the launcher's single source of truth, keeping MemReview in replace mode."""

    import yaml

    from custom_agents.stable_agent_identity import configured_startup_worker_slots
    from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
    from docker.launch_headless import build_startup_agent_commands
    from runtime_settings.instance_config import (
        GatewayInstanceConfig,
        startup_agent_type,
    )

    inst_root = tmp_path / "inst_c15"
    inst_root.mkdir(parents=True, exist_ok=True)
    config_path = inst_root / "instance_config.yaml"
    cfg = GatewayInstanceConfig(instance_name="test-c15", instance_root=str(inst_root))
    cfg.save(config_path)
    loaded_cfg = GatewayInstanceConfig.load_for_process(config_path)

    # Write TEAM_AGENTS.yaml with mode='replace' and NO MemReview entry.
    comp_path = loaded_cfg.layout.team_composition_path
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    comp_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 4,
                "startup_agents": {
                    "mode": "replace",
                    "agents": [
                        {"named_agent_type": "Researcher", "count": 2, "enabled": True},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    launcher_commands = build_startup_agent_commands(loaded_cfg)
    expected_slots = frozenset(
        worker_identity_slot(agent_host_runtime(label), startup_agent_type(label))
        for label, _cmd in launcher_commands
    )

    fake_agent = SimpleNamespace(instance_config_path=str(config_path))
    actual_slots = configured_startup_worker_slots(fake_agent)
    assert actual_slots == expected_slots
    mem_review_slot = worker_identity_slot(agent_host_runtime(MEM_REVIEW_AGENT_TYPE), MEM_REVIEW_AGENT_TYPE)
    assert mem_review_slot in expected_slots
    assert mem_review_slot in (actual_slots or frozenset())


def test_c16_overnight_restart_defers_startup_takeover_and_allows_post_grace_orphan_takeover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C16: Even when owner snapshot & heartbeat are hours old (overnight stop), startup takeover defers."""

    from custom_agents.agent_state_store import AgentStateStore
    from custom_agents.orphaned_work_takeover import is_restarting_active_stable_agent
    from custom_agents.runtime_recovery import (
        _restore_saved_tasks,
        _take_over_deferred_messages,
    )
    from custom_messages.contracts.control_v1 import AgentStatus

    settings = _storage_settings(tmp_path, "c16.db")
    store = RuntimeStateStore(storage_settings=settings)
    state_store = AgentStateStore(storage_settings=settings)
    owner_id = "res_overnight_owner"
    sibling_id = "res_overnight_sib"
    boot_now = datetime.now(timezone.utc)
    hours_ago = boot_now - timedelta(hours=8)

    for slot_host, aid in (("agent-researcher-2", owner_id), ("agent-researcher-1", sibling_id)):
        store.claim_or_get_stable_agent_identity(
            team_id=TEAM,
            identity_slot=worker_identity_slot(slot_host, "Researcher"),
            host_runtime=slot_host,
            named_agent_type="Researcher",
            role=ROLE_WORKER,
            candidate_agent_id=aid,
        )

    # Hours-old snapshot + dead prior process status (8 hours > 600s owner_gone_after).
    import sqlite3

    _save_snapshot(store, owner_agent_id=owner_id, agent_type="Researcher", task_id="task-overnight")
    with sqlite3.connect(settings.sqlite_path) as conn:
        conn.execute(
            "UPDATE active_task_runtime SET updated_at = ? WHERE owner_agent_id = ?",
            (hours_ago.isoformat(), owner_id),
        )
        conn.commit()
    state_store.upsert(
        AgentStatus(
            self_id=owner_id,
            team_id=TEAM,
            name="Researcher",
            named_agent_type="Researcher",
            agent_role="worker",
            is_paused=False,
            status_type=MessageMetaType.RESPONSE,
            last_seen_at=hours_ago.isoformat(),
            process_identity="host:oldrun:999998:1",
        )
    )
    monkeypatch.setattr(
        "custom_agents.runtime_recovery.gone_owner_ids",
        lambda _agent, owner_ids, **_kwargs: asyncio.sleep(0, result=[o for o in owner_ids if o != sibling_id]),
    )

    class _OpsRuntime:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    adopted_owners: list[list[str]] = []
    deferred_filtered: list[list[str]] = []

    class _FakeDeferredInbox:
        async def restore_role(self, *, stale_owner_filter: Any) -> bool:
            eligible = await stale_owner_filter([owner_id])
            deferred_filtered.append(list(eligible))
            return bool(eligible)

    sibling = SimpleNamespace(
        id=sibling_id,
        name="Researcher",
        team_id=TEAM,
        named_agent_type="Researcher",
        is_team_lead=False,
        started_at=boot_now,
        schedule_maintenance={},
        _runtime_state_store=store,
        logger=logging.getLogger("test.c16.sibling"),
        _agent_liveness_owner_gone_after_seconds=600.0,
        _recovered_previous_agent_ids=(),
        deferred_inbox=_FakeDeferredInbox(),
        task_manager=SimpleNamespace(operations_runtime=_OpsRuntime(), runtime_state_store=store, storage_settings=settings, runtime_snapshot_coordinator=SimpleNamespace(restore_runtime_state=lambda: None, restore_runtime_state_for_owner_ids=lambda ids: adopted_owners.append(list(ids)) or {"task_count": 1})),
        stores=AgentStoreRegistry(agent_state_store=state_store),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    # Idle sibling reaches startup recovery first: must NOT steal the 8-hour-old active stable owner's task or deferred inbox.
    assert asyncio.run(_restore_saved_tasks(sibling, same_role_takeover_enabled=True)) is None
    assert adopted_owners == []
    assert asyncio.run(_take_over_deferred_messages(sibling)) is False
    assert deferred_filtered == [[]]

    # Shortly after boot (within 600s of sibling._started_at), orphaned_work_takeover also defers.
    assert is_restarting_active_stable_agent(
        sibling, owner_id, updated_at=hours_ago, now=boot_now + timedelta(seconds=30)
    ) is True

    # Once owner_gone_after elapses AFTER boot_now without the owner returning, orphan takeover is allowed.
    assert is_restarting_active_stable_agent(
        sibling, owner_id, updated_at=hours_ago, now=boot_now + timedelta(seconds=601)
    ) is False


def test_c17_assign_partition_agent_id_runs_lost_reassignment_when_usable_wait_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C17: assign_partition_agent_id runs C14 lost-partition reassignment even when usable wait returns empty."""

    from custom_agents.agent_host import AgentProcessHost, assign_partition_agent_id
    from custom_transport.protocol1.host_runtime import HostProfile
    from ua_kernel.instance_layout import InstanceLayout

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path, "c17.db"))
    persisted_id = draw_agent_id(TEAM, {1}, 8, prefix="leadc17")
    slot = lead_identity_slot(LEAD_HOST_RUNTIME)
    store.claim_or_get_stable_agent_identity(
        team_id=TEAM,
        identity_slot=slot,
        host_runtime=LEAD_HOST_RUNTIME,
        named_agent_type="TeamLead",
        role=ROLE_LEAD,
        candidate_agent_id=persisted_id,
    )

    # Persisted partition 1 starts released (so wait_for_usable_partition returns empty on a joined host).
    tracker = _FakePartitionTracker(TEAM, LEAD_HOST_RUNTIME, usable=set())
    tracker.set_record(1, _owned_part(1, LEAD_HOST_RUNTIME, state=RELEASED, reason="host_lost", sequence=2))
    host = AgentProcessHost(
        InstanceLayout(tmp_path / "inst_c17"),
        HostProfile(LEAD_HOST_RUNTIME, (TEAM,), ("lead_host",), agent_types=("TeamLead",), session_limit=4),
        TEAM,
    )
    host.ensure_started = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    host.partitions = tracker  # type: ignore[assignment]
    host.partition_wait_seconds = 0.05

    async def _empty_usable(*_args: Any, **_kwargs: Any) -> frozenset[int]:
        return frozenset()

    host.wait_for_usable_partition = _empty_usable  # type: ignore[method-assign]
    monkeypatch.setattr("custom_agents.agent_host.process_host", lambda: host)

    adopted: list[str] = []
    lead_agent = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_random_c17")

    def _adopt(new_id: str) -> None:
        adopted.append(new_id)
        lead_agent.id = new_id

    lead_agent.adopt_agent_id = _adopt
    fake_adapter = SimpleNamespace(nats_connection=None)

    async def _run() -> None:
        async def _rebalance() -> None:
            await asyncio.sleep(0.08)
            tracker.set_record(1, _owned_part(1, "other-live-host", state=OWNED, sequence=3))
            tracker.set_usable({4})

        task = asyncio.create_task(_rebalance())
        await assign_partition_agent_id(lead_agent, fake_adapter)
        await task

    asyncio.run(_run())

    assert len(adopted) == 1
    assert lead_agent.id != persisted_id
    assert lead_agent.id != "agent_random_c17"
    assert agent_partition(TEAM, lead_agent.id, 8) == 4
    old_row = store.get_stable_agent_identity_by_agent_id(team_id=TEAM, agent_id=persisted_id)
    assert old_row is not None and old_row.status == "retired"
    assert persisted_id in lead_agent._recovered_previous_agent_ids


def test_c24_assign_partition_agent_id_honors_should_exit_while_waiting_for_join(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C24: assign_partition_agent_id exits promptly without adopting an ID when agent.should_exit fires while waiting for host join."""

    import threading

    from custom_agents.agent_host import AgentProcessHost, assign_partition_agent_id
    from custom_transport.protocol1.host_runtime import HostProfile
    from ua_kernel.instance_layout import InstanceLayout

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path, "c24.db"))
    persisted_id = draw_agent_id(TEAM, {1}, 8, prefix="leadc24")
    slot = lead_identity_slot(LEAD_HOST_RUNTIME)
    store.claim_or_get_stable_agent_identity(
        team_id=TEAM,
        identity_slot=slot,
        host_runtime=LEAD_HOST_RUNTIME,
        named_agent_type="TeamLead",
        role=ROLE_LEAD,
        candidate_agent_id=persisted_id,
    )

    host = AgentProcessHost(
        InstanceLayout(tmp_path / "inst_c24"),
        HostProfile(LEAD_HOST_RUNTIME, (TEAM,), ("lead_host",), agent_types=("TeamLead",), session_limit=4),
        TEAM,
    )
    host.ensure_started = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    host.partitions = None

    async def _empty_usable(*_args: Any, **_kwargs: Any) -> frozenset[int]:
        return frozenset()

    host.wait_for_usable_partition = _empty_usable  # type: ignore[method-assign]
    monkeypatch.setattr("custom_agents.agent_host.process_host", lambda: host)

    # Start a real background loop for the host with joined_event, stop_event, drain_started_event all unset.
    bg_loop = asyncio.new_event_loop()
    loop_ready = threading.Event()

    def _run_bg_loop() -> None:
        asyncio.set_event_loop(bg_loop)
        host.loop = bg_loop
        host.joined_event = asyncio.Event()
        host.stop_event = asyncio.Event()
        host.drain_started_event = asyncio.Event()
        loop_ready.set()
        bg_loop.run_forever()

    thread = threading.Thread(target=_run_bg_loop, daemon=True)
    thread.start()
    assert loop_ready.wait(timeout=2.0)

    adopted: list[str] = []
    lead_agent = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_boot_c24")
    lead_agent.adopt_agent_id = lambda new_id: adopted.append(new_id)
    fake_adapter = SimpleNamespace(nats_connection=None)

    async def _run() -> None:
        lead_agent.should_exit = asyncio.Event()

        async def _trigger_exit() -> None:
            await asyncio.sleep(0.05)
            lead_agent.should_exit.set()

        trigger = asyncio.create_task(_trigger_exit())
        await asyncio.wait_for(assign_partition_agent_id(lead_agent, fake_adapter), timeout=1.0)
        await trigger

    try:
        asyncio.run(_run())
    finally:
        async def _cancel_all() -> None:
            current = asyncio.current_task()
            pending = [t for t in asyncio.all_tasks() if t is not current]
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        asyncio.run_coroutine_threadsafe(_cancel_all(), bg_loop).result(timeout=2.0)
        bg_loop.call_soon_threadsafe(bg_loop.stop)
        thread.join(timeout=2.0)
        bg_loop.close()

    assert adopted == []
    assert lead_agent.id == "agent_boot_c24"


def test_f1_replacement_worker_takes_over_dead_configured_worker_without_startup_grace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1: A freshly launched replacement worker (protocol1.worker_launch is not None) must NOT apply
    its own _started_at startup grace to a dead configured worker, and adopts its saved work."""

    import sqlite3

    from custom_agents.agent_instantiation_service import launch_id_for
    from custom_agents.orphaned_work_takeover import takeover_request_id
    from custom_agents.runtime_recovery import _take_over_saved_tasks
    from custom_agents.stable_agent_identity import is_restarting_active_stable_agent

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path, "f1_takeover.db"))
    w_runtime = agent_host_runtime("Researcher#1")
    slot = worker_identity_slot(w_runtime, "Researcher")
    dead_worker_id = "worker_dead_f1"
    owner_person = "person_f1_owner"
    old_time = datetime.now(timezone.utc) - timedelta(hours=8)

    store.claim_or_get_stable_agent_identity(
        team_id=TEAM,
        identity_slot=slot,
        host_runtime=w_runtime,
        named_agent_type="Researcher",
        role=ROLE_WORKER,
        candidate_agent_id=dead_worker_id,
        now=old_time.isoformat(),
    )
    _save_snapshot(
        store,
        owner_agent_id=dead_worker_id,
        team_id=TEAM,
        agent_type="Researcher",
        task_id="task_dead_f1",
    )
    with sqlite3.connect(str(tmp_path / "f1_takeover.db")) as conn:
        conn.execute(
            "UPDATE active_task_runtime SET updated_at = ? WHERE owner_agent_id = ?",
            (old_time.isoformat(), dead_worker_id),
        )
        conn.commit()

    adopted_owners: list[str] = []

    class _OpsRuntime:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    now = datetime.now(timezone.utc)
    takeover_launch_id = launch_id_for(TEAM, owner_person, takeover_request_id(dead_worker_id, 1))
    replacement = SimpleNamespace(
        id="rep_worker_f1",
        team_id=TEAM,
        named_agent_type="Researcher",
        protocol1=AgentProtocol1Collaborators(worker_launch=SimpleNamespace(
            launch_id=takeover_launch_id,
            source="delegation",
            owner_canonical_user_id=owner_person,
        )),
        started_at=now,
        logger=logging.getLogger("test.f1.replacement"),
        _recovered_previous_agent_ids=[],
        task_manager=SimpleNamespace(db_path=str(tmp_path / "f1_takeover.db"), storage_settings=_storage_settings(tmp_path, "f1_takeover.db"), runtime_state_store=store, operations_runtime=_OpsRuntime(), runtime_snapshot_coordinator=SimpleNamespace(restore_runtime_state_for_owner_ids=lambda oids: (
                adopted_owners.extend(oids) or {"task_count": len(oids), "top_level_task_ids": ["task_dead_f1"]}
            ))),
        stores=AgentStoreRegistry(agent_state_store=None),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    # Takeover replacement aimed at dead_worker_id MUST NOT apply own-start grace.
    assert (
        is_restarting_active_stable_agent(
            replacement, dead_worker_id, updated_at=old_time, now=now, startup_recovery=True
        )
        is False
    )

    # C31: Pool, schedule, and manual launched workers MUST still defer across long overnight
    # downtime (preserving C13/C16 so a pool worker cannot steal a restarting configured worker's work).
    for non_takeover_source in ("pool", "schedule", "manual"):
        launched_peer = SimpleNamespace(
            id=f"{non_takeover_source}_worker_c31",
            team_id=TEAM,
            named_agent_type="Researcher",
            protocol1=AgentProtocol1Collaborators(worker_launch=SimpleNamespace(
                launch_id=launch_id_for(TEAM, owner_person, f"{non_takeover_source}_req_1"),
                source=non_takeover_source,
                owner_canonical_user_id=owner_person,
            )),
            started_at=now,
            logger=logging.getLogger(f"test.c31.{non_takeover_source}"),
            task_manager=SimpleNamespace(db_path=str(tmp_path / "f1_takeover.db"), storage_settings=_storage_settings(tmp_path, "f1_takeover.db"), runtime_state_store=store, operations_runtime=_OpsRuntime(), runtime_snapshot_coordinator=SimpleNamespace(restore_runtime_state_for_owner_ids=lambda oids: (
                    adopted_owners.extend(oids) or {"task_count": len(oids)}
                ))),
            stores=AgentStoreRegistry(agent_state_store=None),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )
        assert (
            is_restarting_active_stable_agent(
                launched_peer, dead_worker_id, updated_at=old_time, now=now, startup_recovery=True
            )
            is True
        )

    # Configured startup worker without protocol1.worker_launch still preserves startup grace (C16).
    startup_peer = SimpleNamespace(
        id="peer_worker_f1",
        team_id=TEAM,
        named_agent_type="Researcher",
        protocol1=AgentProtocol1Collaborators(worker_launch=None),
        started_at=now,
        logger=logging.getLogger("test.f1.peer"),
        task_manager=SimpleNamespace(
            db_path=str(tmp_path / "f1_takeover.db"),
            storage_settings=_storage_settings(tmp_path, "f1_takeover.db"),
            runtime_state_store=store,
        ),
        stores=AgentStoreRegistry(agent_state_store=None),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    assert (
        is_restarting_active_stable_agent(
            startup_peer, dead_worker_id, updated_at=old_time, now=now, startup_recovery=True
        )
        is True
    )

    async def _gone(_agent: Any, owner_ids: list[str], **_kwargs: Any) -> list[str]:
        return list(owner_ids)

    async def _immediate(_agent: Any, _cands: Any, owner_ids: list[str]) -> list[str]:
        return list(owner_ids)

    monkeypatch.setattr("custom_agents.runtime_recovery.gone_owner_ids", _gone)
    monkeypatch.setattr(
        "custom_agents.runtime_recovery._queue_protocol1_pre_adoption_takeovers", _immediate
    )
    monkeypatch.setattr("custom_agents.runtime_recovery._recovery_now", lambda _a: now)

    # Pool worker running _take_over_saved_tasks adopts NOTHING (defers to active stable worker).
    pool_worker = SimpleNamespace(
        id="pool_worker_c31_exec",
        team_id=TEAM,
        named_agent_type="Researcher",
        protocol1=AgentProtocol1Collaborators(worker_launch=SimpleNamespace(
            launch_id=launch_id_for(TEAM, owner_person, "pool_work_1"),
            source="pool",
            owner_canonical_user_id=owner_person,
        )),
        started_at=now,
        logger=logging.getLogger("test.c31.pool_exec"),
        _recovered_previous_agent_ids=[],
        task_manager=SimpleNamespace(db_path=str(tmp_path / "f1_takeover.db"), storage_settings=_storage_settings(tmp_path, "f1_takeover.db"), runtime_state_store=store, operations_runtime=_OpsRuntime(), runtime_snapshot_coordinator=SimpleNamespace(restore_runtime_state_for_owner_ids=lambda oids: (
                adopted_owners.extend(oids) or {"task_count": len(oids)}
            ))),
        stores=AgentStoreRegistry(agent_state_store=None),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    assert asyncio.run(_take_over_saved_tasks(pool_worker)) is None
    assert adopted_owners == []

    # Takeover replacement launched specifically for dead_worker_id DOES adopt its work.
    restored = asyncio.run(_take_over_saved_tasks(replacement))
    assert restored is not None
    assert adopted_owners == [dead_worker_id]


def test_f2_resolve_stable_agent_id_wakes_on_should_exit_and_connect_nats_bails_before_attach(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F2: resolve_stable_agent_id wakes immediately on agent.should_exit during pending partition
    wait (returning None without mutating DB), and _connect_nats returns before attach_agent."""

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path, "f2_exit.db"))
    slot = lead_identity_slot(LEAD_HOST_RUNTIME)
    persisted_id = draw_agent_id(TEAM, frozenset({2}), 8)
    store.claim_or_get_stable_agent_identity(
        team_id=TEAM,
        identity_slot=slot,
        host_runtime=LEAD_HOST_RUNTIME,
        named_agent_type="TeamLead",
        role=ROLE_LEAD,
        candidate_agent_id=persisted_id,
    )
    tracker = _FakePartitionTracker(TEAM, LEAD_HOST_RUNTIME, usable=set())  # partition 2 is pending
    host = _FakeHost(TEAM, LEAD_HOST_RUNTIME, tracker)
    lead_agent = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="boot_f2")

    async def _run_resolve() -> Any:
        lead_agent.should_exit = asyncio.Event()

        async def _exit_soon() -> None:
            await asyncio.sleep(0.05)
            lead_agent.should_exit.set()

        trigger = asyncio.create_task(_exit_soon())
        res = await asyncio.wait_for(
            resolve_stable_agent_id(lead_agent, host, wait_timeout=10.0, poll_interval=5.0),
            timeout=1.0,
        )
        await trigger
        return res

    result = asyncio.run(_run_resolve())
    assert result is None
    # Persisted stable identity was NOT retired or reassigned.
    still_active = store.get_stable_agent_identity(team_id=TEAM, identity_slot=slot)
    assert still_active is not None and still_active.agent_id == persisted_id

    # Verify UniversalAgent._connect_nats bails right after assign_partition_agent_id when should_exit is set.
    from custom_agents.strands_agent import UniversalAgent

    attached: list[Any] = []

    async def _fake_assign(agent_obj: Any, _adapter: Any) -> None:
        agent_obj.should_exit.set()

    monkeypatch.setattr("custom_agents.strands_agent.assign_partition_agent_id", _fake_assign)
    monkeypatch.setattr(
        "custom_agents.strands_agent.attach_agent",
        lambda agent_obj, _adapter: attached.append(agent_obj),
    )

    async def _run_connect_nats() -> None:
        async def _noop_cleanup(*_args: Any, **_kwargs: Any) -> None:
            pass

        dummy = SimpleNamespace(
            turn_execution=AgentTurnExecutionState(runtime_loop=None),
            _activity_client=None,
            should_exit=asyncio.Event(),
            logger=logging.getLogger("test.f2.connect"),
            id="agent_f2",
            _close_nats_adapter=None,
            _cleanup_nats_runtime_on_exit=_noop_cleanup,
            protocol1=AgentProtocol1Collaborators(),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )

        async def _acquire() -> tuple[Any, bool]:
            return SimpleNamespace(close=lambda: None), True

        dummy._acquire_host_adapter = _acquire
        await UniversalAgent._connect_nats(dummy)  # type: ignore[arg-type]

    asyncio.run(_run_connect_nats())
    assert attached == []


@pytest.mark.parametrize(
    "backend",
    [
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres, pytest.mark.integration]),
    ],
)
def test_f3_concurrent_stable_identity_claim_and_reassign_on_conflict_safe(
    backend: str,
    tmp_path: Path,
) -> None:
    """F3, C34: Concurrent claim_or_get_stable_agent_identity and reassign_stable_agent_identity
    calls use ON CONFLICT DO NOTHING + re-select and converge cleanly on one active row across
    both SQLite and PostgreSQL (when LIVE_TEST_POSTGRES_DSN is configured)."""

    import concurrent.futures
    import threading

    from tests.delegated_task_support import delegated_task_storage

    with delegated_task_storage(backend, tmp_path) as storage:
        store = RuntimeStateStore(storage_settings=storage)
        w_rt = agent_host_runtime("Researcher#1")
        slot = worker_identity_slot(w_rt, "Researcher")
        claim_barrier = threading.Barrier(6)

        def _claim(idx: int) -> str:
            claim_barrier.wait()
            row = store.claim_or_get_stable_agent_identity(
                team_id=TEAM,
                identity_slot=slot,
                host_runtime=w_rt,
                named_agent_type="Researcher",
                role=ROLE_WORKER,
                candidate_agent_id=f"agent_f3_claim_{idx}",
            )
            return row.agent_id

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            claimed_ids = list(pool.map(_claim, range(6)))
        assert len(set(claimed_ids)) == 1

        # Also exercise barrier-synchronized concurrent reassign_stable_agent_identity on an empty slot.
        slot2 = worker_identity_slot(agent_host_runtime("Developer#1"), "Developer")
        reassign_barrier = threading.Barrier(4)

        def _reassign(idx: int) -> str:
            reassign_barrier.wait()
            _retired, active = store.reassign_stable_agent_identity(
                team_id=TEAM,
                identity_slot=slot2,
                host_runtime=agent_host_runtime("Developer#1"),
                named_agent_type="Developer",
                role=ROLE_WORKER,
                new_agent_id=f"agent_f3_re_{idx}",
            )
            return active.agent_id

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            _ = list(pool.map(_reassign, range(4)))
        active_rows = store.list_stable_agent_identities(team_id=TEAM, status=STABLE_IDENTITY_ACTIVE)
        assert sum(1 for r in active_rows if r.identity_slot == slot2) == 1


def test_f8_close_earlier_session_rearms_cleanup_when_hosted_session_is_none(tmp_path: Path) -> None:
    """F8: _close_earlier_session re-arms _cleanup_needed=True when hosted.session is None,
    so once the new session opens, the next upkeep pass closes the prior session."""

    from custom_agents.agent_host import AgentProcessHost
    from custom_transport.protocol1.host_runtime import HostProfile
    from ua_kernel.instance_layout import InstanceLayout

    host = AgentProcessHost(
        InstanceLayout(tmp_path / "inst_f8"),
        HostProfile("worker-rt-f8", (TEAM,), ("worker_host",), agent_types=("Researcher",), session_limit=1),
        TEAM,
    )
    closed_sessions: list[str] = []
    sess_old = SimpleNamespace(runtime="worker-rt-f8", agent="stable_agent_f8", session="sess_old_1")
    sess_new = SimpleNamespace(runtime="worker-rt-f8", agent="stable_agent_f8", session="sess_new_2")
    sessions_by_id = {"sess_old_1": sess_old, "sess_new_2": sess_new}

    async def _take_trust(_record: str, _key: str, *, now: Any) -> bool:
        return True

    async def _keys(_record: str, _prefix: str) -> list[str]:
        return [
            f"session.inst-f8.{TEAM}.sess_old_1",
            f"session.inst-f8.{TEAM}.sess_new_2",
        ]

    async def _request(kind: str, body: dict[str, Any]) -> dict[str, Any]:
        assert kind == "sessions.close"
        closed_sessions.append(str(body["session"]))
        return {"outcome": "ok"}

    host.host = SimpleNamespace(  # type: ignore[assignment]
        identity=SimpleNamespace(installation="inst-f8"),
        clock=lambda: datetime.now(timezone.utc),
        records=SimpleNamespace(take_trust_record=_take_trust, keys=_keys),
        live=SimpleNamespace(
            trust=SimpleNamespace(
                store=SimpleNamespace(
                    agent_session=lambda _inst, _team, sid: sessions_by_id.get(sid),
                )
            )
        ),
    )
    host._request = _request  # type: ignore[method-assign]

    hosted = SimpleNamespace(session=None)
    host.agents["stable_agent_f8"] = hosted  # type: ignore[assignment]

    # Pass 1: hosted.session is still None (opening in flight) -> nothing closed, _cleanup_needed re-armed!
    asyncio.run(host._close_earlier_sessions())
    assert closed_sessions == []
    assert host._cleanup_needed is True

    # Pass 2: hosted.session is now sess_new_2 -> sess_old_1 is closed, sess_new_2 stays open, cleanup done!
    hosted.session = "sess_new_2"
    asyncio.run(host._close_earlier_sessions())
    assert closed_sessions == ["sess_old_1"]
    assert host._cleanup_needed is False


def test_f11_orphaned_work_takeover_logs_deferred_stable_agent_once_across_passes(
    lead: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F11: Deferred stable owners stay in _owner_memory across passes so the deferral log emits once."""

    use_signed_contexts(monkeypatch)
    lead.is_team_lead = True
    lead.schedule_maintenance = {}
    store = lead.task_manager.runtime_state_store
    w_runtime = agent_host_runtime("Worker")
    slot = worker_identity_slot(w_runtime, "Worker")
    stable_worker_id = "worker_stable_f11"

    save_now = datetime.now(timezone.utc)
    store.claim_or_get_stable_agent_identity(
        team_id=lead.team_id,
        identity_slot=slot,
        host_runtime=w_runtime,
        named_agent_type="Worker",
        role=ROLE_WORKER,
        candidate_agent_id=stable_worker_id,
        now=save_now.isoformat(),
    )
    held_work(lead, owner=stable_worker_id, signed=True, task_id="task_f11_deferred")

    with caplog.at_level(logging.INFO):
        assert asyncio.run(take_over_orphaned_work(lead, now=save_now + timedelta(seconds=10), clock=1.0)) == 0
        assert asyncio.run(take_over_orphaned_work(lead, now=save_now + timedelta(seconds=20), clock=100.0)) == 0
    assert caplog.text.count("event=orphaned_work_takeover_deferred_stable_agent") == 1


def test_c02_unowned_partition_during_settle_preserves_upgrade_seeded_and_persisted_ids(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C02: With only 1 starter partition usable during startup settle, both one-time upgrade seeding
    and persisted stable ID resolution preserve an ID whose partition is currently unowned so
    sessions.open claims it for this host, while foreign-owned and released partitions are not seeded."""

    # 1. Upgrade seeding: host only owns starter partition 0, while prior ID hashes to unowned partition 5.
    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path, "c02_seed.db"))
    tracker = _FakePartitionTracker(TEAM, LEAD_HOST_RUNTIME, usable={0})
    host = _FakeHost(TEAM, LEAD_HOST_RUNTIME, tracker)
    prior_id_p5 = draw_agent_id(TEAM, {5}, 8, prefix="leadup")
    _save_snapshot(store, owner_agent_id=prior_id_p5, agent_type="TeamLead", task_id="task_upgrade_p5")

    lead_upgrade = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_boot")
    res_seed = asyncio.run(resolve_stable_agent_id(lead_upgrade, host))
    assert res_seed is not None
    assert res_seed.agent_id == prior_id_p5
    assert res_seed.action == "assigned"
    assert res_seed.partition == 5

    # 2. Subsequent restart during settle: partition 5 is still unowned, host has starter partition 0.
    # Persisted ID must return immediately (kept_pending_partition) without waiting for settle expiry!
    lead_restart = _make_agent(store, agent_type="TeamLead", is_team_lead=True, initial_id="agent_boot2")
    with caplog.at_level(logging.INFO):
        res_persisted = asyncio.run(
            asyncio.wait_for(
                resolve_stable_agent_id(lead_restart, host, wait_timeout=None, poll_interval=5.0),
                timeout=1.0,
            )
        )
    assert res_persisted is not None
    assert res_persisted.agent_id == prior_id_p5
    assert res_persisted.action == "kept_pending_partition"
    assert res_persisted.partition == 5
    assert "event=stable_agent_id_kept_unowned_partition" in caplog.text

    # 3. Upgrade seeding must NOT reuse a prior ID whose partition is owned by another live host or RELEASED.
    store2 = RuntimeStateStore(storage_settings=_storage_settings(tmp_path, "c02_foreign.db"))
    tracker2 = _FakePartitionTracker(TEAM, LEAD_HOST_RUNTIME, usable={0})
    tracker2.set_record(6, _owned_part(6, "worker-other", state=OWNED, sequence=1))
    host2 = _FakeHost(TEAM, LEAD_HOST_RUNTIME, tracker2)
    prior_id_p6 = draw_agent_id(TEAM, {6}, 8, prefix="leadfor")
    _save_snapshot(store2, owner_agent_id=prior_id_p6, agent_type="TeamLead", task_id="task_foreign_p6")
    lead_foreign = _make_agent(store2, agent_type="TeamLead", is_team_lead=True, initial_id="agent_boot3")
    res_foreign = asyncio.run(resolve_stable_agent_id(lead_foreign, host2))
    assert res_foreign is not None
    assert res_foreign.agent_id != prior_id_p6
    assert res_foreign.partition == 0


def test_c07_concurrent_upgrade_seeding_conflict_draws_fresh_starter_id_without_traceback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C07: Two hosts of the same agent type concurrently seeding the same prior owner ID in an unowned
    partition resolve cleanly: winner persists the seeded ID, loser catches the primary-key conflict,
    logs concise INFO (no WARNING/ERROR traceback), and persists a fresh ID in its starter partition."""

    store = RuntimeStateStore(storage_settings=_storage_settings(tmp_path, "c07_seed_race.db"))
    shared_prior_id = draw_agent_id(TEAM, {5}, 8, prefix="resseed")
    _save_snapshot(store, owner_agent_id=shared_prior_id, agent_type="Researcher", task_id="task_seed_race")

    # Simulate two hosts seeing the same unowned prior ID before either writes:
    # host-1 owns starter partition 0, host-2 owns starter partition 1; partition 5 is unowned for both.
    tracker_1 = _FakePartitionTracker(TEAM, "agent-res-1", usable={0})
    tracker_2 = _FakePartitionTracker(TEAM, "agent-res-2", usable={1})
    host_1 = _FakeHost(TEAM, "agent-res-1", tracker_1)
    host_2 = _FakeHost(TEAM, "agent-res-2", tracker_2)

    worker_1 = _make_agent(store, agent_type="Researcher", is_team_lead=False, initial_id="boot_w1")
    worker_2 = _make_agent(store, agent_type="Researcher", is_team_lead=False, initial_id="boot_w2")

    # First host wins the seeded ID claim.
    res_1 = asyncio.run(resolve_stable_agent_id(worker_1, host_1))
    assert res_1 is not None
    assert res_1.agent_id == shared_prior_id
    assert res_1.action == "assigned"

    # Force host-2 to race (as if it read used_ids right before host-1 committed the INSERT).
    orig_list = store.list_stable_agent_identities
    first_call = True

    def _stale_first_list(*args: Any, **kwargs: Any) -> Any:
        nonlocal first_call
        if first_call:
            first_call = False
            return []
        return orig_list(*args, **kwargs)

    store.list_stable_agent_identities = _stale_first_list  # type: ignore[method-assign]
    with caplog.at_level(logging.INFO):
        res_2 = asyncio.run(resolve_stable_agent_id(worker_2, host_2))
    store.list_stable_agent_identities = orig_list  # type: ignore[method-assign]

    assert res_2 is not None
    assert res_2.action == "assigned"
    assert res_2.agent_id != shared_prior_id
    assert res_2.partition == 1
    persisted_2 = store.get_stable_agent_identity(
        team_id=TEAM,
        identity_slot=worker_identity_slot("agent-res-2", "Researcher"),
    )
    assert persisted_2 is not None and persisted_2.agent_id == res_2.agent_id
    assert "event=stable_agent_id_seed_conflict" in caplog.text
    assert not any(rec.levelno >= logging.WARNING for rec in caplog.records)


def test_f5_is_unique_violation_distinguishes_unique_and_pk_from_other_integrity_errors(tmp_path: Path) -> None:
    """F5: _is_unique_violation matches UNIQUE / PRIMARY KEY violations only, never CHECK or NOT NULL errors."""

    import sqlite3

    from custom_agents.stable_agent_identity import _is_unique_violation

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY, val TEXT NOT NULL CHECK (val != 'bad'))")
    conn.execute("INSERT INTO t (id, val) VALUES ('a', 'ok')")

    with pytest.raises(sqlite3.IntegrityError) as pk_err:
        conn.execute("INSERT INTO t (id, val) VALUES ('a', 'ok')")
    assert _is_unique_violation(pk_err.value) is True

    with pytest.raises(sqlite3.IntegrityError) as notnull_err:
        conn.execute("INSERT INTO t (id, val) VALUES ('b', NULL)")
    assert _is_unique_violation(notnull_err.value) is False

    with pytest.raises(sqlite3.IntegrityError) as check_err:
        conn.execute("INSERT INTO t (id, val) VALUES ('c', 'bad')")
    assert _is_unique_violation(check_err.value) is False
    conn.close()

    assert _is_unique_violation(SimpleNamespace(sqlstate="23505")) is True  # type: ignore[arg-type]
    assert _is_unique_violation(SimpleNamespace(sqlstate="23502")) is False  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_resolve_stable_agent_id_tolerates_agent_without_should_exit_attribute(tmp_path: Path) -> None:
    """resolve_stable_agent_id reads should_exit defensively like other optional agent attributes."""

    store = RuntimeStateStore(str(tmp_path / "stable_id_no_exit.db"))
    agent = SimpleNamespace(
        id="agent-init",
        team_id="team_alpha",
        named_agent_type="Researcher",
        is_team_lead=False,
        protocol1=AgentProtocol1Collaborators(),
        task_manager=SimpleNamespace(runtime_state_store=store),
    )
    host = SimpleNamespace(
        team="team_alpha",
        profile=SimpleNamespace(runtime="agent-Researcher#1"),
        partitions=None,
    )
    resolved = await resolve_stable_agent_id(agent, host)
    assert resolved is not None
    assert resolved.agent_id == "agent-init"
    assert resolved.action == "assigned"


