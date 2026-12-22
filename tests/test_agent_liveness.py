"""One rule decides whether an agent holding saved work is gone, and status rows survive a lead's exit.

Real SQLite launch, status and snapshot stores with the scheduled-worker test
lead (its launcher records starts instead of running threads) and real child
processes standing in for startup agents. Before 2026-10-17 a startup agent was
judged by its heartbeat alone: 30 seconds when another agent of its type
started, 600 for the lead's replacement pass. The exiting lead also deleted
every status row of its team, and stored replayed presence with the time it
arrived. A live startup agent could lose its work and keep running it.
"""
# ruff: noqa: F811 -- imported pytest fixture is injected by name

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.agent_liveness import (
    LivenessPurpose,
    OwnerEvidence,
    gone_owner_ids,
    owner_liveness,
    prune_departed_agent_rows,
)
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentWorkerPoolState,
)
from custom_agents.agent_state_store import AgentStateStore
from custom_agents.orphaned_work_takeover import (
    _orphaned_owners,
    take_over_orphaned_work,
)
from custom_agents.runtime_recovery import recover_runtime_after_restart
from custom_agents.strands_agent import UniversalAgent
from custom_agents.stuck_tasks import OwnerWork, StuckTasks, stuck_task_settings
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState
from custom_messages.enums import ControlType, MessageMetaType
from runtime_hosting.blocking_io import BlockingIOLane
from runtime_hosting.process_run import (
    ProcessIdentity,
    current_process_identity,
    process_start_ticks,
)
from storage.agent_state_repository import create_agent_state_repository
from storage.config import resolve_storage_settings
from tests.test_orphaned_work_takeover import held_work, launch_record
from tests.test_schedule_worker_service import lead  # noqa: F401

STARTUP = "agent_startup_worker"
TEST = LivenessPurpose.STARTUP_TAKEOVER
GONE_AFTER = timedelta(seconds=600)


@pytest.fixture
def team(lead):
    lead.stores.agent_state_store = AgentStateStore(
        storage_settings=lead.task_manager.storage_settings, logger=logging.getLogger("test.liveness")
    )
    lead.schedule_maintenance = {}
    lead.same_role_runtime_takeover_enabled = True
    return lead


@pytest.fixture
def live_process():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        yield child
    finally:
        child.kill()
        child.wait()


def identity_of(pid: int, *, run_id: str | None = None, hostname: str | None = None) -> str:
    current = current_process_identity()
    return ProcessIdentity(
        run_id if run_id is not None else current.run_id,
        hostname or current.hostname,
        pid,
        process_start_ticks(pid),
    ).text()


def exited_identity() -> str:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return identity_of(child.pid)


def status(agent_id, *, seen_ago=timedelta(0), identity=None, exiting=False, agent_type="Worker"):
    seen = None if seen_ago is None else (datetime.now(timezone.utc) - seen_ago).isoformat()
    return AgentStatus(
        status_type=MessageMetaType.RESPONSE, info_type=ControlType.STATUS_REQUEST_BASIC,
        named_agent_type=agent_type, self_id=agent_id, is_paused=False, name=agent_id,
        team_id="team", agent_role="worker", is_exiting=exiting, last_seen_at=seen,
        process_identity=identity,
    )


def report(team, agent_id, **fields) -> AgentStatus:
    value = status(agent_id, **fields)
    team.stores.agent_state_store.upsert(value)
    return value


def stuck_since(team, owner_id):
    [row] = [r for r in team.task_manager.runtime_state_store.peek_task_runtime_by_team("team") if r.owner_agent_id == owner_id]
    owner = OwnerWork(owner_id, row.owner_named_agent_type, None, decode_runtime_snapshot(row.runtime_state_json))
    return StuckTasks(team, stuck_task_settings(team)).owner_gone_since(owner, datetime.now(timezone.utc))


def replacements(team):
    return [start for start in team.starts if start.named_agent_type == "Worker"]


# -- a startup agent is judged by its own process ----------------------------------


@pytest.mark.asyncio
async def test_a_live_startup_agent_with_an_old_heartbeat_keeps_its_work(team, live_process):
    """Host sleep left the heartbeat 20 minutes old; the process still runs."""
    held_work(team, owner=STARTUP, signed=True)
    report(team, STARTUP, seen_ago=timedelta(minutes=20), identity=identity_of(live_process.pid))
    assert owner_liveness(team, STARTUP, purpose=TEST).evidence is OwnerEvidence.PROCESS_ALIVE
    assert await gone_owner_ids(team, [STARTUP], purpose=TEST) == []
    assert await take_over_orphaned_work(team, clock=1.0) == 0
    assert stuck_since(team, STARTUP) is None


@pytest.mark.asyncio
async def test_an_exited_startup_agent_is_taken_over_at_once(team):
    held_work(team, owner=STARTUP, signed=True)
    report(team, STARTUP, identity=exited_identity())
    decision = owner_liveness(team, STARTUP, purpose=TEST)
    assert (decision.evidence, decision.gone) == (OwnerEvidence.PROCESS_GONE, True)
    assert await gone_owner_ids(team, [STARTUP], purpose=TEST) == [STARTUP]
    assert await take_over_orphaned_work(team, clock=1.0) == 1


# -- one heartbeat threshold everywhere ----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("silent_for", "gone"), [(timedelta(seconds=35), False), (GONE_AFTER + timedelta(seconds=1), True)])
async def test_every_caller_uses_one_heartbeat_threshold(team, silent_for, gone):
    """35 seconds of silence used to cost a startup agent its work at another agent's start."""
    held_work(team, owner=STARTUP, signed=True)
    report(team, STARTUP, seen_ago=silent_for)
    now = datetime.now(timezone.utc)
    # Startup takeover and schedule coalescing both ask gone_owner_ids.
    assert (await gone_owner_ids(team, [STARTUP], purpose=TEST) == [STARTUP]) is gone
    assert bool(_orphaned_owners(team, now)) is gone
    assert (stuck_since(team, STARTUP) is not None) is gone


# -- status rows across a lead's exit and restart -------------------------------------


def exiting_agent(team, agent_id, *, is_lead):
    """The parts of an agent its exit cleanup touches."""
    from custom_agents.agent_runtime_state import (
        AgentStrandsRuntimeState,
        AgentTurnExecutionState,
    )

    agent = SimpleNamespace(
        id=agent_id,
        team_id="team",
        is_team_lead=is_lead,
        logger=logging.getLogger("test.liveness.exit"),
        _agent_state_io=BlockingIOLane(),
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(
            task=None,
            timers=set(),
            owned_tasks=set(),
        ),
        _local_schedule_task=None,
        _self_refresh_task=None,
        _scheduler_task=None,
        stores=AgentStoreRegistry(agent_state_store=team.stores.agent_state_store),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(
            strands_model=None,
            strands_generation=0,
            context_engine=None,
            context_debug_dump_plugin=None,
        ),
    )
    agent.get_self_status = lambda is_exiting=False, **_: status(agent_id, exiting=is_exiting, agent_type="TeamArchitect")

    async def _get_self_status_async(*, is_exiting=False, **_kwargs):
        return agent.get_self_status(is_exiting=is_exiting)

    agent.get_self_status_async = _get_self_status_async
    agent.refresh_self_agent_state = partial(UniversalAgent.refresh_self_agent_state, agent)
    agent._cancel_scheduler_pass = partial(UniversalAgent._cancel_scheduler_pass, agent)
    agent.set_exit_flag = agent.should_exit.set
    return agent


@pytest.mark.asyncio
async def test_the_self_refresh_loop_checks_the_catalog_and_moves_the_status_row_forward(
    team, tmp_path, monkeypatch, caplog
):
    """Every SELF_REFRESH_SECONDS the agent checks its skill catalog and refreshes its own status row.

    The row's time is the heartbeat the liveness rules read; with the loop broken, live agents
    would look gone after a minute. The real loop runs here with a short interval and a real
    store. A failed row write is logged and the next tick writes it (the catalog check catches
    its own errors, ``repair_agent_skill_catalog``, so a failing write is the failure that matters).
    """

    import custom_agents.strands_agent as strands_agent

    worker = exiting_agent(team, "agent_worker", is_lead=False)
    worker.is_executing = False
    worker.instance_root = str(tmp_path / "instance")  # no managed skills installed
    catalog_scans: list[bool] = []
    worker.refresh_skills_plugins = lambda *, force: catalog_scans.append(force)
    stale = report(team, "agent_worker", seen_ago=timedelta(minutes=5))

    reasons: list[str] = []
    real_check = strands_agent.repair_agent_skill_catalog

    async def checked(agent, *, reason):
        reasons.append(reason)
        return await real_check(agent, reason=reason)

    store = team.stores.agent_state_store
    real_upsert = store.upsert
    writes: list[str] = []

    def upsert_failing_once(status):
        writes.append(status.last_seen_at)
        if len(writes) == 1:
            raise OSError("database is locked")
        return real_upsert(status)

    monkeypatch.setattr(strands_agent, "repair_agent_skill_catalog", checked)
    monkeypatch.setattr(strands_agent, "SELF_REFRESH_SECONDS", 0.01)
    monkeypatch.setattr(store, "upsert", upsert_failing_once)

    loop = asyncio.create_task(UniversalAgent._self_refresh_loop(worker))
    try:
        async with asyncio.timeout(10):
            while len(writes) < 3:
                await asyncio.sleep(0.01)
                assert store.get_by_id("agent_worker").last_seen_at == stale.last_seen_at or len(writes) >= 2
    finally:
        worker.set_exit_flag()
        await asyncio.wait_for(loop, timeout=5)

    assert "event=agent_state_row_refresh_failed agent_id=agent_worker error_type=OSError" in caplog.text
    assert "event=agent_self_refresh_failed" not in caplog.text, "the loop went on by itself"
    assert store.get_by_id("agent_worker").last_seen_at > stale.last_seen_at
    assert len(reasons) >= 3 and set(reasons) == {"self_refresh"}
    assert len(catalog_scans) >= 3 and not any(catalog_scans), "the real check scanned without forcing a reload"


async def run_exit_cleanup(agent, monkeypatch):
    monkeypatch.setattr("custom_agents.strands_agent._stop_local_team_members", AsyncMock())
    await UniversalAgent._cleanup_nats_runtime_on_exit(agent, AsyncMock())


def test_prune_removes_rows_unseen_past_gone_after(team, live_process):
    old = GONE_AFTER + timedelta(seconds=100)
    report(team, "silent", seen_ago=old)
    report(team, "exited", seen_ago=old, exiting=True)
    report(team, "ended_worker", seen_ago=old)
    launch_record(team, AgentLaunchState.FAILED, agent_id="ended_worker")
    report(team, "live_startup", seen_ago=old, identity=identity_of(live_process.pid))
    report(team, "recent", seen_ago=timedelta(seconds=10), exiting=True)
    report(team, "lead", seen_ago=old)
    assert prune_departed_agent_rows(team) == 3
    remaining = {s.self_id for s in team.stores.agent_state_store.query({"team_id": "team"})}
    assert remaining == {"live_startup", "recent", "lead"}


# -- startup takeover that loses a race ---------------------------------------------


@pytest.mark.asyncio
async def test_startup_takeover_that_loses_a_race_reads_again_and_continues(team, monkeypatch, caplog):
    """Two agents of one type start together; the one that loses must keep starting."""
    held_work(team, owner="gone_owner", signed=True)
    report(team, "rival")  # alive: the loser's second read must not take the rival's work
    rival = TaskManager(db_path=team.task_manager.db_path)
    rival.set_owner_identity(agent_id="rival", agent_name="rival", team_id="team", named_agent_type="Worker")
    starting = TaskManager(db_path=team.task_manager.db_path)
    starting.set_owner_identity(agent_id="starting", agent_name="starting", team_id="team", named_agent_type="Worker")
    store = starting.runtime_state_store
    read = store.load_task_runtime_by_owner

    def rival_commits_after_this_read(owner_agent_id):
        rows = read(owner_agent_id)
        if owner_agent_id == "gone_owner":
            rival.runtime_snapshot_coordinator.restore_runtime_state_for_owner_ids(["gone_owner"])
        return rows

    monkeypatch.setattr(store, "load_task_runtime_by_owner", rival_commits_after_this_read)
    agent = SimpleNamespace(
        id="starting", team_id="team", named_agent_type="Worker", same_role_runtime_takeover_enabled=True,
        task_manager=starting, schedule_maintenance={},
        protocol1=AgentProtocol1Collaborators(local_team_runtime=None), logger=logging.getLogger("test.liveness.race"),
        stores=AgentStoreRegistry(agent_state_store=team.stores.agent_state_store),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    agent.deferred_inbox = UniversalAgent.deferred_inbox.fget(SimpleNamespace(
        _deferred_inbox=None, id="starting", name="starting", team_id="team", named_agent_type="Worker",
        task_manager=starting, logger=agent.logger, deferred_message_warning_threshold=0, max_deferred_messages=10,
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    ))
    with caplog.at_level(logging.WARNING):
        await recover_runtime_after_restart(agent)
    # The loser reads the saved work again once (PR 6): the rival holds it now,
    # so the second read adopts nothing and the agent keeps starting.
    assert "event=runtime_recovery_conflict_retrying" in caplog.text
    assert starting.list_task_infos() == []
    assert [info.task.task_id for info in rival.list_task_infos()] == ["work-1"]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres])])
def status_repository(request, tmp_path):
    if request.param == "postgres":
        dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
        if not dsn:
            pytest.skip("LIVE_TEST_POSTGRES_DSN is required for real PostgreSQL status rows")
        config = {"backend": "postgres", "postgres": {"dsn": dsn}}
    else:
        config = {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "status.db")}}
    return create_agent_state_repository(resolve_storage_settings(config))


# -- process identity stays between agents ----------------------------------------
