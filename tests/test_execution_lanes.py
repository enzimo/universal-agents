"""Requests sent in a parallel thread run in execution lanes of their own.

The team lead runs a request a person sent in a thread set to Run concurrently
in Web Chat beside its other work; everything else shares the main
lane, one turn at a time (runtime_hosting.execution_lanes,
runtime_hosting.agent_execution).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime, timedelta, timezone
from functools import partial
from types import SimpleNamespace

import pytest

from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentTurnExecutionState,
)
from runtime_hosting.execution_lanes import (
    executing_parallel_task_ids,
    is_parallel_request,
    lane_for_task,
    parallel_lane,
)
from custom_agents import execution_lanes_runtime
from custom_agents.execution_lanes_runtime import ParallelLanes
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_manager import TaskManager
from custom_agents.task_queue_safety import queued_parallel_lanes
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.providers.schedules import _build_schedule_payload_meta
from runtime_hosting.agent_execution import MAIN_LANE, AgentExecutionLanes, current_lane


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _meta(*, parallel: bool, delivery_mode: str = "interactive") -> MessageMeta:
    return MessageMeta(
        conversation_id="conversation",
        gateway_context=GatewayContext(
            canonical_user_id="owner", delivery_mode=delivery_mode, parallel_thread=parallel
        ),
    )


def _manager(tmp_path, *, lead: bool = True) -> TaskManager:
    manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    manager.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
    manager.parallel_lanes_enabled = lead
    return manager


def _add(manager: TaskManager, task_id: str, *, parallel: bool, delivery_mode: str = "interactive") -> None:
    assert manager.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=task_id),
        MessageHeader(from_agent_id="gateway"),
        _meta(parallel=parallel, delivery_mode=delivery_mode),
        owner_person_id="owner",
    )


# -- the lanes ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_lanes_run_at_once_and_one_lane_runs_one_owner_at_a_time():
    lanes = AgentExecutionLanes()
    inside: list[str] = []
    release = asyncio.Event()

    async def hold(lane: str, name: str) -> None:
        async with lanes.hold(lane):
            inside.append(name)
            assert current_lane() == lane
            await release.wait()

    main = asyncio.create_task(hold(MAIN_LANE, "main"))
    parallel = asyncio.create_task(hold("parallel:a", "parallel"))
    waiting = asyncio.create_task(hold("parallel:a", "same request"))
    await asyncio.sleep(0.01)

    assert inside == ["main", "parallel"]
    assert lanes.busy and lanes.main_busy and lanes.held_lanes() == [MAIN_LANE, "parallel:a"]
    release.set()
    await asyncio.gather(main, parallel, waiting)
    assert inside == ["main", "parallel", "same request"]
    assert not lanes.busy
    # A parallel lane's lock goes with its last user; the main one stays.
    assert set(lanes._locks) == {MAIN_LANE}


@pytest.mark.asyncio
async def test_an_owner_shares_its_lane_inline_but_never_takes_a_second_one():
    lanes = AgentExecutionLanes()
    async with lanes.hold("parallel:a"):
        async with lanes.hold("parallel:a"):
            assert lanes.owned_by_current_task("parallel:a")
        with pytest.raises(RuntimeError, match="one lane at a time"):
            async with lanes.hold(MAIN_LANE):
                pass
    assert not lanes.busy


# -- which lane --------------------------------------------------------------------


def test_only_a_team_leads_interactive_request_from_a_parallel_thread_gets_a_lane(tmp_path):
    manager = _manager(tmp_path)
    _add(manager, "parallel", parallel=True)
    _add(manager, "ordinary", parallel=False)
    _add(manager, "maintenance", parallel=True, delivery_mode="autonomous")

    assert lane_for_task(manager, "parallel") == parallel_lane("parallel")
    assert lane_for_task(manager, "ordinary") == MAIN_LANE
    assert lane_for_task(manager, "maintenance") == MAIN_LANE, "only interactive requests"
    assert lane_for_task(manager, "unknown") == MAIN_LANE
    assert lane_for_task(_manager(tmp_path / "worker", lead=False), "parallel") == MAIN_LANE
    assert not is_parallel_request(_meta(parallel=False))


def test_a_schedule_set_up_in_a_parallel_thread_is_claimed_while_the_main_lane_is_busy(tmp_path):
    """Owner, 2026-10-29: such runs start independently of whatever else runs.

    The schedule row records that its runs are parallel requests
    (``execution_lanes.schedule_runs_in_parallel_lane``), so a claim limited to them takes it
    and leaves an earlier ordinary one for the main lane
    (``scheduled_runtime._schedule_claim_scope``).
    """

    manager = _manager(tmp_path)
    _add(manager, "parallel", parallel=True)
    _add(manager, "ordinary", parallel=False)
    store = ScheduleStore(db_path=str(tmp_path / "schedules.db"))
    lead = SimpleNamespace(id="lead")
    now = datetime.now(timezone.utc)
    due = {"ordinary": now - timedelta(minutes=2), "parallel": now - timedelta(minutes=1)}
    for source, due_at in due.items():
        schedule_id = f"schedule-{source}"
        header, meta = _build_schedule_payload_meta(lead, schedule_id, task_info=manager.get_task_info(source))
        store.add(
            ScheduledMessage(
                schedule_id=schedule_id,
                next_fire_at=due_at.isoformat(),
                payload=Task(task_id=f"run-of-{source}", task_type=MessageMetaType.REQUEST, problem_statement="Run"),
                payload_header=header,
                payload_meta=meta,
                interval_ms=3_600_000,
            )
        )
    claim = partial(
        store.claim_next_due, claimer_agent_id="lead", claimer_named_agent_type=None,
        claimer_team_id=None, allow_unscoped=True,
    )

    assert store.get_earliest_fire_time(parallel_thread=True) == due["parallel"].isoformat()
    assert store.get_earliest_fire_time() == due["ordinary"].isoformat()
    assert claim(parallel_thread=True)["schedule_id"] == "schedule-parallel"
    assert claim(parallel_thread=True) is None, "the ordinary schedule waits for the main lane"
    assert claim()["schedule_id"] == "schedule-ordinary"


# -- the task manager --------------------------------------------------------------


def test_a_parallel_task_neither_takes_nor_preempts_the_main_slot(tmp_path):
    manager = _manager(tmp_path)
    _add(manager, "ordinary", parallel=False)
    _add(manager, "parallel", parallel=True)

    # The main lane takes ordinary work only; the parallel lane its own request.
    assert queued_parallel_lanes(manager) == [parallel_lane("parallel")]
    assert manager.get_next_task_to_process() == "ordinary"
    assert manager.update_main_task_state("ordinary", ProgressState.IN_PROGRESS, _now())
    assert manager.get_next_task_to_process(parallel_lane("parallel")) == "parallel"
    assert manager.update_main_task_state("parallel", ProgressState.IN_PROGRESS, _now())

    assert manager.get_task_info("ordinary").state == ProgressState.IN_PROGRESS, "not paused by the parallel task"
    assert manager.current_task_id == "ordinary"
    assert executing_parallel_task_ids(manager) == ["parallel"]
    assert manager.update_main_task_state("parallel", ProgressState.WAITING, _now())
    assert manager.current_task_id == "ordinary"
    assert executing_parallel_task_ids(manager) == []


# -- the limit ----------------------------------------------------------------------


# -- starting and restarting lane workers ----------------------------------------------


class _Operations:
    async def run(self, function, *args, **kwargs):
        await asyncio.sleep(0)
        return function(*args, **kwargs)


class _Mailbox:
    """A runtime coordinator whose events, if any, fail every time."""

    def __init__(self, roots: list[str]) -> None:
        self.attempts = 0
        self.runtime = SimpleNamespace(
            list_deferred_runtime_event_root_ids=lambda: list(roots),
            get_active_runtime_lease=lambda _root: None,
        )

    def enabled(self) -> bool:
        return True

    def available(self) -> bool:
        return True

    async def drain_deferred_events(self, _root: str) -> bool:
        self.attempts += 1
        return False


def _lane_host(monkeypatch, *, queued: list[str], next_task, mailbox: _Mailbox | None = None) -> SimpleNamespace:
    """An agent with the real lane gate, release callback, start pass and lane workers.

    ``queued`` lists the lanes with a queued task; ``next_task(lane)`` stands for
    starting the lane's next task (``check_and_process_next_task``).
    """

    lanes = AgentExecutionLanes()
    host = SimpleNamespace(
        id="lead",
        paused=False,
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(
            owned_tasks=set(),
            task=None,
            requested=False,
            timers=set(),
        ),
        turn_execution=AgentTurnExecutionState(
            parallel_lanes=ParallelLanes(),
            pending_interrupt_responses={},
            execution_lanes=lanes,
        ),
        logger=logging.getLogger("test_execution_lanes"),
        task_manager=SimpleNamespace(parallel_lanes_enabled=True, operations_runtime=_Operations(), runtime_operations_coordinator=SimpleNamespace(due_turn_action_retry_records=list)),
        deferred_inbox=None,
        check_and_process_next_task=next_task,
    )
    coordinator = mailbox or _Mailbox([])
    host.get_runtime_coordinator = lambda: coordinator

    async def no_due_actions(_lane):
        return False

    host.drain_due_turn_action_outbox = no_due_actions
    host.start_parallel_lanes = partial(execution_lanes_runtime.start_parallel_lanes, host)

    @contextlib.asynccontextmanager
    async def scope(lane: str = MAIN_LANE):
        try:
            async with lanes.hold(lane):
                yield
        finally:
            # Like UniversalAgent.execution_scope, which reports the agent's
            # state after the release, so the worker ends a little later.
            await asyncio.sleep(0.01)

    host.execution_scope = scope
    lanes.on_release = partial(execution_lanes_runtime.release_lane, host)

    async def lane_of(_agent, task_id):
        return parallel_lane(task_id) if task_id else MAIN_LANE

    monkeypatch.setattr(execution_lanes_runtime, "lane_of", lane_of)
    monkeypatch.setattr(execution_lanes_runtime, "queued_parallel_lanes", lambda _manager: list(queued))
    return host


async def _stop(host: SimpleNamespace) -> None:
    host.should_exit.set()
    for timer in host.pending_work.timers:
        timer.cancel()
    tasks = [task for task in (*host.pending_work.owned_tasks, host.turn_execution.parallel_lanes.task) if task is not None]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
