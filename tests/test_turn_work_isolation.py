"""Each turn reads its task, person model and Strands agent from its own work record.

An agent may run several model turns at once (threads started with Launch
parallel thread). Nothing a turn reads may come from agent-wide "current"
state, or it gets the task, person, grants and model of whichever turn
started last (custom_tools.runtime_context.TaskWork).
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from custom_agents import control_runtime
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
)
from custom_agents.person_model_runtime import active_bundle
from custom_agents.strands_parts import StrandsParts
from custom_agents.tool_loading import LoadedTools
from custom_agents.turn_registry import running_turn_task_ids, running_turn_works
from custom_tools.runtime_context import active_task_context, bound_task_id, task_work
from custom_agents.turn_registry import end_turn, start_turn


class TurnHost(SimpleNamespace):
    """The agent's own turn bookkeeping, without a model or transport."""

    def running_turn_works(self):
        return running_turn_works(self)

    def running_turn_task_ids(self):
        return running_turn_task_ids(self)


def _parts(generation: int = 0) -> StrandsParts:
    return StrandsParts(
        agent=SimpleNamespace(messages=[], model="team-model"),
        loaded=LoadedTools(),
        sync=None,
        generation=generation,
    )


def _host(*, current_task_id: str | None = None) -> TurnHost:
    main = _parts()
    tasks = {
        task_id: SimpleNamespace(meta=SimpleNamespace(conversation_id=f"conversation-{task_id}"))
        for task_id in ("task-a", "task-b", "task-main")
    }
    return TurnHost(
        id="agent-1",
        logger=logging.getLogger("test_turn_work_isolation"),
        turn_execution=AgentTurnExecutionState(running_turns={}),
        strands_runtime=AgentStrandsRuntimeState(
            strands_parts=main,
            strands_agent=main.agent,
            strands_generation=0,
            strands_model="team-model",
        ),
        task_manager=SimpleNamespace(get_task_info=tasks.get, current_task_id=current_task_id),
    )


@pytest.mark.asyncio
async def test_overlapping_handlings_each_read_their_own_task_in_hooks_and_threads():
    host = _host(current_task_id="task-main")
    both_bound = asyncio.Barrier(2)
    seen: dict[str, tuple] = {}

    async def handle(task_id: str) -> None:
        with task_work(task_id):
            await both_bound.wait()
            in_thread = await asyncio.to_thread(bound_task_id)
            in_child = await asyncio.create_task(asyncio.sleep(0, result=bound_task_id()))
            task, meta = active_task_context(host)
            seen[task_id] = (bound_task_id(), in_thread, in_child, task, meta.conversation_id)

    await asyncio.gather(handle("task-a"), handle("task-b"))

    assert seen == {
        "task-a": ("task-a", "task-a", "task-a", "task-a", "conversation-task-a"),
        "task-b": ("task-b", "task-b", "task-b", "task-b", "conversation-task-b"),
    }


@pytest.mark.asyncio
async def test_a_stop_reaches_only_the_turns_of_its_task_graph():
    host = _host()
    started = {task_id: asyncio.Event() for task_id in ("task-a", "task-b")}
    release_b = asyncio.Event()

    async def turn(task_id: str, release: asyncio.Event) -> str:
        with task_work(task_id):
            start_turn(host, task_id)
            try:
                started[task_id].set()
                await release.wait()
                return "finished"
            finally:
                end_turn(host)

    turn_a = asyncio.create_task(turn("task-a", asyncio.Event()))
    turn_b = asyncio.create_task(turn("task-b", release_b))
    await asyncio.gather(*(event.wait() for event in started.values()))
    assert sorted(host.running_turn_task_ids()) == ["task-a", "task-b"]

    stopped = await control_runtime._interrupt_active_execution(
        host, root_task_id="task-a", graph_task_ids={"task-a"}, reason="task_stopped"
    )

    assert stopped is not None and stopped.task_id == "task-a"
    assert stopped.tool_stop.is_requested()
    assert turn_a.cancelled()
    assert not turn_b.done()
    assert host.running_turn_task_ids() == ["task-b"]
    release_b.set()
    assert await turn_b == "finished"
    assert host.turn_execution.running_turns == {}


@pytest.mark.asyncio
async def test_background_work_started_in_a_turn_runs_without_that_turns_task_lane_or_model():
    """Regression (PR #57 review): the queue drain and retry timers copied the context of the
    turn that started them, so a drain replayed another request's saved delegation as a child
    of that turn's request."""

    from custom_agents import pending_work_runtime
    from custom_agents.execution_lanes_runtime import ParallelLanes
    from custom_tools.runtime_context import get_agent_ref, set_agent_ref
    from runtime_hosting.agent_execution import AgentExecutionLanes, current_lane

    seen: list[tuple[str, object, object, object]] = []

    class Host(SimpleNamespace):
        async def continue_pending_work(self) -> bool:
            seen.append(("drain", bound_task_id(), current_lane(), get_agent_ref()))
            return True

    host = Host(
        id="lead",
        paused=False,
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(
            requested=False,
            task=None,
            timers=set(),
            failures=0,
            retry=None,
            owned_tasks=set(),
        ),
        turn_execution=AgentTurnExecutionState(parallel_lanes=ParallelLanes()),
        task_manager=SimpleNamespace(parallel_lanes_enabled=False),
        main_lane_busy=False,
        logger=logging.getLogger("test_turn_work_isolation"),
    )
    set_agent_ref(host)
    lanes = AgentExecutionLanes()
    async with lanes.hold("parallel:task_A"):
        with task_work("task_A") as work:
            work.person_model = object()
            pending_work_runtime.wake_pending_work_after(host, 0.01)
            pending_work_runtime.schedule_pending_work(host)
            assert active_bundle(host) is work.person_model
    await asyncio.sleep(0.05)

    assert seen == [("drain", None, None, host), ("drain", None, None, host)], "the agent reference is kept"
    assert active_bundle(host) is None
    # A record whose handling finished never lends its person's model.
    assert work.handling_finished
    with task_work("task_B") as other:
        other.person_model = object()
        other.handling_finished = True
        assert active_bundle(host) is None
