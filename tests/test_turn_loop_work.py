"""A sync tool's asynchronous work runs on its turn's own loop and stops with the turn.

``custom_agents.turn_registry.run_on_turn_loop`` exists because a sync Strands
call made in a tool's worker thread runs on a fresh event loop in another
thread, where model clients bound to the turn's loop fail or retry (PR #114
review, finding 114-loop). These tests run the real ``start_turn`` and
``end_turn`` and call the tool in a worker thread, as Strands does.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import threading
from typing import Any

import pytest

from custom_agents import turn_registry
from custom_agents.turn_registry import end_turn, run_on_turn_loop, start_turn
from ua_kernel.turn_errors import TurnEnded
from custom_tools.runtime_context import task_work
from ua_kernel.ports.turn_context import TaskWork
from tests.task_work_support import turn_agent

_SEEN_BY_TOOL: contextvars.ContextVar[str | None] = contextvars.ContextVar("seen_by_tool", default=None)


@pytest.fixture(autouse=True)
def fast_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(turn_registry, "TURN_POLL_SECONDS", 0.01)


class _Probe:
    """A coroutine that records whether it ran, to check refused work never started and was closed."""

    def __init__(self) -> None:
        self.ran = False
        self.coroutine = self._body()

    async def _body(self) -> str:
        self.ran = True
        return "unused"

    def closed_unrun(self) -> bool:
        return not self.ran and inspect.getcoroutinestate(self.coroutine) == inspect.CORO_CLOSED


class _OwnerOnStoppedLoop:
    """A turn's owner whose event loop is not running."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def done(self) -> bool:
        return False

    def get_loop(self) -> asyncio.AbstractEventLoop:
        return self._loop


def _work_states() -> dict[str, Any]:
    """Each way a work record has no running turn, applied to a record of a running turn."""

    def handling_finished(agent, work):
        work.handling_finished = True

    def no_turn(agent, work):
        agent.turn_execution.running_turns.pop(work.turn_owner)
        work.turn_owner = None

    def removed_by_end_turn(agent, work):
        # end_turn removes the turn and puts the team model back before the runner finishes.
        agent.turn_execution.running_turns.pop(work.turn_owner)

    def replaced_by_a_later_turn(agent, work):
        agent.turn_execution.running_turns[work.turn_owner] = TaskWork(task_id=work.task_id, turn_owner=work.turn_owner)

    def stop_requested(agent, work):
        work.tool_stop.request("stopped by the test")

    return {
        "handling_finished": handling_finished,
        "no_turn": no_turn,
        "removed_by_end_turn": removed_by_end_turn,
        "replaced_by_a_later_turn": replaced_by_a_later_turn,
        "stop_requested": stop_requested,
    }


@pytest.mark.asyncio
async def test_work_outside_a_turn_is_refused_and_never_started():
    agent = turn_agent()
    probe = _Probe()

    with pytest.raises(TurnEnded, match="test-work was not started"):
        await asyncio.to_thread(run_on_turn_loop, agent, probe.coroutine, name="test-work")

    assert probe.closed_unrun()


@pytest.mark.asyncio
async def test_a_tool_thread_that_outlives_its_stopped_turn_is_refused():
    """The stopped-thread case of finding 114-failclosed: the turn ended while the tool still ran."""

    agent = turn_agent()
    turn_cancelled = threading.Event()
    outcome: dict[str, Any] = {}

    def lingering_tool() -> None:
        turn_cancelled.wait(5)
        probe = _Probe()
        try:
            run_on_turn_loop(agent, probe.coroutine, name="test-work")
        except TurnEnded as exc:
            outcome["error"] = exc
        outcome["closed_unrun"] = probe.closed_unrun()

    async def turn() -> None:
        start_turn(agent, "task-a")
        try:
            await asyncio.to_thread(lingering_tool)
        finally:
            end_turn(agent)

    # The task's handling is still open (handling_finished is False): only the turn ended.
    with task_work("task-a") as work:
        owner = asyncio.create_task(turn())
        await asyncio.sleep(0.05)
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner
        turn_cancelled.set()
        for _ in range(500):
            if outcome:
                break
            await asyncio.sleep(0.01)
        assert work.handling_finished is False

    assert isinstance(outcome.get("error"), TurnEnded)
    assert outcome["closed_unrun"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["tool_stop", "owner_cancelled"])
async def test_a_stop_while_the_work_runs_cancels_it_on_the_turns_loop(stop):
    agent = turn_agent()
    started = asyncio.Event()
    seen: dict[str, Any] = {}

    async def slow_work() -> str:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            seen["cancelled_on_loop"] = True
            raise
        return "unused"

    def tool() -> None:
        try:
            run_on_turn_loop(agent, slow_work(), name="test-work")
        except TurnEnded as exc:
            seen["error"] = exc
            seen["owned_after"] = set(agent.pending_work.owned_tasks)

    async def turn() -> None:
        tool_stop = start_turn(agent, "task-a")
        thread = asyncio.create_task(asyncio.to_thread(tool))
        try:
            await started.wait()
            if stop == "tool_stop":
                tool_stop.request("stopped by the test")
            else:
                asyncio.current_task().cancel()
            await asyncio.shield(thread)
        finally:
            end_turn(agent)
            await thread

    with task_work("task-a"):
        owner = asyncio.create_task(turn())
        await asyncio.gather(owner, return_exceptions=True)

    assert isinstance(seen.get("error"), TurnEnded)
    assert seen["cancelled_on_loop"] is True
    assert seen["owned_after"] == set()
