"""Queue wakeups and background work have one owner, and shutdown waits for all of it."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentTurnExecutionState,
)
from custom_agents.pending_work_runtime import (
    close_pending_work,
    run_as_owned_task,
    schedule_pending_work,
    start_owned_task,
)


def _agent(**extra):
    agent = SimpleNamespace(
        id="lead",
        paused=False,
        is_executing=False,
        main_lane_busy=False,
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(
            task=None,
            timers=set(),
            owned_tasks=set(),
        ),
        turn_execution=AgentTurnExecutionState(),
        continue_pending_work=AsyncMock(),
        logger=logging.getLogger("test_pending_work_runtime"),
    )
    for key, value in extra.items():
        setattr(agent, key, value)
    return agent


@pytest.mark.asyncio
async def test_pending_work_coalesces_wakeups_and_joins_shutdown():
    entered, cleaning, release_cleanup = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def drain():
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release_cleanup.wait()

    agent = _agent(continue_pending_work=AsyncMock(side_effect=drain))
    schedule_pending_work(agent)
    original = agent.pending_work.task
    await entered.wait()
    schedule_pending_work(agent)
    assert agent.pending_work.task is original
    shutdown = asyncio.create_task(close_pending_work(agent))
    await cleaning.wait()
    try:
        assert not shutdown.done()
        assert agent.should_exit.is_set()
        schedule_pending_work(agent)
        assert agent.pending_work.task is original
    finally:
        release_cleanup.set()
        await asyncio.wait_for(shutdown, 2)
    assert agent.pending_work.task is None
    agent.continue_pending_work.assert_awaited_once()


@pytest.mark.asyncio
async def test_shutdown_cancels_and_joins_owned_tasks():
    started, cleaned = asyncio.Event(), asyncio.Event()

    async def send():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)  # cleanup that itself awaits is still joined
            cleaned.set()

    agent = _agent()
    task = start_owned_task(agent, send, name="send:one")
    assert task in agent.pending_work.owned_tasks
    await started.wait()
    await close_pending_work(agent)
    assert task.done() and cleaned.is_set()
    assert agent.pending_work.owned_tasks == set()


@pytest.mark.asyncio
async def test_no_owned_task_starts_once_the_agent_is_stopping(caplog):
    created = []

    def make():
        created.append(True)
        return asyncio.sleep(0)

    agent = _agent()
    agent.should_exit.set()
    with caplog.at_level(logging.WARNING, logger="test_pending_work_runtime"):
        assert start_owned_task(agent, make, name="send:late") is None
    assert created == []  # the coroutine is never created, so nothing is left unawaited
    assert "event=owned_task_refused" in caplog.text and "send:late" in caplog.text


@pytest.mark.asyncio
async def test_work_run_as_owned_returns_its_result_and_failure():
    agent = _agent()

    async def answer():
        assert asyncio.current_task() in agent.pending_work.owned_tasks  # shutdown would cancel it
        return 42

    async def fails():
        raise ConnectionError("broker unavailable")

    assert await run_as_owned_task(agent, answer(), name="answer") == 42
    with pytest.raises(ConnectionError):
        await run_as_owned_task(agent, fails(), name="fails")
    assert agent.pending_work.owned_tasks == set()
