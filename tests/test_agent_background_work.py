"""An agent's background work is owned, joined at shutdown, and stops once exit is requested.

Before 2026-10-17 a ``resume`` control message, scheduler enqueues and outbox
retries each started their own drain with a bare ``asyncio.create_task``.
Shutdown did not wait for them, so a continuation could write task state or
publish after the transport had closed.
"""

from __future__ import annotations

import asyncio
import logging
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
)
from custom_agents.pending_work_runtime import close_pending_work
from ua_kernel.task_errors import AgentStopping
from custom_agents.strands_agent import UniversalAgent
from custom_agents.agent_coroutine_runtime import run_agent_coroutine
from tests.broker_access_support import forget_task_context_keys


def _stopping_agent(**extra):
    agent = SimpleNamespace(
        id="agent_stopping",
        team_id=None,
        paused=False,
        is_executing=False,
        main_lane_busy=False,  # the main lane (runtime_hosting.agent_execution)
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(
            task=None,
            timers=set(),
            owned_tasks=set(),
        ),
        turn_execution=AgentTurnExecutionState(),
        _local_schedule_task=None,
        _self_refresh_task=None,
        _scheduler_task=None,
        logger=logging.getLogger("test_agent_background_work"),
        refresh_self_agent_state=AsyncMock(),
        stores=AgentStoreRegistry(agent_state_store=None),
    )
    agent._cancel_scheduler_pass = lambda: UniversalAgent._cancel_scheduler_pass(agent)
    for key, value in extra.items():
        setattr(agent, key, value)
    return agent


@pytest.mark.asyncio
async def test_resume_continuation_is_joined_before_transport_close():
    events: list[str] = []
    started = asyncio.Event()

    async def resumed_turn():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            events.append("turn_stopped")
            raise
        events.append("turn_wrote_state")

    agent = _stopping_agent(paused=True, continue_pending_work=resumed_turn)
    await UniversalAgent.resume(agent)
    await started.wait()

    async def close_transport():
        events.append("transport_closed")

    await UniversalAgent._cleanup_nats_runtime_on_exit(agent, SimpleNamespace(close=close_transport))

    assert events == ["turn_stopped", "transport_closed"]
    leftovers = [task for task in asyncio.all_tasks() if task.get_name().startswith("pending-work:")]
    assert all(task.done() for task in leftovers)


@pytest.fixture
def scheduled_world(tmp_path, monkeypatch):
    """A manager and a worker sharing a schedule store; the cached signing keys are forgotten after."""
    from tests import scheduled_run_support as runs

    yield runs.build_world(tmp_path, monkeypatch)
    forget_task_context_keys()


def _tool_agent(loop):
    return SimpleNamespace(
        id="agent_tools",
        turn_execution=AgentTurnExecutionState(runtime_loop=loop),
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(
            task=None,
            timers=set(),
            owned_tasks=set(),
        ),
        logger=logging.getLogger("test_agent_background_work"),
    )


async def _send_from_tool_thread(agent, coroutine, **kwargs):
    """Call the send helper from a worker thread, as Strands runs a sync tool."""
    return await asyncio.to_thread(run_agent_coroutine, agent, coroutine, **kwargs)


@pytest.mark.asyncio
async def test_shutdown_cancels_and_joins_a_tool_send_in_progress():
    agent = _tool_agent(asyncio.get_running_loop())
    sending, stopped = asyncio.Event(), []

    async def slow_send():
        sending.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            stopped.append(True)
            raise

    def tool() -> Exception | None:
        try:
            run_agent_coroutine(agent, slow_send())
        except Exception as exc:  # what the tool's own error handling receives
            return exc
        return None

    seen = asyncio.create_task(asyncio.to_thread(tool))
    await asyncio.wait_for(sending.wait(), 5)
    assert len(agent.pending_work.owned_tasks) == 1
    await close_pending_work(agent)
    assert stopped == [True] and agent.pending_work.owned_tasks == set()
    error = await seen  # the tool reports the send as not done, and says why
    assert isinstance(error, AgentStopping)
    assert str(error) == "the agent is shutting down, so the message was not sent"


# -- owned work and a deferred message's hand-off (main's DeferredHandoff rule) --


@pytest.mark.asyncio
@pytest.mark.parametrize("owned_by", ["start_owned_task", "tool_send"])
async def test_a_save_by_owned_work_started_during_a_dispatch_does_not_take_the_message(tmp_path, owned_by):
    """Only the dispatching task's own save may take a waiting message (``DeferredHandoff``).

    Owned work runs as its own asyncio task: ``start_owned_task`` creates one,
    and a tool's send runs in a task the tool thread starts on the agent loop.
    Both copy the dispatch's context, so only the task check
    (``submitting_task``) keeps their saves from the hand-off. Here the owned
    work admits the message's own task, the one save that would take the
    message out of the deferred row, and then the dispatch fails: the message
    must stay in the deferred row for the retry.
    """
    from custom_agents.pending_work_runtime import start_owned_task
    from tests.test_custody_loss import OLD, admit, deferred_ids, held_and_deferred

    task_manager, inbox = await held_and_deferred(tmp_path)
    agent = _tool_agent(asyncio.get_running_loop())

    async def admit_the_message_task():
        # The lane copies an operation's arguments, so the manager goes in the operation itself.
        await task_manager.operations_runtime.run(partial(admit, task_manager, "m1"))

    async def dispatch(_envelope):
        if owned_by == "start_owned_task":
            await start_owned_task(agent, admit_the_message_task, name="owned:admit")
        else:
            await _send_from_tool_thread(agent, admit_the_message_task())
        raise RuntimeError("handling failed after the owned work saved")

    assert await inbox.drain(dispatch=dispatch, available=lambda: True) is False
    assert deferred_ids(task_manager.runtime_state_store, OLD) == ["m1"]
    assert [item.msg_content.task_id for item in inbox.messages] == ["m1"]
    assert agent.pending_work.owned_tasks == set()
