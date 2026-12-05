"""An agent stops running a task another agent took over (custom_agents.custody_loss).

The snapshot coordinator drops a taken-over task at the old holder's next save
(tests/test_task_custody.py); these tests cover what the agent does next: stop
the running turn as a transfer and send no failure reply for the task.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_tools.runtime_context import TaskWork
from custom_agents.control_runtime import _interrupt_active_execution, consume_handback_interrupt, handle_interrupted_turn
from custom_agents.custody_loss import custody_moved, install_custody_listeners
from custom_agents.sdk.strands.turn_tool_stop import CUSTODY_LOST_REASON
from custom_agents.turn_failure_runtime import fail_task_after_turn_error
from custom_tools.tool_stop import ToolStop


def _agent(running_task_id: str | None, held: set[str]) -> SimpleNamespace:
    listener: dict[str, object] = {}
    manager = SimpleNamespace(
        set_custody_lost_listener=lambda callback: listener.update(callback=callback),
        get_task_info=lambda task_id: object() if task_id in held else None,
        fail_task=AsyncMock(),
    )
    return SimpleNamespace(
        id="worker_a",
        _logger=logging.getLogger("custody-release-test"),
        task_manager=manager,
        deferred_inbox=SimpleNamespace(on_custody_lost=None),
        # The turn running now (custom_agents.turn_registry), by its asyncio task.
        _running_turns={object(): TaskWork(task_id=running_task_id)},
        listener=listener,
    )


@pytest.mark.asyncio
async def test_a_released_running_turn_is_stopped_as_a_transfer_without_a_reply():
    agent = _agent("taken", held={"kept"})
    stops: list[tuple[str, set[str]]] = []

    async def interrupt_turn(_agent, *, root_task_id, graph_task_ids, reason):
        stops.append((root_task_id, set(graph_task_ids), reason))
        return asyncio.current_task()

    install_custody_listeners(agent, interrupt_turn=interrupt_turn)
    # The coordinator calls the listener on the storage thread.
    caller = threading.Thread(target=agent.listener["callback"], args=(("taken",),))
    caller.start()
    caller.join()
    for _ in range(20):
        await asyncio.sleep(0)
        if stops:
            break
    await asyncio.gather(*agent._custody_release.interrupts.values())

    assert stops == [("taken", {"taken"}, CUSTODY_LOST_REASON)]
    # The stopped turn is a transfer: no cancellation record, consumed once.
    assert consume_handback_interrupt(agent, "taken")
    assert not consume_handback_interrupt(agent, "taken")
    # A late failure of the released task sends nothing; a task this agent holds fails as usual.
    assert custody_moved(agent, "taken", RuntimeError("task record missing"))
    assert not custody_moved(agent, "kept", RuntimeError("boom"))
    agent._conversation_store = None
    await fail_task_after_turn_error(agent, "taken", None, RuntimeError("task record missing"))
    agent.task_manager.fail_task.assert_not_called()


@pytest.mark.asyncio
async def test_an_interrupted_released_turn_records_no_cancellation():
    agent = _agent("taken", held=set())
    install_custody_listeners(agent, interrupt_turn=AsyncMock(return_value=None))
    agent._custody_release.interrupting_task_ids.add("taken")
    agent._cancel_task_tree_locally = AsyncMock()
    await handle_interrupted_turn(agent, task_id="taken", task_info=None)
    agent._cancel_task_tree_locally.assert_not_called()


@pytest.mark.asyncio
async def test_a_task_this_agent_holds_again_is_its_own():
    """A redelivered request or a handed-back task it picked up again fails as usual."""
    agent = _agent(None, held=set())
    install_custody_listeners(agent, interrupt_turn=AsyncMock(return_value=None))
    agent.listener["callback"](("t1",))
    await asyncio.sleep(0)
    assert custody_moved(agent, "t1", RuntimeError())
    agent.task_manager.get_task_info = lambda task_id: object()
    assert not custody_moved(agent, "t1", RuntimeError())
    agent.task_manager.get_task_info = lambda task_id: None
    assert not custody_moved(agent, "t1", RuntimeError())  # it left the released set


@pytest.mark.asyncio
async def test_separate_custody_losses_stop_each_turn_while_another_is_cleaning_up():
    cleanup_started = {name: asyncio.Event() for name in ("first", "second")}
    finish_cleanup = asyncio.Event()

    async def run_turn(name):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if name in cleanup_started:
                cleanup_started[name].set()
            if name == "first":
                await finish_cleanup.wait()
            raise

    turns = {name: asyncio.create_task(run_turn(name)) for name in ("first", "second", "kept")}
    stops = {name: ToolStop(agent_id="worker_a", task_id=name) for name in turns}
    agent = _agent(None, held={"kept"})
    agent._running_turns = {
        turn: TaskWork(task_id=name, turn_owner=turn, tool_stop=stops[name])
        for name, turn in turns.items()
    }
    install_custody_listeners(agent, interrupt_turn=_interrupt_active_execution)
    try:
        await asyncio.sleep(0)
        agent.listener["callback"](("first",))
        await asyncio.wait_for(cleanup_started["first"].wait(), 2)
        agent.listener["callback"](("second",))
        await asyncio.wait_for(cleanup_started["second"].wait(), 2)
        # A duplicate notification must not cancel the first turn's cleanup again.
        agent.listener["callback"](("first",))
        await asyncio.sleep(0)
        assert not turns["first"].done()
        assert stops["first"].reason == stops["second"].reason == CUSTODY_LOST_REASON
        assert not turns["kept"].done() and not stops["kept"].is_requested()

        finish_cleanup.set()
        await asyncio.wait_for(asyncio.gather(*agent._custody_release.interrupts.values()), 2)
        assert turns["first"].cancelled() and turns["second"].cancelled()
        assert not agent._custody_release.interrupts
        for name in ("first", "second"):
            assert consume_handback_interrupt(agent, name)
            assert not consume_handback_interrupt(agent, name)
    finally:
        finish_cleanup.set()
        for turn in turns.values():
            if not turn.done():
                turn.cancel()
        await asyncio.gather(*turns.values(), return_exceptions=True)


def test_a_released_task_withdraws_its_access_requests_but_keeps_the_request_access(monkeypatch):
    """Regression (2026-10-17 review round 3): a task another agent took over kept its
    access request open in the person's Inbox, so the person could be asked twice.
    The request this agent's run waited on is withdrawn; access bound to the person's
    request stays, because the task goes on with its new holder."""
    from custom_agents import access_runtime

    withdrawn: list[tuple[str, str, str | None]] = []
    service = SimpleNamespace(
        store=SimpleNamespace(
            waiting_for_task=lambda team, task_id, *, agent_id=None, agent_type=None: (
                [SimpleNamespace(request_id="req_1")] if agent_id == "worker_1" and task_id == "T" else []
            )
        ),
        end_task_grants=lambda ids: pytest.fail("a released task must not end the request's access"),
    )
    requests = SimpleNamespace(
        service=service,
        withdraw=lambda request_id, why, expected_requester_agent_id=None: withdrawn.append(
            (request_id, why, expected_requester_agent_id)
        ),
    )
    monkeypatch.setattr(access_runtime, "runtime_requests", lambda _agent: requests)
    released: list = []
    manager = SimpleNamespace(
        add_task_terminal_callback=lambda _callback: None, add_task_release_callback=released.append,
    )
    agent = SimpleNamespace(id="worker_1", team_id="team", is_team_lead=False, task_manager=manager)

    access_runtime.register_task_access_cleanup(agent)
    (callback,) = released
    callback("T")

    assert [request_id for request_id, _why, _expected in withdrawn] == ["req_1"]
    assert "moved to another agent" in withdrawn[0][1]
    assert withdrawn[0][2] == "worker_1"


def test_ended_and_released_task_cleanup_clears_tool_call_memory_and_withdraws_requests(monkeypatch):
    """Combined PR #257 + PR #258 cleanup: clears per-call tool-call memory and withdraws waiting requests."""
    import contextvars
    from custom_agents import access_runtime
    from custom_messages.contracts.task_v1 import ProgressState
    from custom_tools import runtime_context as rc

    lookup_calls: list[tuple[str, str, str | None, str | None]] = []
    withdrawn: list[tuple[str, str, str | None]] = []

    def _waiting_for_task(team, task_id, *, agent_id=None, agent_type=None):
        lookup_calls.append((team, task_id, agent_id, agent_type))
        return [SimpleNamespace(request_id=f"req_{task_id}")]

    service = SimpleNamespace(
        store=SimpleNamespace(waiting_for_task=_waiting_for_task),
        end_task_grants=lambda _ids: [],
    )
    requests = SimpleNamespace(
        service=service,
        withdraw=lambda request_id, why, expected_requester_agent_id=None: withdrawn.append(
            (request_id, why, expected_requester_agent_id)
        ),
    )
    monkeypatch.setattr(access_runtime, "runtime_requests", lambda _agent: requests)
    agent = SimpleNamespace(
        id="worker_1",
        team_id="team",
        named_agent_type="WebResearchAgent",
        is_team_lead=False,
        task_manager=SimpleNamespace(get_task_info=lambda _tid: None),
    )

    ended_scope = contextvars.copy_context().run(rc.begin_tool_call, "task-end")
    released_scope = contextvars.copy_context().run(rc.begin_tool_call, "task-rel")
    other_scope = contextvars.copy_context().run(rc.begin_tool_call, "task-other")
    try:
        assert ended_scope.call_token in rc._active_tool_calls
        assert released_scope.call_token in rc._active_tool_calls

        access_runtime._clean_up_ended_task(agent, "task-end", ProgressState.COMPLETED)
        assert ended_scope.call_token not in rc._active_tool_calls
        assert released_scope.call_token in rc._active_tool_calls
        assert other_scope.call_token in rc._active_tool_calls

        access_runtime._clean_up_released_task(agent, "task-rel")
        assert released_scope.call_token not in rc._active_tool_calls
        assert other_scope.call_token in rc._active_tool_calls

        # Task end withdraws by agent_type (PR #258); custody release withdraws by agent_id.
        assert lookup_calls == [
            ("team", "task-end", None, "WebResearchAgent"),
            ("team", "task-rel", "worker_1", None),
        ]
        assert [rid for rid, _why, _expected in withdrawn] == ["req_task-end", "req_task-rel"]
        assert [expected for _rid, _why, expected in withdrawn] == [None, "worker_1"]
    finally:
        rc.forget_task_tool_calls("task-end")
        rc.forget_task_tool_calls("task-rel")
        rc.forget_task_tool_calls("task-other")


@pytest.mark.parametrize("early_return", ["empty_team", "auth_off"])
@pytest.mark.parametrize("cleanup_kind", ["ended", "released"])
def test_cleanup_clears_tool_call_memory_on_early_return(monkeypatch, early_return: str, cleanup_kind: str):
    """C02: forget_task_tool_calls runs even when withdraw_waiting_requests returns None (empty team_id or auth off)."""
    from custom_agents import access_runtime
    from custom_messages.contracts.task_v1 import ProgressState
    from custom_tools import runtime_context as rc

    auth_off_calls = 0
    if early_return == "empty_team":
        monkeypatch.setattr(
            access_runtime,
            "runtime_requests",
            lambda _agent: pytest.fail("runtime_requests must not be called when team_id is empty"),
        )
        team_id = ""
    else:

        def _auth_off(_agent):
            nonlocal auth_off_calls
            auth_off_calls += 1
            raise access_runtime.AuthorizationOff("authorization disabled")

        monkeypatch.setattr(access_runtime, "runtime_requests", _auth_off)
        team_id = "team"

    agent = SimpleNamespace(
        id="worker_1",
        team_id=team_id,
        named_agent_type="WebResearchAgent",
        is_team_lead=False,
        task_manager=SimpleNamespace(get_task_info=lambda _tid: None),
    )
    task_id = f"task-{cleanup_kind}-{early_return}"
    scope = rc.begin_tool_call(task_id)
    try:
        assert scope.call_token in rc._active_tool_calls
        if cleanup_kind == "ended":
            access_runtime._clean_up_ended_task(agent, task_id, ProgressState.FAILED)
        else:
            access_runtime._clean_up_released_task(agent, task_id)
        assert scope.call_token not in rc._active_tool_calls
        assert auth_off_calls == (1 if early_return == "auth_off" else 0)
    finally:
        rc.forget_task_tool_calls(task_id)


def test_withdraw_waiting_requests_logs_skipped_rebound_request(monkeypatch, caplog):
    """C08: a HandDownRefused during late custody-move release emits a structured info log."""
    from access_control.decisions import HandDownRefused
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents import access_runtime
    from storage.access_repository import REQUEST_MOVED_REFUSAL

    def _refuse(request_id, *, why, expected_requester_agent_id=None):
        raise HandDownRefused(REQUEST_MOVED_REFUSAL.format(request_id=request_id))

    requests = SimpleNamespace(
        service=SimpleNamespace(
            store=SimpleNamespace(
                waiting_for_task=lambda team, task_id, *, agent_id=None, agent_type=None: [
                    SimpleNamespace(request_id="req_rebound_1")
                ]
            )
        ),
        withdraw=_refuse,
    )
    monkeypatch.setattr(access_runtime, "runtime_requests", lambda _agent: requests)
    agent = SimpleNamespace(id="worker_old", team_id="team")

    with caplog.at_level(logging.INFO, logger=access_runtime.__name__):
        access_runtime.withdraw_waiting_requests(agent, "task-rebound", why=CUSTODY_MOVE_WITHDRAWAL_REASON)

    assert any(
        "event=access_request_withdraw_skipped" in rec.message
        and "request_id=req_rebound_1" in rec.message
        and "task_id=task-rebound" in rec.message
        and "moved to another agent and was not withdrawn" in rec.message
        for rec in caplog.records
    ), [rec.message for rec in caplog.records]
