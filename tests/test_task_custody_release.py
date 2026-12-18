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

from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.control_runtime import consume_handback_interrupt
from custom_agents.custody_loss import custody_moved, install_custody_listeners
from custom_agents.sdk.strands.turn_tool_stop import CUSTODY_LOST_REASON
from custom_agents.turn_failure_runtime import fail_task_after_turn_error
from ua_kernel.ports.turn_context import TaskWork


def _agent(running_task_id: str | None, held: set[str]) -> SimpleNamespace:
    listener: dict[str, object] = {}
    manager = SimpleNamespace(get_task_info=lambda task_id: object() if task_id in held else None, fail_task=AsyncMock(), runtime_snapshot_coordinator=SimpleNamespace(set_custody_lost_listener=lambda callback: listener.update(callback=callback)))
    return SimpleNamespace(
        id="worker_a",
        logger=logging.getLogger("custody-release-test"),
        stores=AgentStoreRegistry(),
        task_manager=manager,
        deferred_inbox=SimpleNamespace(on_custody_lost=None),
        # The turn running now (custom_agents.turn_registry), by its asyncio task.
        turn_execution=AgentTurnExecutionState(running_turns={object(): TaskWork(task_id=running_task_id)}),
        listener=listener,
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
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
    await asyncio.gather(*agent.protocol1.custody_release.interrupts.values())

    assert stops == [("taken", {"taken"}, CUSTODY_LOST_REASON)]
    # The stopped turn is a transfer: no cancellation record, consumed once.
    assert consume_handback_interrupt(agent, "taken")
    assert not consume_handback_interrupt(agent, "taken")
    # A late failure of the released task sends nothing; a task this agent holds fails as usual.
    assert custody_moved(agent, "taken", RuntimeError("task record missing"))
    assert not custody_moved(agent, "kept", RuntimeError("boom"))
    agent.stores.conversation_store = None
    await fail_task_after_turn_error(agent, "taken", None, RuntimeError("task record missing"))
    agent.task_manager.fail_task.assert_not_called()


def test_a_released_task_withdraws_its_access_requests_but_keeps_the_request_access(monkeypatch):
    """Regression (2026-10-17 review round 3): a task another agent took over kept its
    access request open in the person's Inbox, so the person could be asked twice.
    The request this agent's run waited on is withdrawn; access bound to the person's
    request stays, because the task goes on with its new holder."""
    from custom_agents import access_runtime
    from custom_agents.task_manager_ports import CUSTODY_MOVED_REASSIGNED

    withdrawn: list[tuple[str, str, str | None]] = []
    service = SimpleNamespace(
        store=SimpleNamespace(waiting_for_task=lambda team, agent_id, task_id: [SimpleNamespace(request_id="req_1")]),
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
        add_task_terminal_callback=lambda _callback: None,
        add_task_release_callback=released.append,
    )
    agent = SimpleNamespace(
        id="worker_1",
        team_id="team",
        is_team_lead=False,
        task_manager=manager,
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    access_runtime.register_task_access_cleanup(agent)
    (callback,) = released
    callback("T", CUSTODY_MOVED_REASSIGNED)

    assert [request_id for request_id, _why, _expected in withdrawn] == ["req_1"]
    assert "moved to another agent" in withdrawn[0][1]
    assert withdrawn[0][2] == "worker_1"
