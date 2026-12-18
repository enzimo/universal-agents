"""A previous owner that is still running releases work another agent took over.

Real SQLite snapshot stores and two real task managers sharing them, as two
agent processes would. Before 2026-10-17 the previous owner's next save wrote
its row again, so two agents held and ran the same task (probe: the replacement
and the old startup agent both held ``work``, and a later merge kept the older
copy). Now its save is refused, it forgets the work without saving or replying,
and it keeps taking new work.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentStrandsRuntimeState,
)
from custom_agents.control_runtime import (
    _interrupt_active_execution,
    consume_handback_interrupt,
)
from custom_agents.custody_loss import install_custody_listeners
from custom_agents.deferred_message_runtime import (
    _CURRENT_HANDOFF,
    DeferredHandoff,
    DeferredInboxOwner,
    DeferredMessageInbox,
)
from custom_agents.sdk.strands.turn_tool_stop import CUSTODY_LOST_REASON
from custom_agents.task_manager import TaskManager
from custom_agents.turn_failure_runtime import fail_task_after_turn_error
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.tool_stop import ToolStop
from storage.runtime_custody import RuntimeCustodyLost, RuntimeRecoveryConflict
from tests.task_work_support import TurnHost, register_turn
from tests.test_deferred_message_inbox import _envelope

OLD, NEW = "startup_old", "replacement"


def manager(tmp_path, owner: str) -> TaskManager:
    task_manager = TaskManager(db_path=str(tmp_path / "runtime.db"))
    task_manager.set_owner_identity(
        agent_id=owner, agent_name=owner, team_id="team", named_agent_type="ResearchAgent"
    )
    return task_manager


def admit(task_manager: TaskManager, task_id: str) -> None:
    assert task_manager.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Compare reports"),
        MessageHeader(),
        MessageMeta(),
        owner_person_id=None,
    )


def holders(task_manager: TaskManager) -> dict[str, list[str]]:
    rows = task_manager.runtime_state_store.peek_task_runtime_by_team("team")
    return {
        row.owner_agent_id: sorted(t.task_id for t in decode_runtime_snapshot(row.runtime_state_json).tasks)
        for row in rows
    }


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def test_a_still_running_previous_owner_cannot_duplicate_a_task_after_takeover(tmp_path, caplog):
    old = manager(tmp_path, OLD)
    admit(old, "work")
    new = manager(tmp_path, NEW)
    new.runtime_snapshot_coordinator.restore_runtime_state_for_owner_ids([OLD])
    released: list[tuple[str, ...]] = []
    old.runtime_snapshot_coordinator.set_custody_lost_listener(released.append)

    # The old owner keeps working; its next state change finds its row gone.
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeCustodyLost):
        old.update_main_task_state("work", ProgressState.IN_PROGRESS, now())
    assert released == [("work",)]
    assert old.list_task_infos() == []
    assert holders(old) == {NEW: ["work"]}
    assert any("event=runtime_custody_lost" in record.getMessage() for record in caplog.records)

    # It keeps taking new work, saved in a new row of its own.
    admit(old, "next")
    assert holders(old) == {NEW: ["work"], OLD: ["next"]}

    # A later takeover of both finds no task held twice.
    later = manager(tmp_path, "later")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        later.runtime_snapshot_coordinator.restore_runtime_state_for_owner_ids([OLD, NEW])
    assert sorted(info.task.task_id for info in later.list_task_infos()) == ["next", "work"]
    assert not [r for r in caplog.records if getattr(r, "reason", None) == "duplicate"]


def agent_for(task_manager: TaskManager, inbox: DeferredMessageInbox) -> TurnHost:
    return TurnHost(
        id=OLD,
        task_manager=task_manager,
        deferred_inbox=inbox,
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        send_task_error_response=AsyncMock(),
        logger=logging.getLogger("test.custody_loss"),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=None),
        protocol1=AgentProtocol1Collaborators(
            custody_release=None,
            lease_loss_wind_down=None,
        ),
    )


def inbox_for(owner: str, task_manager: TaskManager) -> DeferredMessageInbox:
    return DeferredMessageInbox(
        owner=DeferredInboxOwner(owner, owner, "team", "ResearchAgent"),
        repository=task_manager.runtime_state_store,
        is_execution_cancelled=AsyncMock(return_value=False),
        logger=logging.getLogger("test.custody_loss.inbox"),
    )


@pytest.mark.asyncio
async def test_custody_loss_stops_the_running_turn_without_a_handback_or_a_failure_reply(tmp_path):
    old = manager(tmp_path, OLD)
    agent = agent_for(old, inbox_for(OLD, old))
    install_custody_listeners(agent, interrupt_turn=_interrupt_active_execution)
    await old.operations_runtime.run(partial(admit, old, "work"))
    task_info = old.get_task_info("work")
    turn = asyncio.create_task(asyncio.sleep(60))
    turn_stop = ToolStop(agent_id=OLD, task_id="work")
    register_turn(agent, "work", turn, turn_stop)
    manager(tmp_path, NEW).runtime_snapshot_coordinator.restore_runtime_state_for_owner_ids([OLD])

    with pytest.raises(RuntimeCustodyLost):
        await old.operations_runtime.run(old.update_main_task_state, "work", ProgressState.IN_PROGRESS, now())
    await asyncio.sleep(0)
    await asyncio.gather(*agent.protocol1.custody_release.interrupts.values())
    assert turn.cancelled()
    # The turn's running commands were asked to stop, with the custody reason.
    assert turn_stop.is_requested()
    assert turn_stop.reason == CUSTODY_LOST_REASON
    # The interrupted turn is a transfer: no cancellation record, consumed once.
    assert consume_handback_interrupt(agent, "work") is True
    assert consume_handback_interrupt(agent, "work") is False

    # A turn of the released task that fails afterwards is not failed or answered here.
    await fail_task_after_turn_error(agent, "work", task_info, RuntimeError("provider timed out"))
    agent.send_task_error_response.assert_not_awaited()
    agent.team_comms.send_message.assert_not_awaited()
    assert holders(old) == {NEW: ["work"]}


@pytest.mark.asyncio
async def test_the_deferred_inbox_refuses_to_recreate_taken_over_messages(tmp_path):
    old_manager = manager(tmp_path, OLD)
    old_inbox = inbox_for(OLD, old_manager)
    released: list[int] = []
    old_inbox.on_custody_lost = released.append
    await old_inbox.admit(_envelope("first"))
    new_inbox = inbox_for(NEW, old_manager)
    assert await new_inbox.restore_owners([OLD])

    with pytest.raises(RuntimeCustodyLost):
        await old_inbox.admit(_envelope("second"))
    assert released == [1] and len(old_inbox) == 0
    repository = old_manager.runtime_state_store
    assert repository.load_deferred_messages_by_owner(OLD) == []
    assert len(repository.load_deferred_messages_by_owner(NEW)) == 1

    # The refused message was never accepted; a redelivery makes a new row.
    await old_inbox.admit(_envelope("second"))
    assert len(repository.load_deferred_messages_by_owner(OLD)) == 1


# -- review 2026-10-17: a refused admission and tasks this agent holds again ------


def test_a_new_request_refused_by_the_custody_check_is_admitted_on_redelivery(tmp_path):
    """The first save after the takeover is a new request: it was never saved here."""
    old = manager(tmp_path, OLD)
    admit(old, "work")
    manager(tmp_path, NEW).runtime_snapshot_coordinator.restore_runtime_state_for_owner_ids([OLD])
    released: list[tuple[str, ...]] = []
    old.runtime_snapshot_coordinator.set_custody_lost_listener(released.append)
    with pytest.raises(RuntimeCustodyLost):  # not a KeyError from the admission rollback
        admit(old, "next")
    assert released == [("work",)]
    admit(old, "next")  # the request is redelivered
    assert holders(old) == {NEW: ["work"], OLD: ["next"]}


def failing_agent(task_manager: TaskManager, monkeypatch) -> SimpleNamespace:
    from custom_agents.agent_runtime_state import AgentStoreRegistry

    agent = agent_for(task_manager, inbox_for(OLD, task_manager))
    agent.notify_context_after_turn = AsyncMock()
    agent.stores = AgentStoreRegistry()
    agent.team_id, agent.named_agent_type = "team", "ResearchAgent"
    monkeypatch.setattr("custom_agents.conversation_runtime.finalize_conversation_turn", AsyncMock())
    return agent


# -- review 2026-10-17 (F1): deferred messages move into the task row once -----------


def deferred_ids(repository, owner):
    return [
        item["msg_content"]["task_id"]
        for row in repository.load_deferred_messages_by_owner(owner)
        for item in json.loads(row.messages_json)
    ]


async def taken_over_deferred(tmp_path, ids, *, old_had_task):
    """The old owner defers ``ids``; a new agent takes its task row and deferred row over."""
    old = manager(tmp_path, OLD)
    if old_had_task:
        admit(old, "running")
    old_inbox = inbox_for(OLD, old)
    for task_id in ids:
        await old_inbox.admit(_envelope(task_id))
    new = manager(tmp_path, NEW)
    if old_had_task:
        new.runtime_snapshot_coordinator.restore_runtime_state_for_owner_ids([OLD])
    new_inbox = inbox_for(NEW, new)
    assert await new_inbox.restore_owners([OLD])
    return old, old_inbox, new, new_inbox


def dispatcher(task_manager, runs):
    async def dispatch(envelope):
        admit(task_manager, envelope.msg_content.task_id)
        runs.append(envelope.msg_content.task_id)

    return dispatch


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [["m1"], ["m1", "m2"]])
@pytest.mark.parametrize("old_noticed_first", [False, True])
async def test_a_deferred_message_never_runs_twice_across_a_takeover(tmp_path, ids, old_noticed_first, caplog):
    """The reviewer's probe: every variant ran ``m1`` on both agents before the fix."""
    old, old_inbox, new, new_inbox = await taken_over_deferred(tmp_path, ids, old_had_task=old_noticed_first)
    if old_noticed_first:
        old.runtime_snapshot_coordinator.set_custody_lost_listener(lambda task_ids: None)
        with pytest.raises(RuntimeCustodyLost):
            old.update_main_task_state("running", ProgressState.IN_PROGRESS, now())
    old_runs, new_runs = [], []
    with caplog.at_level(logging.WARNING):
        assert await old_inbox.drain(dispatch=dispatcher(old, old_runs), available=lambda: True) is False
    assert await new_inbox.drain(dispatch=dispatcher(new, new_runs), available=lambda: True) is True
    assert old_runs == [] and new_runs == ids
    # The refusal dropped the whole inbox, is not retried here, and is logged with the ids.
    assert len(old_inbox) == 0 and old_inbox._holds_row is False
    assert "event=runtime_custody_lost" in caplog.text and "store=deferred_messages" in caplog.text
    assert await old_inbox.drain(dispatch=dispatcher(old, old_runs), available=lambda: True) is True
    assert old_runs == []


@pytest.mark.asyncio
async def test_the_hand_off_and_a_takeover_never_both_win(tmp_path):
    """A takeover read the row before the old owner's hand-off committed: its transfer is refused."""
    old = manager(tmp_path, OLD)
    old_inbox = inbox_for(OLD, old)
    await old_inbox.admit(_envelope("m1"))
    stale_rows = old.runtime_state_store.load_deferred_messages_by_owner(OLD)
    runs: list[str] = []
    assert await old_inbox.drain(dispatch=dispatcher(old, runs), available=lambda: True) is True
    new = manager(tmp_path, NEW)
    with pytest.raises(RuntimeRecoveryConflict):
        await inbox_for(NEW, new).restore_rows(stale_rows)
    assert runs == ["m1"] and holders(old) == {OLD: ["m1"]}
    assert deferred_ids(old.runtime_state_store, OLD) == []


@pytest.mark.asyncio
async def test_a_crash_right_after_the_hand_off_leaves_the_message_in_the_task_row_only(tmp_path):
    """The process stops after the save that took the message, before the inbox removed it."""
    old = manager(tmp_path, OLD)
    old_inbox = inbox_for(OLD, old)
    envelope = _envelope("m1")
    await old_inbox.admit(envelope)
    handoff = DeferredHandoff(
        envelope.msg_header.message_id, dispatch_task=asyncio.current_task(), admission_task_id="m1",
    )
    token = _CURRENT_HANDOFF.set(handoff)
    try:
        admit(old, "m1")
    finally:
        _CURRENT_HANDOFF.reset(token)
    assert handoff.committed
    # Nothing else runs in the old process. Its replacement takes both rows over.
    new = manager(tmp_path, NEW)
    new.runtime_snapshot_coordinator.restore_runtime_state_for_owner_ids([OLD])
    new_inbox = inbox_for(NEW, new)
    await new_inbox.restore_owners([OLD])
    assert [info.task.task_id for info in new.list_task_infos()] == ["m1"]
    assert len(new_inbox) == 0


# -- review 2026-10-17 (C1, S1): only the dispatching task's own save takes the message --


async def held_and_deferred(tmp_path):
    """This agent holds ``other`` and has ``m1`` waiting in its deferred inbox."""
    task_manager = manager(tmp_path, OLD)
    admit(task_manager, "other")
    inbox = inbox_for(OLD, task_manager)
    await inbox.admit(_envelope("m1"))
    return task_manager, inbox


async def unrelated_save(task_manager):
    """A full save of another task through the real storage lane, as background work makes it."""
    await task_manager.operations_runtime.run(
        task_manager.update_main_task_state, "other", ProgressState.IN_PROGRESS, now()
    )


def assert_only_deferred(task_manager, inbox):
    assert deferred_ids(task_manager.runtime_state_store, OLD) == ["m1"]
    assert [item.msg_content.task_id for item in inbox.messages] == ["m1"]
    assert holders(task_manager) == {OLD: ["other"]}


@pytest.mark.asyncio
async def test_a_save_by_a_task_started_during_the_dispatch_does_not_take_the_message(tmp_path):
    """Probe A1: before, the child's save took m1 out and the failed dispatch left it in no row."""
    task_manager, inbox = await held_and_deferred(tmp_path)

    async def dispatch(envelope):
        await asyncio.create_task(unrelated_save(task_manager))
        raise RuntimeError("handling failed before it saved anything")

    assert await inbox.drain(dispatch=dispatch, available=lambda: True) is False
    assert_only_deferred(task_manager, inbox)
