"""Race actual runtime entry points against an occupied Strands instance."""

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from strands import Agent
from strands.models.model import Model

from custom_agents import subtask_watchdog_runtime, task_message_runtime
from custom_agents.agent_runtime_state import (
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
)
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.runtime_context import task_work
from runtime_hosting.agent_execution import AgentExecutionLanes
from tests.task_work_support import TurnHost


class HeldModel(Model):
    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    def update_config(self, **config):
        pass

    def get_config(self):
        return {"model_id": "local-held-provider"}

    async def structured_output(self, *args, **kwargs):
        raise AssertionError("No structured output expected")
        yield

    async def stream(self, *args, **kwargs):
        self.entered.set()
        await self.release.wait()
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "done"}}}
        yield {"contentBlockStop": {"contentBlockIndex": 0}}
        yield {"messageStop": {"stopReason": "end_turn"}}


class RuntimeHost(TurnHost):
    # Use the production admission and ownership methods, with local provider I/O.
    is_executing = UniversalAgent.is_executing
    main_lane_busy = UniversalAgent.main_lane_busy
    execution_scope = UniversalAgent.execution_scope
    process_llm_interaction = UniversalAgent.process_llm_interaction
    resume_parent_task_if_ready = UniversalAgent.resume_parent_task_if_ready
    check_and_process_next_task = UniversalAgent.check_and_process_next_task
    can_continue_pending_work = UniversalAgent.can_continue_pending_work

    async def run_turn(self, content, header, meta):
        """A runner's turn: the task's handling binds its work record (runtime_context.task_work)."""
        with task_work(self._history_task_id_for_content(content)):
            return await self.process_llm_interaction(content, header, meta)


@pytest.fixture
def host(tmp_path, monkeypatch):
    manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    manager.set_owner_identity("agent", "agent", "team", "TeamArchitect")
    provider = HeldModel()
    sdk = Agent(model=provider, callback_handler=None)
    preparations = []

    async def invoke(content, header, meta):
        preparations.append(content.task_id)
        sdk.messages.clear()
        await sdk.invoke_async(content.problem_statement)
        return Task(
            task_id=content.task_id, task_type=MessageMetaType.RESPONSE, answer="done"
        )

    async def complete(task_id, timestamp):
        await manager.operations_runtime.run(manager.complete_task, task_id, timestamp)

    async def apply_result(agent, task_id, task_info, result):
        await complete(task_id, datetime.now(timezone.utc).isoformat())

    monkeypatch.setattr(
        subtask_watchdog_runtime, "finalize_conversation_turn", AsyncMock()
    )
    monkeypatch.setattr(
        task_message_runtime, "apply_task_processing_result", apply_result
    )
    monkeypatch.setattr(task_message_runtime, "finalize_conversation_turn", AsyncMock())
    from custom_agents.agent_runtime_state import AgentStoreRegistry

    return RuntimeHost(
        id="agent",
        name="agent",
        team_id="team",
        named_agent_type="TeamArchitect",
        task_manager=manager,
        paused=False,
        should_exit=asyncio.Event(),
        turn_execution=AgentTurnExecutionState(execution_lanes=AgentExecutionLanes()),
        test_task_id=None,
        logger=logging.getLogger(__name__),
        refresh_self_agent_state=AsyncMock(),
        notify_context_after_turn=AsyncMock(),
        send_task_error_response=AsyncMock(),
        _complete_task_and_schedule_aar_review=complete,
        stores=AgentStoreRegistry(),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=sdk),
        turn_executor=SimpleNamespace(process_llm_interaction=invoke),
        provider=provider,
        preparations=preparations,
    )


def add_task(host, task_id, *, waiting=False):
    task = Task(
        task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=task_id
    )
    host.task_manager.add_task(
        task, MessageHeader(from_agent_id="gateway"), MessageMeta(),
        owner_person_id=None,
    )
    if waiting:
        host.task_manager.update_main_task_state(
            task_id, ProgressState.WAITING, datetime.now(timezone.utc).isoformat()
        )
    return task


@pytest.mark.asyncio
async def test_parent_and_aar_wait_for_actual_model_turn_without_failing(host):
    original = Task(
        task_id="original",
        task_type=MessageMetaType.REQUEST,
        problem_statement="original",
    )
    add_task(host, "parent", waiting=True)
    # WAITING parents normally leave the runnable queue through their first turn.
    host.task_manager.task_state.task_queue.clear()
    add_task(host, "aar")
    active = asyncio.create_task(
        host.run_turn(original, MessageHeader(), MessageMeta())
    )
    await asyncio.wait_for(host.provider.entered.wait(), 2)
    parent = asyncio.create_task(host.resume_parent_task_if_ready("parent"))
    try:
        await asyncio.sleep(0)
        assert not parent.done()
        assert host.is_executing
        assert host.preparations == ["original"]
        assert host.task_manager.get_task_info("parent").state == ProgressState.WAITING
        assert await host.check_and_process_next_task() is False
        assert list(host.task_manager.task_state.task_queue) == ["aar"]
        host.provider.release.set()
        await asyncio.wait_for(asyncio.gather(active, parent), 3)
        assert not host.is_executing
        assert await host.check_and_process_next_task() is True
        assert host.preparations == ["original", "parent", "aar"]
        host.send_task_error_response.assert_not_awaited()
        assert host.task_manager.get_task_info("parent") is None
        assert host.task_manager.get_task_info("aar") is None
    finally:
        host.provider.release.set()
        await asyncio.gather(active, parent, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_waiter_cannot_release_or_reset_active_turn(host):
    task = Task(
        task_id="original",
        task_type=MessageMetaType.REQUEST,
        problem_statement="original",
    )
    active = asyncio.create_task(
        host.run_turn(task, MessageHeader(), MessageMeta())
    )
    await asyncio.wait_for(host.provider.entered.wait(), 2)
    waiter = asyncio.create_task(
        host.run_turn(
            task.model_copy(update={"task_id": "waiting"}),
            MessageHeader(),
            MessageMeta(),
        )
    )
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    try:
        assert host.is_executing
        assert host.preparations == ["original"]
        assert not active.done()
    finally:
        host.provider.release.set()
        await active
    assert not host.is_executing


@pytest.mark.asyncio
async def test_cancelled_owner_finishes_sdk_cleanup_before_waiter_starts(host):
    original = Task(
        task_id="original",
        task_type=MessageMetaType.REQUEST,
        problem_statement="original",
    )
    active = asyncio.create_task(
        host.run_turn(original, MessageHeader(), MessageMeta())
    )
    await asyncio.wait_for(host.provider.entered.wait(), 2)
    waiting = asyncio.create_task(
        host.run_turn(
            original.model_copy(update={"task_id": "waiting"}),
            MessageHeader(),
            MessageMeta(),
        )
    )
    active.cancel()
    with pytest.raises(asyncio.CancelledError):
        await active
    host.provider.release.set()
    result = await asyncio.wait_for(waiting, 3)
    assert result.task_id == "waiting"
    assert host.preparations == ["original", "waiting"]
    assert not host.is_executing


@pytest.mark.asyncio
@pytest.mark.parametrize("drained", [False, True], ids=["direct", "queued"])
async def test_a_turn_reports_busy_when_it_starts_and_idle_when_it_ends(host, drained):
    """Web Chat's activity mesh hears of work as it starts and ends: the agent's record follows
    each change at once (custom_agents.agent_host), through its own state refresh."""

    seen = []

    async def refresh(*, is_exiting=False):
        seen.append((host.is_executing, is_exiting))

    host.refresh_self_agent_state = refresh
    original = Task(task_id="original", task_type=MessageMetaType.REQUEST, problem_statement="original")
    host.provider.release.set()
    if drained:
        add_task(host, original.task_id)
        assert await asyncio.wait_for(host.check_and_process_next_task(), 3)
    else:
        await asyncio.wait_for(host.run_turn(original, MessageHeader(), MessageMeta()), 3)
    # A repeated report of the same state writes nothing (the host writes on change).
    changes = [state for index, state in enumerate(seen) if index == 0 or seen[index - 1] != state]
    assert changes == [(True, False), (False, False)]


@pytest.mark.asyncio
async def test_a_fresh_turn_reloads_guidance_after_the_prior_turn_fails(host, monkeypatch):
    from custom_agents import task_steering_runtime
    from custom_agents.task_steering_runtime import (
        apply_person_task_steer,
        consume_pending_proactive_guidance_message,
    )

    monkeypatch.setattr(task_steering_runtime, "schedule_pending_work", lambda _agent: None)
    task = add_task(host, "guided")
    host.mid_turn_steering = {"enabled": True}
    host.turn_execution.pending_proactive_task_steering = {}
    host.turn_execution.processed_task_steering_ids = set()
    host.turn_execution.consumed_task_steering_ids = {}
    async def _no_files(*_args, **_kwargs):
        return []
    await apply_person_task_steer(
        host,
        task_info=host.task_manager.get_task_info(task.task_id),
        decoded=SimpleNamespace(
            steer_id="steer_budget_1",
            guidance_text="Use the revised budget.",
            attachments=(),
            replied_message=None,
        ),
        keep_files=_no_files,
    )
    read = []
    async def invoke(content, _header, _meta):
        read.append(await consume_pending_proactive_guidance_message(host, content.task_id))
        if len(read) == 1:
            raise RuntimeError("provider failed before recording a decision")
        return Task(task_id=content.task_id, task_type=MessageMetaType.RESPONSE)
    host.turn_executor.process_llm_interaction = invoke
    with pytest.raises(RuntimeError, match="before recording a decision"):
        await host.run_turn(task, MessageHeader(), MessageMeta())
    await host.run_turn(task, MessageHeader(), MessageMeta())
    assert len(read) == 2
    assert all("Use the revised budget." in guidance for guidance in read)


@pytest.mark.asyncio
async def test_user_stop_cancels_sdk_child_without_cancelling_its_owner(host):
    from custom_agents.control_runtime import _interrupt_active_execution

    invoke = host.turn_executor.process_llm_interaction

    async def tracked_invoke(content, header, meta):
        from custom_agents.turn_registry import end_turn, start_turn

        start_turn(host, content.task_id)
        try:
            return await invoke(content, header, meta)
        finally:
            end_turn(host)

    host.turn_executor.process_llm_interaction = tracked_invoke
    task = Task(task_id="stopped", task_type=MessageMetaType.REQUEST, problem_statement="wait")

    async def owner():
        with pytest.raises(asyncio.CancelledError):
            await host.run_turn(task, MessageHeader(), MessageMeta())
        assert asyncio.current_task().cancelling() == 0

    running = asyncio.create_task(owner())
    try:
        await asyncio.wait_for(host.provider.entered.wait(), 2)
        assert all(work.turn_owner is not running for work in host.running_turn_works())
        await _interrupt_active_execution(
            host, root_task_id="stopped", graph_task_ids={"stopped"}, reason="task_stopped"
        )
        await asyncio.wait_for(running, 2)
        assert not host.is_executing
        assert host.running_turn_works() == []
        host.provider.release.set()
        result = await host.run_turn(
            task.model_copy(update={"task_id": "next"}), MessageHeader(), MessageMeta())
        assert result.task_id == "next"
    finally:
        host.provider.release.set()
        await asyncio.gather(running, return_exceptions=True)
