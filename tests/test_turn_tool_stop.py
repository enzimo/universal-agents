"""A stopped turn ends only after the commands its tools started have ended.

Real pieces: a Strands agent with its default ConcurrentToolExecutor, the real
shell tool in Strands' worker thread, the sandbox and process supervisor, the
production execution scope (``UniversalAgent.process_llm_interaction``) and
the production stop (``control_runtime._interrupt_active_execution``). Only
the model is scripted.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from strands import Agent
from strands.models.model import Model

from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.control_runtime import _interrupt_active_execution
from custom_agents.sdk.strands.turn_tool_stop import (
    TASK_STOPPED_REASON,
    invoke_with_tool_stop,
)
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.runtime_context import task_work
from custom_tools.tool_stop import ToolStop
from ua_kernel.ports.tool_stop import TOOL_STOP_STATE_KEY
from runtime_hosting.agent_execution import MAIN_LANE, AgentExecutionLanes
from tests.task_work_support import (
    TurnHost,
    register_turn,
    set_agent_ref,
    strands_parts,
)
from tests.turn_tool_stop_support import (
    agents_folder,
    kill_if_alive,
    long_command,
    process_alive,
    shell_agent,
    turn_invoke_kwargs,
    wait_for_pid,
)

LOGGER = logging.getLogger("tests.turn_tool_stop")


class Host(TurnHost):
    """The production execution scope and turn bookkeeping, without NATS or storage."""

    is_executing = UniversalAgent.is_executing
    main_lane_busy = UniversalAgent.main_lane_busy
    execution_scope = UniversalAgent.execution_scope
    process_llm_interaction = UniversalAgent.process_llm_interaction


def make_host(sdk: Agent) -> Host:
    host = Host(
        id="agent",
        turn_execution=AgentTurnExecutionState(execution_lanes=AgentExecutionLanes()),
        # Every turn here is ordinary work: the main lane.
        task_manager=SimpleNamespace(operations_runtime=TaskOperationRuntime(), lane_of=lambda _task_id: MAIN_LANE),
        logger=LOGGER,
        refresh_self_agent_state=AsyncMock(),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=sdk),
    )

    async def turn(content, header, meta):
        # What LLMTurnExecutor does around the model call.
        from custom_agents.turn_registry import end_turn, start_turn

        tool_stop = start_turn(host, content.task_id)
        try:
            await invoke_with_tool_stop(
                host.strands_runtime.strands_agent,
                "go",
                tool_stop=tool_stop,
                invoke_kwargs=turn_invoke_kwargs(content.task_id),
                callback_handler=lambda **_: None,
                logger=LOGGER,
            )
            return Task(task_id=content.task_id, task_type=MessageMetaType.RESPONSE, answer="done")
        finally:
            end_turn(host)

    host.turn_executor = SimpleNamespace(process_llm_interaction=turn)
    return host


def running_stop(host: Host):
    """The ToolStop of the host's one running turn."""

    [work] = host.running_turn_works()
    return work.tool_stop


def task(task_id: str = "task-1") -> Task:
    return Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="run it")


@pytest.fixture
def work_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands_without_agent):
    set_agent_ref(None)
    folder = agents_folder(tmp_path, monkeypatch)
    yield folder
    for pid_file in folder.glob("*.pid"):
        kill_if_alive(pid_file)
    set_agent_ref(None)


async def start_owner(host: Host, observed: dict) -> asyncio.Task:
    """The code that runs a turn and handles its cancellation (task_message_runtime)."""

    async def owner():
        turn_task = task()
        try:
            with task_work(turn_task.task_id):
                await host.process_llm_interaction(turn_task, MessageHeader(), MessageMeta())
        except asyncio.CancelledError:
            # Here the runtime archives the task, replies and frees the slot.
            observed["pids_alive_when_owner_resumed"] = [process_alive(pid) for pid in observed["pids"]]
            observed["slot_busy_when_owner_resumed"] = host.is_executing
            raise

    return asyncio.create_task(owner())


@pytest.mark.asyncio
async def test_a_stop_returns_only_after_the_running_command_ended(work_dir: Path) -> None:
    pid_file = work_dir / "cmd.pid"
    host = make_host(shell_agent([long_command(pid_file)], work_dir))
    observed: dict = {"pids": []}
    running = await start_owner(host, observed)
    observed["pids"].append(await wait_for_pid(pid_file))
    turn_stop = running_stop(host)

    started = time.monotonic()
    await _interrupt_active_execution(host, root_task_id="task-1", graph_task_ids={"task-1"}, reason=TASK_STOPPED_REASON)
    stop_seconds = time.monotonic() - started

    assert not process_alive(observed["pids"][0])
    assert stop_seconds < 6
    assert turn_stop.reason == TASK_STOPPED_REASON and turn_stop.running() == ()
    with pytest.raises(asyncio.CancelledError):
        await running
    # The owner learned of the stop only after the command had ended.
    assert observed["pids_alive_when_owner_resumed"] == [False]
    assert not host.is_executing
    assert host.turn_execution.running_turns == {}


@pytest.mark.asyncio
async def test_cancelling_the_owner_at_shutdown_ends_the_running_command(work_dir: Path) -> None:
    """Shutdown cancels the turn's owner (close_pending_work, transport close)."""

    pid_file = work_dir / "cmd.pid"
    host = make_host(shell_agent([long_command(pid_file)], work_dir))
    observed: dict = {"pids": []}
    running = await start_owner(host, observed)
    observed["pids"].append(await wait_for_pid(pid_file))

    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, 8)

    assert not process_alive(observed["pids"][0])
    assert not host.is_executing


class HeldModel(Model):
    """A model call that waits until released, so a stop lands between tool calls."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()

    def update_config(self, **config):
        pass

    def get_config(self):
        return {"model_id": "held"}

    async def structured_output(self, *args, **kwargs):
        raise AssertionError("No structured output expected")
        yield

    async def stream(self, *args, **kwargs):
        self.entered.set()
        await asyncio.sleep(3600)
        yield {"messageStart": {"role": "assistant"}}


@pytest.mark.asyncio
async def test_a_stop_ends_a_command_of_a_turn_run_by_the_production_turn_executor(work_dir: Path, caplog) -> None:
    """The invocation keywords come from the real LLMTurnExecutor._prepare_invocation.

    A test that called Strands with keywords no real turn uses once passed
    while every real turn ran its commands without a stop. These are the
    keywords a real turn passes, and only ones ``invoke_async`` declares.
    """

    from collections import deque
    from dataclasses import replace

    from tests.test_runtime_owner_boundaries import build_turn_owner

    caplog.set_level(logging.WARNING)
    pid_file = work_dir / "cmd.pid"
    sdk = shell_agent([long_command(pid_file)], work_dir)
    production_kwargs: dict = {}

    async def invoke(prompt, **kwargs):
        production_kwargs.update(kwargs)
        return await sdk.invoke_async(prompt, **kwargs)

    executor, _ = build_turn_owner(invoke=invoke, guidance=deque([""]), committed=[], cleared=[])
    stops: list[ToolStop] = []

    def set_active_execution_context(task_id):
        stops.append(ToolStop(agent_id="independent", task_id=task_id))
        return stops[-1]

    executor.effects = replace(executor.effects, set_active_execution_context=set_active_execution_context)
    turn_task = Task(task_id="production-turn", task_type=MessageMetaType.REQUEST, problem_statement="run it")
    running = asyncio.create_task(executor.process_llm_interaction(turn_task, MessageHeader(), MessageMeta()))
    pid = await wait_for_pid(pid_file)
    [stop] = stops

    assert set(production_kwargs) == {"cancel_signal", "invocation_state", "structured_output_model", "structured_output_prompt"}
    assert production_kwargs["cancel_signal"] is stop.event
    assert production_kwargs["invocation_state"][TOOL_STOP_STATE_KEY] is stop
    assert [call.tool_name for call in stop.running()] == ["shell"]
    host = TurnHost(id="independent", logger=LOGGER)
    register_turn(host, turn_task.task_id, running, stop)
    await _interrupt_active_execution(
        host, root_task_id=turn_task.task_id, graph_task_ids={turn_task.task_id}, reason=TASK_STOPPED_REASON
    )

    assert not process_alive(pid)
    with pytest.raises(asyncio.CancelledError):
        await running
    assert "event=tool_stop_missing" not in caplog.text


BACKGROUND = "sh -c 'echo $$ > {pid}; exec sleep 60' > /dev/null 2>&1 & sleep 0.3; echo started"


@pytest.mark.asyncio
@pytest.mark.parametrize("during_error_handler", [False, True], ids=["applying_result", "settling_failure"])
async def test_a_resumed_turn_stopped_after_its_model_call_ends_background_processes(
    tmp_path: Path, monkeypatch, during_error_handler: bool
) -> None:
    """Resumed turns end leftovers on a stop, including while settling a failure."""

    import subprocess
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock

    from custom_agents.task_manager import TaskManager
    from custom_agents.task_steering_runtime import (
        StrandsInterruptedTurnSession,
        resume_interrupted_task_turn,
    )
    from custom_messages.contracts.task_v1 import (
        TaskSteering,
        TaskSteeringInterruptRecord,
    )
    from custom_messages.enums import TaskSteeringType
    from ua_kernel.ports.tool_stop import TOOL_STOP_STATE_KEY

    manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    manager.set_owner_identity("manager", "Manager", "team", "TeamArchitect")
    task = Task(task_id="resumed", task_type=MessageMetaType.REQUEST, problem_statement="resume")
    manager.add_task(task, MessageHeader(from_agent_id="gateway"), MessageMeta(), owner_person_id=None)
    background: list[int] = []
    in_post_processing, hold = asyncio.Event(), asyncio.Event()

    async def invoke(prompt, **kwargs):
        # Stands in for a resumed Strands call whose command left a server running.
        record = kwargs["invocation_state"][TOOL_STOP_STATE_KEY].process_group_recorder("shell")
        leader = subprocess.Popen(
            ["sh", "-c", "sleep 60 >/dev/null 2>&1 & echo $!"], stdout=subprocess.PIPE, start_new_session=True
        )
        record(leader.pid)
        background.append(int(leader.stdout.readline()))
        leader.wait()
        return SimpleNamespace(stop_reason="end_turn")

    async def dispatch(_agent, **kwargs):
        if during_error_handler:
            raise ValueError("Invalid result after the resumed command returned")
        await wait_for_stop()

    async def wait_for_stop(*args, **kwargs):
        in_post_processing.set()
        await hold.wait()

    monkeypatch.setattr("custom_agents.task_steering_runtime.settle_failed_turn", wait_for_stop)

    now = datetime.now(timezone.utc).isoformat()
    session = StrandsInterruptedTurnSession(
        task.task_id, strands_parts(SimpleNamespace(invoke_async=invoke)), {}, lambda **_: None, "prompt", task,
        MessageHeader(from_agent_id="gateway"), MessageMeta(), now,
        [TaskSteeringInterruptRecord(interrupt_id="interrupt_1", reason={"access_request_id": "areq_1"})],
    )
    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=task.task_id,
        interrupt_responses=[{"interrupt_id": "interrupt_1", "response": {"access_request_id": "areq_1", "status": "granted"}}],
    )
    stops: list[ToolStop] = []
    monkeypatch.setattr(
        "custom_agents.turn_registry.start_turn",
        lambda _agent, task_id: stops.append(ToolStop(agent_id="manager", task_id=task_id)) or stops[-1],
    )
    monkeypatch.setattr("custom_agents.turn_registry.end_turn", lambda _agent: None)
    monkeypatch.setattr(
        "custom_agents.turn_action_outbox_runtime._execute_turn_decision_outbox",
        dispatch,
    )
    agent = SimpleNamespace(
        id="manager",
        name="Manager",
        task_manager=manager,
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={task.task_id: session},
            pending_interrupt_responses={task.task_id: steering},
        ),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=None),
        _strands_agent_replacement_required=False,
        refresh_self_agent_state=AsyncMock(),
        apply_task_processing_result=AsyncMock(),
        logger=LOGGER,
        turn_executor=SimpleNamespace(
            _apply_agent_result_transformer=lambda _, result: result,
            yield_for_missing_work_skills=AsyncMock(return_value=None),  # no work session
            decode_result=lambda **_: SimpleNamespace(decision=None, structured_output_details=None),
        ),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    resumed = asyncio.create_task(resume_interrupted_task_turn(agent, task.task_id))
    try:
        await asyncio.wait_for(in_post_processing.wait(), 10)
        [pid] = background
        assert process_alive(pid)

        resumed.cancel()
        with pytest.raises(asyncio.CancelledError):
            await resumed

        assert not process_alive(pid)
        assert stops[0].reason == "turn_cancelled"
    finally:
        for leftover in background:
            if process_alive(leftover):
                os.kill(leftover, 9)
