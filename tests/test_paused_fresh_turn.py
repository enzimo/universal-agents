"""Unexpected Strands interrupts fail the turn cleanly and replace the Strands agent (C06).

All waiting tools use single-path durable waits instead of in-process Strands
interrupts. If a rogue plugin or SDK bug ever returns ``stop_reason ==
"interrupt"``, ``LLMTurnExecutor`` immediately replaces the Strands agent so
no later turn hits Strands' ``TypeError`` on reuse, and raises
``UnexpectedStrandsInterruptError`` without provider retries.
"""

from __future__ import annotations

import logging
from collections import deque
from types import SimpleNamespace

import pytest

from custom_agents.execution_lanes import parallel_lane
from custom_agents.execution_lanes_runtime import ParallelLanes
from custom_agents.task_steering_runtime import replace_strands_agent_for_current_turn
from custom_agents.turn_failure_runtime import (
    UNEXPECTED_STRANDS_INTERRUPT_MESSAGE,
    UnexpectedStrandsInterruptError,
    task_runtime_error_message,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.runtime_context import task_work
from runtime_hosting.agent_execution import AgentExecutionLanes
from tests.task_work_support import strands_parts
from tests.test_runtime_owner_boundaries import build_turn_owner


@pytest.mark.asyncio
async def test_c06_unexpected_strands_interrupt_replaces_agent_and_fails_without_retry() -> None:
    calls = 0
    replaced: list[bool] = []

    async def invoke(prompt, **kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            stop_reason="interrupt",
            interrupts=[SimpleNamespace(id="rogue-1", name="rogue", reason={"kind": "unexpected"})],
            structured_output=None,
        )

    executor, _ = build_turn_owner(
        invoke=invoke,
        guidance=deque(["", ""]),
        committed=[],
        cleared=[],
        effect_overrides={
            "replace_corrupted_strands_agent": lambda: replaced.append(True),
        },
    )
    task = Task(
        task_id="task-rogue-int",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Do work",
    )
    with task_work(task.task_id):
        with pytest.raises(UnexpectedStrandsInterruptError, match="no longer supported"):
            await executor.process_llm_interaction(task, MessageHeader(), MessageMeta())

    assert calls == 1, "must not retry unexpected interrupt as a provider failure"
    assert replaced == [True], "corrupted Strands agent must be replaced immediately"
    # C27: the requester gets plain words, never the internal exception text.
    requester_text = task_runtime_error_message(
        UnexpectedStrandsInterruptError("Unexpected Strands interrupt returned on task task-rogue-int")
    )
    assert requester_text == UNEXPECTED_STRANDS_INTERRUPT_MESSAGE
    assert "Strands" not in requester_text


@pytest.mark.asyncio
async def test_c06_replace_strands_agent_for_current_turn_replaces_main_and_parallel_lanes(caplog) -> None:
    """C06 + C27: future turns get a fresh Strands agent, while the failing turn keeps work.strands for transcript archival."""

    old_main_agent = object()
    new_main_agent = object()
    old_main_parts = strands_parts(old_main_agent)
    new_main_parts = strands_parts(new_main_agent)
    old_parallel_parts = strands_parts(object())

    def recreate() -> None:
        host._strands_agent = new_main_agent
        host._strands_parts = new_main_parts

    p_lane = parallel_lane("p1")
    host = SimpleNamespace(
        id="agent-1",
        _strands_agent=old_main_agent,
        _strands_parts=old_main_parts,
        _create_strands_agent=recreate,
        _parallel_lanes=ParallelLanes(parts={p_lane: old_parallel_parts}),
        _logger=logging.getLogger("test.c06"),
    )
    lanes = AgentExecutionLanes()

    with caplog.at_level(logging.WARNING):
        with task_work("task-main") as work:
            work.strands = old_main_parts
            replace_strands_agent_for_current_turn(host)
            assert host._strands_agent is new_main_agent
            assert host._strands_parts is new_main_parts
            assert work.strands is old_main_parts, "failing turn keeps its parts so its transcript can be archived"

        async with lanes.hold(p_lane):
            with task_work("task-parallel") as work:
                work.strands = old_parallel_parts
                replace_strands_agent_for_current_turn(host)
                assert p_lane not in host._parallel_lanes.parts
                assert work.strands is old_parallel_parts, "parallel failing turn keeps its parts and never falls back to main"

    assert caplog.text.count("event=strands_agent_replaced_after_unexpected_interrupt") == 2
