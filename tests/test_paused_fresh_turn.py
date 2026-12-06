"""Unexpected Strands interrupts fail the turn cleanly and replace the Strands agent (C06).

All waiting tools use single-path durable waits instead of in-process Strands
interrupts. If a rogue plugin or SDK bug ever returns ``stop_reason ==
"interrupt"``, ``LLMTurnExecutor`` immediately replaces the Strands agent so
no later turn hits Strands' ``TypeError`` on reuse, and raises
``UnexpectedStrandsInterruptError`` without provider retries.
"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from custom_agents.turn_failure_runtime import (
    UNEXPECTED_STRANDS_INTERRUPT_MESSAGE,
    UnexpectedStrandsInterruptError,
    task_runtime_error_message,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.runtime_context import task_work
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
