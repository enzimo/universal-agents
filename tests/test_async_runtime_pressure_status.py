"""Regression tests for async runtime-pressure collection in agent status responses."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from custom_agents.agent_runtime_state import AgentStrandsRuntimeState
from custom_agents.live_controls import status_reply_async
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_manager import TaskManager
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ControlType, MessageMetaType, ProgressState
from custom_tools.providers.diagnostics import build_runtime_pressure_snapshot_async


class _OwningLoopTaskManager:
    """TaskManager stub that enforces TaskOperationRuntime's owning-event-loop contract."""

    def __init__(self, task_id: str, task_info: Any) -> None:
        self.operations_runtime = TaskOperationRuntime()
        self.current_task_id = task_id
        self._task_info = task_info

    def _require_lane(self) -> None:
        if not self.operations_runtime.inside_operation():
            self.operations_runtime.run_sync(lambda: None)

    def get_task_info(self, task_id: str) -> Any:
        self._require_lane()
        return self._task_info if task_id == self.current_task_id else None

    def get_task(self, *, task_id: str) -> Any:
        self._require_lane()
        return self._task_info.task if task_id == self.current_task_id else None

    def render_execution_digest_markdown(self, *, task_id: str) -> str:
        self._require_lane()
        return f"Digest for {task_id}"

    def summarize_task_history_markdown(self, *, task_id: str, include_execution_digest: bool = False) -> str:
        _ = include_execution_digest
        self._require_lane()
        return f"History for {task_id}"

    def get_pending_subtasks(self, task_id: str) -> list[Any]:
        _ = task_id
        self._require_lane()
        return []

    def get_task_history_entries(self, task_id: str, limit: int = 50) -> list[Any]:
        _ = (task_id, limit)
        self._require_lane()
        return []

    def get_subtasks(self, task_id: str) -> list[Any]:
        _ = task_id
        self._require_lane()
        return []


@pytest.mark.asyncio
async def test_build_runtime_pressure_snapshot_async_runs_on_owning_event_loop() -> None:
    """build_runtime_pressure_snapshot_async succeeds on the owning event loop without run_sync error."""

    task_id = "task_busy_1"
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Run scheduled check",
    )
    task_info = SimpleNamespace(
        task=task,
        meta=MessageMeta(),
        state=ProgressState.IN_PROGRESS,
        created_at=datetime.now(timezone.utc),
    )
    tm = _OwningLoopTaskManager(task_id, task_info)
    tm.operations_runtime.loop = asyncio.get_running_loop()

    fake_model = SimpleNamespace(count_tokens=lambda *_a, **_kw: 42)
    agent = SimpleNamespace(
        id="agent_boa_1",
        task_manager=tm,
        context_window_tokens=128000,
        max_tool_calls_per_task=40,
        inner_loop_context={"enabled": True, "max_total_tokens": 64000},
        strands_runtime=AgentStrandsRuntimeState(strands_agent=SimpleNamespace(messages=[], model=fake_model)),
    )

    snapshot = await build_runtime_pressure_snapshot_async(agent, task_id)
    assert snapshot["current_task_id"] == task_id
    assert snapshot["context_window_tokens"] == 128000
    assert snapshot["pending_subtask_count"] == 0
    assert snapshot["recent_failure_count"] == 0


@pytest.mark.asyncio
async def test_get_self_status_async_and_live_status_reply_on_owning_event_loop(tmp_path: Path) -> None:
    """get_self_status_async + status_reply_async report current_task_id and runtime_pressure on a live loop."""

    task_manager = TaskManager(
        db_path=str(tmp_path / "status_async.db"),
        logger=logging.getLogger("TaskManager.status_async"),
    )
    fake_model = MagicMock()
    fake_model.count_tokens.return_value = 42
    with (
        patch("custom_agents.strands_agent.Agent") as mock_agent_cls,
        patch(
            "custom_agents.strands_agent.UniversalAgent.configure_model",
            return_value=fake_model,
        ),
    ):
        mock_agent_cls.return_value.messages = []
        mock_agent_cls.return_value.model = fake_model
        agent = UniversalAgent(
            role="Worker",
            tools=[],
            team_id="team_ua",
            named_agent_type="BackgroundOperationsAgent",
            is_team_lead=False,
            task_manager=task_manager,
            instance_root=str(tmp_path / "instance"),
        )

    task_id = "task_busy_2"
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Run scheduled check",
    )
    header = MessageHeader(
        from_agent_id="scheduler",
        to_routing_path=agent.id,
        response_routing_key="edge:gateway",
        agent_signature="",
    )
    meta = MessageMeta()

    # Bind the owning event loop and admit + start a real in-progress task.
    await task_manager.operations_runtime.run(
        task_manager.add_task, task, header, meta, owner_person_id="Alexei"
    )
    next_task = await task_manager.operations_runtime.run(task_manager.get_next_task_to_process)
    assert next_task == task_id
    await task_manager.operations_runtime.run(
        task_manager.update_main_task_state,
        task_id,
        ProgressState.IN_PROGRESS,
        datetime.now(timezone.utc).isoformat(),
    )
    assert task_manager.operations_runtime.loop is asyncio.get_running_loop()

    status = await agent.get_self_status_async(info_type=ControlType.STATUS_REQUEST_FULL)
    assert status.current_task_id == task_id
    assert status.diagnostic is not None
    assert "runtime_pressure_error" not in status.diagnostic
    assert status.diagnostic["runtime_pressure"]["current_task_id"] == task_id
    assert status.diagnostic["current_task_id"] == task_id
    assert status.diagnostic["current_task_status"] is not None

    reply = await status_reply_async(agent, full=True)
    assert reply["outcome"] == "ok"
    assert reply["current_task_id"] == task_id
    diag = json.loads(reply["diagnostic_json"])
    assert "runtime_pressure_error" not in diag
    assert diag["runtime_pressure"]["current_task_id"] == task_id
