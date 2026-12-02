"""Subtask history stays isolated from its parent's wait count and turn-work notes."""

from __future__ import annotations

import pytest

from custom_agents.task_manager import TaskManager
from custom_agents.turn_work_notes import ENDED_BY_WAIT, note_details
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from tests.test_task_wait_limit import ESCALATE, _executor, _manager, _record_waits, _turn


@pytest.mark.asyncio
async def test_child_history_does_not_spend_its_parents_waits_or_become_its_own_turns(tmp_path):
    manager = _manager(tmp_path)
    _record_waits(manager, 1)
    manager.add_subtask(
        "run_1",
        Task(task_id="child", parent_task_id="run_1", task_type=MessageMetaType.REQUEST),
        MessageHeader(),
        MessageMeta(),
    )
    for _ in range(4):
        manager.record_turn_work(
            "child",
            note_details(
                tool_calls=[{"tool": "knowledge_write", "input": "child-only work", "status": "success"}],
                sent=["child question"],
                started_wait=True,
                ended_by=ENDED_BY_WAIT,
            ),
        )
    manager.bubble_subtask_result("run_1", "child")
    manager.bubble_subtask_result("run_1", "child")
    assert manager.count_started_waits("run_1") == 1
    assert manager.count_started_waits("child") == 4
    assert "child-only work" not in manager.render_earlier_turn_work_markdown("run_1")
    assert "child-only work" in manager.render_earlier_turn_work_markdown("child")
    restored = TaskManager(db_path=str(tmp_path / "worker.db"))
    restored.set_owner_identity("worker_1", "worker", "team", "KnowledgeCurator")
    restored.restore_runtime_state()
    assert restored.count_started_waits("run_1") == 1
    assert restored.count_started_waits("child") == 4
    await _executor(restored, 5)._stop_at_wait_limit(_turn(restored), ESCALATE)
