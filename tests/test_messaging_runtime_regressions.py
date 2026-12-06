"""Delivery, claim and steering regressions at their runtime boundaries."""

import logging
from types import SimpleNamespace

import pytest

from custom_agents.task_manager import TaskManager
from custom_agents.task_steering_runtime import (
    consume_pending_proactive_guidance_message,
    handle_task_steering_message,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import MessageMetaType, TaskSteeringType


def _steering_agent(manager):
    return SimpleNamespace(
        id="lead", name="Lead", team_id="team", task_manager=manager,
        mid_turn_steering={"enabled": True}, _pending_proactive_task_steering={},
        _processed_task_steering_ids=set(), _agent_id_by_name={}, named_agent_type_queue_map={},
        _logger=logging.getLogger(__name__),
    )


@pytest.mark.asyncio
async def test_accepted_guidance_and_deduplication_survive_restart(tmp_path, monkeypatch):
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_guidance_meta,
        use_gateway_key,
    )

    use_gateway_key(monkeypatch)
    try:
        path = str(tmp_path / "tasks.db")
        manager = TaskManager(db_path=path)
        manager.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
        manager.add_task(Task(task_id="root", task_type=MessageMetaType.REQUEST), MessageHeader(), MessageMeta(conversation_id="conv_root"), owner_person_id=None)
        steering = TaskSteering(steering_type=TaskSteeringType.PROACTIVE_GUIDANCE, target_task_id="root", conversation_id="conv_root", guidance_text="Use the revised budget.", idempotency_key="budget-change")
        header = MessageHeader(from_agent_id="gateway")
        meta = signed_guidance_meta(steering, team_id="team", task_id="root", conversation_id="conv_root", person_id=None, is_response_requested=False)
        await handle_task_steering_message(_steering_agent(manager), steering, header, meta)
        restored = TaskManager(db_path=path)
        restored.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
        assert restored.restore_runtime_state()
        restarted = _steering_agent(restored)
        await handle_task_steering_message(restarted, steering, header, meta)
        accepted = [entry for entry in restored.get_task_info("root").task.execution_history if entry.details and entry.details.get("event") == "task_steering_proactive_guidance_accepted"]
        assert len(accepted) == 1
        assert "Use the revised budget." in await consume_pending_proactive_guidance_message(restarted, "root")
        assert await consume_pending_proactive_guidance_message(restarted, "root") == ""
        # A model checkpoint is held only in memory until its decision is saved.
        # Losing that process must present the guidance to the next turn again.
        interrupted = TaskManager(db_path=path)
        interrupted.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
        assert interrupted.restore_runtime_state()
        interrupted_agent = _steering_agent(interrupted)
        assert "Use the revised budget." in await consume_pending_proactive_guidance_message(interrupted_agent, "root")
        assert interrupted.create_turn_action_batch("root", []) is not None
        finished = TaskManager(db_path=path)
        finished.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
        assert finished.restore_runtime_state()
        assert await consume_pending_proactive_guidance_message(_steering_agent(finished), "root") == ""
    finally:
        forget_task_context_keys()


@pytest.mark.asyncio
async def test_guidance_is_not_accepted_when_task_history_cannot_be_saved(tmp_path, monkeypatch):
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_guidance_meta,
        use_gateway_key,
    )

    use_gateway_key(monkeypatch)
    try:
        manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
        manager.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
        manager.add_task(Task(task_id="root", task_type=MessageMetaType.REQUEST), MessageHeader(), MessageMeta(conversation_id="conv_root"), owner_person_id=None)
        original_history = list(manager.get_task_info("root").task.execution_history)
        persist_calls: list[str] = []

        def fail_persist(task_id: str) -> bool:
            persist_calls.append(task_id)
            return False

        monkeypatch.setattr(manager.runtime_snapshot_coordinator, "persist_task_history", fail_persist)
        agent = _steering_agent(manager)
        steering = TaskSteering(steering_type=TaskSteeringType.PROACTIVE_GUIDANCE, target_task_id="root", conversation_id="conv_root", guidance_text="Use the revised budget.")
        meta = signed_guidance_meta(steering, team_id="team", task_id="root", conversation_id="conv_root", person_id=None, is_response_requested=False)
        await handle_task_steering_message(agent, steering, MessageHeader(from_agent_id="gateway"), meta)
        assert persist_calls == ["root"]
        assert agent._pending_proactive_task_steering == {}
        assert agent._processed_task_steering_ids == set()
        assert manager.get_task_info("root").task.execution_history == original_history
    finally:
        forget_task_context_keys()
