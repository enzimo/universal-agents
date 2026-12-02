"""A worker's input request is refused by its parent (agents never relay Strands interrupts)."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.task_manager import TaskManager
from custom_agents.task_steering_runtime import (
    WORKER_INTERRUPT_REFUSED,
    handle_task_steering_message,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import TaskSteering
from custom_messages.enums import (
    RequesterType,
    TaskSteeringStatus,
    TaskSteeringType,
)

TEAM = "team_relay"
PARENT_ID = "agent_lead"
WORKER_ID = "agent_worker"


def _agent(agent_id: str, tmp_path, **extra) -> SimpleNamespace:
    manager = TaskManager(db_path=str(tmp_path / f"{agent_id}.db"))
    manager.set_owner_identity(agent_id, agent_id, TEAM, extra.get("named_agent_type", "TeamArchitect"))
    return SimpleNamespace(
        id=agent_id,
        name=agent_id,
        team_id=TEAM,
        named_agent_type=extra.get("named_agent_type", "TeamArchitect"),
        task_manager=manager,
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _agent_id_by_name={},
        named_agent_type_queue_map={},
        _logger=logging.getLogger(f"tests.relay.{agent_id}"),
        _processed_task_steering_ids=set(),
        mid_turn_steering={"enabled": True},
    )


@pytest.mark.asyncio
async def test_parent_refuses_a_worker_input_request(tmp_path, caplog) -> None:
    parent = _agent(PARENT_ID, tmp_path)
    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_REQUEST,
        target_task_id="child_task",
        target_agent_id=WORKER_ID,
        status=TaskSteeringStatus.PENDING,
    )
    header = MessageHeader(from_agent_id=WORKER_ID, to_routing_path=PARENT_ID, response_routing_key=WORKER_ID)
    meta = MessageMeta(
        msg_correlation_id="corr_child",
        conversation_id="conv_1",
        requester_type=RequesterType.AGENT_REQUESTER,
        is_response_requested=True,
    )

    caplog.set_level(logging.WARNING)
    await handle_task_steering_message(parent, steering, header, meta)
    refusal = parent.team_comms.send_message.await_args.kwargs
    assert refusal["routing_key"] == WORKER_ID
    status = refusal["message"].msg_content
    assert isinstance(status, TaskSteering)
    assert status.steering_type == TaskSteeringType.STATUS
    assert status.status == TaskSteeringStatus.REJECTED
    assert status.status_reason == WORKER_INTERRUPT_REFUSED
    assert "event=worker_interrupt_refused" in caplog.text
