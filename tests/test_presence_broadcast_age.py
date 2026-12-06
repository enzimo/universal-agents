"""Presence replay survives startup delays; expired control broadcasts do not."""

from datetime import datetime, timedelta, timezone

import pytest

from custom_agents.pending_work_runtime import close_pending_work
from custom_agents.agent_state_store import AgentStateStore
from custom_messages.contracts.control_v1 import AgentStatus, ControlInstruction, Instruction
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.enums import ControlType, MessageMetaType, RoutingType
from tests.pending_work_support import Delivery, DrainAgent, use_simple_queue_checks
from tests.test_turn_action_outbox import _make_agent


@pytest.mark.asyncio
@pytest.mark.parametrize("status_type", [MessageMetaType.REQUEST, MessageMetaType.RESPONSE, None])
async def test_expired_broadcast_only_dispatches_agent_status(monkeypatch, status_type):
    use_simple_queue_checks(monkeypatch)
    agent = DrainAgent()
    agent.max_broadcast_age_ms = 100
    sent_at = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
    content = (
        AgentStatus(
            self_id="other_worker", named_agent_type="Worker", team_id=agent.team_id,
            status_type=status_type, info_type=ControlType.STATUS_REQUEST_BASIC,
            is_paused=False, name="Other worker", agent_role="worker", last_seen_at=sent_at,
        )
        if status_type is not None
        else ControlInstruction(type=ControlType.CONTROL_MSG, instruction=Instruction(instruction="pause"))
    )
    delivery = Delivery(
        MessageEnvelope(
            msg_content=content,
            msg_header=MessageHeader(
                from_agent_id="other_worker", to_routing_path=RoutingType.ALL_AGENTS_ROUTE,
                timestamp=sent_at,
            ),
        ),
        RoutingType.ALL_AGENTS_ROUTE.value,
    )
    try:
        await agent.on_nats_delivery(delivery)
        assert delivery.acked
        assert len(agent.dispatched) == (1 if status_type is not None else 0)
        if status_type is not None:
            assert delivery.envelope.msg_content.last_seen_at == sent_at
    finally:
        await close_pending_work(agent)


@pytest.mark.asyncio
async def test_current_memory_is_persisted_instead_of_an_old_exit(tmp_path):
    agent = _make_agent(tmp_path)
    store = AgentStateStore(storage_settings=agent.task_manager.storage_settings)
    object.__setattr__(agent, "_agent_state_store", store)
    now = datetime.now(timezone.utc)
    current = AgentStatus(
        self_id="worker", named_agent_type="WebResearchAgent", team_id=agent.team_id,
        status_type=MessageMetaType.RESPONSE, info_type=ControlType.STATUS_REQUEST_BASIC,
        is_paused=False, name="Target worker", agent_role="worker", last_seen_at=now.isoformat(),
    )
    agent.known_agents.agent_map["worker"] = current
    store.upsert(current.model_copy(update={"last_seen_at": (now - timedelta(seconds=60)).isoformat()}))
    old_exit = current.model_copy(update={
        "last_seen_at": (now - timedelta(seconds=30)).isoformat(), "is_exiting": True,
    })
    try:
        await agent.handle_agent_status_message(
            old_exit, MessageHeader(from_agent_id="worker"), MessageMeta()
        )
        assert agent.known_agents.agent_map["worker"].is_exiting is False
        assert store.get_by_id("worker").is_exiting is False
        assert store.get_by_id("worker").last_seen_at == current.last_seen_at
    finally:
        await close_pending_work(agent)
