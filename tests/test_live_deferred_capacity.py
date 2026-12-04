"""A full paused inbox retains a JetStream message for later admission."""

import asyncio
import threading
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.deferred_message_runtime import requires_execution_slot
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_agents.strands_agent import UniversalAgent
from custom_transport.nats_adapter import NatsTransportAdapter
from custom_transport.subjects import NatsSubjectMapper
from id_generation import new_id
from live_nats_client import nats_transport_config_from_env
from tests.test_deferred_message_inbox import _envelope, inbox as inbox


def _scheduled_envelope(task_id: str) -> MessageEnvelope:
    """A slot-requiring Step 8 legacy message still delivered via ``on_nats_delivery``."""
    return MessageEnvelope(
        msg_content=ScheduledMessage(
            schedule_id=f"sched_{task_id}",
            payload=Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=task_id),
        ),
        msg_header=MessageHeader(from_agent_id="other", to_routing_path="worker"),
        msg_meta=MessageMeta(),
    )


def _envelope_id(envelope: MessageEnvelope) -> str:
    content = envelope.msg_content
    return str(getattr(content, "task_id", None) or getattr(getattr(content, "payload", None), "task_id", ""))


def _paused_worker(inbox, team_id, state_refreshes):
    async def refresh_self_agent_state(*, is_exiting: bool = False) -> None:
        state_refreshes.append(is_exiting)

    # on_nats_delivery republishes agent state and wakes pending work after
    # every delivery, and admission consults the task queue before the inbox.
    return SimpleNamespace(
        id="worker",
        team_id=team_id,
        named_agent_type_queue_map={},
        paused=True,
        is_executing=False,
        main_lane_busy=False,
        deferred_inbox=inbox,
        _logger=inbox.logger,
        _message_targets_other_team=lambda _: False,
        _requires_execution_slot=requires_execution_slot,
        _refresh_self_agent_state=refresh_self_agent_state,
        _should_exit=asyncio.Event(),
        _pending_work_task=None,
        _send_task_error_response=AsyncMock(),
        nats_max_deliver=5,
        task_manager=SimpleNamespace(
            operations_runtime=TaskOperationRuntime(),
            identity=SimpleNamespace(owner_agent_id="worker"),
            runtime_state_store=SimpleNamespace(get_task_custody=lambda _t, _ids: {}),
            is_buffer_full=lambda: False,
            get_task_info=lambda _task_id: None,
            get_task_from_db=lambda _task_id, **_kwargs: None,
            get_max_queued_top_level_tasks=lambda: 10,
        ),
    )


def _result_envelope(task_id):
    envelope = _envelope(task_id)
    envelope.msg_content.task_type = MessageMetaType.RESPONSE
    return envelope


@pytest.mark.asyncio
@pytest.mark.live
@pytest.mark.nats
async def test_full_inbox_naks_result_then_admits_redelivery_after_capacity_is_released(
    inbox,
):
    """Results keep broker custody while the paused inbox is full."""
    inbox.capacity = 1
    await inbox.admit(_envelope("already-owned"))
    mapper = NatsSubjectMapper(team_id=new_id("capacity"))
    adapter = NatsTransportAdapter(
        config=nats_transport_config_from_env(), mapper=mapper
    )
    state_refreshes = []
    agent = _paused_worker(inbox, mapper.team_id, state_refreshes)
    rejected, admitted = asyncio.Event(), asyncio.Event()
    deliveries = []

    async def receive(delivery):
        deliveries.append(delivery.redelivery_count)
        await UniversalAgent.on_nats_delivery(agent, delivery)
        if len(deliveries) == 1:
            assert [_envelope_id(item) for item in inbox.messages] == [
                "already-owned"
            ]
            rejected.set()
        elif any(_envelope_id(item) == "broker-owned" for item in inbox.messages):
            admitted.set()

    await adapter.connect(reconcile_topology=True)
    try:
        await adapter.subscribe_route(
            name="capacity",
            routing_key="worker",
            durable_name="capacity",
            handler=receive,
        )
        await adapter.publish(
            envelope=_scheduled_envelope("broker-owned"), routing_key="worker"
        )
        await asyncio.wait_for(rejected.wait(), timeout=5)
        await inbox.clear()
        await asyncio.wait_for(admitted.wait(), timeout=8)
        assert len(deliveries) >= 2
        assert [_envelope_id(item) for item in inbox.messages] == ["broker-owned"]
        assert len(state_refreshes) >= len(deliveries)
        assert not any(state_refreshes)
        agent._send_task_error_response.assert_not_awaited()
    finally:
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.live
@pytest.mark.nats
async def test_full_task_queue_rejects_new_request_once_without_redelivery(inbox, tmp_path):
    """Requests use task capacity even while paused and the result inbox is full (over protocol 1)."""
    from tests.live_protocol1_work_support import (
        delete_live_protocol1_streams,
        ensure_live_protocol1_streams,
        publish_live_protocol1_task_request,
        start_live_agent_protocol1_work,
    )

    inbox.capacity = 1
    await inbox.admit(_envelope("already-owned"))
    team_id = new_id("cap")
    mapper = NatsSubjectMapper(team_id=team_id)
    adapter = NatsTransportAdapter(
        config=nats_transport_config_from_env(), mapper=mapper
    )
    agent = _paused_worker(inbox, team_id, [])
    agent.is_team_lead = True
    agent.named_agent_type = "TeamArchitect"
    agent.task_manager.is_buffer_full = lambda: True
    agent.task_manager.storage_settings = None
    agent._handle_task_request = MethodType(UniversalAgent._handle_task_request, agent)
    agent._send_task_error_response = AsyncMock()
    handled = asyncio.Event()
    deliveries = []

    orig_handle = agent._handle_task_request

    async def tracked_handle(*args, **kwargs):
        deliveries.append(1)
        try:
            return await orig_handle(*args, **kwargs)
        finally:
            handled.set()

    agent._handle_task_request = tracked_handle

    await adapter.connect(reconcile_topology=True)
    created_streams = await ensure_live_protocol1_streams(adapter._js, team_id, agent_ids=("worker",))
    bridge_handle = await start_live_agent_protocol1_work(
        agent, js=adapter._js, tmp_path=tmp_path, default_edge="web", subscribe_inbox=True
    )
    try:
        await publish_live_protocol1_task_request(
            js=adapter._js,
            team_id=team_id,
            manager_id="worker",
            task_id="rejected-request",
            instructions="Do work while queue is full.",
            delivery_ref="dr_" + "C" * 43,
        )
        await asyncio.wait_for(handled.wait(), timeout=10)
        # A refused (NAK) delivery is redelivered promptly; none may arrive.
        await asyncio.sleep(2)
        assert len(deliveries) == 1
        assert [_envelope_id(item) for item in inbox.messages] == [
            "already-owned"
        ]
        agent._send_task_error_response.assert_awaited_once()
        rejected_task, _header, _meta, message = (
            agent._send_task_error_response.await_args.args
        )
        assert rejected_task.task_id == "rejected-request"
        assert "task queue is full" in message
    finally:
        await bridge_handle.stop()
        await delete_live_protocol1_streams(adapter._js, created_streams)
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.live
@pytest.mark.nats
async def test_transport_close_joins_inflight_durable_admission(inbox, monkeypatch):
    started, release = threading.Event(), threading.Event()
    original = inbox.repository.add_deferred_message

    def blocked_commit(**kwargs):
        started.set()
        assert release.wait(5)
        return original(**kwargs)

    monkeypatch.setattr(inbox.repository, "add_deferred_message", blocked_commit)
    mapper = NatsSubjectMapper(team_id=new_id("close_custody"))
    adapter = NatsTransportAdapter(
        config=nats_transport_config_from_env(), mapper=mapper
    )
    await adapter.connect(reconcile_topology=True)

    async def receive(delivery):
        await inbox.admit(delivery.envelope)
        await delivery.ack()

    close = None
    try:
        await adapter.subscribe_route(
            name="custody",
            routing_key="worker",
            durable_name="custody",
            handler=receive,
        )
        await adapter.publish(envelope=_scheduled_envelope("inflight"), routing_key="worker")
        assert await asyncio.to_thread(started.wait, 2)
        close = asyncio.create_task(adapter.close())
        await asyncio.sleep(0.05)
        assert not close.done(), (
            "transport close released its storage callback before commit"
        )
    finally:
        release.set()
        await asyncio.wait_for(close if close else adapter.close(), 3)
    assert len(inbox) == 1
    assert inbox.repository.load_deferred_messages_by_owner("worker")
