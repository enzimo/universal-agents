"""Live protocol 1 JetStream tests for deferred inbox backpressure, full-queue rejection, and shutdown join."""

from __future__ import annotations

import asyncio
import threading
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from nats.js.api import ConsumerConfig

from custom_agents.protocol1_work import (
    DecodedProtocol1TaskRequest,
    create_agent_protocol1_work_bridge,
)
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
from custom_messages.wire.queues import agent_consumers
from custom_transport.nats_adapter import NatsTransportAdapter
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from custom_transport.protocol1.live import LiveHost
from id_generation import new_id
from live_nats_client import nats_transport_config_from_env
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from tests.broker_access_support import TEST_INSTALLATION, broker_trust_store
from tests.live_protocol1_work_support import (
    delete_live_protocol1_streams,
    ensure_live_protocol1_streams,
    live_agent_identity,
    publish_live_protocol1_task_request,
    start_live_agent_protocol1_work,
)
from tests.test_deferred_message_inbox import _envelope, inbox as inbox


def _envelope_id(envelope: MessageEnvelope) -> str:
    content = envelope.msg_content
    return str(getattr(content, "task_id", None) or "")


def _paused_lead(inbox, team_id: str, *, full_task_queue: bool = False):
    return SimpleNamespace(
        id="worker",
        team_id=team_id,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        paused=True,
        is_executing=False,
        main_lane_busy=False,
        deferred_inbox=inbox,
        _logger=inbox.logger,
        _should_exit=asyncio.Event(),
        _pending_work_task=None,
        _send_task_error_response=AsyncMock(),
        nats_max_deliver=5,
        task_manager=SimpleNamespace(
            operations_runtime=TaskOperationRuntime(),
            identity=SimpleNamespace(owner_agent_id="worker"),
            storage_settings=None,
            runtime_state_store=SimpleNamespace(get_task_custody=lambda _t, _ids: {}),
            is_buffer_full=lambda: full_task_queue,
            get_task_info=lambda _task_id: None,
            get_task_from_db=lambda _task_id, **_kwargs: None,
            get_max_queued_top_level_tasks=lambda: 10,
        ),
    )


async def _ensure_agent_partition_consumers(js, team_id: str, agent_id: str) -> None:
    tr = contract_transport()
    for qc in agent_consumers(tr, team_id, agent_id, DEFAULT_PARTITION_COUNT):
        await js.add_consumer(qc.stream, config=ConsumerConfig(**qc.config))


@pytest.mark.asyncio
@pytest.mark.live
@pytest.mark.nats
async def test_full_inbox_defers_and_admits_after_capacity_is_released(inbox, tmp_path):
    """While deferred_inbox is full, Protocol1DurableReceiver ready-gating keeps broker custody until capacity frees."""

    inbox.capacity = 1
    await inbox.admit(_envelope("already-owned"))
    team_id = new_id("cap")
    adapter = NatsTransportAdapter(config=nats_transport_config_from_env(), team_id=team_id)
    admitted = asyncio.Event()

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "p1_cap.db")))
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"agent:{team_id}:worker")
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    identity = live_agent_identity(team_id, "worker", is_lead=True)

    async def _admit_request(
        decoded: DecodedProtocol1TaskRequest,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        status: ReplayStatus = await inbox.admit_with_replay(
            decoded.envelope,
            replay_admission=replay_admission,
        )
        if any(_envelope_id(item) == "broker-owned" for item in inbox.messages):
            admitted.set()
        return status

    await adapter.connect()
    js = adapter._js
    assert js is not None
    created_streams = await ensure_live_protocol1_streams(js, team_id, agent_ids=("worker",))
    await _ensure_agent_partition_consumers(js, team_id, "worker")
    live = LiveHost(adapter.nats_connection, identity, SimpleNamespace(store=broker_trust_store()))
    setter = DeadLetterSetter(live)
    bridge = create_agent_protocol1_work_bridge(
        team_id=team_id,
        agent_id="worker",
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        js=js,
        owner_scope=f"host:{team_id}:{identity.runtime}",
        identity_provider=lambda: identity,
        on_task_request=_admit_request,
        inbox_ready=lambda: len(inbox) < inbox.capacity,
        is_closing=lambda: adapter.is_closing,
    )
    _ctrl_rx, inbox_rx = bridge.build_receivers(
        js=js,
        live=live,
        dead_letter_setter=setter,
        installation=TEST_INSTALLATION,
        runtime_id=identity.runtime,
    )
    await inbox_rx.start()
    try:
        await publish_live_protocol1_task_request(
            js=js,
            team_id=team_id,
            manager_id="worker",
            task_id="broker-owned",
            instructions="Wait in JetStream while inbox is full.",
            delivery_ref="dr_" + "B" * 43,
        )
        # While inbox is full, PullRunner does not ask for the next message; broker keeps custody.
        await asyncio.sleep(1.0)
        assert not admitted.is_set()
        assert [_envelope_id(item) for item in inbox.messages] == ["already-owned"]

        # Releasing inbox capacity allows the pull receiver to admit the waiting message cleanly.
        await inbox.clear()
        await asyncio.wait_for(admitted.wait(), timeout=10.0)
        assert [_envelope_id(item) for item in inbox.messages] == ["broker-owned"]
    finally:
        await inbox_rx.stop()
        await delete_live_protocol1_streams(js, created_streams)
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.live
@pytest.mark.nats
async def test_full_task_queue_rejects_new_request_once_without_redelivery(inbox, tmp_path):
    """Requests use task capacity even while paused and the result inbox is full (over protocol 1)."""

    inbox.capacity = 1
    await inbox.admit(_envelope("already-owned"))
    team_id = new_id("cap")
    adapter = NatsTransportAdapter(config=nats_transport_config_from_env(), team_id=team_id)
    agent = _paused_lead(inbox, team_id, full_task_queue=True)
    agent._handle_task_request = MethodType(UniversalAgent._handle_task_request, agent)
    handled = asyncio.Event()
    deliveries: list[int] = []

    orig_handle = agent._handle_task_request

    async def tracked_handle(*args, **kwargs):
        deliveries.append(1)
        try:
            return await orig_handle(*args, **kwargs)
        finally:
            handled.set()

    agent._handle_task_request = tracked_handle

    await adapter.connect()
    created_streams = await ensure_live_protocol1_streams(adapter._js, team_id, agent_ids=("worker",))
    bridge_handle = await start_live_agent_protocol1_work(
        agent,
        js=adapter._js,
        tmp_path=tmp_path,
        default_edge="web",
        subscribe_inbox=True,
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
        await asyncio.wait_for(handled.wait(), timeout=10.0)
        # A refused (NAK) delivery is redelivered promptly; none may arrive.
        await asyncio.sleep(2.0)
        assert len(deliveries) == 1
        assert [_envelope_id(item) for item in inbox.messages] == ["already-owned"]
        agent._send_task_error_response.assert_awaited_once()
        rejected_task, _header, _meta, message = agent._send_task_error_response.await_args.args
        assert rejected_task.task_id == "rejected-request"
        assert "task queue is full" in message
    finally:
        await bridge_handle.stop()
        await delete_live_protocol1_streams(adapter._js, created_streams)
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.live
@pytest.mark.nats
async def test_receiver_stop_joins_inflight_durable_admission(inbox, tmp_path, monkeypatch):
    """Protocol1DurableReceiver.stop() joins an in-flight SQLite deferred_inbox commit before closing."""

    started, release = threading.Event(), threading.Event()
    original = inbox.repository.add_deferred_message

    def blocked_commit(**kwargs):
        started.set()
        assert release.wait(5)
        return original(**kwargs)

    monkeypatch.setattr(inbox.repository, "add_deferred_message", blocked_commit)
    team_id = new_id("close")
    adapter = NatsTransportAdapter(config=nats_transport_config_from_env(), team_id=team_id)

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "p1_close.db")))
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"agent:{team_id}:worker")
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    identity = live_agent_identity(team_id, "worker", is_lead=True)

    async def _admit_request(
        decoded: DecodedProtocol1TaskRequest,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        await inbox.admit(decoded.envelope)
        return replay_ledger.record_standalone(replay_admission)

    await adapter.connect()
    js = adapter._js
    assert js is not None
    created_streams = await ensure_live_protocol1_streams(js, team_id, agent_ids=("worker",))
    await _ensure_agent_partition_consumers(js, team_id, "worker")
    live = LiveHost(adapter.nats_connection, identity, SimpleNamespace(store=broker_trust_store()))
    setter = DeadLetterSetter(live)
    bridge = create_agent_protocol1_work_bridge(
        team_id=team_id,
        agent_id="worker",
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        js=js,
        owner_scope=f"host:{team_id}:{identity.runtime}",
        identity_provider=lambda: identity,
        on_task_request=_admit_request,
        is_closing=lambda: adapter.is_closing,
    )
    _ctrl_rx, inbox_rx = bridge.build_receivers(
        js=js,
        live=live,
        dead_letter_setter=setter,
        installation=TEST_INSTALLATION,
        runtime_id=identity.runtime,
    )
    await inbox_rx.start()
    stop_task: asyncio.Task[None] | None = None
    try:
        await publish_live_protocol1_task_request(
            js=js,
            team_id=team_id,
            manager_id="worker",
            task_id="inflight-admission",
            instructions="Block during durable SQLite commit.",
            delivery_ref="dr_" + "D" * 43,
        )
        assert await asyncio.to_thread(started.wait, 5.0)
        stop_task = asyncio.create_task(inbox_rx.stop())
        await asyncio.sleep(0.1)
        assert not stop_task.done(), "Protocol1DurableReceiver.stop() returned before in-flight commit finished"
    finally:
        release.set()
        if stop_task is not None:
            await asyncio.wait_for(stop_task, timeout=5.0)
        else:
            await inbox_rx.stop()
        await delete_live_protocol1_streams(js, created_streams)
        await adapter.close()

    assert len(inbox) == 1
    assert inbox.repository.load_deferred_messages_by_owner("worker")
