"""Live NATS guarantees the lease-loss wind-down relies on.

A winding-down worker leaves its named-type queue group without deleting the
shared consumer, so the remaining workers keep receiving delegated work. A
handback published twice with the same id reaches the lead once.
"""

import asyncio
from datetime import datetime, timezone

import pytest

from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handback_v1 import (
    HandedBackTaskV1,
    WorkerLeaseLossEvidenceV1,
    WorkerTaskHandbackV1,
    handback_identity,
)
from custom_messages.enums import MessageMetaType
from custom_transport.base import TransportPublishOptions
from custom_transport.base import FetchPolicy
from custom_transport.nats_adapter import NatsTransportAdapter
from custom_transport.subjects import NatsSubjectMapper
from id_generation import new_id
from live_nats_client import nats_transport_config_from_env

pytestmark = [pytest.mark.asyncio, pytest.mark.live, pytest.mark.nats]

WORKER_TYPE = "WebResearchAgent"


def _work(task_id: str, route: str) -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=ScheduledMessage(
            schedule_id=f"sched_{task_id}",
            payload=Task(task_id=task_id, task_type=MessageMetaType.REQUEST),
        ),
        msg_header=MessageHeader(from_agent_id="lead", to_routing_path=route),
        msg_meta=MessageMeta(),
    )


async def _subscribe_worker(adapter, mapper, name, route, received):
    async def handler(delivery):
        received.append(delivery.envelope.msg_content.payload.task_id)
        await delivery.ack()

    await adapter.subscribe_route(
        name=name,
        routing_key=route,
        handler=handler,
        durable_name=mapper.durable_name(f"workers_{WORKER_TYPE}"),
        consumer_role="named_worker",
        owner_agent_id=name,
        fetch_policy=FetchPolicy.WHEN_READY,
        ready=lambda: True,
    )


async def _wait_until(predicate, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("condition not reached before timeout")
        await asyncio.sleep(0.05)


async def test_leaving_the_worker_queue_keeps_the_shared_consumer_for_other_workers():
    mapper = NatsSubjectMapper(team_id=new_id("handback"))
    route = f"{mapper.team_id}_{WORKER_TYPE}"
    config = nats_transport_config_from_env()
    leaving = NatsTransportAdapter(config=config, mapper=mapper)
    staying = NatsTransportAdapter(config=config, mapper=mapper)
    publisher = NatsTransportAdapter(config=config, mapper=mapper)
    leaving_received: list[str] = []
    staying_received: list[str] = []
    await leaving.connect(reconcile_topology=True)
    await staying.connect(reconcile_topology=True)
    await publisher.connect(reconcile_topology=True)
    try:
        await _subscribe_worker(leaving, mapper, "worker_a", route, leaving_received)
        await _subscribe_worker(staying, mapper, "worker_b", route, staying_received)

        assert await leaving.unsubscribe_consumer_role("named_worker") == 1
        for index in range(5):
            await publisher.publish(envelope=_work(f"after_{index}", route), routing_key=route)
        await _wait_until(lambda: len(staying_received) == 5)

        assert leaving_received == []
        assert sorted(staying_received) == [f"after_{index}" for index in range(5)]
    finally:
        await publisher.close()
        await staying.close()
        await leaving.close()


async def test_a_resent_handback_reaches_the_lead_once():
    mapper = NatsSubjectMapper(team_id=new_id("handback"))
    lead_route = f"{mapper.team_id}_TeamArchitect"
    config = nats_transport_config_from_env()
    lead = NatsTransportAdapter(config=config, mapper=mapper)
    worker = NatsTransportAdapter(config=config, mapper=mapper)
    received: list[WorkerTaskHandbackV1] = []

    async def lead_handler(delivery):
        received.append(delivery.envelope.msg_content)
        await delivery.ack()

    handback_id = handback_identity(worker_agent_id="worker_a", launch_id="launch_a", task_id="t1")
    handback = WorkerTaskHandbackV1(
        handback_id=handback_id,
        team_id=mapper.team_id,
        worker_agent_id="worker_a",
        worker_named_agent_type=WORKER_TYPE,
        evidence=WorkerLeaseLossEvidenceV1(
            launch_id="launch_a",
            lease_lost_at_utc=datetime.now(timezone.utc),
            reason="stale_launch_lease",
        ),
        handed_back=HandedBackTaskV1(
            task_id="t1",
            disposition="interrupted",
            prior_state="in_progress",
            task=Task(task_id="t1", task_type=MessageMetaType.REQUEST),
            header=MessageHeader(),
            meta=MessageMeta(),
        ),
    )
    await lead.connect(reconcile_topology=True)
    await worker.connect(reconcile_topology=True)
    try:
        await lead.subscribe_route(
            name="lead",
            routing_key=lead_route,
            handler=lead_handler,
            durable_name=mapper.durable_name("type_TeamArchitect"),
        )
        for _attempt in range(2):
            # Each retry builds a new envelope (new message id); only the
            # handback id is stable, as in the wind-down publish loop.
            envelope = MessageEnvelope(
                msg_content=handback,
                msg_header=MessageHeader(
                    from_agent_id="worker_a",
                    to_routing_path=lead_route,
                    idempotency_key=handback_id,
                ),
                msg_meta=MessageMeta(),
            )
            await worker.publish(
                envelope=envelope,
                routing_key=lead_route,
                options=TransportPublishOptions(durable=True, idempotency_key=handback_id),
            )
        await _wait_until(lambda: len(received) == 1)
        await asyncio.sleep(1.0)

        assert [item.handback_id for item in received] == [handback_id]
    finally:
        await worker.close()
        await lead.close()


async def test_returned_task_reaches_another_worker_with_its_notice(tmp_path, monkeypatch):
    """Lead handler -> protocol 1 pool work stream -> a different worker, over real NATS."""

    import logging
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import custom_agents.worker_handback_runtime as runtime
    from custom_agents.protocol1_work import decode_task_request_envelope
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.redispatch_v1 import DispatchedActionNoteV1
    from custom_messages.wire.queues import pool_consumer
    from custom_messages.wire.frame import Receiver, verify_frame
    from custom_transport.protocol1.contract_files import transport as contract_transport
    from tests.broker_access_support import TEST_INSTALLATION, broker_trust_store
    from tests.live_protocol1_work_support import (
        delete_live_protocol1_streams,
        ensure_live_protocol1_streams,
        start_live_agent_protocol1_work,
    )

    team_id = new_id("hb")
    route = f"{team_id}_{WORKER_TYPE}"
    # Like the runtime, both sides know which route is the shared type queue.
    mapper = NatsSubjectMapper(
        team_id=team_id, named_agent_type_queue_map={WORKER_TYPE: route}
    )
    # JetStream dedupes Nats-Msg-Id per stream, so identities must be unique per run.
    worker_a = new_id("agent")
    launch_a = new_id("launch")
    config = nats_transport_config_from_env()
    lead_adapter = NatsTransportAdapter(config=config, mapper=mapper)
    worker_adapter = NatsTransportAdapter(config=config, mapper=mapper)
    received: list[MessageEnvelope] = []

    manager = TaskManager(db_path=str(tmp_path / "lead.db"))
    manager.set_owner_identity("lead", "Lead", mapper.team_id, "TeamArchitect")
    monkeypatch.setattr(
        runtime,
        "AgentLaunchRepository",
        lambda _settings: SimpleNamespace(
            get=lambda launch_id, team_id: SimpleNamespace(
                agent_id=worker_a, owner_canonical_user_id="alice"
            )
        ),
    )
    monkeypatch.setattr(runtime, "interruption_limit", lambda agent: 3)
    lead = SimpleNamespace(
        id="lead",
        name="Lead",
        named_agent_type="TeamArchitect",
        team_id=mapper.team_id,
        is_team_lead=True,
        task_manager=manager,
        named_agent_type_queue_map={WORKER_TYPE: route},
        _logger=logging.getLogger("live.redispatch"),
        # A replacement worker is already consuming the queue.
        _probe_live_named_agent_type=AsyncMock(return_value=object()),
        _schedule_store=None,
    )
    note = DispatchedActionNoteV1(
        action_id="a1", action_type="notify_user", status="dispatched", summary="Sent draft"
    )
    handback = WorkerTaskHandbackV1(
        handback_id=handback_identity(worker_agent_id=worker_a, launch_id=launch_a, task_id="t1"),
        team_id=mapper.team_id,
        worker_agent_id=worker_a,
        worker_named_agent_type=WORKER_TYPE,
        evidence=WorkerLeaseLossEvidenceV1(
            launch_id=launch_a,
            lease_lost_at_utc=datetime.now(timezone.utc),
            reason="stale_launch_lease",
        ),
        handed_back=HandedBackTaskV1(
            task_id="t1",
            disposition="interrupted",
            prior_state="in_progress",
            task=Task(task_id="t1", task_type=MessageMetaType.REQUEST, problem_statement="report"),
            header=MessageHeader(
                from_agent_id="lead", to_routing_path=worker_a, response_routing_key="lead"
            ),
            meta=MessageMeta(),
            dispatched_actions=(note,),
        ),
    )
    await lead_adapter.connect(reconcile_topology=True)
    await worker_adapter.connect(reconcile_topology=True)
    p1_streams: list[str] = []
    lead_p1 = None
    try:
        assert lead_adapter._js is not None and worker_adapter._js is not None
        p1_streams = await ensure_live_protocol1_streams(
            lead_adapter._js, team_id, agent_ids=["lead"], pool_types=(WORKER_TYPE,)
        )
        lead_p1 = await start_live_agent_protocol1_work(
            lead,
            js=lead_adapter._js,
            tmp_path=tmp_path / "lead_p1",
            default_edge="web",
            subscribe_inbox=False,
            subscribe_control=False,
        )
        transport = contract_transport()
        pool_cons = pool_consumer(transport, team_id, WORKER_TYPE)
        sub = await worker_adapter._js.pull_subscribe_bind(
            pool_cons.config["durable_name"], stream=pool_cons.stream
        )

        assert await runtime.handle_worker_task_handback(
            lead,
            handback=handback,
            msg_header=MessageHeader(from_agent_id=worker_a),
            msg_meta=MessageMeta(),
        )
        # A redelivered handback must not send the task out a second time.
        await runtime.handle_worker_task_handback(
            lead,
            handback=handback,
            msg_header=MessageHeader(from_agent_id=worker_a),
            msg_meta=MessageMeta(),
        )

        msgs = await sub.fetch(1, timeout=5.0)
        pool_receiver = Receiver(
            installation=TEST_INSTALLATION,
            team=team_id,
            target="pool",
            id=WORKER_TYPE,
            runtime="worker-b",
            agent_role="worker",
        )
        for msg in msgs:
            await msg.ack()
            verified = verify_frame(
                msg.data,
                trust=broker_trust_store(),
                receiver=pool_receiver,
                arrived_on=msg.subject,
                now=datetime.now(timezone.utc),
                replay=lambda *_args: None,
            )
            decoded = decode_task_request_envelope(verified, receiver_agent_id="worker_b")
            received.append(decoded.envelope)
        await asyncio.sleep(0.5)
        with pytest.raises(Exception):
            await sub.fetch(1, timeout=0.5)

        [envelope] = received
        assert envelope.msg_content.task_id == "t1"
        assert envelope.msg_header.response_routing_key == "lead"
        notice = envelope.msg_meta.redispatch_notice
        assert notice is not None
        assert notice.prior_disposition == "interrupted"
        assert len(notice.dispatched_actions) == 1
        assert notice.dispatched_actions[0].action_id == note.action_id
        assert notice.dispatched_actions[0].action_type == note.action_type
        assert notice.dispatched_actions[0].status == "sent"
        assert notice.dispatched_actions[0].summary == note.summary
    finally:
        if lead_p1 is not None:
            await lead_p1.stop()
        if p1_streams and lead_adapter._js is not None:
            await delete_live_protocol1_streams(lead_adapter._js, p1_streams)
        await worker_adapter.close()
        await lead_adapter.close()
