"""Real JetStream admission claims and receipts waiting for the team lead."""

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from custom_agents.delegated_work_runtime import send_task_claim
from assistant_gateway.application.deferred_delivery import GatewayDeferredDeliveryApplication, GatewayDeferredDeliverySettings
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType
from custom_tools.comms_tools import TeamComms
from test_live_nats_replacement_semantics import _adapter, _subscribe_queue, _team

pytestmark = [pytest.mark.live, pytest.mark.integration, pytest.mark.nats, pytest.mark.asyncio]


async def test_delivery_receipt_waits_for_an_undiscovered_lead(tmp_path):
    import json

    from nats.js.api import StorageType, StreamConfig

    from assistant_gateway.protocol1_work import create_gateway_protocol1_work_bridge
    from custom_messages.wire.queues import queue_stream_config, team_queue_streams
    from custom_transport.protocol1.contract_files import transport as contract_transport
    from custom_transport.protocol1.ids import new_message_id
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger
    from tests.broker_access_support import broker_gateway_identity
    from tests.queue_limits_support import TEST_QUEUE_LIMITS

    team = _team("rcpt")
    adapter = _adapter(team)
    await adapter.connect(reconcile_topology=True)
    tr = contract_transport()
    team_spec = next(s for s in team_queue_streams(tr, team, 1) if s.name == f"UA1_TEAM_WORK_{team}")
    await adapter._js.add_stream(
        config=StreamConfig(
            name=team_spec.name,
            subjects=list(queue_stream_config(tr, team_spec, TEST_QUEUE_LIMITS)["subjects"]),
            storage=StorageType.MEMORY,
        )
    )
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gw.db")))
    gw_identity = broker_gateway_identity(team)
    bridge = create_gateway_protocol1_work_bridge(
        team_id=team,
        edge_ids=("web",),
        outbox_repository=Protocol1DurableOutboxRepository(settings),
        replay_ledger=Protocol1ReplayLedger(settings, receiver_scope=f"gateway:{team}"),
        js=adapter._js,
        owner_scope=f"gateway:{team}",
        projection=SimpleNamespace(),
        requests=SimpleNamespace(),
        manager_client=SimpleNamespace(),
        identity_provider=lambda: gw_identity,
        admin_targets_resolver=lambda: (),
    )
    application = GatewayDeferredDeliveryApplication(
        settings=GatewayDeferredDeliverySettings(instance_name="example", response_route=f"{team}_gateway_response"),
        delivery=None,
        sessions=None,
        manager=SimpleNamespace(manager_id=None, settings=SimpleNamespace(team_id=team)),
        event_output=None,
        clock=None,
        protocol1_work=bridge,
    )
    try:
        envelope = MessageEnvelope(
            msg_content=Task(task_id="result", task_type=MessageMetaType.RESPONSE),
            msg_header=MessageHeader(message_id=new_message_id(), from_agent_id="departed-lead"),
            msg_meta=MessageMeta(conversation_id="conversation", requester_type=RequesterType.TIMER_REQUESTER),
        )
        kwargs = dict(
            envelope=envelope,
            delivery_state="delivered",
            delivery_via="digest",
            delivered_at=datetime.now(timezone.utc).isoformat(),
        )
        await application.send_receipt(**kwargs)
        await application.send_receipt(**kwargs)
        # Re-publication uses the same Nats-Msg-Id, so UA1_TEAM_WORK_<team> holds one stored receipt.
        info = await adapter._js.stream_info(team_spec.name)
        assert info.state.messages == 1
        raw = await adapter._js.get_msg(team_spec.name, seq=info.state.last_seq)
        frame = json.loads(raw.data.decode("utf-8"))
        assert frame["kind"] == "delivery.receipt"
        assert frame["body"]["task_id"] == "result"
        assert frame["body"]["via"] == "digest"
    finally:
        try:
            await adapter._js.delete_stream(team_spec.name)
        except Exception:
            pass
        await adapter.close()


async def test_same_worker_reclaims_within_duplicate_window():
    team = _team("claim_reentry")
    adapter = _adapter(team)
    await adapter.connect(reconcile_topology=True)
    comms = TeamComms(team_id=team, nats_adapter=adapter)
    try:
        replies = await _subscribe_queue(adapter, name="claims", routing_key="lead", durable_name="claims")
        agent = SimpleNamespace(id="worker", name="Worker", team_id=team, named_agent_type="ResearchAgent", team_comms=comms, _logger=logging.getLogger(__name__))
        for worker in ("worker", "other-worker", "worker"):
            agent.id = worker
            assert await send_task_claim(agent, task_id="child", parent_task_id="root", header=MessageHeader(response_routing_key="lead"), meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER, is_response_requested=True))
            delivery = await asyncio.wait_for(replies.get(), 3)
            assert delivery.envelope.msg_content.worker_agent_id == worker
            await delivery.ack()
    finally:
        await adapter.close()


