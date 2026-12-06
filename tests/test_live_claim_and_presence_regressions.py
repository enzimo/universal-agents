"""Real JetStream admission claims and receipts waiting for the team lead."""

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
from tests.live_nats_support import live_nats_adapter as _adapter, live_team_id as _team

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
    await adapter.connect()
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


async def test_same_worker_reclaims_within_duplicate_window(tmp_path):
    import json

    from nats.js.api import AckPolicy, ConsumerConfig, DeliverPolicy

    from custom_agents.protocol1_work import create_agent_protocol1_work_bridge
    from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
    from custom_messages.wire.queues import agent_consumers
    from custom_transport.protocol1.contract_files import transport as contract_transport
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger
    from tests.live_protocol1_work_support import (
        delete_live_protocol1_streams,
        ensure_live_protocol1_streams,
        live_agent_identity,
    )

    team = _team("cre")
    adapter = _adapter(team)
    await adapter.connect()
    created_streams = await ensure_live_protocol1_streams(adapter._js, team, agent_ids=("lead",))
    tr = contract_transport()
    lead_control = next(
        c for c in agent_consumers(tr, team, "lead", DEFAULT_PARTITION_COUNT)
        if c.config["durable_name"].startswith("control~")
    )
    sub = await adapter._js.pull_subscribe(
        lead_control.config["filter_subject"],
        durable=lead_control.config["durable_name"],
        stream=lead_control.stream,
        config=ConsumerConfig(
            durable_name=lead_control.config["durable_name"],
            filter_subject=lead_control.config["filter_subject"],
            ack_policy=AckPolicy.EXPLICIT,
            deliver_policy=DeliverPolicy.ALL,
        ),
    )
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "claim.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"claim:{team}")
    try:
        for worker in ("worker", "other-worker", "worker"):
            identity = live_agent_identity(team, worker, is_lead=False, agent_type="ResearchAgent")
            bridge = create_agent_protocol1_work_bridge(
                team_id=team,
                agent_id=worker,
                outbox_repository=outbox_repo,
                replay_ledger=replay_ledger,
                js=adapter._js,
                owner_scope=f"host:{team}:{identity.runtime}",
                identity_provider=lambda _id=identity: _id,
                on_task_request=lambda *_a, **_kw: None,
                agent_role="worker",
                team_lead_id_provider=lambda: "lead",
            )
            agent = SimpleNamespace(
                id=worker,
                name="Worker",
                team_id=team,
                named_agent_type="ResearchAgent",
                _protocol1_work_bridge=bridge,
                _logger=logging.getLogger(__name__),
            )
            assert await send_task_claim(
                agent,
                task_id="child",
                parent_task_id="root",
                header=MessageHeader(response_routing_key="lead"),
                meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER, is_response_requested=True),
            )
            [msg] = await sub.fetch(batch=1, timeout=5)
            frame = json.loads(msg.data.decode("utf-8"))
            assert frame["kind"] == "task.claimed"
            assert frame["issuer"]["agent"] == worker
            assert frame["body"]["task_id"] == "child"
            await msg.ack()
    finally:
        await sub.unsubscribe()
        await delete_live_protocol1_streams(adapter._js, created_streams)
        await adapter.close()


