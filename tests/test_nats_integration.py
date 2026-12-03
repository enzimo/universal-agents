"""Live NATS/JetStream integration tests for structured agent messaging."""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

from custom_agents.task_manager import TaskManager

from custom_agents.structured_llm_messages import (
    StructuredAgentTurnDecision,
    StructuredTaskPayload,
    TaskResponseAction,
)
from custom_messages.contracts.access_v2 import AccessRequestResolvedV1
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType
from custom_transport.base import SubscriptionDelivery
from custom_transport.nats_adapter import NatsTransportAdapter
from custom_transport.subjects import NatsSubjectMapper
from live_nats_client import (
    LiveNatsClient,
    nats_transport_config_from_env,
    resolve_live_transport_settings,
)
from runtime_settings.projection import _project_transport
from id_generation import new_id


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.integration,
    pytest.mark.live,
    pytest.mark.nats,
]


class FakeAgentResult:
    def __init__(self, structured_output: StructuredAgentTurnDecision):
        self.structured_output = structured_output

    def __str__(self) -> str:
        return self.structured_output.model_dump_json()


class FakeStrandsAgent:
    def __init__(self, *responses: StructuredAgentTurnDecision):
        self._responses = list(responses)
        self.messages = []

    async def invoke_async(self, prompt: str, **_: object) -> FakeAgentResult:
        if not self._responses:
            raise AssertionError("FakeStrandsAgent received more invocations than expected.")
        return FakeAgentResult(self._responses.pop(0))


def _response(answer: str) -> StructuredAgentTurnDecision:
    return StructuredAgentTurnDecision(
        actions=[
            TaskResponseAction(
                task=StructuredTaskPayload(task_type=MessageMetaType.RESPONSE, answer=answer),
            )
        ],
    )


async def test_can_connect_to_nats_server() -> None:
    team_id = new_id("nats_conn")
    adapter = NatsTransportAdapter(
        config=nats_transport_config_from_env(),
        mapper=NatsSubjectMapper(team_id=team_id),
    )
    await adapter.connect(reconcile_topology=True)
    try:
        assert adapter.connected is True
    finally:
        await adapter.close()


async def test_can_publish_and_consume_direct_task_message() -> None:
    team_id = new_id("nats_direct")
    route = new_id("agent")
    async with LiveNatsClient(team_id) as client:
        queue = await client.subscribe_route(route)
        envelope = MessageEnvelope(
            msg_content=ScheduledMessage(
                schedule_id="sched_direct_test",
                payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Integration test task"),
            ),
            msg_meta=MessageMeta(from_agent_name="TestAgent"),
            msg_header=MessageHeader(from_agent_id="test_agent_001", to_routing_path=route, agent_signature=""),
        )

        await client.publish(route, envelope)
        delivered = await queue.get(timeout=5)

        assert isinstance(delivered.msg_content, ScheduledMessage)
        assert delivered.msg_content.payload.problem_statement == "Integration test task"
        assert delivered.msg_header.to_routing_path == route


async def test_access_decision_wakes_the_requester_durably() -> None:
    """The gateway's "request decided" message reaches the waiting agent's route."""

    team_id = new_id("nats_awake")
    requester = new_id("agent")
    async with LiveNatsClient(team_id) as client:
        queue = await client.subscribe_route(requester)
        resolved = AccessRequestResolvedV1(
            message_id=new_id("access_resolved"),
            team_id=team_id,
            request_id=new_id("access_request"),
        )
        envelope = MessageEnvelope(
            msg_content=resolved,
            msg_meta=MessageMeta(
                from_agent_name="gateway",
                requester_type=RequesterType.USER_REQUESTER,
                is_response_requested=False,
                msg_correlation_id=new_id("corr"),
            ),
            msg_header=MessageHeader(
                from_agent_id="gateway_queue",
                to_routing_path=requester,
                idempotency_key=resolved.message_id,
                agent_signature="",
            ),
        )

        await client.publish(requester, envelope, durable=True)
        delivered = await queue.get(timeout=5)

        assert isinstance(delivered.msg_content, AccessRequestResolvedV1)
        assert delivered.msg_content.request_id == resolved.request_id
        assert delivered.msg_header.to_routing_path == requester


async def test_core_operational_fanout_is_not_replayed() -> None:
    team_id = new_id("nats_ops")
    mapper = NatsSubjectMapper(team_id=team_id)
    async with LiveNatsClient(team_id) as client:
        from custom_messages.contracts.task_v1 import TaskStatus

        envelope = MessageEnvelope(
            msg_content=TaskStatus(status_type=MessageMetaType.REQUEST, task_id="live_only"),
            msg_meta=MessageMeta(from_agent_name="TestAgent"),
            msg_header=MessageHeader(
                from_agent_id="test_agent_001",
                to_routing_path="__all_agents__",
                agent_signature="",
            ),
        )
        await client.publish("__all_agents__", envelope, operational=True, durable=False)

        received = asyncio.Queue()

        async def handler(delivery) -> None:
            await received.put(delivery.envelope)
            await delivery.ack()

        await client.adapter.subscribe_subject(
            name="late-operational-subscriber",
            subject=mapper.operational_subject(),
            handler=handler,
            delivery=SubscriptionDelivery.CORE,
        )

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(received.get(), timeout=0.5)


async def test_named_type_work_is_buffered_until_worker_subscription() -> None:
    team_id = new_id("nats_named")
    named_queue = f"{team_id}_CodeWritingAgent"
    async with LiveNatsClient(team_id) as client:
        client.mapper = NatsSubjectMapper(
            team_id=team_id,
            named_agent_type_queue_map={"CodeWritingAgent": named_queue},
        )
        client.adapter.mapper = client.mapper
        envelope = MessageEnvelope(
            msg_content=ScheduledMessage(
                schedule_id="sched_buffered_work",
                payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="buffered work"),
            ),
            msg_meta=MessageMeta(from_agent_name="TestAgent", to_named_agent_type="CodeWritingAgent"),
            msg_header=MessageHeader(from_agent_id="test_agent_001", to_routing_path=named_queue, agent_signature=""),
        )

        await client.publish(named_queue, envelope)
        queue = await client.subscribe_route(named_queue)
        delivered = await queue.get(timeout=5)

        assert isinstance(delivered.msg_content, ScheduledMessage)
        assert delivered.msg_content.payload.problem_statement == "buffered work"


async def test_universal_agent_receives_nats_task_and_replies(tmp_path) -> None:
    import json

    from nats.js.api import AckPolicy, ConsumerConfig, DeliverPolicy

    from custom_agents.strands_agent import UniversalAgent
    from custom_messages.wire.queues import edge_consumer, edge_stream_name
    from custom_transport.protocol1.contract_files import transport as contract_transport
    from tests.live_protocol1_work_support import (
        delete_live_protocol1_streams,
        ensure_live_protocol1_streams,
        publish_live_protocol1_task_request,
        start_live_agent_protocol1_work,
    )

    team_id = new_id("na")
    fake_model = FakeStrandsAgent(_response("nats agent ok"))
    agent_task = None
    transport = resolve_live_transport_settings()

    async with LiveNatsClient(team_id, transport=transport) as client:
        with patch("custom_agents.strands_agent.Agent", return_value=fake_model), patch(
            "custom_agents.strands_agent.UniversalAgent._configure_model",
            return_value=MagicMock(),
        ):
            agent = UniversalAgent(
                **_project_transport(transport_cfg=transport.model_dump()),
                role="NATS integration agent",
                tools=[],
                team_id=team_id,
                named_agent_type="TeamArchitect",
                is_team_lead=True,
                skills_enabled=False,
                task_manager=TaskManager(db_path=str(tmp_path / "nats-agent.db")),
            )
            created_streams: list[str] = []
            lead_p1 = None
            edge_sub = None
            try:
                assert agent.task_manager._db_path == str(tmp_path / "nats-agent.db")
                agent_task = asyncio.create_task(agent.connect())
                deadline = asyncio.get_running_loop().time() + 10
                while asyncio.get_running_loop().time() < deadline:
                    if getattr(agent, "_operational_exchange_name", None):
                        break
                    await asyncio.sleep(0.05)
                else:
                    raise AssertionError("Agent did not finish NATS setup.")

                js = agent._ensure_nats_transport_adapter()._js
                created_streams = await ensure_live_protocol1_streams(js, team_id, agent_ids=(agent.id,))
                lead_p1 = await start_live_agent_protocol1_work(
                    agent, js=js, tmp_path=tmp_path, default_edge="web", subscribe_inbox=True
                )
                tr = contract_transport()
                cons = edge_consumer(tr, team_id, "web")
                edge_sub = await js.pull_subscribe(
                    cons.config["filter_subject"],
                    durable=cons.config["durable_name"],
                    stream=edge_stream_name(tr, team_id),
                    config=ConsumerConfig(
                        durable_name=cons.config["durable_name"],
                        filter_subject=cons.config["filter_subject"],
                        ack_policy=AckPolicy.EXPLICIT,
                        deliver_policy=DeliverPolicy.ALL,
                    ),
                )
                task_id = new_id("task")
                await publish_live_protocol1_task_request(
                    js=js,
                    team_id=team_id,
                    manager_id=agent.id,
                    task_id=task_id,
                    instructions="Reply with nats agent ok.",
                    delivery_ref="dr_" + "N" * 43,
                )
                [msg] = await edge_sub.fetch(batch=1, timeout=20)
                frame = json.loads(msg.data.decode("utf-8"))
                await msg.ack()
                assert frame["kind"] == "task.result"
                assert frame["body"]["task_id"] == task_id
                assert frame["body"]["outcome"]["answer"]["text"] == "nats agent ok"
            finally:
                if edge_sub is not None:
                    with contextlib.suppress(Exception):
                        await edge_sub.unsubscribe()
                if lead_p1 is not None:
                    with contextlib.suppress(Exception):
                        await lead_p1.stop()
                if created_streams:
                    with contextlib.suppress(Exception):
                        await delete_live_protocol1_streams(client.adapter._js, created_streams)
                if agent_task is not None:
                    agent.set_exit_flag()
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(agent_task, timeout=10)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the flushed file's name from /proc")
async def test_an_agent_flushes_its_records_before_it_replies(tmp_path, monkeypatch) -> None:
    """Decision 78: an agent's task records skip the per-commit flush and are on disk before its reply leaves.

    A real agent, its real stores and a real NATS server, in a process that defers flushes as an
    agent process does (``custom_agents.commit_flushes``). Between receiving the task and
    publishing the reply the agent commits its task records many times without a flush, and the
    reply's publish waits for a flush of the task database's write-ahead log.
    """
    import json

    from nats.js.api import AckPolicy, ConsumerConfig, DeliverPolicy
    from nats.js.client import JetStreamContext

    from custom_agents import commit_flushes
    from custom_agents.strands_agent import UniversalAgent
    from custom_messages.wire.queues import edge_consumer, edge_stream_name
    from custom_transport import send_barrier
    from custom_transport.protocol1.contract_files import transport as contract_transport
    from storage import sqlite_connection
    from tests.live_protocol1_work_support import (
        delete_live_protocol1_streams,
        ensure_live_protocol1_streams,
        publish_live_protocol1_task_request,
        start_live_agent_protocol1_work,
    )

    database = os.path.realpath(str(tmp_path / "nats-agent.db"))
    events: list[tuple[str, str]] = []
    monkeypatch.setattr(sqlite_connection, "_FLUSHES_DEFERRED", True)
    monkeypatch.setattr(sqlite_connection, "_UNFLUSHED", {})
    monkeypatch.setattr(sqlite_connection, "_FOLDER_FLUSHED", set())
    note = sqlite_connection._note_unflushed_commit
    monkeypatch.setattr(
        sqlite_connection, "_note_unflushed_commit", lambda path: (events.append(("note", path)), note(path))
    )
    flush_descriptor = sqlite_connection._flush_descriptor

    def recording_flush(fd: int) -> None:
        flush_descriptor(fd)
        events.append(("flush", os.readlink(f"/proc/self/fd/{fd}")))

    monkeypatch.setattr(sqlite_connection, "_flush_descriptor", recording_flush)

    async def barrier() -> None:
        events.append(("barrier", ""))
        await commit_flushes._flush_before_send()

    monkeypatch.setattr(send_barrier, "_BEFORE_SEND", barrier)
    publish = JetStreamContext.publish

    async def recording_publish(self, subject, *args, **kwargs):
        events.append(("publish", subject))
        return await publish(self, subject, *args, **kwargs)

    monkeypatch.setattr(JetStreamContext, "publish", recording_publish)

    team_id = new_id("nf")
    fake_model = FakeStrandsAgent(_response("flushed reply"))
    agent_task = None
    transport = resolve_live_transport_settings()
    async with LiveNatsClient(team_id, transport=transport) as client:
        with patch("custom_agents.strands_agent.Agent", return_value=fake_model), patch(
            "custom_agents.strands_agent.UniversalAgent._configure_model", return_value=MagicMock(),
        ):
            agent = UniversalAgent(
                **_project_transport(transport_cfg=transport.model_dump()),
                role="NATS integration agent",
                tools=[],
                team_id=team_id,
                named_agent_type="TeamArchitect",
                is_team_lead=True,
                skills_enabled=False,
                task_manager=TaskManager(db_path=database),
            )
            created_streams: list[str] = []
            lead_p1 = None
            edge_sub = None
            try:
                agent_task = asyncio.create_task(agent.connect())
                deadline = asyncio.get_running_loop().time() + 10
                while not getattr(agent, "_operational_exchange_name", None):
                    if asyncio.get_running_loop().time() > deadline:
                        raise AssertionError("Agent did not finish NATS setup.")
                    await asyncio.sleep(0.05)
                js = agent._ensure_nats_transport_adapter()._js
                created_streams = await ensure_live_protocol1_streams(js, team_id, agent_ids=(agent.id,))
                lead_p1 = await start_live_agent_protocol1_work(
                    agent, js=js, tmp_path=tmp_path, default_edge="web", subscribe_inbox=True
                )
                tr = contract_transport()
                cons = edge_consumer(tr, team_id, "web")
                edge_sub = await js.pull_subscribe(
                    cons.config["filter_subject"],
                    durable=cons.config["durable_name"],
                    stream=edge_stream_name(tr, team_id),
                    config=ConsumerConfig(
                        durable_name=cons.config["durable_name"],
                        filter_subject=cons.config["filter_subject"],
                        ack_policy=AckPolicy.EXPLICIT,
                        deliver_policy=DeliverPolicy.ALL,
                    ),
                )
                await publish_live_protocol1_task_request(
                    js=js,
                    team_id=team_id,
                    manager_id=agent.id,
                    task_id=new_id("task"),
                    instructions="Reply.",
                    delivery_ref="dr_" + "F" * 43,
                )
                [msg] = await edge_sub.fetch(batch=1, timeout=20)
                frame = json.loads(msg.data.decode("utf-8"))
                await msg.ack()
                assert frame["body"]["outcome"]["answer"]["text"] == "flushed reply"
            finally:
                if edge_sub is not None:
                    with contextlib.suppress(Exception):
                        await edge_sub.unsubscribe()
                if lead_p1 is not None:
                    with contextlib.suppress(Exception):
                        await lead_p1.stop()
                if created_streams:
                    with contextlib.suppress(Exception):
                        await delete_live_protocol1_streams(client.adapter._js, created_streams)
                if agent_task is not None:
                    agent.set_exit_flag()
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(agent_task, timeout=10)

    kinds = [(kind, value) for kind, value in events]
    received = next(i for i, (kind, value) in enumerate(kinds) if kind == "publish" and ".work.agent." in value)
    replied = next(i for i, (kind, value) in enumerate(kinds) if kind == "publish" and ".work.edge." in value)
    handling = kinds[received:replied]
    # The task records were committed many times, each without a flush of its own ...
    assert sum(1 for kind, value in handling if kind == "note" and value == database) >= 10
    # ... and the reply's own barrier (copy-first work.team or primary work.edge) flushed
    # the task database's log after the last commit and before the reply left.
    last_note = max(i for i, (kind, value) in enumerate(kinds[:replied]) if kind == "note" and value == database)
    assert ("barrier", "") in kinds[last_note:replied]
    assert ("flush", f"{database}-wal") in kinds[last_note:replied]
    # A handful of flushes for the whole task instead of one or two per commit.
    assert sum(1 for kind, _value in handling if kind == "flush") <= 8
