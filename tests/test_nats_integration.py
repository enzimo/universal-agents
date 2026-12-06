"""Live NATS/JetStream integration tests for structured agent messaging."""

from __future__ import annotations

import contextlib
import uuid

import pytest


from custom_agents.structured_llm_messages import (
    StructuredAgentTurnDecision,
    StructuredTaskPayload,
    TaskResponseAction,
)
from custom_messages.contracts.access_v2 import AccessRequestResolvedV1
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType
from custom_transport.nats_adapter import NatsTransportAdapter
from custom_transport.subjects import NatsSubjectMapper
from live_nats_client import (
    LiveNatsClient,
    nats_transport_config_from_env,
)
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


async def test_can_publish_and_consume_direct_task_message() -> None:
    team_id = new_id("nats_direct")
    route = new_id("agent")
    async with LiveNatsClient(team_id) as client:
        queue = await client.subscribe_route(route)
        envelope = MessageEnvelope(
            msg_content=Task(task_type=MessageMetaType.REQUEST, problem_statement="Integration test task"),
            msg_meta=MessageMeta(from_agent_name="TestAgent"),
            msg_header=MessageHeader(from_agent_id="test_agent_001", to_routing_path=route, agent_signature=""),
        )

        await client.publish(route, envelope)
        delivered = await queue.get(timeout=5)

        assert isinstance(delivered.msg_content, Task)
        assert delivered.msg_content.problem_statement == "Integration test task"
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


async def test_nats_object_store_round_trips_attachment_bytes(tmp_path) -> None:
    team_id = new_id("nats_object")
    bucket = new_id("ua_attach_live")
    object_name = f"{uuid.uuid4().hex}/sample.txt"
    source = tmp_path / "sample.txt"
    destination = tmp_path / "downloaded.txt"
    source.write_text("live object store attachment bytes\n", encoding="utf-8")
    adapter = NatsTransportAdapter(
        config=nats_transport_config_from_env(),
        mapper=NatsSubjectMapper(team_id=team_id),
    )
    await adapter.connect(reconcile_topology=True)
    try:
        await adapter.put_object(
            bucket=bucket,
            object_name=object_name,
            path=str(source),
            ttl_seconds=60,
            max_bytes=1024 * 1024,
            headers={"attachment_id": "live-test-attachment"},
        )
        await adapter.get_object(bucket=bucket, object_name=object_name, destination_path=str(destination))

        assert destination.read_bytes() == source.read_bytes()
    finally:
        if getattr(adapter, "_js", None) is not None:
            with contextlib.suppress(Exception):
                await adapter._js.delete_object_store(bucket)
        await adapter.close()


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
            msg_content=Task(task_type=MessageMetaType.REQUEST, problem_statement="buffered work"),
            msg_meta=MessageMeta(from_agent_name="TestAgent", to_named_agent_type="CodeWritingAgent"),
            msg_header=MessageHeader(from_agent_id="test_agent_001", to_routing_path=named_queue, agent_signature=""),
        )

        await client.publish(named_queue, envelope)
        queue = await client.subscribe_route(named_queue)
        delivered = await queue.get(timeout=5)

        assert isinstance(delivered.msg_content, Task)
        assert delivered.msg_content.problem_statement == "buffered work"
