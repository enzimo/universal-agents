from __future__ import annotations

from types import SimpleNamespace

import pytest

from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
from custom_messages.contracts.access_v2 import AccessRequestResolvedV1, PersonStanding
from custom_messages.contracts.control_v1 import (
    ManagerRuntimeWorkCommand,
    PersonStandingCommandV1,
)
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SignupAutomationRequest,
    SignupAutomationResult,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import (
    Task,
    TaskProgressStatus,
    TaskQuery,
    TaskStatus,
    TaskSteering,
)
from custom_messages.enums import MessageMetaType, TaskSteeringType
from custom_transport.base import InboundDelivery


class _CaptureNatsAdapter:
    def __init__(self) -> None:
        self.connected = False
        self.connect_count = 0
        self.close_count = 0
        self.route_subscription = None
        self.subject_subscriptions: list[dict] = []
        self.publish_calls: list[dict] = []
        self.usage_calls = 0
        self.unexpected_close_handler = None

    def set_unexpected_close_handler(self, handler) -> None:
        self.unexpected_close_handler = handler

    async def connect(self, *, reconcile_topology=False) -> None:
        assert reconcile_topology is True
        self.connect_count += 1
        self.connected = True

    async def close(self) -> None:
        self.close_count += 1
        self.connected = False

    async def jetstream_account_usage(self):
        self.usage_calls += 1
        return SimpleNamespace(storage_bytes=128)

    async def subscribe_route(self, **kwargs):
        self.route_subscription = dict(kwargs)

    async def subscribe_subject(self, **kwargs):
        self.subject_subscriptions.append(dict(kwargs))

    async def publish(self, **kwargs) -> None:
        self.publish_calls.append(dict(kwargs))


def _config(tmp_path) -> GatewayInstanceConfig:
    return GatewayInstanceConfig.create(
        instance_name="runtime_test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="America/Chicago",
        manager_agent_id="manager_1",
    )


def _envelope() -> MessageEnvelope:
    """Envelope for a non-moved Step 10 kind still carried on NatsGatewayManagerRuntime."""
    from custom_messages.contracts.schedule_v1 import ScheduledMessage

    return MessageEnvelope(
        msg_content=ScheduledMessage(
            schedule_id="sched_1",
            payload=Task(task_id="t_sched_1", task_type=MessageMetaType.REQUEST, problem_statement="run"),
        ),
        msg_header=MessageHeader(
            from_agent_id="gateway",
            to_routing_path="manager_1",
            idempotency_key="idem_1",
        ),
        msg_meta=MessageMeta(msg_correlation_id="corr_1"),
    )


@pytest.mark.asyncio
async def test_nats_manager_runtime_owns_subscriptions_ack_and_publish_modes(
    tmp_path,
) -> None:
    adapter = _CaptureNatsAdapter()
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        adapter=adapter,  # type: ignore[arg-type]
    )
    responses: list[MessageEnvelope] = []

    await runtime.connect(
        on_response=lambda envelope: _append_async(responses, envelope),
    )

    assert runtime.connected is True
    assert adapter.connect_count == 1
    assert adapter.route_subscription is not None
    # Step 8 Decision 68: <prefix>.operational is deleted; no subject subscriptions remain.
    assert adapter.subject_subscriptions == []

    acked: list[str] = []

    async def ack() -> None:
        acked.append("ack")

    envelope = _envelope()
    await adapter.route_subscription["handler"](
        InboundDelivery(
            envelope=envelope,
            logical_route="gateway",
            transport_subject="team_test.gateway.response",
            _ack=ack,
        )
    )
    assert responses == [envelope]
    assert acked == ["ack"]

    await runtime.publish_durable(envelope, routing_key="manager_1")
    assert adapter.publish_calls[0]["options"].durable is True
    assert len(adapter.publish_calls) == 1

    await runtime.close()
    assert runtime.connected is False
    assert adapter.close_count == 1


@pytest.mark.asyncio
async def test_nats_manager_runtime_closes_partial_connection_on_subscribe_failure(
    tmp_path,
) -> None:
    adapter = _CaptureNatsAdapter()

    async def fail_subscribe(**_kwargs):
        raise RuntimeError("subscription failed")

    adapter.subscribe_route = fail_subscribe  # type: ignore[method-assign]
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        adapter=adapter,  # type: ignore[arg-type]
    )

    with pytest.raises(RuntimeError, match="subscription failed"):
        await runtime.connect(
            on_response=_discard_async,
        )

    assert runtime.connected is False
    assert adapter.close_count == 1


@pytest.mark.asyncio
async def test_stream_setup_before_the_gateway_starts_sets_up_and_disconnects(tmp_path) -> None:
    adapter = _CaptureNatsAdapter()
    adapter.stream_names = lambda: ("TEAM_TEST_WORK",)  # type: ignore[attr-defined]
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        adapter=adapter,  # type: ignore[arg-type]
    )

    assert await runtime.prepare_topology() == ("TEAM_TEST_WORK",)
    assert (adapter.connect_count, adapter.close_count) == (1, 1)
    assert adapter.route_subscription is None and not adapter.subject_subscriptions
    assert runtime.connected is False

    await runtime.connect(on_response=_discard_async)
    with pytest.raises(RuntimeError, match="before it connects"):
        await runtime.prepare_topology()


@pytest.mark.asyncio
async def test_nats_manager_runtime_does_not_ack_failed_application_handling(
    tmp_path,
) -> None:
    adapter = _CaptureNatsAdapter()
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        adapter=adapter,  # type: ignore[arg-type]
    )

    async def fail_handling(_envelope: MessageEnvelope) -> None:
        raise RuntimeError("application handling failed")

    await runtime.connect(
        on_response=fail_handling,
    )
    acked: list[str] = []

    async def ack() -> None:
        acked.append("ack")

    with pytest.raises(RuntimeError, match="application handling failed"):
        await adapter.route_subscription["handler"](
            InboundDelivery(
                envelope=_envelope(),
                logical_route="gateway",
                transport_subject="team_test.gateway.response",
                _ack=ack,
            )
        )

    assert acked == []
    await runtime.close()


async def _append_async(items: list, item) -> None:
    items.append(item)


async def _discard_async(_item) -> None:
    return None


@pytest.mark.asyncio
async def test_a_durable_message_nats_already_held_is_logged(tmp_path, caplog) -> None:
    """NATS drops a repeated message id within its duplicate window; the gateway says so in its log."""

    class _AckingAdapter(_CaptureNatsAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.acks = [SimpleNamespace(duplicate=False), SimpleNamespace(duplicate=True)]

        async def publish(self, **kwargs):  # type: ignore[override]
            self.publish_calls.append(dict(kwargs))
            return self.acks.pop(0)

    adapter = _AckingAdapter()
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        adapter=adapter,  # type: ignore[arg-type]
    )
    envelope = _envelope()

    with caplog.at_level("WARNING"):
        await runtime.publish_durable(envelope, routing_key="manager_1")
        assert "event=gateway_durable_publish_duplicate" not in caplog.text
        await runtime.publish_durable(envelope, routing_key="manager_1")

    [line] = [record.getMessage() for record in caplog.records if "event=gateway_durable_publish_duplicate" in record.getMessage()]
    assert "routing_key=manager_1 idempotency_key=idem_1 message_class=ScheduledMessage" in line
    assert [call["options"].idempotency_key for call in adapter.publish_calls] == ["idem_1", "idem_1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        Task(task_type=MessageMetaType.REQUEST, problem_statement="hello"),
        TaskQuery(task_id="task_1", query_type=MessageMetaType.REQUEST, question="which one?"),
        UserNotification(text="done"),
        SecureCredentialCollectionRequest(
            credential_request_id="cred_1",
            service_name="GitHub",
            credential_key="github_token",
            purpose="Read repos",
            parent_task_id="task_1",
        ),
        SecureCredentialCollectionResult(
            credential_request_id="cred_1",
            status="credential_stored",
            credential_key="github_token",
            service_name="GitHub",
            parent_task_id="task_1",
        ),
        SignupAutomationRequest(
            signup_request_id="signup_1",
            service_name="GitHub",
            signup_url="https://github.com/signup",
            credential_key="github_token",
            parent_task_id="task_1",
        ),
        SignupAutomationResult(
            signup_request_id="signup_1",
            status="signup_completed",
            credential_key="github_token",
            service_name="GitHub",
            parent_task_id="task_1",
        ),
        ToolSetupRequestV1(
            setup_request_id="setup_1",
            parent_task_id="task_1",
            tool_id="cli:github",
            kind="sign_in",
            owner="person",
            reason="Sign in to GitHub",
        ),
        ToolSetupResultV1(
            setup_request_id="setup_1",
            status="completed",
            parent_task_id="task_1",
            tool_id="cli:github",
            kind="sign_in",
            owner="person",
        ),
        ManagerRuntimeWorkCommand(
            command_id="cmd_1",
            command_type=MessageMetaType.REQUEST,
            action="cancel",
            scope="user",
        ),
        PersonStandingCommandV1(
            command_id="standing_1",
            team_id="team_test",
            person_id="usr_alice",
            standing=PersonStanding.DISABLED,
        ),
        TaskProgressStatus(
            status_type=MessageMetaType.REQUEST,
            canonical_user_id="usr_alice",
            session_key="sess_1",
            conversation_id="conv_1",
        ),
        TaskStatus(
            status_type=MessageMetaType.REQUEST,
            task_id="task_1",
        ),
        TaskSteering(
            steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
            target_task_id="task_1",
            message="Steer it",
        ),
        AccessRequestResolvedV1(
            message_id="msg_1",
            team_id="team_test",
            request_id="req_1",
        ),
    ],
)
async def test_nats_manager_runtime_refuses_moved_protocol1_kinds(
    tmp_path,
    payload,
    caplog,
) -> None:
    """Moved step 6a, 6b, and 8 kinds are refused unconditionally on both legacy publish and inbound delivery."""
    adapter = _CaptureNatsAdapter()
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        adapter=adapter,  # type: ignore[arg-type]
    )
    envelope = MessageEnvelope(
        msg_content=payload,
        msg_header=MessageHeader(
            from_agent_id="gateway",
            to_routing_path="manager_1",
            idempotency_key="idem_moved",
        ),
        msg_meta=MessageMeta(msg_correlation_id="corr_moved"),
    )
    with pytest.raises(RuntimeError, match="moved to protocol 1"):
        await runtime.publish_durable(envelope, routing_key="manager_1")
    assert adapter.publish_calls == []

    responses: list[MessageEnvelope] = []
    await runtime.connect(
        on_response=lambda item: _append_async(responses, item),
    )
    acked: list[str] = []

    async def ack() -> None:
        acked.append("ack")

    with caplog.at_level("WARNING"):
        await adapter.route_subscription["handler"](
            InboundDelivery(
                envelope=envelope,
                logical_route="gateway",
                transport_subject="team_test.gateway.response",
                _ack=ack,
            )
        )
    assert responses == []
    assert acked == ["ack"]
    assert "event=gateway_legacy_response_moved_kind_refused" in caplog.text
    await runtime.close()


@pytest.mark.asyncio
async def test_nats_manager_runtime_connected_tracks_live_adapter_while_preserving_started_lifecycle(
    tmp_path,
) -> None:
    adapter = _CaptureNatsAdapter()
    seen: list[object] = []
    handler = lambda exc: seen.append(exc)  # noqa: E731
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        adapter=adapter,  # type: ignore[arg-type]
        on_unexpected_close=handler,
    )
    assert adapter.unexpected_close_handler is handler
    assert runtime.connected is False

    await runtime.connect(on_response=_discard_async)
    assert runtime.connected is True

    # Transient NATS reconnect flips live connected False, without pretending
    # the runtime was never started or that JetStream is disabled.
    adapter.connected = False
    assert runtime.connected is False
    usage = await runtime.jetstream_usage()
    assert usage is not None and adapter.usage_calls == 1
    # Calling connect() again while started must stay a no-op.
    await runtime.connect(on_response=_discard_async)
    assert adapter.connect_count == 1
    with pytest.raises(RuntimeError, match="before it connects"):
        await runtime.prepare_topology()

    # After reconnect completes, live connected returns True.
    adapter.connected = True
    assert runtime.connected is True

    await runtime.close()
    assert runtime.connected is False
    assert await runtime.jetstream_usage() is None


def test_nats_manager_runtime_forwards_on_unexpected_close_to_created_adapter(tmp_path) -> None:
    handler = lambda _exc: None  # noqa: E731
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        on_unexpected_close=handler,
    )
    assert runtime._adapter._on_unexpected_close is handler

    service_runtime = NatsGatewayManagerRuntime.for_gateway_service(
        _config(tmp_path),
        on_unexpected_close=handler,
    )
    assert service_runtime._adapter._on_unexpected_close is handler


@pytest.mark.asyncio
async def test_a_send_refused_while_reconnecting_reaches_the_gateway_as_its_own_error(tmp_path) -> None:
    """The runtime passes the transport's refusal on as the gateway's error, so the application
    layer catches it without importing custom_transport; other publish errors pass through unchanged."""

    from assistant_gateway.application.ports import GatewayMessageServerReconnecting
    from custom_transport.base import TransportReconnectingError

    adapter = _CaptureNatsAdapter()
    refusal = TransportReconnectingError()

    async def refuse(**_kwargs):
        raise refusal

    adapter.publish = refuse  # type: ignore[method-assign]
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        adapter=adapter,  # type: ignore[arg-type]
    )

    with pytest.raises(GatewayMessageServerReconnecting, match="reconnecting") as durable:
        await runtime.publish_durable(_envelope(), routing_key="manager_1")
    assert durable.value.__cause__ is refusal

    async def fail(**_kwargs):
        raise RuntimeError("publish failed")

    adapter.publish = fail  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="publish failed") as other:
        await runtime.publish_durable(_envelope(), routing_key="manager_1")
    assert not isinstance(other.value, GatewayMessageServerReconnecting)


@pytest.mark.asyncio
async def test_nats_adapter_refuses_step6b_moved_classes_on_legacy_gateway_and_agent_subjects() -> None:
    """NatsTransportAdapter refuses all 6 moved classes on legacy gateway/agent paths while keeping delegate refusals."""

    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from custom_messages.enums import RequesterType
    from custom_transport.nats_adapter import NatsTransportAdapter, NatsTransportConfig
    from custom_transport.subjects import NatsSubjectMapper

    mapper = NatsSubjectMapper(team_id="team_test", subject_prefix="team_test", user_queue_name="team_test_user_queue")
    adapter = NatsTransportAdapter(config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"]), mapper=mapper)
    adapter._nc = SimpleNamespace()
    adapter.publish_subject = AsyncMock(return_value=None)  # type: ignore[method-assign]

    moved_payloads = [
        SecureCredentialCollectionRequest(
            credential_request_id="cred_1",
            service_name="GitHub",
            credential_key="github_token",
            purpose="Read repos",
            parent_task_id="task_1",
        ),
        SecureCredentialCollectionResult(
            credential_request_id="cred_1",
            status="credential_stored",
            credential_key="github_token",
            service_name="GitHub",
            parent_task_id="task_1",
        ),
        SignupAutomationRequest(
            signup_request_id="signup_1",
            service_name="GitHub",
            signup_url="https://github.com/signup",
            credential_key="github_token",
            parent_task_id="task_1",
        ),
        SignupAutomationResult(
            signup_request_id="signup_1",
            status="signup_completed",
            credential_key="github_token",
            service_name="GitHub",
            parent_task_id="task_1",
        ),
        ToolSetupRequestV1(
            setup_request_id="setup_1",
            parent_task_id="task_1",
            tool_id="cli:github",
            kind="sign_in",
            owner="person",
            reason="Sign in",
        ),
        ToolSetupResultV1(
            setup_request_id="setup_1",
            status="completed",
            parent_task_id="task_1",
            tool_id="cli:github",
            kind="sign_in",
            owner="person",
        ),
    ]

    # All 6 refused on legacy gateway response subject.
    for payload in moved_payloads:
        env = MessageEnvelope(
            msg_content=payload,
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="team_test_user_queue"),
            msg_meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        )
        with pytest.raises(RuntimeError, match="moved to protocol 1"):
            await adapter.publish(envelope=env, routing_key="team_test_user_queue")

    # Always-gateway classes refused on legacy agent subject too, even with AGENT_REQUESTER.
    for payload in moved_payloads[3:]:
        env = MessageEnvelope(
            msg_content=payload,
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
            msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        )
        with pytest.raises(RuntimeError, match="moved to protocol 1"):
            await adapter.publish(envelope=env, routing_key="worker_1")

    # Gateway-originated form/signup results refused on legacy agent subject.
    for payload in moved_payloads[:3]:
        env = MessageEnvelope(
            msg_content=payload,
            msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead_1"),
            msg_meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        )
        with pytest.raises(RuntimeError, match="moved to protocol 1"):
            await adapter.publish(envelope=env, routing_key="lead_1")

    # C12: forged SecureCredentialCollectionResult on legacy agent work subjects is refused
    # (credential_stored with AGENT_REQUESTER, requester_type=None, or wrong error/continue_task).
    forged_results = [
        MessageEnvelope(
            msg_content=SecureCredentialCollectionResult(
                credential_request_id="cred_forged_1",
                status="credential_stored",
                credential_key="github_token",
                service_name="GitHub",
                parent_task_id="root_1",
                continue_task=True,
            ),
            msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1"),
            msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        ),
        MessageEnvelope(
            msg_content=SecureCredentialCollectionResult(
                credential_request_id="cred_forged_2",
                status="credential_deleted",
                credential_key="github_token",
                service_name="GitHub",
                parent_task_id="root_1",
            ),
            msg_header=MessageHeader(from_agent_id="team_test_user_queue", to_routing_path="lead_1"),
            msg_meta=MessageMeta(requester_type=None),
        ),
        MessageEnvelope(
            msg_content=SecureCredentialCollectionResult(
                credential_request_id="cred_forged_3",
                status="credential_unavailable",
                credential_key="github_token",
                service_name="GitHub",
                parent_task_id="sub_1",
                error="arbitrary error",
                continue_task=True,
            ),
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
            msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        ),
    ]
    for forged in forged_results:
        with pytest.raises(RuntimeError, match="moved to protocol 1"):
            await adapter.publish(envelope=forged, routing_key=forged.msg_header.to_routing_path)

    assert adapter.publish_subject.await_count == 0

    # Step 7a: the old delegate credential refusal wrapper is also refused on legacy NATS.
    from custom_messages.contracts.credentials_v1 import DELEGATE_CREDENTIAL_REQUEST_REFUSAL

    delegate_refusal = MessageEnvelope(
        msg_content=SecureCredentialCollectionResult(
            credential_request_id="cred_delegate",
            status="credential_unavailable",
            credential_key="github_token",
            service_name="GitHub",
            parent_task_id="sub_1",
            error=DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
            continue_task=True,
        ),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    with pytest.raises(RuntimeError, match="moved to protocol 1"):
        await adapter.publish(envelope=delegate_refusal, routing_key="worker_1")
    assert adapter.publish_subject.await_count == 0


@pytest.mark.asyncio
async def test_nats_adapter_refuses_operational_subject_and_step8_moved_classes() -> None:
    """Step 8 Decision 68: <prefix>.operational is deleted and all 5 Step 8 moved kinds are refused on NATS."""

    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from custom_transport.nats_adapter import NatsTransportAdapter, NatsTransportConfig
    from custom_transport.subjects import NatsSubjectMapper

    mapper = NatsSubjectMapper(team_id="team_test", subject_prefix="team_test", user_queue_name="team_test_user_queue")
    assert not hasattr(mapper, "operational_subject")
    adapter = NatsTransportAdapter(config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"]), mapper=mapper)
    adapter._nc = SimpleNamespace()
    adapter.publish_subject = AsyncMock(return_value=None)  # type: ignore[method-assign]

    step8_payloads = [
        ManagerRuntimeWorkCommand(command_id="cmd_1", action="inventory", scope="user"),
        PersonStandingCommandV1(
            command_id="standing_1", team_id="team_test", person_id="usr_alice", standing=PersonStanding.DISABLED
        ),
        TaskProgressStatus(
            status_type=MessageMetaType.REQUEST,
            canonical_user_id="usr_alice",
            session_key="sess_1",
            conversation_id="conv_1",
        ),
        TaskStatus(status_type=MessageMetaType.REQUEST, task_id="task_1"),
        TaskSteering(steering_type=TaskSteeringType.STATUS, target_task_id="task_1", status_reason="Applied"),
        TaskSteering(steering_type=TaskSteeringType.PROACTIVE_GUIDANCE, target_task_id="task_1", message="Hi"),
    ]
    for payload in step8_payloads:
        env = MessageEnvelope(
            msg_content=payload,
            msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead_1"),
            msg_meta=MessageMeta(),
        )
        with pytest.raises(RuntimeError, match="moved to protocol 1"):
            await adapter.publish(envelope=env, routing_key="lead_1")

    # Any raw publish to *.operational is also refused (real publish_subject, not mocked).
    raw_adapter = NatsTransportAdapter(config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"]), mapper=mapper)
    raw_adapter._nc = SimpleNamespace()
    with pytest.raises(RuntimeError, match="operational"):
        await raw_adapter.publish_subject(subject="ua.team_test.operational", envelope=_envelope())

    assert adapter.publish_subject.await_count == 0
