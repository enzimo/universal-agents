from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path

import pytest

from access_control.identity import (
    ENV_VERIFY_KEYS,
    ISSUER_GATEWAY,
    ContextSigner,
    ContextVerifier,
    generate_signing_key,
    guidance_delivery_digest,
    verify_keys_value,
)
from access_control.ownership import steering_context_id
from assistant_gateway.bootstrap import bootstrap_instance
from assistant_gateway.application.thread_guidance import (
    GUIDANCE_ANSWER_IGNORED_EVENT,
    GUIDANCE_REASON_AGENT_MISMATCH,
    GUIDANCE_REASON_CONTEXT_MISMATCH,
    GUIDANCE_REASON_CORRELATION_MISMATCH,
    GUIDANCE_REASON_DELIVERY_MISMATCH,
    GUIDANCE_REASON_PROOF_INVALID,
    GUIDANCE_REASON_PROOF_MISSING,
    GUIDANCE_REASON_STATUS_MISMATCH,
    GUIDANCE_REASON_TARGET_TASK_MISMATCH,
    GUIDANCE_REASON_WRONG_SENDER,
    NOT_STARTED_TEXT,
    REQUEST_FINISHED_TEXT,
    UNCONFIRMED_TEXT,
    UNVERIFIED_REFUSAL_TEXT,
)
from assistant_gateway.domain.request_state import RUN_STATE_RUNNING
from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.gateway import (
    UserGateway,
    REQUEST_STATUS_WAITING_FOR_CREDENTIAL,
    REQUEST_STATUS_WAITING_FOR_CREDENTIAL_RESULT,
)
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RequesterType,
    RoutingType,
    TaskSteeringStatus,
    TaskSteeringStatusCode,
    TaskSteeringType,
)
from tests.broker_access_support import (
    forget_task_context_keys,
    scheduler_context_signer,
    use_gateway_and_scheduler_keys,
)


@pytest.fixture(autouse=True)
def _task_context_keys(monkeypatch: pytest.MonkeyPatch):
    use_gateway_and_scheduler_keys(monkeypatch)
    yield
    forget_task_context_keys()


def _config(tmp_path: Path) -> GatewayInstanceConfig:
    return GatewayInstanceConfig.create(
        instance_name="steering_test",
        instance_root=str(tmp_path),
        team_id="team_steering",
        timezone="UTC",
        manager_agent_id="manager_agent_1",
        response_queue_name="team_steering_gateway",
        heartbeat_enabled=False,
        quiet_hours_enabled=False,
    )


async def _send_task_steering(
    gateway: UserGateway,
    text: str,
    *,
    session_key: str,
    target_task_id: str,
    canonical_user_id: str | None = None,
):
    session = gateway.session_repository.get_session(session_key)
    assert session is not None
    gateway.state_store.record_request(
        correlation_id="corr_running",
        session_key=session_key,
        request_kind="interactive",
        request_text="Prepare the report",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id=target_task_id,
        run_state=RUN_STATE_RUNNING,
    )
    return await gateway.application.send_user_message(
        text, session_key=session_key, canonical_user_id=canonical_user_id
    )


class _SteeringTransport:
    def __init__(self) -> None:
        self.gateway: UserGateway | None = None
        self.operational: list[tuple[MessageEnvelope, str]] = []

    async def publish_durable(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        del envelope, routing_key

    async def publish_operational(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        self.operational.append((envelope, routing_key))
        assert self.gateway is not None
        steering = envelope.msg_content
        assert isinstance(steering, TaskSteering)
        correlation_id = envelope.msg_meta.msg_correlation_id
        assert correlation_id is not None
        assert envelope.msg_meta.gateway_context is not None
        assert envelope.msg_meta.gateway_context.task_context is not None
        proof = scheduler_context_signer().issue_guidance_status(
            team_id=self.gateway.config.gateway.team_id,
            agent_id="manager_agent_1",
            correlation_id=correlation_id,
            steering_context_id=steering_context_id(steering),
            delivery_digest=guidance_delivery_digest(envelope.msg_meta.gateway_context.task_context),
            target_task_id=steering.target_task_id,
            status=TaskSteeringStatus.ACCEPTED,
            status_code=None,
            status_reason="accepted",
        )
        await self.gateway._manager_client.handle_response(
            MessageEnvelope(
                msg_content=TaskSteering(
                    steering_type=TaskSteeringType.STATUS,
                    target_task_id=steering.target_task_id,
                    target_correlation_id=(steering.target_correlation_id),
                    conversation_id=steering.conversation_id,
                    status=TaskSteeringStatus.ACCEPTED,
                    status_reason="accepted",
                    status_proof=proof,
                ),
                msg_header=MessageHeader(
                    from_agent_id="manager_agent_1",
                    to_routing_path="team_steering_gateway",
                    agent_signature="",
                ),
                msg_meta=MessageMeta(
                    msg_correlation_id=correlation_id,
                    conversation_id=steering.conversation_id,
                    requester_type=RequesterType.AGENT_REQUESTER,
                ),
            )
        )


class _StaleSteeringThenTaskTransport:
    def __init__(self) -> None:
        self.gateway: UserGateway | None = None
        self.operational: list[MessageEnvelope] = []
        self.durable: list[MessageEnvelope] = []

    async def publish_operational(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        del routing_key
        self.operational.append(envelope)
        assert self.gateway is not None
        steering = envelope.msg_content
        assert isinstance(steering, TaskSteering)
        correlation_id = envelope.msg_meta.msg_correlation_id
        assert correlation_id is not None
        assert envelope.msg_meta.gateway_context is not None
        assert envelope.msg_meta.gateway_context.task_context is not None
        proof = scheduler_context_signer().issue_guidance_status(
            team_id=self.gateway.config.gateway.team_id,
            agent_id="manager_agent_1",
            correlation_id=correlation_id,
            steering_context_id=steering_context_id(steering),
            delivery_digest=guidance_delivery_digest(envelope.msg_meta.gateway_context.task_context),
            target_task_id=steering.target_task_id,
            status=TaskSteeringStatus.STALE,
            status_code=TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND,
            status_reason="Target task was not found.",
        )
        await self.gateway._manager_client.handle_response(
            MessageEnvelope(
                msg_content=TaskSteering(
                    steering_id=steering.steering_id,
                    steering_type=TaskSteeringType.STATUS,
                    target_task_id=steering.target_task_id,
                    target_correlation_id=steering.target_correlation_id,
                    conversation_id=steering.conversation_id,
                    status=TaskSteeringStatus.STALE,
                    status_code=TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND,
                    status_reason="Target task was not found.",
                    idempotency_key=steering.idempotency_key,
                    status_proof=proof,
                ),
                msg_header=MessageHeader(
                    from_agent_id="manager_agent_1",
                    to_routing_path="team_steering_gateway",
                    agent_signature="",
                ),
                msg_meta=MessageMeta(
                    msg_correlation_id=correlation_id,
                    conversation_id=steering.conversation_id,
                    requester_type=RequesterType.AGENT_REQUESTER,
                ),
            )
        )

    async def publish_durable(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        del routing_key
        self.durable.append(envelope)
        assert self.gateway is not None
        task = envelope.msg_content
        assert isinstance(task, Task)
        await self.gateway._manager_client.handle_response(
            MessageEnvelope(
                msg_content=Task(
                    task_id=task.task_id,
                    task_type=MessageMetaType.RESPONSE,
                    answer="Restart request accepted.",
                ),
                msg_header=MessageHeader(
                    from_agent_id="manager_agent_1",
                    to_routing_path="team_steering_gateway",
                    agent_signature="",
                ),
                msg_meta=envelope.msg_meta.model_copy(
                    update={
                        "requester_type": RequesterType.USER_REQUESTER,
                        "is_response_requested": False,
                    }
                ),
            )
        )


@pytest.mark.asyncio
async def test_gateway_task_steering_uses_session_owner_display_name(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.user.display_name = "Riley"
    config.gateway.users.enabled = True
    config.save()
    bootstrap_instance(config)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    transport = _SteeringTransport()
    gateway = UserGateway(
        config,
        state_store=store,
        manager_transport=transport,
    )
    transport.gateway = gateway
    alice = store.create_gateway_user(
        display_name="Alice",
        timezone="America/Chicago",
    )
    store.create_team_membership(
        canonical_user_id=alice.canonical_user_id,
        team_id=config.gateway.team_id,
        role="member",
    )
    session = store.create_session(
        session_key="website:web-chat:alice",
        conversation_id="conversation_alice",
        manager_agent_id=config.manager.manager_agent_id,
        channel_name="website",
        user_id=alice.canonical_user_id,
        chat_id="web-chat",
        owner_canonical_user_id=alice.canonical_user_id,
    )

    await _send_task_steering(
        gateway,
        "include Alice's constraint",
        session_key=session.session_key,
        target_task_id="task_active",
        canonical_user_id=alice.canonical_user_id,
    )

    assert len(transport.operational) == 1
    published, _ = transport.operational[0]
    assert published.msg_meta.from_agent_name == "Alice"
    assert published.msg_meta.request_timezone == "America/Chicago"
    assert published.msg_meta.gateway_context is not None
    assert (
        published.msg_meta.gateway_context.canonical_user_id == alice.canonical_user_id
    )


@pytest.mark.parametrize(
    ("request_kind", "credential_status"),
    [
        ("interactive", REQUEST_STATUS_WAITING_FOR_CREDENTIAL),
        (
            "secure_credential_collection_result",
            REQUEST_STATUS_WAITING_FOR_CREDENTIAL_RESULT,
        ),
    ],
)
@pytest.mark.asyncio
async def test_user_message_during_credential_workflow_stays_with_running_request(
    tmp_path: Path,
    request_kind: str,
    credential_status: str,
) -> None:
    transport = _StaleSteeringThenTaskTransport()
    gateway = UserGateway(_config(tmp_path), manager_transport=transport)
    transport.gateway = gateway
    session = gateway.application.resolve_session(
        channel_name="cli", user_id="user", chat_id="cli"
    )
    gateway.state_store.record_request(
        correlation_id="corr_credential",
        session_key=session.session_key,
        request_kind=request_kind,
        request_text="store credential",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id="task_waiting_for_credential",
        run_state=RUN_STATE_RUNNING,
        status=credential_status,
    )
    gateway._manager_client.register_response_channel(
        "corr_credential",
        queue=asyncio.Queue(),
    )

    try:
        response = await gateway.application.send_user_message(
            "restart yourself", session_key=session.session_key
        )
    finally:
        gateway._manager_client.unregister_response_channel("corr_credential")

    assert response.message_type == "task_steering"
    assert response.text == NOT_STARTED_TEXT
    assert len(transport.operational) == 1
    assert transport.durable == []
    assert gateway.request_repository.get_held_guidance(response.correlation_id) is not None
    credential_request = gateway.state_store.get_request("corr_credential")
    assert credential_request is not None
    assert credential_request.status == credential_status


@pytest.mark.asyncio
async def test_running_request_ignores_completed_guidance(
    tmp_path: Path,
) -> None:
    gateway = UserGateway(_config(tmp_path))
    session = gateway.application.resolve_session(
        channel_name="cli",
        user_id="user",
        chat_id="cli",
    )
    gateway.state_store.record_request(
        correlation_id="corr_credential_parent",
        session_key=session.session_key,
        request_kind="interactive",
        request_text="store credential",
        conversation_id=session.conversation_id,
        followup_to_task_id="task_waiting_for_credential",
        status=REQUEST_STATUS_WAITING_FOR_CREDENTIAL,
        active_task_id="task_credential",
        run_state=RUN_STATE_RUNNING,
    )
    gateway.state_store.record_request(
        correlation_id="corr_completed_steering",
        session_key=session.session_key,
        request_kind="task_steering",
        request_text="include this detail",
        conversation_id=session.conversation_id,
        followup_to_task_id="task_waiting_for_credential",
        status="accepted",
    )

    running = gateway._request_service.running_request(
        session_key=session.session_key, conversation_id=session.conversation_id
    )
    assert running.correlation_id == "corr_credential_parent"
    assert running.active_task_id == "task_credential"


@pytest.mark.asyncio
async def test_guidance_for_a_task_the_lead_has_not_admitted_is_held_without_new_work(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.gateway.users.enabled = True
    config.save()
    bootstrap_instance(config)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    transport = _StaleSteeringThenTaskTransport()
    gateway = UserGateway(
        config,
        state_store=store,
        manager_transport=transport,
    )
    transport.gateway = gateway
    user = store.create_gateway_user(
        display_name="Web User",
        timezone="UTC",
    )
    store.create_team_membership(
        canonical_user_id=user.canonical_user_id,
        team_id=config.gateway.team_id,
        role="member",
    )
    session = store.create_session(
        session_key="website:web-chat:stale-steering",
        conversation_id="conversation_stale_steering",
        manager_agent_id=config.manager.manager_agent_id,
        channel_name="website",
        user_id=user.canonical_user_id,
        chat_id="web-chat",
        owner_canonical_user_id=user.canonical_user_id,
    )
    gateway.state_store.record_request(
        correlation_id="corr_stale_active_task",
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Long-running request",
        conversation_id=session.conversation_id,
        followup_to_task_id="task_previous",
        active_task_id="task_waiting_for_admission",
        run_state=RUN_STATE_RUNNING,
        status="pending",
    )

    response = await gateway.application.send_user_message(
        "restart yourself",
        session_key=session.session_key,
        channel_name="website",
        user_id=user.canonical_user_id,
        chat_id="web-chat",
        original_message_id="web_restart_request",
        canonical_user_id=user.canonical_user_id,
    )

    assert response.message_type == "task_steering"
    assert response.text == NOT_STARTED_TEXT
    assert len(transport.operational) == 1
    assert transport.durable == []
    running = gateway.state_store.get_request("corr_stale_active_task")
    assert running.run_state == RUN_STATE_RUNNING
    guidance = gateway.state_store.get_request(response.correlation_id)
    assert guidance.request_kind == "task_steering"
    assert guidance.status == "held"
    held = gateway.request_repository.get_held_guidance(response.correlation_id)
    assert held.target_correlation_id == running.correlation_id
    history = gateway._transcript_service.history_page(
        owner_canonical_user_id=session.owner_canonical_user_id,
        session_key=session.session_key,
        before_cursor=None,
    )
    assert [message.content for message in history.messages] == [
        "restart yourself",
        NOT_STARTED_TEXT,
    ]


@pytest.mark.asyncio
async def test_uncertain_request_publication_keeps_later_messages_on_that_request(
    tmp_path: Path,
) -> None:
    class UncertainPublication(_SteeringTransport):
        durable_attempts = 0

        async def publish_durable(self, envelope, *, routing_key):
            self.durable_attempts += 1
            # The broker may have saved the message before this error.
            raise RuntimeError("Publication acknowledgment was lost")

    transport = UncertainPublication()
    gateway = UserGateway(_config(tmp_path), manager_transport=transport)
    transport.gateway = gateway
    session = gateway.application.start_new_session()

    with pytest.raises(RuntimeError, match="acknowledgment was lost"):
        await gateway.application.send_user_message(
            "Prepare the report", session_key=session.session_key
        )
    running = gateway._request_service.running_request(
        session_key=session.session_key, conversation_id=session.conversation_id
    )
    assert running is not None
    response = await gateway.application.send_user_message(
        "Use June figures", session_key=session.session_key
    )

    assert response.message_type == "task_steering"
    assert transport.durable_attempts == 1
    steering = transport.operational[0][0].msg_content
    assert steering.target_task_id == running.active_task_id
    assert steering.target_correlation_id == running.correlation_id


@pytest.mark.asyncio
async def test_newer_guidance_waits_for_an_older_in_flight_publication(tmp_path: Path) -> None:
    class DelayedFirstGuidance(_SteeringTransport):
        def __init__(self):
            super().__init__()
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def publish_operational(self, envelope, *, routing_key):
            if envelope.msg_content.guidance_text == "First guidance":
                self.entered.set()
                await self.release.wait()
            await super().publish_operational(envelope, routing_key=routing_key)

    transport = DelayedFirstGuidance()
    gateway = UserGateway(_config(tmp_path), manager_transport=transport)
    transport.gateway = gateway
    session = gateway.application.start_new_session()
    first = asyncio.create_task(_send_task_steering(
        gateway, "First guidance", session_key=session.session_key, target_task_id="task_running"
    ))
    try:
        async with asyncio.timeout(10):
            await transport.entered.wait()
            second = await gateway.application.send_user_message(
                "Second guidance", session_key=session.session_key
            )
            assert transport.operational == []
            # The timer must obey the same ordering as a direct send.
            await gateway._thread_guidance.retry_held()
            assert transport.operational == []
            transport.release.set()
            await first
            await gateway._thread_guidance.retry_held()
    finally:
        transport.release.set()
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)

    assert [envelope.msg_content.guidance_text for envelope, _ in transport.operational] == [
        "First guidance", "Second guidance"
    ]
    assert gateway.request_repository.get_held_guidance(second.correlation_id) is None


@pytest.mark.asyncio
async def test_unconfirmed_older_guidance_keeps_its_order_after_gateway_restart(tmp_path: Path) -> None:
    config = _config(tmp_path)
    path = str(tmp_path / "gateway.db")
    first_transport = _StaleSteeringThenTaskTransport()
    first_gateway = UserGateway(config, state_store=GatewayStateStore(path), manager_transport=first_transport)
    first_transport.gateway = first_gateway
    session = first_gateway.application.start_new_session()
    first = await _send_task_steering(
        first_gateway, "First guidance", session_key=session.session_key, target_task_id="task_running"
    )
    assert first_gateway.request_repository.get_held_guidance(first.correlation_id) is not None

    next_transport = _StaleSteeringThenTaskTransport()
    next_gateway = UserGateway(config, state_store=GatewayStateStore(path), manager_transport=next_transport)
    next_transport.gateway = next_gateway
    second = await next_gateway.application.send_user_message("Second guidance", session_key=session.session_key)
    await next_gateway._thread_guidance.retry_held()

    assert next_transport.operational
    assert all(envelope.msg_content.guidance_text == "First guidance" for envelope in next_transport.operational)
    assert next_gateway.request_repository.get_held_guidance(second.correlation_id) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("root_status", ["open_wait", "timed_out", "waiting_for_credential", "waiting_for_credential_result"])
async def test_sibling_schedule_final_never_finishes_the_original_chat_request(tmp_path: Path, root_status: str) -> None:
    class CaptureRoot(_SteeringTransport):
        def __init__(self):
            super().__init__()
            self.root = None
            self.started = asyncio.Event()

        async def publish_durable(self, envelope, *, routing_key):
            self.root = envelope
            self.started.set()

    transport = CaptureRoot()
    gateway = UserGateway(_config(tmp_path), manager_transport=transport)
    transport.gateway = gateway
    session = gateway.application.start_new_session()
    original = asyncio.create_task(gateway.application.send_user_message(
        "Save a timer and delegate the rest", session_key=session.session_key
    ))
    try:
        async with asyncio.timeout(10):
            await transport.started.wait()
            root = transport.root
            correlation = root.msg_meta.msg_correlation_id
            root_id = root.msg_content.task_id
            if root_status != "open_wait":
                original.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await original
                gateway.state_store.update_request_status(correlation, root_status)
            before = gateway.state_store.get_request(correlation)

            def response(task_id, text):
                return MessageEnvelope(
                    msg_content=Task(task_id=task_id, task_type=MessageMetaType.RESPONSE, answer=text),
                    msg_header=MessageHeader(from_agent_id="manager_agent_1"),
                    msg_meta=root.msg_meta,
                )

            await gateway._manager_client.handle_response(response("task_scheduled", "Timer result"))
            after = gateway.state_store.get_request(correlation)
            assert after == before
            assert after.run_state == RUN_STATE_RUNNING
            if root_status == "open_wait":
                assert not original.done()
            await gateway._manager_client.handle_response(response(root_id, "Original result"))
            if root_status == "open_wait":
                assert (await original).text == "Original result"
            assert gateway.state_store.get_request(correlation).run_state == "finished"
    finally:
        original.cancel()
        await asyncio.gather(original, return_exceptions=True)


async def _append_async(items: list[object], item: object) -> None:
    items.append(item)


@pytest.mark.asyncio
async def test_genuine_gateway_signed_refusal_reaches_person_and_does_not_block_later_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C13: a genuinely gateway-signed message refused by the lead reaches the person and does not block later messages."""
    from assistant_gateway.application.thread_guidance import UNCONFIRMED_TEXT
    from custom_agents.task_steering_runtime import (
        GUIDANCE_CONTEXT_REJECTED_REASON,
        consume_pending_proactive_guidance_message,
        handle_task_steering_message,
    )
    from tests.test_nats_transport_and_task_steering import (
        _F15_CONV,
        _F15_TASK,
        _F15_TEAM,
        _f15_harness,
    )

    use_gateway_and_scheduler_keys(monkeypatch)
    try:
        _mgr, lead_agent, lead_replies, _fw = _f15_harness(tmp_path / "lead")
        config = _config(tmp_path)
        config.gateway.team_id = _F15_TEAM
        config.manager.manager_agent_id = lead_agent.id
        config.save()
        bootstrap_instance(config)
        store = GatewayStateStore(str(tmp_path / "gateway.db"))

        emitted: list[object] = []

        class _RealLeadTransport:
            def __init__(self) -> None:
                self.gateway: UserGateway | None = None
                self.deliver_reply_inline = True
                self.sent_envelopes: list[MessageEnvelope] = []
                self.deferred_replies: list[MessageEnvelope] = []

            async def publish_durable(self, envelope, *, routing_key):
                del envelope, routing_key

            async def publish_operational(self, envelope, *, routing_key):
                del routing_key
                self.sent_envelopes.append(envelope)
                before = len(lead_replies)
                await handle_task_steering_message(
                    lead_agent,
                    envelope.msg_content,
                    envelope.msg_header,
                    envelope.msg_meta,
                )
                assert len(lead_replies) == before + 1
                reply = lead_replies[-1]
                if self.deliver_reply_inline:
                    assert self.gateway is not None
                    await self.gateway._manager_client.handle_response(reply)
                else:
                    self.deferred_replies.append(reply)

        transport = _RealLeadTransport()
        gateway = UserGateway(config, state_store=store, manager_transport=transport)
        transport.gateway = gateway
        gateway._event_output.emit = lambda event: _append_async(emitted, event)  # type: ignore[method-assign]
        gateway._thread_guidance._settings = type(gateway._thread_guidance._settings)(
            response_route=gateway._thread_guidance._settings.response_route,
            status_timeout_seconds=0.02,
            retry_seconds=15.0,
        )
        # Session owned by another person: the gateway signs a genuine context for
        # "usr_other", which the real lead refuses (reason=another_person).
        session = store.create_session(
            session_key="website:web-chat:other",
            conversation_id=_F15_CONV,
            manager_agent_id=lead_agent.id,
            channel_name="website",
            user_id="usr_other",
            chat_id="web-chat",
            owner_canonical_user_id="usr_other",
        )
        store.record_request(
            correlation_id="corr_running",
            session_key=session.session_key,
            request_kind="interactive",
            request_text="Prepare the report",
            conversation_id=_F15_CONV,
            followup_to_task_id=None,
            active_task_id=_F15_TASK,
            run_state=RUN_STATE_RUNNING,
        )

        # 1. Inline refusal: person is told it was not used, copy is released.
        refused_reply = await gateway.application.send_user_message(
            "Change the chart to Q4.",
            session_key=session.session_key,
            canonical_user_id="usr_other",
        )
        assert len(transport.sent_envelopes) == 1
        assert lead_replies[-1].msg_content.status == TaskSteeringStatus.REJECTED
        assert lead_replies[-1].msg_content.status_code is None
        assert GUIDANCE_CONTEXT_REJECTED_REASON in refused_reply.text
        assert refused_reply.text != UNCONFIRMED_TEXT
        assert gateway.request_repository.get_held_guidance(refused_reply.correlation_id) is None
        assert await consume_pending_proactive_guidance_message(lead_agent, _F15_TASK) == ""

        # 2. A later message on the same request is NOT blocked behind the refused copy.
        second_reply = await gateway.application.send_user_message(
            "Second message on same request.",
            session_key=session.session_key,
            canonical_user_id="usr_other",
        )
        assert len(transport.sent_envelopes) == 2
        assert lead_replies[-1].msg_content.status == TaskSteeringStatus.REJECTED
        assert GUIDANCE_CONTEXT_REJECTED_REASON in second_reply.text
        assert gateway.request_repository.get_held_guidance(second_reply.correlation_id) is None

        # 3. Late refusal (arriving after inline timeout) also tells the person,
        # releases the held copy, and allows subsequent messages to flow.
        transport.deliver_reply_inline = False
        late_reply = await gateway.application.send_user_message(
            "Late refused guidance.",
            session_key=session.session_key,
            canonical_user_id="usr_other",
        )
        assert late_reply.text == UNCONFIRMED_TEXT
        assert gateway.request_repository.get_held_guidance(late_reply.correlation_id) is not None
        assert len(transport.deferred_replies) == 1
        await gateway._manager_client.handle_response(transport.deferred_replies.pop())
        assert gateway.request_repository.get_held_guidance(late_reply.correlation_id) is None
        assert len(emitted) == 1
        assert GUIDANCE_CONTEXT_REJECTED_REASON in emitted[0].text

        transport.deliver_reply_inline = True
        after_late_reply = await gateway.application.send_user_message(
            "Follow-up after late refusal.",
            session_key=session.session_key,
            canonical_user_id="usr_other",
        )
        assert len(transport.sent_envelopes) == 4
        assert lead_replies[-1].msg_content.status == TaskSteeringStatus.REJECTED
        assert GUIDANCE_CONTEXT_REJECTED_REASON in after_late_reply.text
        assert gateway.request_repository.get_held_guidance(after_late_reply.correlation_id) is None
    finally:
        forget_task_context_keys()


class _RealLeadGatewayHarness:
    """Wires a real UserGateway against a real _f15_harness team lead."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        owner_id: str | None = None,
        status_timeout_seconds: float = 0.05,
        clock=None,
        context_verifier: ContextVerifier | None = None,
    ) -> None:
        from custom_agents.task_steering_runtime import handle_task_steering_message
        from tests.test_nats_transport_and_task_steering import (
            _F15_CONV,
            _F15_OWNER,
            _F15_TASK,
            _F15_TEAM,
            _f15_harness,
        )

        self.team_id = _F15_TEAM
        self.task_id = _F15_TASK
        self.conversation_id = _F15_CONV
        self.owner_id = owner_id or _F15_OWNER
        self.manager, self.lead, self.lead_replies, self.forwarded = _f15_harness(
            tmp_path / "lead"
        )
        self.emitted: list[object] = []
        self.sent_envelopes: list[MessageEnvelope] = []
        self.deferred_replies: list[MessageEnvelope] = []
        self.deliver_reply_inline = True
        self.drop_outbound = False
        self.on_publish = None

        harness = self

        class _Transport:
            async def publish_durable(self, envelope, *, routing_key):
                del envelope, routing_key

            async def publish_operational(self, envelope, *, routing_key):
                del routing_key
                harness.sent_envelopes.append(envelope)
                if harness.on_publish is not None:
                    await harness.on_publish(envelope)
                if harness.drop_outbound:
                    return
                before = len(harness.lead_replies)
                await handle_task_steering_message(
                    harness.lead,
                    envelope.msg_content,
                    envelope.msg_header,
                    envelope.msg_meta,
                )
                assert len(harness.lead_replies) == before + 1
                reply = harness.lead_replies[-1]
                if harness.deliver_reply_inline:
                    await harness.gateway._manager_client.handle_response(reply)
                else:
                    harness.deferred_replies.append(reply)

        config = _config(tmp_path)
        config.gateway.team_id = self.team_id
        config.manager.manager_agent_id = self.lead.id
        config.save()
        bootstrap_instance(config)
        self.store = GatewayStateStore(str(tmp_path / "gateway.db"))
        self.gateway = UserGateway(
            config,
            state_store=self.store,
            manager_transport=_Transport(),
            clock=clock,
        )
        if context_verifier is not None:
            self.gateway._thread_guidance._context_verifier = context_verifier
        self.gateway._event_output.emit = (  # type: ignore[method-assign]
            lambda event: _append_async(self.emitted, event)
        )
        self.gateway._thread_guidance._settings = type(
            self.gateway._thread_guidance._settings
        )(
            response_route=self.gateway._thread_guidance._settings.response_route,
            status_timeout_seconds=status_timeout_seconds,
            retry_seconds=15.0,
        )
        self.session = self.store.create_session(
            session_key=f"website:web-chat:{self.owner_id}",
            conversation_id=self.conversation_id,
            manager_agent_id=self.lead.id,
            channel_name="website",
            user_id=self.owner_id,
            chat_id="web-chat",
            owner_canonical_user_id=self.owner_id,
        )
        self.store.record_request(
            correlation_id="corr_running",
            session_key=self.session.session_key,
            request_kind="interactive",
            request_text="Prepare the report",
            conversation_id=self.conversation_id,
            followup_to_task_id=None,
            active_task_id=self.task_id,
            run_state=RUN_STATE_RUNNING,
        )

    async def send_guidance(self, text: str):
        return await self.gateway.application.send_user_message(
            text,
            session_key=self.session.session_key,
            canonical_user_id=self.owner_id,
        )

    def forged_status_envelope(
        self,
        *,
        correlation_id: str,
        status: TaskSteeringStatus,
        status_code: TaskSteeringStatusCode | None = None,
        status_reason: str = "Forged refusal.",
        from_agent_id: str | None = None,
        target_task_id: str | None = None,
        status_proof=None,
    ) -> MessageEnvelope:
        return MessageEnvelope(
            msg_content=TaskSteering(
                steering_type=TaskSteeringType.STATUS,
                target_task_id=self.task_id if target_task_id is None else target_task_id,
                target_correlation_id="corr_running",
                conversation_id=self.conversation_id,
                status=status,
                status_code=status_code,
                status_reason=status_reason,
                idempotency_key=correlation_id,
                status_proof=status_proof,
            ),
            msg_header=MessageHeader(
                from_agent_id=self.lead.id if from_agent_id is None else from_agent_id,
                to_routing_path=self.gateway.config.manager.response_queue_name,
                agent_signature="",
            ),
            msg_meta=MessageMeta(
                msg_correlation_id=correlation_id,
                conversation_id=self.conversation_id,
                requester_type=RequesterType.AGENT_REQUESTER,
            ),
        )


@pytest.mark.parametrize(
    ("status", "status_code", "proof_kind", "expected_reason"),
    [
        (TaskSteeringStatus.REJECTED, None, "missing", GUIDANCE_REASON_PROOF_MISSING),
        (TaskSteeringStatus.ACCEPTED, None, "missing", GUIDANCE_REASON_PROOF_MISSING),
        (
            TaskSteeringStatus.STALE,
            TaskSteeringStatusCode.TARGET_TASK_TERMINAL,
            "missing",
            GUIDANCE_REASON_PROOF_MISSING,
        ),
        (TaskSteeringStatus.REJECTED, None, "bad_signature", GUIDANCE_REASON_PROOF_INVALID),
        (TaskSteeringStatus.ACCEPTED, None, "unknown_key", GUIDANCE_REASON_PROOF_INVALID),
        (TaskSteeringStatus.REJECTED, None, "expired", GUIDANCE_REASON_PROOF_INVALID),
    ],
)
@pytest.mark.asyncio
async def test_forged_status_reply_is_ignored_on_late_and_inline_paths(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    status: TaskSteeringStatus,
    status_code: TaskSteeringStatusCode | None,
    proof_kind: str,
    expected_reason: str,
) -> None:
    """A1: forged STATUS replies (missing or invalid proof) leave guidance held, notify nothing, and warn."""
    harness = _RealLeadGatewayHarness(tmp_path)
    harness.drop_outbound = True
    held_reply = await harness.send_guidance("Use June figures.")
    assert held_reply.text == UNCONFIRMED_TEXT
    corr_id = held_reply.correlation_id
    held = harness.gateway.request_repository.get_held_guidance(corr_id)
    assert held is not None
    expected_ctx = steering_context_id(TaskSteering.model_validate_json(held.steering_json))
    sent_ctx = harness.sent_envelopes[-1].msg_meta.gateway_context.task_context
    assert sent_ctx is not None
    delivery_digest = guidance_delivery_digest(sent_ctx)

    def make_forged(target_corr: str, target_ctx: str, target_digest: str) -> MessageEnvelope:
        if proof_kind == "missing":
            proof = None
        elif proof_kind == "bad_signature":
            genuine = scheduler_context_signer().issue_guidance_status(
                team_id=harness.team_id,
                agent_id=harness.lead.id,
                correlation_id=target_corr,
                steering_context_id=target_ctx,
                delivery_digest=target_digest,
                target_task_id=harness.task_id,
                status=status,
                status_code=status_code,
                status_reason="Forged refusal.",
            )
            proof = genuine.model_copy(update={"signature": "AAAA" + genuine.signature[4:]})
        elif proof_kind == "unknown_key":
            other_priv, _pub = generate_signing_key("scheduler")
            proof = ContextSigner.from_value("scheduler", other_priv).issue_guidance_status(
                team_id=harness.team_id,
                agent_id=harness.lead.id,
                correlation_id=target_corr,
                steering_context_id=target_ctx,
                delivery_digest=target_digest,
                target_task_id=harness.task_id,
                status=status,
                status_code=status_code,
                status_reason="Forged refusal.",
            )
        elif proof_kind == "expired":
            past = datetime.now(timezone.utc) - timedelta(hours=48)
            proof = scheduler_context_signer().issue_guidance_status(
                team_id=harness.team_id,
                agent_id=harness.lead.id,
                correlation_id=target_corr,
                steering_context_id=target_ctx,
                delivery_digest=target_digest,
                target_task_id=harness.task_id,
                status=status,
                status_code=status_code,
                status_reason="Forged refusal.",
                now=past,
            )
        else:
            raise AssertionError(proof_kind)

        return harness.forged_status_envelope(
            correlation_id=target_corr,
            status=status,
            status_code=status_code,
            status_reason="Forged refusal.",
            status_proof=proof,
        )

    forged = make_forged(corr_id, expected_ctx, delivery_digest)

    # Late path: ignored, stays held, person told nothing, warning logged.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._manager_client.handle_response(forged)
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    assert harness.emitted == []
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={expected_reason}" in record.getMessage()
        and f"held_correlation_id={corr_id}" in record.getMessage()
        for record in caplog.records
    )

    # Inline retry path on a fresh harness: forged reply arrives during wait -> ignored, stays held.
    inline_harness = _RealLeadGatewayHarness(tmp_path / "inline")
    inline_harness.drop_outbound = True
    inline_held = await inline_harness.send_guidance("Use July figures.")
    inline_corr = inline_held.correlation_id
    inline_record = inline_harness.gateway.request_repository.get_held_guidance(inline_corr)
    assert inline_record is not None
    inline_ctx = steering_context_id(TaskSteering.model_validate_json(inline_record.steering_json))

    async def inject_forged(envelope: MessageEnvelope) -> None:
        env_ctx = envelope.msg_meta.gateway_context.task_context
        assert env_ctx is not None
        inline_forged = make_forged(inline_corr, inline_ctx, guidance_delivery_digest(env_ctx))
        await inline_harness.gateway._manager_client.handle_response(inline_forged)

    inline_harness.on_publish = inject_forged
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await inline_harness.gateway._thread_guidance.retry_held()
    assert inline_harness.gateway.request_repository.get_held_guidance(inline_corr) is not None
    assert inline_harness.emitted == []
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={expected_reason}" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_replayed_genuine_proof_from_another_guidance_message_is_rejected(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A1: replaying a genuine lead-signed proof from guidance G1 onto G2 leaves G2 held and logs a warning."""
    harness = _RealLeadGatewayHarness(tmp_path)

    # G1 is delivered to the real lead and gets a genuine signed ACCEPTED proof.
    g1_reply = await harness.send_guidance("First genuine guidance.")
    assert harness.gateway.request_repository.get_held_guidance(g1_reply.correlation_id) is None
    g1_proof = harness.lead_replies[-1].msg_content.status_proof
    assert g1_proof is not None

    # G2 is held (lead has not answered G2 yet).
    harness.drop_outbound = True
    g2_reply = await harness.send_guidance("Second held guidance.")
    assert g2_reply.text == UNCONFIRMED_TEXT
    g2_corr = g2_reply.correlation_id
    assert harness.gateway.request_repository.get_held_guidance(g2_corr) is not None

    # Replay 1: G1's proof pasted onto an envelope carrying G2's correlation_id.
    replayed_corr = harness.lead_replies[-1].model_copy(
        update={
            "msg_meta": harness.lead_replies[-1].msg_meta.model_copy(
                update={"msg_correlation_id": g2_corr}
            )
        }
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._manager_client.handle_response(replayed_corr)
    assert harness.gateway.request_repository.get_held_guidance(g2_corr) is not None
    assert harness.emitted == []
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={GUIDANCE_REASON_CORRELATION_MISMATCH}" in record.getMessage()
        for record in caplog.records
    )

    # Replay 2: proof matching G2's correlation_id and delivery_digest but naming G1's steering_context_id.
    g2_ctx = harness.sent_envelopes[-1].msg_meta.gateway_context.task_context
    assert g2_ctx is not None
    wrong_ctx_proof = scheduler_context_signer().issue_guidance_status(
        team_id=harness.team_id,
        agent_id=harness.lead.id,
        correlation_id=g2_corr,
        steering_context_id=g1_proof.proof.steering_context_id,
        delivery_digest=guidance_delivery_digest(g2_ctx),
        target_task_id=harness.task_id,
        status=TaskSteeringStatus.ACCEPTED,
        status_code=None,
        status_reason="Accepted.",
    )
    replayed_ctx = harness.forged_status_envelope(
        correlation_id=g2_corr,
        status=TaskSteeringStatus.ACCEPTED,
        status_reason="Accepted.",
        status_proof=wrong_ctx_proof,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._manager_client.handle_response(replayed_ctx)
    assert harness.gateway.request_repository.get_held_guidance(g2_corr) is not None
    assert harness.emitted == []
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={GUIDANCE_REASON_CONTEXT_MISMATCH}" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("mutation", "expected_reason"),
    [
        ("status", GUIDANCE_REASON_STATUS_MISMATCH),
        ("status_code", GUIDANCE_REASON_STATUS_MISMATCH),
        ("status_reason", GUIDANCE_REASON_STATUS_MISMATCH),
        ("target_task_id", GUIDANCE_REASON_TARGET_TASK_MISMATCH),
        ("from_agent_id", GUIDANCE_REASON_WRONG_SENDER),
    ],
)
@pytest.mark.asyncio
async def test_tampered_genuine_status_reply_is_rejected(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    mutation: str,
    expected_reason: str,
) -> None:
    """A1: mutating any bound field of a genuine lead-signed reply causes the gateway to ignore it."""
    harness = _RealLeadGatewayHarness(tmp_path)
    harness.deliver_reply_inline = False
    held_reply = await harness.send_guidance("Include the appendix.")
    corr_id = held_reply.correlation_id
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    genuine = harness.deferred_replies.pop()
    assert genuine.msg_content.status_proof is not None

    if mutation == "status":
        tampered = genuine.model_copy(
            update={
                "msg_content": genuine.msg_content.model_copy(
                    update={"status": TaskSteeringStatus.REJECTED}
                )
            }
        )
    elif mutation == "status_code":
        tampered = genuine.model_copy(
            update={
                "msg_content": genuine.msg_content.model_copy(
                    update={"status_code": TaskSteeringStatusCode.TARGET_TASK_TERMINAL}
                )
            }
        )
    elif mutation == "status_reason":
        tampered = genuine.model_copy(
            update={
                "msg_content": genuine.msg_content.model_copy(
                    update={"status_reason": "Injected phishing text."}
                )
            }
        )
    elif mutation == "target_task_id":
        tampered = genuine.model_copy(
            update={
                "msg_content": genuine.msg_content.model_copy(
                    update={"target_task_id": "task_other"}
                )
            }
        )
    elif mutation == "from_agent_id":
        tampered = genuine.model_copy(
            update={
                "msg_header": genuine.msg_header.model_copy(
                    update={"from_agent_id": "worker_impostor"}
                )
            }
        )
    else:
        raise AssertionError(mutation)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._manager_client.handle_response(tampered)

    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    assert harness.emitted == []
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={expected_reason}" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_reflection_probe_unsigned_refusal_does_not_settle_held_guidance(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Attack B end-to-end: a rogue worker cannot use the real lead to mint a refusal proof for held guidance."""
    from custom_agents.task_steering_runtime import handle_task_steering_message

    harness = _RealLeadGatewayHarness(tmp_path)
    harness.drop_outbound = True
    held_reply = await harness.send_guidance("Use Q4 totals.")
    corr_id = held_reply.correlation_id
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    captured_genuine = harness.sent_envelopes[-1]

    # Rogue worker sends both an unsigned forged copy and a gateway_context-stripped copy
    # to the real team lead naming the person's held correlation_id and gateway response route.
    stripped = captured_genuine.model_copy(
        update={
            "msg_header": MessageHeader(
                from_agent_id="rogue_worker",
                to_routing_path=RoutingType.ALL_AGENTS_ROUTE,
                response_routing_key=harness.gateway.config.manager.response_queue_name,
            ),
            "msg_meta": captured_genuine.msg_meta.model_copy(update={"gateway_context": None}),
        }
    )
    before = len(harness.lead_replies)
    await handle_task_steering_message(
        harness.lead, stripped.msg_content, stripped.msg_header, stripped.msg_meta
    )
    assert len(harness.lead_replies) == before + 1
    reflected_reply = harness.lead_replies[-1]
    assert reflected_reply.msg_content.status is TaskSteeringStatus.REJECTED
    assert reflected_reply.msg_content.status_proof is None

    # Deliver the real lead's reflected reply to the real gateway: ignored, guidance stays held.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._manager_client.handle_response(reflected_reply)
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    assert harness.emitted == []
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={GUIDANCE_REASON_PROOF_MISSING}" in record.getMessage()
        for record in caplog.records
    )

    # When the real gateway retries against the real lead, the genuine guidance settles cleanly.
    harness.drop_outbound = False
    await harness.gateway._thread_guidance.retry_held()
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is None
    assert harness.gateway.state_store.get_request(corr_id).status == "accepted"


@pytest.mark.asyncio
async def test_wait_loop_discards_racing_forged_replies_and_logs_once_with_ignored_count(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C05: racing forged replies are discarded during wait, logged once, counted on final log, and never hang on frozen clock."""

    class _FrozenClock:
        def __init__(self, moment: datetime) -> None:
            self._moment = moment

        def now_utc(self) -> datetime:
            return self._moment

    frozen = _FrozenClock(datetime.now(timezone.utc))
    harness = _RealLeadGatewayHarness(tmp_path, status_timeout_seconds=0.15, clock=frozen)

    # 1. Racing forger sends 5 forged REJECTED replies right before the real lead's signed ACCEPTED arrives.
    async def race_forgeries(envelope: MessageEnvelope) -> None:
        corr_id = envelope.msg_meta.msg_correlation_id
        assert corr_id is not None
        for idx in range(5):
            forged = harness.forged_status_envelope(
                correlation_id=corr_id,
                status=TaskSteeringStatus.REJECTED,
                status_reason=f"Forged flood #{idx}",
            )
            await harness.gateway._manager_client.handle_response(forged)

    harness.on_publish = race_forgeries
    caplog.clear()
    with caplog.at_level(logging.INFO):
        reply = await harness.send_guidance("Include the methodology section.")

    assert reply.text != UNCONFIRMED_TEXT
    assert harness.gateway.request_repository.get_held_guidance(reply.correlation_id) is None
    assert harness.gateway.state_store.get_request(reply.correlation_id).status == "accepted"
    ignored_warnings = [
        record.getMessage()
        for record in caplog.records
        if f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
    ]
    assert len(ignored_warnings) == 1
    assert any(
        "event=gateway_guidance_settled" in record.getMessage()
        and "ignored_count=5" in record.getMessage()
        for record in caplog.records
    )

    # 2. Flood without any genuine reply under a frozen GatewayClock: deadline from loop.time() expires cleanly.
    harness.drop_outbound = True
    caplog.clear()
    with caplog.at_level(logging.INFO):
        held_reply = await asyncio.wait_for(
            harness.send_guidance("Second guidance flooded."), timeout=2.0
        )

    assert held_reply.text == UNVERIFIED_REFUSAL_TEXT
    assert harness.gateway.request_repository.get_held_guidance(held_reply.correlation_id) is not None
    ignored_warnings = [
        record.getMessage()
        for record in caplog.records
        if f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
    ]
    assert len(ignored_warnings) == 1
    assert any(
        "event=gateway_guidance_held" in record.getMessage()
        and "ignored_count=5" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_unverifiable_gateway_context_refusal_stays_held_and_blocks_later_guidance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C01 pinning test: unverifiable gateway context gets unsigned refusal, stays held, and later guidance waits."""
    from custom_agents.task_steering_runtime import GUIDANCE_STATUS_UNSIGNED_REFUSAL_EVENT

    # Build the gateway while it still has its normal gateway signer and scheduler verifier.
    harness = _RealLeadGatewayHarness(tmp_path, status_timeout_seconds=0.05)

    # Simulate a stale/rotated gateway verify key on the lead: the lead trusts only an unrelated gateway key.
    _other_priv, other_pub = generate_signing_key(ISSUER_GATEWAY)
    monkeypatch.setenv(ENV_VERIFY_KEYS, verify_keys_value([other_pub]))
    forget_task_context_keys()

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        first = await harness.send_guidance("First message with unverifiable gateway key.")

    # Lead sent unsigned REJECTED and logged event=guidance_status_unsigned_refusal;
    # gateway ignored it with reason=proof_missing, kept it held, and did NOT promise
    # the message would be passed.
    assert harness.lead_replies[-1].msg_content.status is TaskSteeringStatus.REJECTED
    assert harness.lead_replies[-1].msg_content.status_proof is None
    assert first.text == UNVERIFIED_REFUSAL_TEXT
    assert "will be passed" not in first.text
    assert harness.gateway.request_repository.get_held_guidance(first.correlation_id) is not None
    assert any(
        f"event={GUIDANCE_STATUS_UNSIGNED_REFUSAL_EVENT}" in record.getMessage()
        and f"correlation_id={first.correlation_id}" in record.getMessage()
        for record in caplog.records
    )
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={GUIDANCE_REASON_PROOF_MISSING}" in record.getMessage()
        and f"held_correlation_id={first.correlation_id}" in record.getMessage()
        for record in caplog.records
    )

    # Immediate retry_held backs off instead of resending or logging again.
    sent_after_first = len(harness.sent_envelopes)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._thread_guidance.retry_held()
    assert len(harness.sent_envelopes) == sent_after_first
    assert caplog.records == []

    # A second message on the same request waits behind the held first copy (never published out of order)
    # and also does not promise the message will be passed.
    sent_before_second = len(harness.sent_envelopes)
    second = await harness.send_guidance("Second message behind unverifiable copy.")
    assert second.text == UNVERIFIED_REFUSAL_TEXT
    assert "will be passed" not in second.text
    assert harness.gateway.request_repository.get_held_guidance(second.correlation_id) is not None
    assert len(harness.sent_envelopes) == sent_before_second


@pytest.mark.asyncio
async def test_signed_stale_not_found_from_real_lead_returns_not_started_and_retry_settles(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C04c + C10: signed STALE/TARGET_TASK_NOT_FOUND returns NOT_STARTED and keeps held; retry settles, both logging ignored_count=0."""
    harness = _RealLeadGatewayHarness(tmp_path)
    # Point the running request at a task the lead has not admitted yet.
    not_yet_task = "task_queued_not_admitted"
    harness.store.record_request(
        correlation_id="corr_running",
        session_key=harness.session.session_key,
        request_kind="interactive",
        request_text="Prepare the report",
        conversation_id=harness.conversation_id,
        followup_to_task_id=None,
        active_task_id=not_yet_task,
        run_state=RUN_STATE_RUNNING,
    )

    caplog.clear()
    with caplog.at_level(logging.INFO):
        reply = await harness.send_guidance("Wait for admission.")
    assert harness.lead_replies[-1].msg_content.status is TaskSteeringStatus.STALE
    assert (
        harness.lead_replies[-1].msg_content.status_code
        is TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND
    )
    assert harness.lead_replies[-1].msg_content.status_proof is not None
    assert reply.text == NOT_STARTED_TEXT
    assert harness.gateway.request_repository.get_held_guidance(reply.correlation_id) is not None
    assert any(
        "event=gateway_guidance_held" in record.getMessage()
        and "ignored_count=0" in record.getMessage()
        for record in caplog.records
    )

    # Once the lead admits the task, retry_held settles the held guidance as ACCEPTED.
    assert harness.manager.add_task(
        Task(
            task_id=not_yet_task,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Prepare the report",
        ),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(msg_correlation_id="corr_running", conversation_id=harness.conversation_id),
        owner_person_id=harness.owner_id,
    )
    caplog.clear()
    with caplog.at_level(logging.INFO):
        await harness.gateway._thread_guidance.retry_held()
    assert harness.lead_replies[-1].msg_content.status is TaskSteeringStatus.ACCEPTED
    assert harness.lead_replies[-1].msg_content.status_proof is not None
    assert harness.gateway.request_repository.get_held_guidance(reply.correlation_id) is None
    assert harness.gateway.state_store.get_request(reply.correlation_id).status == "accepted"
    assert any(
        "event=gateway_guidance_settled" in record.getMessage()
        and "ignored_count=0" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_signed_stale_terminal_from_real_lead_settles_as_request_finished(
    tmp_path: Path,
) -> None:
    """A2: genuine signed STALE/TARGET_TASK_TERMINAL from the real lead settles inline and late as request_finished."""
    harness = _RealLeadGatewayHarness(tmp_path)
    harness.manager.update_main_task_state(
        harness.task_id, ProgressState.COMPLETED, "2026-12-05T12:00:00Z"
    )

    # Inline path.
    inline = await harness.send_guidance("Too late inline.")
    assert harness.lead_replies[-1].msg_content.status is TaskSteeringStatus.STALE
    assert (
        harness.lead_replies[-1].msg_content.status_code
        is TaskSteeringStatusCode.TARGET_TASK_TERMINAL
    )
    assert harness.lead_replies[-1].msg_content.status_proof is not None
    assert inline.text == REQUEST_FINISHED_TEXT
    assert harness.gateway.request_repository.get_held_guidance(inline.correlation_id) is None
    assert harness.gateway.state_store.get_request(inline.correlation_id).status == "request_finished"

    # Late path.
    harness.deliver_reply_inline = False
    late = await harness.send_guidance("Too late after timeout.")
    assert late.text == UNCONFIRMED_TEXT
    assert harness.gateway.request_repository.get_held_guidance(late.correlation_id) is not None
    await harness.gateway._manager_client.handle_response(harness.deferred_replies.pop())
    assert harness.gateway.request_repository.get_held_guidance(late.correlation_id) is None
    assert harness.gateway.state_store.get_request(late.correlation_id).status == "request_finished"
    assert len(harness.emitted) == 1
    assert "finished before your message" in harness.emitted[0].text


@pytest.mark.asyncio
async def test_proof_from_previous_lead_after_manager_change_is_ignored_and_retry_settles(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C04d: a proof from an earlier manager_id is ignored after manager_id changes, and retry against the new lead settles."""
    harness = _RealLeadGatewayHarness(tmp_path)
    old_lead_id = harness.lead.id
    harness.deliver_reply_inline = False
    held_reply = await harness.send_guidance("Guidance across lead restart.")
    corr_id = held_reply.correlation_id
    old_lead_reply = harness.deferred_replies.pop()
    assert old_lead_reply.msg_content.status_proof is not None
    assert old_lead_reply.msg_content.status_proof.proof.agent_id == old_lead_id

    # Lead restarts with a new agent id and the gateway updates its current manager_id.
    new_lead_id = "manager_restarted_2"
    harness.lead.id = new_lead_id
    harness.gateway._manager_client._manager_id = new_lead_id

    # 1. Old lead's reply with old header: rejected with wrong_sender.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._manager_client.handle_response(old_lead_reply)
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={GUIDANCE_REASON_WRONG_SENDER}" in record.getMessage()
        for record in caplog.records
    )

    # 2. Old lead's reply with header spoofed to new_lead_id: rejected with agent_mismatch.
    spoofed_header = old_lead_reply.model_copy(
        update={
            "msg_header": old_lead_reply.msg_header.model_copy(
                update={"from_agent_id": new_lead_id}
            )
        }
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._manager_client.handle_response(spoofed_header)
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={GUIDANCE_REASON_AGENT_MISMATCH}" in record.getMessage()
        for record in caplog.records
    )

    # 3. Retry against the new lead mints a proof for new_lead_id and settles the held copy.
    harness.deliver_reply_inline = True
    await harness.gateway._thread_guidance.retry_held()
    assert harness.lead_replies[-1].msg_content.status_proof is not None
    assert harness.lead_replies[-1].msg_content.status_proof.proof.agent_id == new_lead_id
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is None
    assert harness.gateway.state_store.get_request(corr_id).status == "accepted"


@pytest.mark.asyncio
async def test_unsigned_reply_backoff_caps_rate_limits_warnings_and_does_not_delay_other_threads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F2: unsigned-only attempts back off exponentially (capped), rate-limit warnings, keep other threads fast, and still settle on request finish or lead change."""
    import dataclasses
    from assistant_gateway.application import thread_guidance as tg_mod

    now = [1000.0]
    monkeypatch.setattr(tg_mod, "_monotonic_now", lambda: now[0])

    harness = _RealLeadGatewayHarness(tmp_path, status_timeout_seconds=0.05)
    guidance_svc = harness.gateway._thread_guidance
    guidance_svc._settings = dataclasses.replace(
        guidance_svc._settings,
        unsigned_retry_initial_seconds=60.0,
        unsigned_retry_max_seconds=150.0,
        ignored_warning_interval_seconds=300.0,
    )

    # Simulate stale gateway verify keys on the lead so every attempt gets an unsigned refusal.
    _other_priv, other_pub = generate_signing_key(ISSUER_GATEWAY)
    monkeypatch.setenv(ENV_VERIFY_KEYS, verify_keys_value([other_pub]))
    forget_task_context_keys()

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        first = await harness.send_guidance("Stuck with stale lead keys.")
    corr_stuck = first.correlation_id
    assert first.text == UNVERIFIED_REFUSAL_TEXT
    assert len(harness.sent_envelopes) == 1
    assert sum(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in r.getMessage() for r in caplog.records
    ) == 1

    # Add a second independent thread with a held message while the first is backed off.
    other_session = harness.store.create_session(
        session_key="website:web-chat:other-thread",
        conversation_id="conv_other_thread",
        manager_agent_id=harness.lead.id,
        channel_name="website",
        user_id=harness.owner_id,
        chat_id="web-chat",
        owner_canonical_user_id=harness.owner_id,
    )
    harness.store.record_request(
        correlation_id="corr_other_running",
        session_key=other_session.session_key,
        request_kind="interactive",
        request_text="Other thread request",
        conversation_id="conv_other_thread",
        followup_to_task_id=None,
        active_task_id="task_other_running",
        run_state=RUN_STATE_RUNNING,
    )
    assert harness.manager.add_task(
        Task(
            task_id="task_other_running",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Other thread request",
        ),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(msg_correlation_id="corr_other_running", conversation_id="conv_other_thread"),
        owner_person_id=harness.owner_id,
    )

    # Restore valid keys before creating the second thread's held guidance via drop_outbound,
    # while keeping corr_stuck in backoff (t=1010 < 1060).
    use_gateway_and_scheduler_keys(monkeypatch)
    harness.drop_outbound = True
    other_reply = await harness.gateway.application.send_user_message(
        "Other thread guidance.",
        session_key=other_session.session_key,
        canonical_user_id=harness.owner_id,
    )
    corr_other = other_reply.correlation_id
    assert other_reply.text == UNCONFIRMED_TEXT
    harness.drop_outbound = False

    # Retry at t=1010: corr_stuck is skipped (still backed off until 1060), while corr_other settles immediately!
    now[0] = 1010.0
    sent_before = len(harness.sent_envelopes)
    await guidance_svc.retry_held()
    sent_now = [env.msg_meta.msg_correlation_id for env in harness.sent_envelopes[sent_before:]]
    assert corr_stuck not in sent_now
    assert corr_other in sent_now
    assert harness.gateway.request_repository.get_held_guidance(corr_other) is None
    assert harness.gateway.state_store.get_request(corr_other).status == "accepted"

    # Re-break lead keys to verify exponential backoff cap (60s -> 120s -> 150s cap) and warning rate limit.
    monkeypatch.setenv(ENV_VERIFY_KEYS, verify_keys_value([other_pub]))
    forget_task_context_keys()

    # Attempt #2 at t=1060 (after 60s): retries, schedules next at +120s (1180), warning rate-limited!
    now[0] = 1060.0
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await guidance_svc.retry_held()
    assert harness.sent_envelopes[-1].msg_meta.msg_correlation_id == corr_stuck
    assert guidance_svc._unsigned_backoff[corr_stuck].failures == 2
    assert guidance_svc._unsigned_backoff[corr_stuck].next_retry_at == 1180.0
    assert sum(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in r.getMessage() for r in caplog.records
    ) == 0

    # At t=1179: still skipped.
    now[0] = 1179.0
    before_skip = len(harness.sent_envelopes)
    await guidance_svc.retry_held()
    assert len(harness.sent_envelopes) == before_skip

    # Attempt #3 at t=1180: schedules next at capped +150s (1330), still within 300s warning interval (1180-1000=180 < 300).
    now[0] = 1180.0
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await guidance_svc.retry_held()
    assert guidance_svc._unsigned_backoff[corr_stuck].failures == 3
    assert guidance_svc._unsigned_backoff[corr_stuck].next_retry_at == 1330.0
    assert sum(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in r.getMessage() for r in caplog.records
    ) == 0

    # Attempt #4 at t=1330 (330s > 300s interval): warning fires again once.
    now[0] = 1330.0
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await guidance_svc.retry_held()
    assert guidance_svc._unsigned_backoff[corr_stuck].next_retry_at == 1480.0
    assert sum(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in r.getMessage() for r in caplog.records
    ) == 1

    # Changing manager_id clears backoff immediately (even at t=1331 < 1480) and settles once keys match.
    use_gateway_and_scheduler_keys(monkeypatch)
    now[0] = 1331.0
    harness.lead.id = "manager_after_key_fix"
    harness.gateway._manager_client._manager_id = "manager_after_key_fix"
    await guidance_svc.retry_held()
    assert harness.gateway.request_repository.get_held_guidance(corr_stuck) is None
    assert harness.gateway.state_store.get_request(corr_stuck).status == "accepted"
    assert corr_stuck not in guidance_svc._unsigned_backoff

    # Also verify REQUEST_FINISHED settles immediately even while backed off.
    monkeypatch.setenv(ENV_VERIFY_KEYS, verify_keys_value([other_pub]))
    forget_task_context_keys()
    stuck_two = await harness.send_guidance("Stuck until request ends.")
    assert stuck_two.correlation_id in guidance_svc._unsigned_backoff
    harness.gateway._request_service.finish("corr_running")
    now[0] = 1332.0
    await guidance_svc.retry_held()
    assert harness.gateway.request_repository.get_held_guidance(stuck_two.correlation_id) is None
    assert harness.gateway.state_store.get_request(stuck_two.correlation_id).status == "request_finished"
    assert stuck_two.correlation_id not in guidance_svc._unsigned_backoff


@pytest.mark.asyncio
async def test_verified_late_not_started_reply_clears_unsigned_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C11: a verified late STALE/TARGET_TASK_NOT_FOUND reply clears unsigned-reply backoff so retry_held resends immediately."""
    import dataclasses
    from assistant_gateway.application import thread_guidance as tg_mod

    now = [2000.0]
    monkeypatch.setattr(tg_mod, "_monotonic_now", lambda: now[0])

    harness = _RealLeadGatewayHarness(tmp_path, status_timeout_seconds=0.05)
    guidance_svc = harness.gateway._thread_guidance
    guidance_svc._settings = dataclasses.replace(
        guidance_svc._settings,
        unsigned_retry_initial_seconds=60.0,
        unsigned_retry_max_seconds=300.0,
    )

    queued_task = "task_queued_c11"
    harness.store.record_request(
        correlation_id="corr_running",
        session_key=harness.session.session_key,
        request_kind="interactive",
        request_text="Prepare the report",
        conversation_id=harness.conversation_id,
        followup_to_task_id=None,
        active_task_id=queued_task,
        run_state=RUN_STATE_RUNNING,
    )

    # Capture the lead's genuine signed STALE/TARGET_TASK_NOT_FOUND reply to deliver late,
    # while an unsigned forged refusal naming the manager arrives during the wait window.
    harness.deliver_reply_inline = False

    async def inject_unsigned_forged_refusal(envelope: MessageEnvelope) -> None:
        corr_id = envelope.msg_meta.msg_correlation_id
        assert corr_id is not None
        forged = harness.forged_status_envelope(
            correlation_id=corr_id,
            status=TaskSteeringStatus.REJECTED,
            status_reason="Forged unsigned refusal.",
        )
        await harness.gateway._manager_client.handle_response(forged)

    harness.on_publish = inject_unsigned_forged_refusal
    first = await harness.send_guidance("Wait for admission despite forged unsigned refusal.")
    corr_id = first.correlation_id
    assert first.text == UNVERIFIED_REFUSAL_TEXT
    assert corr_id in guidance_svc._unsigned_backoff
    assert guidance_svc._unsigned_backoff[corr_id].next_retry_at == 2060.0
    late_not_started = harness.deferred_replies.pop()
    assert late_not_started.msg_content.status is TaskSteeringStatus.STALE
    assert (
        late_not_started.msg_content.status_code
        is TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND
    )
    assert late_not_started.msg_content.status_proof is not None

    # Before the late signed reply arrives, retry_held skips the message due to backoff.
    now[0] = 2010.0
    sent_before = len(harness.sent_envelopes)
    await guidance_svc.retry_held()
    assert len(harness.sent_envelopes) == sent_before

    # Deliver the genuine signed late NOT_STARTED reply: guidance stays held, backoff clears.
    await harness.gateway._manager_client.handle_response(late_not_started)
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    assert corr_id not in guidance_svc._unsigned_backoff

    # Now admit the task and call retry_held well before t=2060: it resends immediately and settles.
    assert harness.manager.add_task(
        Task(
            task_id=queued_task,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Prepare the report",
        ),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(msg_correlation_id="corr_running", conversation_id=harness.conversation_id),
        owner_person_id=harness.owner_id,
    )
    harness.on_publish = None
    harness.deliver_reply_inline = True
    now[0] = 2011.0
    await guidance_svc.retry_held()
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is None
    assert harness.gateway.state_store.get_request(corr_id).status == "accepted"


@pytest.mark.asyncio
async def test_earlier_delivery_proof_is_rejected_on_resend_inline_and_late(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F3: a genuine proof signed for delivery #1 (e.g. STALE/TARGET_TASK_NOT_FOUND) cannot settle or downgrade delivery #2."""
    harness = _RealLeadGatewayHarness(tmp_path)
    queued_task = "task_queued_f3"
    harness.store.record_request(
        correlation_id="corr_running",
        session_key=harness.session.session_key,
        request_kind="interactive",
        request_text="Prepare the report",
        conversation_id=harness.conversation_id,
        followup_to_task_id=None,
        active_task_id=queued_task,
        run_state=RUN_STATE_RUNNING,
    )

    # Delivery #1: task not admitted yet -> lead signs STALE/TARGET_TASK_NOT_FOUND for delivery #1.
    first_reply = await harness.send_guidance("Apply F3 delivery binding.")
    corr_id = first_reply.correlation_id
    assert first_reply.text == NOT_STARTED_TEXT
    saved_stale_delivery1 = harness.lead_replies[-1]
    assert saved_stale_delivery1.msg_content.status is TaskSteeringStatus.STALE
    assert (
        saved_stale_delivery1.msg_content.status_code
        is TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND
    )
    assert saved_stale_delivery1.msg_content.status_proof is not None

    # Lead now admits the task.
    assert harness.manager.add_task(
        Task(
            task_id=queued_task,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Prepare the report",
        ),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(msg_correlation_id="corr_running", conversation_id=harness.conversation_id),
        owner_person_id=harness.owner_id,
    )

    # Inline replay on delivery #2: attacker injects delivery #1's saved STALE proof right
    # before the lead's genuine delivery #2 ACCEPTED reply arrives.
    async def inject_old_stale(envelope: MessageEnvelope) -> None:
        del envelope
        await harness.gateway._manager_client.handle_response(saved_stale_delivery1)

    harness.on_publish = inject_old_stale
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._thread_guidance.retry_held()

    assert harness.gateway.request_repository.get_held_guidance(corr_id) is None
    assert harness.gateway.state_store.get_request(corr_id).status == "accepted"
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={GUIDANCE_REASON_DELIVERY_MISMATCH}" in record.getMessage()
        for record in caplog.records
    )

    # Late replay across deliveries: delivery #1 times out (proof saved), delivery #2 times out,
    # then delivery #1's proof arrives late -> rejected with delivery_mismatch; delivery #2's settles.
    harness.on_publish = None
    harness.deliver_reply_inline = False
    second = await harness.send_guidance("Late delivery mismatch check.")
    corr2 = second.correlation_id
    assert second.text == UNCONFIRMED_TEXT
    delivery1_accepted = harness.deferred_replies.pop()

    await harness.gateway._thread_guidance.retry_held()
    delivery2_accepted = harness.deferred_replies.pop()
    assert (
        delivery1_accepted.msg_content.status_proof.proof.delivery_digest
        != delivery2_accepted.msg_content.status_proof.proof.delivery_digest
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._manager_client.handle_response(delivery1_accepted)
    assert harness.gateway.request_repository.get_held_guidance(corr2) is not None
    assert harness.emitted == []
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={GUIDANCE_REASON_DELIVERY_MISMATCH}" in record.getMessage()
        for record in caplog.records
    )

    await harness.gateway._manager_client.handle_response(delivery2_accepted)
    assert harness.gateway.request_repository.get_held_guidance(corr2) is None
    assert harness.gateway.state_store.get_request(corr2).status == "accepted"


@pytest.mark.asyncio
async def test_late_genuine_proof_for_earlier_target_task_is_rejected(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F4 (kills M28): moving active_task_id after the lead signs causes the genuine late reply to be ignored with target_task_mismatch."""
    harness = _RealLeadGatewayHarness(tmp_path)
    harness.deliver_reply_inline = False
    held_reply = await harness.send_guidance("Late genuine reply after target moved.")
    corr_id = held_reply.correlation_id
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    genuine_reply = harness.deferred_replies.pop()
    assert genuine_reply.msg_content.status_proof is not None
    assert genuine_reply.msg_content.target_task_id == harness.task_id
    assert genuine_reply.msg_content.status_proof.proof.target_task_id == harness.task_id

    # Move the running request's active_task_id in the gateway store after the lead signed.
    harness.store.record_request(
        correlation_id="corr_running",
        session_key=harness.session.session_key,
        request_kind="interactive",
        request_text="Prepare the report",
        conversation_id=harness.conversation_id,
        followup_to_task_id=None,
        active_task_id="task_moved_newer",
        run_state=RUN_STATE_RUNNING,
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._manager_client.handle_response(genuine_reply)

    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    assert harness.emitted == []
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={GUIDANCE_REASON_TARGET_TASK_MISMATCH}" in record.getMessage()
        and f"held_correlation_id={corr_id}" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_late_body_retargeted_proof_for_earlier_target_task_is_rejected(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F4 (kills M09): retargeting the reply body's target_task_id to the moved active_task_id while keeping the earlier proof is rejected with target_task_mismatch."""
    harness = _RealLeadGatewayHarness(tmp_path)
    harness.deliver_reply_inline = False
    held_reply = await harness.send_guidance("Late retargeted reply after target moved.")
    corr_id = held_reply.correlation_id
    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    genuine_reply = harness.deferred_replies.pop()
    assert genuine_reply.msg_content.status_proof is not None
    assert genuine_reply.msg_content.status_proof.proof.target_task_id == harness.task_id

    moved_task_id = "task_moved_newer"
    harness.store.record_request(
        correlation_id="corr_running",
        session_key=harness.session.session_key,
        request_kind="interactive",
        request_text="Prepare the report",
        conversation_id=harness.conversation_id,
        followup_to_task_id=None,
        active_task_id=moved_task_id,
        run_state=RUN_STATE_RUNNING,
    )

    retargeted = genuine_reply.model_copy(
        update={
            "msg_content": genuine_reply.msg_content.model_copy(
                update={"target_task_id": moved_task_id}
            )
        }
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await harness.gateway._manager_client.handle_response(retargeted)

    assert harness.gateway.request_repository.get_held_guidance(corr_id) is not None
    assert harness.emitted == []
    assert any(
        f"event={GUIDANCE_ANSWER_IGNORED_EVENT}" in record.getMessage()
        and f"reason={GUIDANCE_REASON_TARGET_TASK_MISMATCH}" in record.getMessage()
        and f"held_correlation_id={corr_id}" in record.getMessage()
        for record in caplog.records
    )
