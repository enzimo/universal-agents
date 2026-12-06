from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from access_control.identity import (
    ContextVerifier,
    guidance_delivery_digest,
)
from access_control.ownership import steering_context_id
from assistant_gateway.bootstrap import bootstrap_instance
from assistant_gateway.application.thread_guidance import (
    GUIDANCE_ANSWER_IGNORED_EVENT,
    GUIDANCE_REASON_CONTEXT_MISMATCH,
    GUIDANCE_REASON_CORRELATION_MISMATCH,
    GUIDANCE_REASON_PROOF_MISSING,
    NOT_STARTED_TEXT,
    REQUEST_FINISHED_TEXT,
    UNCONFIRMED_TEXT,
)
from assistant_gateway.domain.request_state import RUN_STATE_RUNNING
from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.gateway import (
    UserGateway,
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
