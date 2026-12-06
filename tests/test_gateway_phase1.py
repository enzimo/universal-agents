from __future__ import annotations

import asyncio
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import assistant_gateway.application.broker_session_watch as broker_session_watch_module
import assistant_gateway.gateway as gateway_module
from assistant_gateway.application.delivery_presentation import (
    GatewayDeliveryPresentation,
)
from assistant_gateway.application.interactive_commands import GatewayCommandRequest
from assistant_gateway.bootstrap import bootstrap_instance
from assistant_gateway.config import (
    DeliverySettings,
    GatewayInstanceConfig,
)
from assistant_gateway.delivery import (
    evaluate_delivery,
    is_within_quiet_hours,
    summarize_delivery_batch,
)
from assistant_gateway.gateway import UserGateway
from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
from assistant_gateway.store import GatewayStateStore
from custom_agents.conversation_store import ConversationStore
from custom_agents.manager_control_runtime import (
    handle_manager_memory_command,
    handle_manager_topic_command,
)
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_messages.contracts.control_v1 import (
    AgentStatus,
    ManagerMemoryCommand,
    PinnedMemoryCommandPayload,
    SystemStatusMessage,
)
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import (
    Task,
    TaskAnswer,
)
from custom_messages.enums import (
    ControlType,
    MessageMetaType,
    RequesterType,
)
from runtime_settings.transport import TransportSettings
from storage.pinned_memory_repository import create_pinned_memory_repository
from storage.knowledge_repository import create_knowledge_repository
from custom_agents.knowledge_command_runtime import handle_manager_knowledge_command


async def handle_interactive_session_command(*, gateway, **request):
    result = await gateway.command_application.execute(GatewayCommandRequest(**request))
    return result.handled, result.session_key, result.text


class _AsyncNullContext:
    async def __aenter__(self):
        return None

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _CaptureManagerComms:
    def __init__(self) -> None:
        self.messages: list[MessageEnvelope] = []

    async def send_message(self, *, message: MessageEnvelope, routing_key: str) -> None:
        self.messages.append(message)


class _CaptureGatewayManagerTransport:
    def __init__(self, on_durable=None, on_operational=None) -> None:
        self.durable: list[tuple[MessageEnvelope, str]] = []
        self.operational: list[tuple[MessageEnvelope, str]] = []
        self._on_durable = on_durable
        self._on_operational = on_operational

    async def publish_durable(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        self.durable.append((envelope, routing_key))
        if self._on_durable is not None:
            await self._on_durable(envelope, routing_key)

    async def publish_operational(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        self.operational.append((envelope, routing_key))
        if self._on_operational is not None:
            await self._on_operational(envelope, routing_key)


class _FixedGatewayIds:
    def __init__(self, correlation_id: str = "corr_id_deadbeef") -> None:
        self.correlation_id = correlation_id

    def new_correlation_id(self) -> str:
        return self.correlation_id

    def new_local_correlation_id(self) -> str:
        return "local_corr_deadbeef"

    def new_scheduled_job_id(self) -> str:
        return "cron_deadbeef"

    def new_session_key(self) -> str:
        return "session_deadbeef00"

    def new_conversation_id(self) -> str:
        return "conversation_id_deadbeef0000"


class _FixedGatewayClock:
    def __init__(self, value: datetime) -> None:
        self.value = value

    def now_utc(self) -> datetime:
        return self.value


@pytest.fixture
def gateway_signed_commands(monkeypatch: pytest.MonkeyPatch):
    """The manager reads a command's person only from its gateway-signed context."""

    from tests.broker_access_support import context_verify_keys, forget_task_context_keys

    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    forget_task_context_keys()
    yield
    forget_task_context_keys()


def _gateway_signer():
    from tests.broker_access_support import context_signer

    return context_signer()


def _attach_in_process_manager_control(
    gateway: UserGateway,
    config: GatewayInstanceConfig,
) -> ConversationStore:
    comms = _CaptureManagerComms()
    conversation_store = ConversationStore(
        db_path=config.manager_storage_settings.sqlite_path or "",
        storage_settings=config.manager_storage_settings, artifacts_dir=Path(config.manager_storage_settings.sqlite_path or "").parent / "conversation_artifacts",
    )
    manager = SimpleNamespace(
        task_manager=SimpleNamespace(operations_runtime=TaskOperationRuntime()),
        id=config.manager.manager_agent_id or "manager_1234",
        name="Manager",
        is_team_lead=True,
        team_id=config.manager.team_id,
        memory_config=dict(config.agent.memory or {}),
        _logger=logging.getLogger("test.in_process_manager"),
        _pinned_memory_repository=create_pinned_memory_repository(
            config.manager_storage_settings
        ),
        _conversation_store=conversation_store,
        knowledge_config={},
        _knowledge_repository=create_knowledge_repository(config.manager_storage_settings),
        team_comms=comms,
    )

    async def request_manager(request):
        command = request.command
        session = request.session
        comms.messages.clear()
        # As the gateway sends it: the signed-in person, gateway-signed.
        meta = MessageMeta(
            msg_correlation_id="corr_manager_control",
            conversation_id=session.conversation_id,
            request_timezone=config.user.timezone,
            gateway_context=GatewayContext(
                canonical_user_id=request.person.canonical_user_id,
                session_key=session.session_key,
                task_context=_gateway_signer().issue(
                    team_id=request.person.team_id,
                    person_id=request.person.canonical_user_id,
                    person_roles=request.person.roles,
                ),
            ),
        )
        header = MessageHeader(from_agent_id="gateway", response_routing_key="gateway")
        if command.message_class == "ManagerMemoryCommand":
            await handle_manager_memory_command(
                manager,
                command=command,
                msg_header=header,
                msg_meta=meta,
            )
        elif command.message_class == "ManagerKnowledgeCommand":
            await handle_manager_knowledge_command(
                manager,
                command=command,
                msg_header=header,
                msg_meta=meta,
            )
        else:
            await handle_manager_topic_command(
                manager,
                command=command,
                msg_header=header,
                msg_meta=meta,
            )
        return comms.messages[-1].msg_content

    gateway._manager_commands.request = request_manager  # type: ignore[method-assign]
    return conversation_store


class _FakeGatewayManagerRuntime:
    def __init__(
        self,
        *,
        has_live_consumer: bool | None = True,
    ) -> None:
        self.connected = True
        self.has_live_consumer = has_live_consumer
        self.probes: list[str] = []
        self.put_calls: list[dict[str, object]] = []
        self.durable: list[tuple[MessageEnvelope, str]] = []
        self.operational: list[tuple[MessageEnvelope, str]] = []

    async def connect(self, **_kwargs) -> None:
        self.connected = True

    async def close(self) -> None:
        self.connected = False

    async def publish_durable(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        self.durable.append((envelope, routing_key))

    async def publish_operational(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        self.operational.append((envelope, routing_key))

    def stopped_receivers(self) -> tuple:
        return ()

    async def jetstream_usage(self) -> None:
        return None

    async def manager_has_live_consumer(
        self,
        manager_id: str,
    ) -> bool | None:
        self.probes.append(manager_id)
        return self.has_live_consumer

    async def put_object(self, **kwargs):
        self.put_calls.append(dict(kwargs))
        return SimpleNamespace(name=kwargs.get("object_name"))


class _FakeIncomingMessage:
    def __init__(self, envelope: MessageEnvelope):
        self.body = envelope.model_dump_json().encode("utf-8")

    def process(self):
        return _AsyncNullContext()


class _FakeQueueIterator:
    def __init__(
        self, messages: list[_FakeIncomingMessage], *, block_forever: bool = False
    ):
        self._messages = list(messages)
        self._block_forever = block_forever

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._messages:
            return self._messages.pop(0)
        if self._block_forever:
            await asyncio.Future()
        raise StopAsyncIteration


class _FakeQueue:
    def __init__(
        self,
        name: str,
        messages: list[_FakeIncomingMessage],
        *,
        block_forever: bool = False,
    ):
        self.name = name
        self._messages = messages
        self._block_forever = block_forever
        self.consume_handler = None
        self.bound_exchange = None
        self.cancelled_consumer_tags: list[str] = []

    def iterator(self):
        return _FakeQueueIterator(self._messages, block_forever=self._block_forever)

    async def consume(self, handler):
        self.consume_handler = handler
        return "consumer_tag_1"

    async def bind(self, exchange):
        self.bound_exchange = exchange

    async def cancel(self, consumer_tag: str):
        self.cancelled_consumer_tags.append(consumer_tag)


class _FakeExchange:
    def __init__(self):
        self.published_messages: list[tuple[object, str]] = []

    async def publish(self, message, routing_key: str):
        self.published_messages.append((message, routing_key))


class _FakeResponseQueue:
    def __init__(self):
        self.consume_handler = None
        self.cancelled_consumer_tags: list[str] = []

    async def consume(self, handler):
        self.consume_handler = handler
        return "consumer_tag_1"

    async def cancel(self, consumer_tag: str):
        self.cancelled_consumer_tags.append(consumer_tag)


class _FakeConnectChannel:
    def __init__(self):
        self.response_queue = _FakeResponseQueue()
        self.broadcast_queue = _FakeQueue("gateway_broadcast_queue", [])
        self.prefetch_count = None
        self.closed = False
        self.exchange_declarations: list[dict[str, object]] = []

    async def set_qos(self, prefetch_count: int):
        self.prefetch_count = prefetch_count

    async def declare_queue(
        self,
        name: str | None = None,
        durable: bool = True,
        exclusive: bool = False,
        auto_delete: bool = False,
    ):
        if exclusive:
            return self.broadcast_queue
        return self.response_queue

    async def declare_exchange(self, *args, **kwargs):
        self.exchange_declarations.append(dict(kwargs))
        return _FakeExchange()

    async def close(self):
        self.closed = True


class _FakeConnection:
    def __init__(self, channel: _FakeConnectChannel):
        self._channel = channel
        self.closed = False

    async def channel(self):
        return self._channel

    async def close(self):
        self.closed = True


class _FakeChannel:
    def __init__(self, queue: _FakeQueue, exchange: _FakeExchange):
        self.queue = queue
        self.exchange = exchange

    async def declare_queue(self, *args, **kwargs):
        return self.queue

    async def declare_exchange(self, *args, **kwargs):
        return self.exchange


class _FakePassiveQueue:
    def __init__(self, consumer_count: int | None):
        self.declaration_result = SimpleNamespace(consumer_count=consumer_count)


class _FakeLivenessChannel:
    def __init__(
        self,
        *,
        queue: _FakePassiveQueue | None = None,
        queue_error: Exception | None = None,
    ):
        self.queue = queue
        self.queue_error = queue_error

    async def declare_queue(self, *args, **kwargs):
        if self.queue_error is not None:
            raise self.queue_error
        return self.queue


def _fake_nats_adapter() -> SimpleNamespace:
    return SimpleNamespace(
        connect=AsyncMock(),
        subscribe_route=AsyncMock(),
        subscribe_subject=AsyncMock(),
        publish=AsyncMock(),
        close=AsyncMock(),
    )


def _build_test_config(tmp_path: Path) -> GatewayInstanceConfig:
    """A gateway's configuration, saved as a launched instance's always is."""

    config = GatewayInstanceConfig.create(
        instance_name="test_instance",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="America/Chicago",
        manager_agent_id="manager_1234",
        heartbeat_interval_seconds=2,
    )
    config.save()
    return config


async def _link_bootstrap_admin_channel(
    gateway: UserGateway,
    config: GatewayInstanceConfig,
    *,
    channel_name: str,
    user_id: str,
    chat_id: str,
    thread_id: str | None = None,
) -> None:
    _, _, code_message = await handle_interactive_session_command(
        raw_text="/user code",
        gateway=gateway,
        current_session_key=None,
        channel_name="cli",
        user_id=config.user.canonical_user_id,
        chat_id=f"cli:{config.instance_name}",
    )
    assert code_message is not None
    code = str(code_message).split(": ", 1)[1].splitlines()[0]
    _, _, linked = await handle_interactive_session_command(
        raw_text=f"/user link {code}",
        gateway=gateway,
        current_session_key=None,
        channel_name=channel_name,
        user_id=user_id,
        chat_id=chat_id,
        thread_id=thread_id,
    )
    assert linked is not None
    assert "Linked" in linked


def _contains_none(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, dict):
        return any(_contains_none(child) for child in value.values())
    if isinstance(value, list):
        return any(_contains_none(child) for child in value)
    return False


def _unavailable_notice(config: GatewayInstanceConfig) -> str:
    return config.assistant.unavailable_message_template.format(
        assistant_name=config.assistant.display_name,
        agent_name=config.assistant.display_name,
    ).strip()


def _available_notice(config: GatewayInstanceConfig) -> str:
    return config.assistant.available_message_template.format(
        assistant_name=config.assistant.display_name,
        agent_name=config.assistant.display_name,
    ).strip()


def _telegram_transition_unavailable_notice(config: GatewayInstanceConfig) -> str:
    return (
        f"{_unavailable_notice(config)} Telegram polling will pause now, and Telegram only keeps missed "
        "bot messages for up to 24 hours while the manager is offline."
    )


def _telegram_transition_available_notice(config: GatewayInstanceConfig) -> str:
    return (
        f"{_available_notice(config)} Telegram polling will resume now and the gateway will process missed "
        "Telegram messages that are still available from the last 24 hours."
    )


def _manager_status_envelope(
    config: GatewayInstanceConfig,
    *,
    manager_id: str = "manager_live_4321",
    is_exiting: bool = False,
) -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=AgentStatus(
            self_id=manager_id,
            team_id=config.manager.team_id,
            named_agent_type=config.manager.named_agent_type,
            is_paused=False,
            is_executing=False,
            has_execution_capacity=True,
            is_busy=False,
            is_exiting=is_exiting,
            name="manager",
            agent_role="manager",
            last_seen_at=datetime.now(timezone.utc).isoformat(),
            status_type=MessageMetaType.RESPONSE,
            info_type=ControlType.STATUS_REQUEST_BASIC,
        ),
        msg_meta=MessageMeta(),
        msg_header=MessageHeader(
            from_agent_id=manager_id,
            to_routing_path="++<all>++",
            agent_signature="",
        ),
    )


def _set_pending_query_created_at(
    db_path: Path, *, task_query_id: str, created_at: str
) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE gateway_questions SET created_at = ? WHERE task_query_id = ?",
            (created_at, task_query_id),
        )
        conn.commit()


def _response_envelope(
    *, correlation_id: str, conversation_id: str, task_id: str, answer: str
) -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=Task(
            task_id=task_id,
            task_type=MessageMetaType.RESPONSE,
            answer=TaskAnswer(answer=answer),
        ),
        msg_meta=MessageMeta(
            msg_correlation_id=correlation_id,
            conversation_id=conversation_id,
        ),
        msg_header=MessageHeader(
            from_agent_id="manager_1234",
            to_routing_path="user_queue",
            agent_signature="",
        ),
    )


def _timer_response_envelope(
    *,
    correlation_id: str,
    conversation_id: str,
    task_id: str,
    session_key: str,
    scheduled_job_id: str,
    answer: str,
) -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=Task(
            task_id=task_id,
            task_type=MessageMetaType.RESPONSE,
            answer=TaskAnswer(answer=answer),
        ),
        msg_meta=MessageMeta(
            msg_correlation_id=correlation_id,
            conversation_id=conversation_id,
            requester_type=RequesterType.TIMER_REQUESTER,
            gateway_context=GatewayContext(
                session_key=session_key,
                channel_name="local",
                user_id="test-user",
                chat_id="chat_101",
                delivery_mode="cron",
                scheduled_job_id=scheduled_job_id,
            ),
        ),
        msg_header=MessageHeader(
            from_agent_id="manager_1234",
            to_routing_path="user_queue",
            agent_signature="",
        ),
    )


def test_onboarding_bootstrap_copies_a_new_team_env_without_credential_store_keys(tmp_path: Path) -> None:
    config = _build_test_config(tmp_path)
    source_env_path = tmp_path / "source.env"
    source_env_path.write_text(
        "# imported\nOPENAI_API_KEY=source-key\nBRAVE_SEARCH_API_KEY=source-brave\nEXA_API_KEY_FILE=/run/secrets/exa\n",
        encoding="utf-8",
    )
    config.launch.env_file_path = str((config.instance_root_path / "team.env").resolve())

    bootstrap_instance(config, source_env_file_path=str(source_env_path))

    env_text = (config.instance_root_path / "team.env").read_text(encoding="utf-8")
    assert env_text == "# imported\nOPENAI_API_KEY=source-key\n"
    from assistant_gateway.onboarding_account_keys import read_handover

    handover = read_handover(config.instance_root)
    assert handover is not None and handover.keys == {"http:brave-search": "source-brave"}


def test_gateway_instance_config_save_strips_secret_like_env_owned_fields(
    tmp_path: Path,
):
    config = GatewayInstanceConfig.create(
        instance_name="test_instance",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="America/Chicago",
        manager_storage_backend="postgres",
        manager_storage_postgres_dsn="postgresql://team:topsecret@db.internal:5432/team_runtime",
    )
    config.transport = TransportSettings(
        nats_servers=["nats://nats.example.com:4222"],
        nats_user="team_user",
        nats_password="super-secret",
    )

    config.save()

    saved_text = config.config_path.read_text(encoding="utf-8")
    assert "nats://nats.example.com:4222" in saved_text
    assert "nats_user: team_user" in saved_text
    assert "nats_password:" not in saved_text
    assert "user_token:" not in saved_text
    assert "admin_token:" not in saved_text
    assert "ingest_token:" not in saved_text
    assert "postgresql://team:topsecret@db.internal:5432/team_runtime" not in saved_text
    assert "dsn:" not in saved_text

    loaded = GatewayInstanceConfig.load(config.config_path)
    assert loaded.transport.nats_user == "team_user"
    assert loaded.transport.nats_password is None
    assert loaded.gateway.storage.backend == "postgres"
    assert loaded.gateway.storage.postgres.dsn is None
    assert loaded.state.storage.backend == "postgres"
    assert loaded.state.storage.postgres.dsn is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "form_url",
    [
        "http://:8766/credential-collection/broker_session_invalid",
        "http://broker.example.test:invalid/credential-collection/session",
        "https://broker.example.test/credential-collection/session\nignored",
    ],
)
async def test_gateway_rejects_unusable_public_credential_form_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    form_url: str,
) -> None:
    config = _build_test_config(tmp_path)
    config.security_layer.mode = "broker"
    config.security_layer.broker_internal_base_url = "http://127.0.0.1:8766"
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "test-token")
    state_store = GatewayStateStore(str(tmp_path / "state.db"))
    gateway = UserGateway(config, output_sink=None, state_store=state_store)
    state_store.create_session(
        session_key="session_invalid_public_form",
        conversation_id="conversation_invalid_public_form",
        manager_agent_id=config.manager.manager_agent_id,
        owner_canonical_user_id=config.user.canonical_user_id,
    )
    state_store.record_request(
        correlation_id="correlation_invalid_public_form",
        session_key="session_invalid_public_form",
        request_kind="interactive",
        request_text="store a credential",
        conversation_id="conversation_invalid_public_form",
        followup_to_task_id=None,
        status="pending",
    )
    request_content = SecureCredentialCollectionRequest(
        service_name="Example",
        credential_key="example_login",
        purpose="Store a test login.",
        parent_task_id="task_invalid_public_form",
    )
    monkeypatch.setattr(
        gateway._secure_broker,
        "create_collection_session",
        AsyncMock(
            return_value={
                "session_id": "broker_session_invalid_public_form",
                "form_url": form_url,
                "status_url": (
                    "http://127.0.0.1:8766/v1/credential-collection/sessions/"
                    "broker_session_invalid_public_form"
                ),
                "expires_at": "2099-08-29T04:06:47+00:00",
            }
        ),
    )
    monkeypatch.setattr(gateway._secure_broker, "user_form_url", lambda value: value)
    publish_result = AsyncMock()
    monkeypatch.setattr(gateway._credential_workflow, "publish_result", publish_result)

    response = await gateway._credential_workflow.start_collection(
        request_content=request_content,
        request_envelope=_response_envelope(
            correlation_id="correlation_invalid_public_form",
            conversation_id="conversation_invalid_public_form",
            task_id="task_invalid_public_form",
            answer="",
        ),
        correlation_id="correlation_invalid_public_form",
        conversation_id="conversation_invalid_public_form",
        session_key="session_invalid_public_form",
    )

    assert response.transient_action is None
    assert gateway._credential_workflow.pending_poll_count == 0
    assert (
        state_store.get_request("correlation_invalid_public_form").status == "pending"
    )
    publish_result.assert_awaited_once()


async def _watch_credential_form(
    gateway: UserGateway,
    monkeypatch: pytest.MonkeyPatch,
    request_content: SecureCredentialCollectionRequest,
    status: str,
) -> None:
    """The gateway's watcher for an opened form, with the broker reporting ``status`` at once."""

    async def no_wait(_seconds) -> None:
        return None

    monkeypatch.setattr(
        gateway._secure_broker,
        "get_collection_status",
        AsyncMock(
            return_value={
                "session_id": "session_123",
                "status": status,
                "result": {"status": "success", "content": {"status": status, "message": "secret-free broker words"}},
            }
        ),
    )
    monkeypatch.setattr(broker_session_watch_module.asyncio, "sleep", no_wait)
    await gateway._credential_workflow.poll_session(
        status_url="http://127.0.0.1:18600/v1/credential-collection/sessions/session_123",
        session_id="session_123",
        request_content=request_content,
        correlation_id="corr_1",
        conversation_id="conv_1",
        session_key="session_1",
    )


def _credential_form_gateway(tmp_path: Path):
    """An opened form's gateway with real SQLite state and captured chat events."""

    config = _build_test_config(tmp_path)
    events: list = []
    gateway = UserGateway(
        config,
        output_sink=None,
        event_sink=events.append,
        state_store=GatewayStateStore(str(tmp_path / "state.db")),
    )
    gateway.state_store.create_session(
        session_key="session_1",
        conversation_id="conv_1",
        manager_agent_id=config.manager.manager_agent_id,
        owner_canonical_user_id=config.user.canonical_user_id,
    )
    request = SecureCredentialCollectionRequest(
        service_name="Bifrost", credential_key="bifrost_virtual_key", purpose="Store it.", parent_task_id="task_1"
    )
    return gateway, events, request


def test_delivery_policy_quiet_hours_and_digest():
    settings = DeliverySettings()
    now = datetime(2026, 3, 20, 7, 0, tzinfo=timezone.utc)

    assert is_within_quiet_hours(
        timezone_name="America/Chicago",
        delivery_settings=settings,
        now_utc=now,
    )

    decision = evaluate_delivery(
        origin_kind="cron",
        rendered_text="Daily report ready",
        timezone_name="America/Chicago",
        delivery_settings=settings,
        now_utc=now,
    )
    assert decision.action == "defer_to_digest"
    assert decision.available_after is not None

    urgent = evaluate_delivery(
        origin_kind="cron",
        rendered_text="Critical failure in pipeline",
        timezone_name="America/Chicago",
        delivery_settings=settings,
        now_utc=now,
    )
    assert urgent.action == "deliver_now"
    assert summarize_delivery_batch(["a", "b"]).startswith("Deferred summary")


@pytest.mark.asyncio
async def test_gateway_app_user_does_not_get_configured_canonical_user_without_binding(
    tmp_path: Path,
):
    config = _build_test_config(tmp_path)
    bootstrap_instance(config)
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "state.db")),
    )
    published: list[MessageEnvelope] = []

    async def fake_publish(envelope: MessageEnvelope, routing_key: str) -> None:
        published.append(envelope)
        correlation_id = envelope.msg_meta.msg_correlation_id
        await gateway._manager_client.handle_response(
            _response_envelope(
                correlation_id=correlation_id,
                conversation_id="conv_app",
                task_id=envelope.msg_content.task_id,
                answer="ok",
            )
        )

    gateway._publish_envelope = fake_publish  # type: ignore[method-assign]

    response = await gateway.application.send_user_message(
        "hello from telegram",
        channel_name="telegram",
        user_id="tg_123",
        chat_id="chat_123",
    )

    assert published == []
    assert "not linked" in response.text


@pytest.mark.asyncio
async def test_newuser_rejects_mismatched_signed_and_channel_identities(
    tmp_path: Path,
):
    config = _build_test_config(tmp_path)
    bootstrap_instance(config)
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "state.db")),
    )
    await _link_bootstrap_admin_channel(
        gateway,
        config,
        channel_name="telegram",
        user_id="tg_admin",
        chat_id="chat_admin",
    )
    alice = gateway.state_store.create_gateway_user(
        display_name="Alice",
        timezone="UTC",
    )
    gateway.state_store.create_team_membership(
        canonical_user_id=alice.canonical_user_id,
        team_id=config.gateway.team_id,
        role="member",
    )

    _, _, message = await handle_interactive_session_command(
        raw_text='/user invite --new "Bob"',
        gateway=gateway,
        current_session_key=None,
        channel_name="telegram",
        user_id="tg_admin",
        chat_id="chat_admin",
        canonical_user_id=alice.canonical_user_id,
    )

    assert message is not None
    assert "does not match the channel identity" in message
    assert all(
        user.display_name != "Bob"
        for user in gateway.state_store.list_gateway_users(limit=100)
    )


@pytest.mark.asyncio
async def test_newuser_create_requires_admin_role(tmp_path: Path):
    config = _build_test_config(tmp_path)
    bootstrap_instance(config)
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "state.db")),
    )
    await _link_bootstrap_admin_channel(
        gateway,
        config,
        channel_name="telegram",
        user_id="tg_admin",
        chat_id="chat_admin",
    )
    _, _, created_member = await handle_interactive_session_command(
        raw_text='/user tg_member "Member"',
        gateway=gateway,
        current_session_key=None,
        channel_name="telegram",
        user_id="tg_admin",
        chat_id="chat_admin",
    )
    _, _, blocked = await handle_interactive_session_command(
        raw_text='/user tg_other "Other"',
        gateway=gateway,
        current_session_key=None,
        channel_name="telegram",
        user_id="tg_member",
        chat_id="chat_admin",
    )
    other_binding = gateway.state_store.get_active_channel_binding(
        channel_name="telegram",
        external_user_id="tg_other",
    )

    assert created_member is not None and "Registered user" in created_member
    assert blocked == "Only an admin can register new users."
    assert other_binding is None


@pytest.mark.asyncio
async def test_session_debug_commands_are_scoped_to_current_canonical_user(
    tmp_path: Path,
):
    config = _build_test_config(tmp_path)
    bootstrap_instance(config)
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "state.db")),
    )
    await _link_bootstrap_admin_channel(
        gateway,
        config,
        channel_name="telegram",
        user_id="tg_admin",
        chat_id="chat_shared",
    )
    await handle_interactive_session_command(
        raw_text='/user tg_user_a "User A"',
        gateway=gateway,
        current_session_key=None,
        channel_name="telegram",
        user_id="tg_admin",
        chat_id="chat_shared",
    )
    await handle_interactive_session_command(
        raw_text='/user tg_user_b "User B"',
        gateway=gateway,
        current_session_key=None,
        channel_name="telegram",
        user_id="tg_admin",
        chat_id="chat_shared",
    )
    binding_a = gateway.state_store.get_active_channel_binding(
        channel_name="telegram",
        external_user_id="tg_user_a",
    )
    binding_b = gateway.state_store.get_active_channel_binding(
        channel_name="telegram",
        external_user_id="tg_user_b",
    )
    assert binding_a is not None
    assert binding_b is not None
    gateway.state_store.create_session(
        session_key="session_a",
        session_alias="alpha",
        conversation_id="conv_a",
        manager_agent_id="manager_1234",
        channel_name="telegram",
        user_id="tg_user_a",
        chat_id="chat_shared",
        owner_canonical_user_id=binding_a.canonical_user_id,
    )
    gateway.state_store.record_request(
        correlation_id="corr_a",
        session_key="session_a",
        request_kind="interactive",
        request_text="private alpha request",
        conversation_id="conv_a",
        followup_to_task_id=None,
    )
    gateway.state_store.create_session(
        session_key="session_b",
        session_alias="beta",
        conversation_id="conv_b",
        manager_agent_id="manager_1234",
        channel_name="telegram",
        user_id="tg_user_b",
        chat_id="chat_shared",
        owner_canonical_user_id=binding_b.canonical_user_id,
    )
    gateway.state_store.record_request(
        correlation_id="corr_b",
        session_key="session_b",
        request_kind="interactive",
        request_text="private beta request",
        conversation_id="conv_b",
        followup_to_task_id=None,
    )

    _, _, listed = await handle_interactive_session_command(
        raw_text="/list_sessions",
        gateway=gateway,
        current_session_key="session_b",
        channel_name="telegram",
        user_id="tg_user_b",
        chat_id="chat_shared",
    )
    _, _, preview_a = await handle_interactive_session_command(
        raw_text="/preview_session alpha",
        gateway=gateway,
        current_session_key="session_b",
        channel_name="telegram",
        user_id="tg_user_b",
        chat_id="chat_shared",
    )
    _, _, search_a = await handle_interactive_session_command(
        raw_text="/search_session alpha",
        gateway=gateway,
        current_session_key="session_b",
        channel_name="telegram",
        user_id="tg_user_b",
        chat_id="chat_shared",
    )
    _, switched_key, switch_a = await handle_interactive_session_command(
        raw_text="/switch_session alpha",
        gateway=gateway,
        current_session_key="session_b",
        channel_name="telegram",
        user_id="tg_user_b",
        chat_id="chat_shared",
    )

    assert listed is not None
    assert "session_b" in listed
    assert "session_a" not in listed
    assert preview_a == "Session not found: alpha"
    assert search_a == "No sessions matched: alpha"
    assert switch_a == "Session not found: alpha"
    assert switched_key == "session_b"


@pytest.mark.asyncio
async def test_newuser_requires_replace_to_rebind_existing_channel_identity(
    tmp_path: Path,
):
    config = _build_test_config(tmp_path)
    bootstrap_instance(config)
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "state.db")),
    )
    await _link_bootstrap_admin_channel(
        gateway,
        config,
        channel_name="discord",
        user_id="discord_admin",
        chat_id="discord_chat",
    )

    await handle_interactive_session_command(
        raw_text='/user discord_123 "Alice Example"',
        gateway=gateway,
        current_session_key=None,
        channel_name="discord",
        user_id="discord_admin",
        chat_id="discord_chat",
    )
    first_binding = gateway.state_store.get_active_channel_binding(
        channel_name="discord",
        external_user_id="discord_123",
    )
    _, _, blocked = await handle_interactive_session_command(
        raw_text='/user discord_123 "Second User"',
        gateway=gateway,
        current_session_key=None,
        channel_name="discord",
        user_id="discord_admin",
        chat_id="discord_chat",
    )
    _, _, replaced = await handle_interactive_session_command(
        raw_text='/user --replace discord_123 "Second User"',
        gateway=gateway,
        current_session_key=None,
        channel_name="discord",
        user_id="discord_admin",
        chat_id="discord_chat",
    )
    second_binding = gateway.state_store.get_active_channel_binding(
        channel_name="discord",
        external_user_id="discord_123",
    )

    assert first_binding is not None
    assert blocked is not None
    assert "already bound" in blocked
    assert replaced is not None
    assert "Registered user" in replaced
    assert second_binding is not None
    assert second_binding.canonical_user_id != first_binding.canonical_user_id


@pytest.mark.asyncio
async def test_settings_memory_operation_reaches_the_manager_as_the_signed_person(
    tmp_path: Path, gateway_signed_commands: None
):
    """The Settings memory path runs end to end: the gateway checks its person,
    signs it onto the command and computes the actions it may offer."""

    from custom_messages.contracts.control_v1 import PinnedMemoryCommandPayload

    config = _build_test_config(tmp_path)
    bootstrap_instance(config)
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "state.db")),
    )
    _attach_in_process_manager_control(gateway, config)
    await _link_bootstrap_admin_channel(
        gateway,
        config,
        channel_name="telegram",
        user_id="tg_settings_admin",
        chat_id="chat_settings_1",
    )
    operations = gateway._command_operations

    result = await operations.execute_pinned_memory_operation(
        command=PinnedMemoryCommandPayload(
            bank="usermem", action="create", fact_text="Prefers morning summaries."
        ),
        session_key=operations._settings.default_session_key,
        channel_name="telegram",
        user_id="tg_settings_admin",
        chat_id="chat_settings_1",
        thread_id=None,
        canonical_user_id=config.user.canonical_user_id,
    )

    assert result.result.fact is not None
    assert result.result.fact.fact_text == "Prefers morning summaries."
    assert result.can_create is True
    assert result.available_actions


@pytest.mark.asyncio
async def test_usermem_command_requires_registration_and_isolates_by_canonical_user(
    tmp_path: Path, gateway_signed_commands: None,
):
    config = _build_test_config(tmp_path)
    bootstrap_instance(config)
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "state.db")),
    )
    _attach_in_process_manager_control(gateway, config)
    await _link_bootstrap_admin_channel(
        gateway,
        config,
        channel_name="telegram",
        user_id="tg_usermem_admin",
        chat_id="chat_a",
    )
    await _link_bootstrap_admin_channel(
        gateway,
        config,
        channel_name="discord",
        user_id="discord_usermem_admin",
        chat_id="chat_b",
    )

    _, _, blocked = await handle_interactive_session_command(
        raw_text='/usermem add "I prefer short answers"',
        gateway=gateway,
        current_session_key=None,
        channel_name="telegram",
        user_id="tg_user_a",
        chat_id="chat_a",
    )
    await handle_interactive_session_command(
        raw_text='/user tg_user_a "User A"',
        gateway=gateway,
        current_session_key=None,
        channel_name="telegram",
        user_id="tg_usermem_admin",
        chat_id="chat_a",
    )
    _, _, saved = await handle_interactive_session_command(
        raw_text='/usermem add "I prefer short answers"',
        gateway=gateway,
        current_session_key=None,
        channel_name="telegram",
        user_id="tg_user_a",
        chat_id="chat_a",
    )
    _, _, listed_a = await handle_interactive_session_command(
        raw_text="/usermem list",
        gateway=gateway,
        current_session_key=None,
        channel_name="telegram",
        user_id="tg_user_a",
        chat_id="chat_a",
    )
    await handle_interactive_session_command(
        raw_text='/user discord_user_b "User B"',
        gateway=gateway,
        current_session_key=None,
        channel_name="discord",
        user_id="discord_usermem_admin",
        chat_id="chat_b",
    )
    _, _, listed_b = await handle_interactive_session_command(
        raw_text="/usermem list",
        gateway=gateway,
        current_session_key=None,
        channel_name="discord",
        user_id="discord_user_b",
        chat_id="chat_b",
    )

    assert blocked is not None
    assert "Use /user first" in blocked
    assert saved is not None
    assert "User memory saved: usermem #1" in saved
    assert listed_a is not None
    assert "I prefer short answers" in listed_a
    assert listed_b is not None
    assert "No active facts" in listed_b
    assert "I prefer short answers" not in listed_b


def test_delivery_presentation_rejects_manager_control_envelopes() -> None:
    envelope = MessageEnvelope(
        msg_content=ManagerMemoryCommand(
            command_type=MessageMetaType.RESPONSE,
            command=PinnedMemoryCommandPayload(
                bank="usermem",
                action="list",
            ),
            success=True,
        ),
        msg_header=MessageHeader(from_agent_id="manager_1234"),
        msg_meta=MessageMeta(msg_correlation_id="corr_memory_response"),
    )

    assert not GatewayDeliveryPresentation.supports_user_delivery(envelope.msg_content)
    with pytest.raises(
        ValueError,
        match="Unsupported gateway delivery content type: ManagerMemoryCommand",
    ):
        GatewayDeliveryPresentation.render_envelope(envelope)


@pytest.mark.asyncio
async def test_gateway_fails_unmatched_credential_request_closed_after_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _build_test_config(tmp_path)
    delivered_events: list[gateway_module.GatewayDeliveryEvent] = []
    gateway = UserGateway(
        config,
        output_sink=None,
        event_sink=lambda event: delivered_events.append(event),
        state_store=GatewayStateStore(str(tmp_path / "state.db")),
        manager_transport=_CaptureGatewayManagerTransport(),
    )
    session = gateway.application.start_new_session()
    correlation_id = "correlation_unmatched_credential"
    gateway.state_store.record_request(
        correlation_id=correlation_id,
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Store an Example login",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        status="submitted",
    )
    publish_result = AsyncMock()
    monkeypatch.setattr(gateway._credential_workflow, "publish_result", publish_result)
    request_content = SecureCredentialCollectionRequest(
        service_name="Example",
        credential_key="example_login",
        purpose="Store a test login.",
        parent_task_id="task_unmatched_credential",
    )
    envelope = MessageEnvelope(
        msg_content=request_content,
        msg_meta=MessageMeta(
            from_agent_name="TeamArchitect",
            msg_correlation_id=correlation_id,
            conversation_id=session.conversation_id,
            requester_type=RequesterType.AGENT_REQUESTER,
        ),
        msg_header=MessageHeader(
            from_agent_id=config.manager.manager_agent_id,
            to_routing_path=config.manager.response_queue_name,
            agent_signature="",
        ),
    )

    await gateway.inbound_messages.handle(envelope)

    publish_result.assert_awaited_once()
    failure = publish_result.await_args.kwargs["session_payload"]
    assert failure["status"] == "credential_unavailable"
    assert "interactive response expired" in failure["result"]["error"]
    assert delivered_events == []


def _manager_status(config, manager_id: str = "manager_live_123") -> AgentStatus:
    return AgentStatus(
        self_id=manager_id,
        team_id=config.manager.team_id,
        status_type=MessageMetaType.RESPONSE,
        info_type=ControlType.STATUS_REQUEST_BASIC,
        named_agent_type="TeamArchitect",
        is_paused=False,
        is_executing=False,
        has_execution_capacity=True,
        is_busy=False,
        name="manager",
        agent_role="manager",
    )


@pytest.mark.asyncio
async def test_gateway_connect_refreshes_stale_manager_id_before_accepting_requests(
    tmp_path: Path, monkeypatch
):
    config = _build_test_config(tmp_path)
    config.manager.manager_agent_id = "agent_id_stale1234"
    save_mock = Mock()

    def fake_save(self):
        save_mock()

    monkeypatch.setattr(type(config), "save", fake_save)

    fake_adapter = _fake_nats_adapter()
    manager_runtime = NatsGatewayManagerRuntime.from_gateway_config(
        config,
        adapter=fake_adapter,
    )
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "state.db")),
        manager_runtime=manager_runtime,
    )
    gateway._manager_client.discover_manager_id = AsyncMock(
        return_value="agent_id_live5678"
    )

    await gateway.connect(start_services=False)

    assert gateway.config.manager.manager_agent_id == "agent_id_live5678"
    gateway._manager_client.discover_manager_id.assert_awaited_once()
    save_mock.assert_called_once()
    fake_adapter.connect.assert_awaited_once()
    fake_adapter.subscribe_route.assert_awaited_once()
    assert fake_adapter.subscribe_subject.await_count == 2


@pytest.mark.asyncio
async def test_gateway_broadcast_shutdown_nulls_manager_route_and_notifies_pending_waiters(
    tmp_path: Path, monkeypatch
):
    config = _build_test_config(tmp_path)
    config.manager.manager_agent_id = "manager_live_4321"
    save_mock = Mock()
    monkeypatch.setattr(type(config), "save", lambda self: save_mock())

    state_store = GatewayStateStore(str(tmp_path / "state.db"))
    gateway = UserGateway(config, output_sink=None, state_store=state_store)
    pending_queue: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
    gateway._manager_client.register_response_channel(
        "corr_id_waiting",
        queue=pending_queue,
    )
    state_store.record_request(
        correlation_id="corr_id_waiting",
        session_key="session_1",
        request_kind="interactive",
        request_text="Hello?",
        conversation_id="conv_1",
        followup_to_task_id=None,
    )
    envelope = MessageEnvelope(
        msg_content=AgentStatus(
            self_id="manager_live_4321",
            team_id=config.manager.team_id,
            named_agent_type=config.manager.named_agent_type,
            is_paused=False,
            is_executing=False,
            has_execution_capacity=True,
            is_busy=False,
            is_exiting=True,
            name="manager",
            agent_role="manager",
            last_seen_at=datetime.now(timezone.utc).isoformat(),
            status_type=MessageMetaType.RESPONSE,
            info_type=ControlType.STATUS_REQUEST_BASIC,
        ),
        msg_meta=MessageMeta(),
        msg_header=MessageHeader(
            from_agent_id="manager_live_4321",
            to_routing_path="++<all>++",
            agent_signature="",
        ),
    )

    await gateway._manager_client.handle_presence(envelope)

    assert gateway.config.manager.manager_agent_id is None
    save_mock.assert_called_once()
    queued = await pending_queue.get()
    assert isinstance(queued.msg_content, SystemStatusMessage)
    assert queued.msg_content.system_status == _unavailable_notice(config)
    request = state_store.get_request("corr_id_waiting")
    assert request is not None
    assert request.status == "manager_unavailable"


@pytest.mark.asyncio
async def test_gateway_liveness_probe_rediscovers_manager_and_sends_recovery_notice(
    tmp_path: Path, monkeypatch
):
    config = _build_test_config(tmp_path)
    config.manager.manager_agent_id = None
    config.interactive_apps.telegram.enabled = True
    config.interactive_apps.telegram.manager_offline_policy = "pause_telegram_polling"
    save_mock = Mock()
    monkeypatch.setattr(type(config), "save", lambda self: save_mock())

    events: list[str] = []
    delivered_events: list[gateway_module.GatewayDeliveryEvent] = []
    gateway = UserGateway(
        config,
        output_sink=None,
        event_sink=lambda event: delivered_events.append(event),
        state_store=GatewayStateStore(str(tmp_path / "state.db")),
    )
    gateway._started = True
    gateway.manager_transitions.start()
    gateway.manager_transitions.enable_notices()
    gateway._manager_client.set_runtime(
        _FakeGatewayManagerRuntime(has_live_consumer=None),
        use_for_outbound=False,
    )
    gateway._maintenance_schedules.ensure_all = AsyncMock()  # type: ignore[method-assign]
    gateway._manager_client.discover_manager_id = AsyncMock(
        return_value="manager_live_4321"
    )
    gateway.manager_transitions.set_hooks(
        on_manager_available=lambda: events.append("hook:resume"),
    )
    telegram_session = gateway.application.start_new_session(
        channel_name="telegram",
        user_id="user_1",
        chat_id="-100123",
        thread_id="42",
    )

    await gateway._manager_client.check_manager_liveness_once()

    assert gateway.config.manager.manager_agent_id == "manager_live_4321"
    gateway._manager_client.discover_manager_id.assert_awaited_once_with(
        timeout_seconds=gateway_module.MANAGER_RECOVERY_DISCOVERY_TIMEOUT_SECONDS
    )
    gateway._maintenance_schedules.ensure_all.assert_awaited_once()
    save_mock.assert_called_once()
    assert len(delivered_events) == 1
    assert delivered_events[0].text == _telegram_transition_available_notice(config)
    assert delivered_events[0].channel_name == "telegram"
    assert delivered_events[0].chat_id == "-100123"
    assert delivered_events[0].thread_id == "42"
    assert delivered_events[0].session_key == telegram_session.session_key
    assert events == ["hook:resume"]
