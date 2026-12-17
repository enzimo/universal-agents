from __future__ import annotations

from types import SimpleNamespace

import pytest

import assistant_gateway.interactive_apps.telegram as telegram_module
from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.command_composition import build_gateway_command_application
from tests.application_test_doubles import (
    RecordingLinkResults,
    application_from as GatewayApplicationFacade,
    interactive_app_runtime_from,
)
from assistant_gateway.gateway import GatewayDeliveryEvent
from assistant_gateway.interactive_apps.telegram import (
    TelegramInteractiveApp as _TelegramInteractiveApp,
)
from assistant_gateway.runtime_ports import OwnershipPrivateResourceAuthorizer
from assistant_gateway.store import GatewayStateStore
from assistant_gateway.voice import SpeechResponse, TranscriptionResponse
from tests.staged_attachment_helpers import change_staged_copy, staged_attachment


class TelegramInteractiveApp(_TelegramInteractiveApp):
    """Compose explicit host ports around aggregate test fixtures."""

    def __init__(self, config, application, bridge) -> None:
        factory = getattr(telegram_module, "build_voice_client", None)
        voice_client = factory(config.voice) if callable(factory) else None
        super().__init__(
            config.interactive_apps.telegram,
            application,
            bridge,
            interactive_app_runtime_from(
                config, application, voice_client=voice_client
            ),
        )


class _FakeHTTPXRequest:
    instances: list["_FakeHTTPXRequest"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.__class__.instances.append(self)

    @classmethod
    def clear(cls) -> None:
        cls.instances.clear()


class _FakeUpdater:
    def __init__(self) -> None:
        self.start_kwargs = None
        self.start_call_count = 0
        self.stopped = False
        self.stop_call_count = 0

    async def start_polling(self, **kwargs) -> None:
        self.start_kwargs = kwargs
        self.start_call_count += 1

    async def stop(self) -> None:
        self.stopped = True
        self.stop_call_count += 1


class _FakeBot:
    def __init__(self) -> None:
        self.sent_messages: list[dict] = []
        self.sent_audios: list[dict] = []
        self.sent_photos: list[dict] = []
        self.sent_documents: list[dict] = []
        self.chat_actions: list[dict] = []
        self.commands = None
        self.files: dict[str, bytes] = {}

    async def get_me(self):
        return SimpleNamespace(id=999, username="team_test_bot")

    async def set_my_commands(self, commands):
        self.commands = list(commands)

    async def send_message(self, **kwargs):
        self.sent_messages.append(kwargs)
        return SimpleNamespace(message_id=len(self.sent_messages))

    async def send_audio(self, **kwargs):
        self.sent_audios.append(kwargs)
        return SimpleNamespace(message_id=len(self.sent_audios))

    async def send_photo(self, **kwargs):
        self.sent_photos.append(kwargs)
        return SimpleNamespace(message_id=len(self.sent_photos))

    async def send_document(self, **kwargs):
        self.sent_documents.append(kwargs)
        return SimpleNamespace(message_id=len(self.sent_documents))

    async def send_chat_action(self, **kwargs):
        self.chat_actions.append(kwargs)

    async def get_file(self, file_id: str):
        return _FakeTelegramFile(self.files[file_id])


class _FakeRichBot(_FakeBot):
    def __init__(self) -> None:
        super().__init__()
        self.api_requests: list[dict] = []
        self.api_request_error: Exception | None = None

    async def _post(self, endpoint: str, data=None, *, api_kwargs=None, **kwargs):
        self.api_requests.append(
            {
                "endpoint": endpoint,
                "data": data,
                "api_kwargs": dict(api_kwargs or {}),
                "kwargs": kwargs,
            }
        )
        if self.api_request_error is not None:
            raise self.api_request_error
        return SimpleNamespace(message_id=len(self.api_requests))


class _FakeTelegramFile:
    def __init__(self, body: bytes) -> None:
        self.body = body

    async def download_as_bytearray(self):
        return bytearray(self.body)


class _FakeApp:
    def __init__(self) -> None:
        self.bot = _FakeBot()
        self.updater = _FakeUpdater()
        self.handlers = []

    def add_handler(self, handler) -> None:
        self.handlers.append(handler)

    async def initialize(self) -> None:
        return None

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None


class _FakeRichApp(_FakeApp):
    def __init__(self) -> None:
        super().__init__()
        self.bot = _FakeRichBot()


class _FakeBuilder:
    def __init__(self, app: _FakeApp) -> None:
        self.app = app
        self.request_value = None
        self.get_updates_request_value = None
        self.token_value = None
        self.concurrent_updates_value = None

    def token(self, token: str):
        self.token_value = token
        return self

    def request(self, request):
        self.request_value = request
        return self

    def get_updates_request(self, request):
        self.get_updates_request_value = request
        return self

    def concurrent_updates(self, value):
        self.concurrent_updates_value = value
        return self

    def build(self):
        return self.app


class _FakeGateway:
    def __init__(self, state_store: GatewayStateStore) -> None:
        self.state_store = state_store
        self.session_repository = state_store.session_repository
        self.request_repository = state_store.request_repository
        self.delivery_repository = state_store.delivery_repository
        self.sent_user_messages: list[dict] = []

    @staticmethod
    def canonical_user_id_for_context(**_context):
        return None

    @staticmethod
    def gateway_users_enabled() -> bool:
        return False

    def requester_timezone_for_context(self, **_context) -> str:
        return "UTC"

    def start_new_session(
        self,
        *,
        channel_name=None,
        user_id=None,
        chat_id=None,
        thread_id=None,
        canonical_user_id=None,
    ):
        return self.state_store.create_session(
            session_key="session_new",
            conversation_id="conv_new",
            manager_agent_id="manager_1",
            channel_name=channel_name,
            user_id=user_id,
            chat_id=chat_id,
            thread_id=thread_id,
            owner_canonical_user_id=canonical_user_id,
        )

    def resolve_session(
        self,
        *,
        session_key=None,
        channel_name=None,
        user_id=None,
        chat_id=None,
        thread_id=None,
    ):
        if session_key:
            existing = self.state_store.get_session(session_key)
            if existing is not None:
                return existing
        existing = self.state_store.get_active_session_for_channel(
            channel_name=channel_name,
            user_id=user_id,
            chat_id=chat_id,
            thread_id=thread_id,
        )
        if existing is not None:
            return existing
        return self.start_new_session(
            channel_name=channel_name,
            user_id=user_id,
            chat_id=chat_id,
            thread_id=thread_id,
        )

    async def send_user_message(self, text: str, **kwargs):
        self.sent_user_messages.append({"text": text, **kwargs})
        return SimpleNamespace(
            text=f"Reply: {text}",
            conversation_id=kwargs.get("conversation_id") or "conv_reply",
        )

    def switch_session_conversation(
        self,
        *,
        session_key: str,
        conversation_id: str,
        last_task_id: str | None,
    ):
        self.session_repository.upsert_session(
            session_key=session_key,
            conversation_id=conversation_id,
            last_task_id=last_task_id,
            manager_agent_id=None,
        )
        return self.session_repository.get_session(session_key)


class _FakeBridge:
    def __init__(self, outbound_messages=None) -> None:
        self.outbound_messages = list(outbound_messages or [])
        self.inbound_messages = []

    async def handle_inbound(self, inbound):
        self.inbound_messages.append(inbound)
        return list(self.outbound_messages)


class _RegisteredUserGateway:
    def __init__(self, registered_user_ids: set[str]) -> None:
        self.registered_user_ids = registered_user_ids

    def resolve_canonical_user(
        self, *, channel_name: str, external_user_id: str, chat_scope: str
    ):
        if (
            channel_name == "telegram"
            and chat_scope == ""
            and external_user_id in self.registered_user_ids
        ):
            return "user_registered"
        return None


def _make_update(
    *,
    text: str,
    caption: str | None = None,
    chat_id: int = -100123,
    user_id: int = 777,
    message_id: int = 9,
    thread_id: int | None = None,
    chat_type: str = "supergroup",
    voice=None,
    photo=None,
    document=None,
):
    message = SimpleNamespace(
        chat_id=chat_id,
        message_id=message_id,
        message_thread_id=thread_id,
        text=text,
        caption=caption,
        voice=voice,
        audio=None,
        photo=list(photo or []),
        document=document,
        video=None,
        animation=None,
        sticker=None,
        entities=[],
        reply_to_message=None,
        sender_chat=None,
    )
    return SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat_id, type=chat_type),
        effective_user=SimpleNamespace(id=user_id),
        effective_message=message,
        channel_post=None,
    )


def _config(tmp_path) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="mybot",
        instance_root=str(tmp_path / "instance"),
        team_id="team_303",
        timezone="America/Phoenix",
    )
    config.interactive_apps.telegram.enabled = True
    return config


class _FakeVoiceClient:
    def __init__(self) -> None:
        self.transcriptions: list[dict] = []
        self.speeches: list[str] = []
        self.synthesize_error: Exception | None = None

    async def transcribe(self, request):
        self.transcriptions.append(
            {
                "audio": request.audio,
                "filename": request.filename,
                "content_type": request.content_type,
            }
        )
        return TranscriptionResponse(text="transcribed voice request")

    async def synthesize(self, request):
        if self.synthesize_error is not None:
            raise self.synthesize_error
        self.speeches.append(request.text)
        return SpeechResponse(audio=b"mp3-reply", content_type="audio/mpeg")


@pytest.mark.asyncio
async def test_telegram_app_delivers_image_attachment(monkeypatch, tmp_path) -> None:
    class _ReplyParameters:
        def __init__(
            self, *, message_id: int, allow_sending_without_reply: bool
        ) -> None:
            self.message_id = message_id
            self.allow_sending_without_reply = allow_sending_without_reply

    config = _config(tmp_path)
    screenshot = staged_attachment(
        config,
        data=b"png-data",
        filename="site.png",
        content_type="image/png",
        kind="image",
        caption="Screenshot",
    )
    changed = staged_attachment(
        config, data=b"report", filename="report.pdf", content_type="application/pdf"
    )
    # Agent code changes this copy after staging: it must not be sent.
    change_staged_copy(changed, b"not the checked report")
    app = TelegramInteractiveApp(
        config,
        application=GatewayApplicationFacade(SimpleNamespace()),
        bridge=SimpleNamespace(),
    )
    app._app = _FakeApp()
    monkeypatch.setattr(telegram_module, "ReplyParameters", _ReplyParameters)

    await app.deliver_event(
        GatewayDeliveryEvent(
            text="Screenshot attached.",
            session_key="session_1",
            channel_name="telegram",
            user_id="u1",
            chat_id="-100123",
            thread_id="42",
            conversation_id="conv_1",
            scheduled_job_id=None,
            correlation_id="corr_1",
            original_message_id="9",
            attachments=(screenshot, changed),
        )
    )

    assert len(app._app.bot.sent_messages) == 1
    assert len(app._app.bot.sent_photos) == 1
    assert getattr(app._app.bot, "sent_documents", []) == []
    sent = app._app.bot.sent_photos[0]
    assert sent["chat_id"] == -100123
    assert sent["message_thread_id"] == 42
    assert sent["reply_parameters"].message_id == 9
    assert sent["caption"] == "Screenshot"
    assert sent["photo"].getvalue() == b"png-data"
    assert sent["photo"].name == "site.png"


@pytest.mark.asyncio
async def test_telegram_app_delivers_non_allowlisted_image_document_kind_as_photo(
    tmp_path,
) -> None:
    config = _config(tmp_path)
    heic = staged_attachment(
        config,
        data=b"heic-data",
        filename="photo.heic",
        content_type="image/heic",
    )
    assert heic.content_type == "image/heic"
    assert heic.kind == "document"
    app = TelegramInteractiveApp(
        config,
        application=GatewayApplicationFacade(SimpleNamespace()),
        bridge=SimpleNamespace(),
    )
    app._app = _FakeApp()

    await app.deliver_event(
        GatewayDeliveryEvent(
            text="HEIC photo attached.",
            session_key="session_1",
            channel_name="telegram",
            user_id="u1",
            chat_id="-100123",
            thread_id=None,
            conversation_id="conv_1",
            scheduled_job_id=None,
            correlation_id="corr_heic",
            original_message_id=None,
            attachments=(heic,),
        )
    )

    assert len(app._app.bot.sent_photos) == 1
    assert app._app.bot.sent_documents == []
    assert app._app.bot.sent_photos[0]["photo"].getvalue() == b"heic-data"
    assert app._app.bot.sent_photos[0]["photo"].name == "photo.heic"


def test_telegram_app_logs_private_dm_chat_and_user_ids_clearly(
    caplog, tmp_path
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.telegram.allowed_chat_ids = ["-100123"]
    app = TelegramInteractiveApp(
        config,
        application=GatewayApplicationFacade(SimpleNamespace()),
        bridge=SimpleNamespace(),
    )
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=100200300, type="private"),
        effective_user=SimpleNamespace(id=100200300),
        effective_message=None,
        channel_post=None,
    )

    with caplog.at_level("INFO"):
        allowed = app._is_allowed(update)

    assert allowed is False
    assert "non-allowed source chat" in caplog.text
    assert "chat_id=100200300" in caplog.text
    assert "chat_type=private" in caplog.text
    assert "user_id=100200300" in caplog.text
    assert "newuser_target=100200300" in caplog.text
    assert "private chats" in caplog.text


def test_telegram_app_allows_registered_direct_user_without_allowlist_restart(
    tmp_path,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.telegram.allowed_user_ids = ["111"]
    config.interactive_apps.telegram.allowed_chat_ids = ["-100123"]
    app = TelegramInteractiveApp(
        config,
        application=GatewayApplicationFacade(_RegisteredUserGateway({"100200300"})),
        bridge=SimpleNamespace(),
    )
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=100200300, type="private"),
        effective_user=SimpleNamespace(id=100200300),
        effective_message=None,
        channel_post=None,
    )

    assert app._is_allowed(update) is True


@pytest.mark.asyncio
async def test_telegram_app_reply_command_is_cli_only(tmp_path) -> None:
    config = _config(tmp_path)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _FakeGateway(store)
    app = TelegramInteractiveApp(
        config,
        application=GatewayApplicationFacade(
            gateway,
            command_application=build_gateway_command_application(
                config=config,
                operations=gateway,
                session_repository=gateway.session_repository,
                request_repository=gateway.request_repository,
                private_authorizer=OwnershipPrivateResourceAuthorizer(),
                operational_controls=gateway,
                link_results=RecordingLinkResults(),
            ),
        ),
        bridge=SimpleNamespace(),
    )
    app._app = _FakeApp()

    await app._handle_update_text(
        _make_update(
            text="/reply msg_1 continue this thread",
            chat_type="private",
            chat_id=777,
            user_id=777,
        ),
        text="/reply msg_1 continue this thread",
    )

    assert gateway.sent_user_messages == []
    assert (
        "The /reply command is available only in the local CLI."
        in app._app.bot.sent_messages[0]["text"]
    )
