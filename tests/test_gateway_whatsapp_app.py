from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from runtime_settings.instance_config import GatewayInstanceConfig
from tests.application_test_doubles import (
    application_from as GatewayApplicationFacade,
    interactive_app_runtime_from,
)
from assistant_gateway.interactive_apps.whatsapp import (
    WhatsAppInteractiveApp as _WhatsAppInteractiveApp,
)
from assistant_gateway.store import GatewayStateStore
from tests.shared_test_doubles import RecordingBridge as _FakeBridge
from functools import partial
from tests.shared_test_doubles import RegisteredUserGateway as _RegisteredUserGatewayBase


class WhatsAppInteractiveApp(_WhatsAppInteractiveApp):
    """Compose explicit host ports around aggregate test fixtures."""

    def __init__(self, config, application, bridge) -> None:
        super().__init__(
            config.interactive_apps.whatsapp,
            application,
            bridge,
            interactive_app_runtime_from(config, application),
        )


class _FakeMessageResource:
    def __init__(self) -> None:
        self.created: list[dict[str, str]] = []

    def create(self, **kwargs):
        self.created.append(kwargs)
        return SimpleNamespace(sid=f"SM{len(self.created)}")


class _FakeTwilioClient:
    instances: list["_FakeTwilioClient"] = []

    def __init__(self, account_sid: str, auth_token: str) -> None:
        self.account_sid = account_sid
        self.auth_token = auth_token
        self.messages = _FakeMessageResource()
        self.__class__.instances.append(self)


class _FakeRequestValidator:
    instances: list["_FakeRequestValidator"] = []

    def __init__(self, auth_token: str) -> None:
        self.auth_token = auth_token
        self.calls: list[tuple[str, dict[str, str], str]] = []
        self.__class__.instances.append(self)

    def validate(self, url: str, payload: dict[str, str], signature: str) -> bool:
        self.calls.append((url, payload, signature))
        return True


class _FakeRouter:
    def __init__(self) -> None:
        self.routes: list[tuple[str, object]] = []

    def add_post(self, path: str, handler) -> None:
        self.routes.append((path, handler))


class _FakeWebApplication:
    def __init__(self) -> None:
        self.router = _FakeRouter()


class _FakeAppRunner:
    def __init__(self, app) -> None:
        self.app = app
        self.setup_called = False
        self.cleanup_called = False

    async def setup(self) -> None:
        self.setup_called = True

    async def cleanup(self) -> None:
        self.cleanup_called = True


class _FakeTCPSite:
    instances: list["_FakeTCPSite"] = []

    def __init__(self, runner, *, host: str, port: int) -> None:
        self.runner = runner
        self.host = host
        self.port = port
        self.started = False
        self.stopped = False
        self.__class__.instances.append(self)

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True


class _FakeGateway:
    def __init__(self, state_store: GatewayStateStore) -> None:
        self.state_store = state_store
        self.session_repository = state_store.session_repository
        self.request_repository = state_store.request_repository
        self.delivery_repository = state_store.delivery_repository
        self.sent_user_messages: list[dict[str, str | None]] = []

    @staticmethod
    def canonical_user_id_for_context(**_context):
        return None

    @staticmethod
    def gateway_users_enabled() -> bool:
        return False

    @staticmethod
    def requester_timezone_for_context(**_context) -> str:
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

    def switch_session_conversation(
        self,
        *,
        session_key: str,
        conversation_id: str,
        last_task_id: str | None,
    ):
        existing = self.session_repository.get_session(session_key)
        if existing is None:
            return None
        self.session_repository.upsert_session(
            session_key=session_key,
            conversation_id=conversation_id,
            last_task_id=last_task_id,
            manager_agent_id=existing.manager_agent_id,
        )
        return self.session_repository.get_session(session_key)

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





_RegisteredUserGateway = partial(_RegisteredUserGatewayBase, "whatsapp")


def _config(tmp_path) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="mybot",
        instance_root=str(tmp_path / "instance"),
        team_id="team_303",
        timezone="America/Phoenix",
    )
    config.interactive_apps.whatsapp.enabled = True
    return config


def test_whatsapp_app_logs_newuser_target_for_disallowed_sender(
    tmp_path, caplog
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.whatsapp.allowed_sender_ids = ["+15550000000"]
    app = WhatsAppInteractiveApp(
        config,
        application=GatewayApplicationFacade(SimpleNamespace()),
        bridge=SimpleNamespace(),
    )

    with caplog.at_level(logging.INFO):
        allowed = app._is_allowed(
            chat_id="+15551234567",
            user_id="+15551234567",
            external_user_id="whatsapp:+15551234567",
            wa_id="15551234567",
        )

    assert allowed is False
    assert "Ignoring WhatsApp message from non-allowed sender" in caplog.text
    assert "newuser_target=+15551234567" in caplog.text


def test_whatsapp_app_allows_registered_direct_user_without_allowlist_restart(
    tmp_path,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.whatsapp.allowed_sender_ids = ["+15550000000"]
    app = WhatsAppInteractiveApp(
        config,
        application=GatewayApplicationFacade(_RegisteredUserGateway({"+15551234567"})),
        bridge=SimpleNamespace(),
    )

    assert (
        app._is_allowed(
            chat_id="+15551234567",
            user_id="+15551234567",
            external_user_id="whatsapp:+15551234567",
            wa_id="15551234567",
        )
        is True
    )


@pytest.mark.asyncio
async def test_whatsapp_app_routes_inbound_messages_and_delivers_outbound(
    tmp_path,
) -> None:
    config = _config(tmp_path)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _FakeGateway(store)
    bridge = _FakeBridge(
        [
            SimpleNamespace(
                channel_name="whatsapp",
                chat_id="+15551234567",
                thread_id=None,
                text="Manager says hello",
                in_reply_to_message_id="SM123",
                session_key="session_1",
                conversation_id="conv_1",
                suppress_delivery=False,
            )
        ]
    )
    app = WhatsAppInteractiveApp(
        config, application=GatewayApplicationFacade(gateway), bridge=bridge
    )
    app._client = _FakeTwilioClient("AC123", "auth-secret")
    app._from_address = "whatsapp:+15550001111"
    store.create_session(
        session_key="session_1",
        conversation_id="conv_1",
        manager_agent_id="manager_1",
        channel_name="whatsapp",
        user_id="+15551234567",
        chat_id="+15551234567",
        thread_id=None,
    )

    await app._process_inbound_payload(
        {
            "From": "whatsapp:+15551234567",
            "Body": "hello from whatsapp",
            "MessageSid": "SM123",
            "WaId": "15551234567",
        }
    )

    assert bridge.inbound_messages[0].channel_name == "whatsapp"
    assert bridge.inbound_messages[0].chat_id == "+15551234567"
    assert bridge.inbound_messages[0].text == "hello from whatsapp"
    assert app._client.messages.created[0]["to"] == "whatsapp:+15551234567"
    assert app._client.messages.created[0]["from_"] == "whatsapp:+15550001111"
    assert app._client.messages.created[0]["body"] == "Manager says hello"


@pytest.mark.asyncio
async def test_whatsapp_app_rejects_invalid_twilio_signature(tmp_path) -> None:
    class _InvalidValidator:
        def validate(self, url: str, payload: dict[str, str], signature: str) -> bool:
            return False

    class _FakeWebhookRequest:
        headers = {"X-Twilio-Signature": "bad-signature"}
        path_qs = "/webhooks/whatsapp"
        url = "https://gateway.example.com/webhooks/whatsapp"

        async def post(self):
            return {
                "From": "whatsapp:+15551234567",
                "Body": "hello",
                "MessageSid": "SM125",
            }

    config = _config(tmp_path)
    app = WhatsAppInteractiveApp(
        config,
        application=GatewayApplicationFacade(SimpleNamespace()),
        bridge=SimpleNamespace(),
    )
    app._validator = _InvalidValidator()

    response = await app._handle_webhook(_FakeWebhookRequest())

    assert response.status == 403


def test_whatsapp_extract_media_items_caps_huge_num_media(tmp_path) -> None:
    from assistant_gateway.interactive_apps.whatsapp import MAX_WHATSAPP_MEDIA_ITEMS

    config = _config(tmp_path)
    app = WhatsAppInteractiveApp(
        config,
        application=GatewayApplicationFacade(SimpleNamespace()),
        bridge=SimpleNamespace(),
    )
    payload = {
        "NumMedia": "999999999",
        **{
            f"MediaUrl{i}": f"https://api.twilio.com/2010-04-01/Accounts/AC1/Messages/SM1/Media/ME{i}"
            for i in range(MAX_WHATSAPP_MEDIA_ITEMS + 5)
        },
        **{f"MediaContentType{i}": "text/plain" for i in range(MAX_WHATSAPP_MEDIA_ITEMS + 5)},
    }

    items = app._extract_media_items(payload)

    assert len(items) == MAX_WHATSAPP_MEDIA_ITEMS


@pytest.mark.asyncio
async def test_whatsapp_download_rejects_non_twilio_urls_and_strips_auth_on_redirect_and_caps_bytes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from assistant_gateway.inbound_attachments import AttachmentValidationError
    from assistant_gateway.interactive_apps import whatsapp as whatsapp_mod
    from assistant_gateway.interactive_apps.whatsapp import _WhatsAppInboundMedia

    config = _config(tmp_path)
    config.interactive_apps.internal_website.attachments.max_file_bytes = 8
    app = WhatsAppInteractiveApp(
        config,
        application=GatewayApplicationFacade(SimpleNamespace()),
        bridge=SimpleNamespace(),
    )
    app._account_sid = "AC123"
    app._auth_token = "super-secret"

    # Reject non-HTTPS and non-Twilio URLs before making any HTTP call.
    for bad_url in (
        "http://api.twilio.com/media/1",
        "https://evil.example.com/media/1",
        "https://user:pass@api.twilio.com/media/1",
    ):
        with pytest.raises(AttachmentValidationError):
            await app._download_twilio_media(
                _WhatsAppInboundMedia(url=bad_url, filename="a.txt", content_type="text/plain")
            )

    seen_calls: list[tuple[str, object, bool]] = []

    class _FakeContent:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        async def iter_chunked(self, _size: int):
            for chunk in self._chunks:
                yield chunk

        async def read(self, n: int = -1) -> bytes:
            data = b"".join(self._chunks)
            return data[:n] if n >= 0 else data

    class _FakeResponse:
        def __init__(self, status: int, headers: dict[str, str], chunks: list[bytes]) -> None:
            self.status = status
            self.headers = headers
            self.content = _FakeContent(chunks)
            self.closed = False

        def close(self) -> None:
            self.closed = True

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

    responses: list[_FakeResponse] = []

    class _FakeSession:
        def __init__(self, **_kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        def get(self, url: str, *, auth=None, allow_redirects: bool = True):
            seen_calls.append((url, auth, allow_redirects))
            return responses.pop(0)

    monkeypatch.setattr(whatsapp_mod.aiohttp, "ClientSession", _FakeSession)

    # 1) Redirect from api.twilio.com to external CDN drops BasicAuth.
    responses[:] = [
        _FakeResponse(307, {"Location": "https://cdn.example.com/signed-media"}, []),
        _FakeResponse(200, {"Content-Type": "text/plain", "Content-Length": "5"}, [b"hello"]),
    ]
    data, ct = await app._download_twilio_media(
        _WhatsAppInboundMedia(
            url="https://api.twilio.com/2010-04-01/Accounts/AC123/Media/ME1",
            filename="note.txt",
            content_type="",
        )
    )
    assert (data, ct) == (b"hello", "text/plain")
    assert seen_calls[0][1] is not None and seen_calls[0][2] is False
    assert seen_calls[1][0] == "https://cdn.example.com/signed-media"
    assert seen_calls[1][1] is None and seen_calls[1][2] is False

    # 2) Redirect to private/loopback IP is refused.
    responses[:] = [
        _FakeResponse(302, {"Location": "https://127.0.0.1/secret"}, []),
    ]
    with pytest.raises(AttachmentValidationError, match="public address"):
        await app._download_twilio_media(
            _WhatsAppInboundMedia(
                url="https://api.twilio.com/2010-04-01/Accounts/AC123/Media/ME2",
                filename="note.txt",
                content_type="text/plain",
            )
        )

    # 3) Streaming response exceeding max_file_bytes aborts without reading unbounded memory.
    oversized = _FakeResponse(200, {"Content-Type": "text/plain"}, [b"12345", b"67890"])
    responses[:] = [oversized]
    with pytest.raises(AttachmentValidationError, match="exceeds the configured upload limit"):
        await app._download_twilio_media(
            _WhatsAppInboundMedia(
                url="https://api.twilio.com/2010-04-01/Accounts/AC123/Media/ME3",
                filename="big.txt",
                content_type="text/plain",
            )
        )
    assert oversized.closed is True


@pytest.mark.asyncio
async def test_whatsapp_store_media_items_discards_earlier_staged_files_on_failure(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from assistant_gateway.inbound_attachments import AttachmentValidationError
    from assistant_gateway.interactive_apps.whatsapp import _WhatsAppInboundMedia

    config = _config(tmp_path)
    config.interactive_apps.internal_website.attachments.max_file_bytes = 100
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _FakeGateway(store)
    app = WhatsAppInteractiveApp(
        config, application=GatewayApplicationFacade(gateway), bridge=SimpleNamespace()
    )

    downloads = iter(
        [
            (b"first-file", "text/plain"),
            AttachmentValidationError("second file blocked"),
        ]
    )

    async def _fake_download(_media):
        item = next(downloads)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(app, "_download_twilio_media", _fake_download)

    with pytest.raises(AttachmentValidationError, match="second file blocked"):
        await app._store_media_items(
            [
                _WhatsAppInboundMedia(url="https://api.twilio.com/m1", filename="ok.txt", content_type="text/plain"),
                _WhatsAppInboundMedia(url="https://api.twilio.com/m2", filename="bad.txt", content_type="text/plain"),
            ],
            session_key="whatsapp:session_1",
            conversation_id="conv_1",
            caption=None,
        )

    uploads_dir = config.instance_root_path / "state" / "uploads"
    remaining_files = [p for p in uploads_dir.rglob("*") if p.is_file()] if uploads_dir.exists() else []
    assert remaining_files == []
