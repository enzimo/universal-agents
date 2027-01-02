from __future__ import annotations



import inspect
import json
import re
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from runtime_settings.instance_config import (
    GatewayInstanceConfig,
    resolve_activity_collector_runtime_base_url,
)
from assistant_gateway.command_composition import build_gateway_command_application
from assistant_gateway.application.website_application import WebMemoryConflictError
from assistant_gateway.application.gateway_application import GatewayApplicationResponse
from assistant_gateway.application.transient_presentation import GatewayTransientAction
from tests.application_test_doubles import (
    RecordingLinkResults,
    website_application_from as WebsiteGatewayApplicationFacade,
)
from assistant_gateway.gateway import GatewayDeliveryEvent, UserGateway
from assistant_gateway.interactive_apps.website import (
    InternalWebsiteInteractiveApp as _InternalWebsiteInteractiveApp,
)
from assistant_gateway.attachments import (
    gateway_staged_attachment_reader,
)
from assistant_gateway.interactive_apps.website_support import (
    resolve_internal_website_published_sites,
)
from assistant_gateway.interactive_apps.host_ports import (
    InternalWebsiteHostEnvironment,
    InteractiveAppRuntimeContext,
    LocalInteractiveAppAttachmentStore,
)
from assistant_gateway.inbound_attachments import (
    InboundAttachmentStoragePolicy,
    resolve_inbound_attachment_cache_dir,
)
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.mcp_hosting_v1 import HostedMCPStartError
from assistant_gateway.runtime_ports import (
    OwnershipPrivateResourceAuthorizer,
    SystemGatewayIdentitySecrets,
)
from user_docs.published_sites import (
    SITE_INDEX_FILENAME,
    PublishedSiteRecordV1,
    site_folder_parts,
)


class InternalWebsiteInteractiveApp(_InternalWebsiteInteractiveApp):
    """Test composition helper that keeps legacy gateway fakes behind the facade."""

    def __init__(self, config, *, gateway, bridge=None, logger=None) -> None:
        if not config.config_path.exists():
            config.save(config.config_path)
        gateway.command_application = build_gateway_command_application(
            config=config,
            operations=gateway,
            session_repository=gateway.session_repository,
            request_repository=gateway.request_repository,
            private_authorizer=gateway._private_authorizer,
            operational_controls=getattr(gateway, "_operational_controls", gateway),
            link_results=RecordingLinkResults(),
        )
        application = WebsiteGatewayApplicationFacade(
            gateway,
            config=config,
            command_application=gateway.command_application,
        )
        attachment_settings = config.interactive_apps.internal_website.attachments
        environment = _website_environment(config)
        runtime = InteractiveAppRuntimeContext(
            request_timeout_seconds=config.manager.request_timeout_seconds,
            voice=config.voice,
            authorization_presentation_mode=config.authorization.presentation.mode,
            voice_client=None,
            attachments=LocalInteractiveAppAttachmentStore(
                InboundAttachmentStoragePolicy(
                    cache_dir=resolve_inbound_attachment_cache_dir(config),
                    max_file_bytes=attachment_settings.max_file_bytes,
                    allowed_kinds=frozenset(attachment_settings.allowed_kinds),
                ),
                application,
            ),
            outgoing_attachments=gateway_staged_attachment_reader(config),
            website=environment,
        )
        super().__init__(
            config.interactive_apps.internal_website,
            application,
            bridge,
            runtime,
            logger=logger,
        )


def _website_environment(
    config: GatewayInstanceConfig,
) -> InternalWebsiteHostEnvironment:
    return InternalWebsiteHostEnvironment(
        instance_root_path=config.instance_root_path,
        workspace_path=config.workspace_path,
        config_path=config.config_path.resolve(),
        base_url=config.internal_website_base_url,
        public_origin=config.network.public_origin,
        broker_public_base_url=config.secure_tool_broker_public_base_url,
        assistant_display_name=config.assistant.display_name,
        appearance=config.ui.onboarding.appearance.model_dump(mode="json"),
        activity_collector_base_url=(
            resolve_activity_collector_runtime_base_url(config) or ""
        ),
        activity_collector_admin_token=config.activity_collector.resolve_admin_token(),
        activity_collector_request_timeout_seconds=(
            config.activity_collector.request_timeout_seconds
        ),
        agent_debug=dict(config.agent.debug or {}),
    )


class _FakeGateway:
    def __init__(self) -> None:
        # A private database per fake, removed with it: the store treats
        # ":memory:" as a file name in the working directory.
        self._state_dir = tempfile.TemporaryDirectory(prefix="ua-fake-gateway-")
        self.state_store = GatewayStateStore(str(Path(self._state_dir.name) / "state.db"))
        self.session_repository = self.state_store.session_repository
        self.request_repository = self.state_store.request_repository
        self._private_authorizer = OwnershipPrivateResourceAuthorizer()
        self.identity_service = self
        self.sent_user_messages: list[dict] = []
        self.replies_to_pending: list[dict] = []
        # The files sent with each answer, in the order of replies_to_pending.
        self.answer_attachments: list[list] = []
        self.context_debug_controls: list[dict] = []
        self.stop_requests: list[dict] = []
        self.objective_control_calls: list[dict] = []
        self.schedule_control_calls: list[dict] = []
        self.mcp_control_calls: list[dict] = []
        self.memory_calls: list[tuple[str, dict]] = []
        # The id of the question waiting in "pending_session", if any.
        self.waiting_question: str | None = None
        self.event_sink = None

    async def emit_delivery_event(self, event) -> bool:
        if not callable(self.event_sink):
            return False
        result = self.event_sink(event)
        if inspect.isawaitable(result):
            await result
        return True

    @staticmethod
    def is_task_progress_status_request(text, attachments=None) -> bool:
        return str(text or "").strip() == "?" and not attachments

    def start_new_session(
        self,
        *,
        channel_name=None,
        user_id=None,
        chat_id=None,
        thread_id=None,
        canonical_user_id=None,
    ):
        return SimpleNamespace(
            session_key=f"{channel_name}:{chat_id}:{user_id}:new",
            conversation_id="conv_new",
            parallel_thread=True,
        )

    async def waiting_question_id_for_session(self, session_key: str):
        return self.waiting_question if session_key == "pending_session" else None

    async def reply_to_pending_query(
        self,
        *,
        session_key: str,
        task_query_id: str,
        response_text: str,
        replied_message=None,
        knowledge_view=None,
        referenced_conversations=None,
        attachments=None,
        commit_terminal_response=None,
    ):
        del commit_terminal_response
        self.answer_attachments.append(list(attachments or []))
        self.replies_to_pending.append(
            {
                "session_key": session_key,
                "task_query_id": task_query_id,
                "response_text": response_text,
                "knowledge_view": knowledge_view,
                "referenced_conversations": referenced_conversations,
            }
        )
        return GatewayApplicationResponse(
            text=f"Pending reply: {response_text}",
            conversation_id="conv_pending",
            correlation_id="corr_pending",
            task_id="task_pending",
            knowledge_view_sent=knowledge_view is not None,
            referenced_conversations_sent=bool(referenced_conversations),
        )

    async def send_user_message(self, text: str, **kwargs):
        self.sent_user_messages.append({"text": text, **kwargs})
        return SimpleNamespace(
            text=f"Reply: {text}",
            conversation_id=kwargs.get("conversation_id") or "conv_reply",
            correlation_id="corr_reply",
            task_id="task_reply",
            attachments=(),
            knowledge_view_sent=kwargs.get("knowledge_view") is not None,
            referenced_conversations_sent=bool(kwargs.get("referenced_conversations")),
        )

    async def send_context_debug_dump_control(
        self, *, enabled: bool, mode: str, **kwargs
    ):
        self.context_debug_controls.append({"enabled": enabled, "mode": mode, **kwargs})
        return SimpleNamespace(
            text=f"Context debug dump is {str(enabled).lower()} (mode {mode}).",
            live_applied=True,
            conversation_id=kwargs.get("conversation_id") or "conv_debug",
            correlation_id="corr_debug",
            task_id=None,
            message_type="system_status",
            attachments=(),
        )

    async def send_stop_request(self, **kwargs):
        self.stop_requests.append(kwargs)
        return SimpleNamespace(text="Stopped active task.")

    async def stop(self, request):
        route = request.route
        return await self.send_stop_request(
            session_key=request.session_key,
            channel_name=route.channel_name,
            user_id=route.user_id,
            chat_id=route.chat_id,
            thread_id=route.thread_id,
            canonical_user_id=route.canonical_user_id,
        )

    @staticmethod
    def canonical_user_id_for_context(**_context):
        return None

    @staticmethod
    def gateway_users_enabled() -> bool:
        return False

    @staticmethod
    def requester_timezone_for_context(**_context) -> str:
        return "UTC"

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

    @staticmethod
    def resolve_session(*, session_key=None, **_context):
        return SimpleNamespace(
            session_key=session_key or "website:web-chat:resolved",
            conversation_id="conv_resolved",
        )

    def resolve_web_user_token(self, raw_token: str):
        return None

    def resolve_web_token(self, raw_token: str):
        return self.resolve_web_user_token(raw_token)

    def resolve_web_token_with_id(self, raw_token: str):
        resolved = self.resolve_web_token(raw_token)
        if resolved is None:
            return None
        return resolved, f"fake_tok_{raw_token}"

    def is_web_user_token_active(self, canonical_user_id: str, token_id: str) -> bool:
        return bool(token_id) and self.is_web_chat_user_active(canonical_user_id)

    def get_web_chat_appearance(self, canonical_user_id: str):
        record = self.state_store.identity_repository.get_gateway_user_appearance(
            canonical_user_id
        )
        return record.appearance if record is not None else None

    def save_web_chat_appearance(self, *, canonical_user_id: str, appearance: dict):
        record = self.state_store.identity_repository.upsert_gateway_user_appearance(
            canonical_user_id=canonical_user_id,
            appearance=appearance,
        )
        return record.appearance

    def reset_web_chat_appearance(self, canonical_user_id: str) -> bool:
        return self.state_store.identity_repository.delete_gateway_user_appearance(
            canonical_user_id
        )

    @staticmethod
    def consume_web_invite(_raw_token: str):
        return None

    @staticmethod
    def is_web_chat_user_active(_canonical_user_id: str) -> bool:
        return True

    def list_web_chat_team_members(self, *, presence_only=False):
        return [
            {
                "agent_id": "agent_architect",
                "name": "Nova",
                "named_agent_type": "TeamArchitect",
                "is_team_lead": True,
                "status": {
                    "key": "available",
                    "label": "Available",
                    "tone": "success",
                },
                "available_skills": ["prototype", "runtime-operations"],
                "last_seen_at": "2026-08-11T12:00:00+00:00",
            }
        ]

    async def list_web_chat_memories(self, **request):
        self.memory_calls.append(("list", request))
        scope = request["scope"]
        return {
            "scope": scope,
            "memories": [
                {
                    "scope": scope,
                    "memory_id": 7,
                    "fact_text": "Prefer concise release notes.",
                    "tags": ["writing", "release"],
                    "valid_from_utc": "2026-08-01T12:00:00Z",
                    "invalid_after_utc": None,
                    "created_at_utc": "2026-08-01T12:00:00Z",
                    "updated_at_utc": "2026-08-24T12:00:00Z",
                    "record_digest": "a" * 64,
                    "available_actions": (
                        ["edit", "delete"] if scope == "personal" else []
                    ),
                }
            ],
            "offset": request["offset"],
            "limit": request["limit"],
            "total": 1,
            "has_more": False,
        }

    async def mutate_web_chat_memory(self, **request):
        self.memory_calls.append(("mutate", request))
        return {
            "scope": request["scope"],
            "memory_id": request["memory_id"],
            "action": request["action"],
            "memory": (
                {
                    "scope": request["scope"],
                    "memory_id": request["memory_id"],
                    "fact_text": request["fact_text"],
                    "tags": request["tags"],
                    "valid_from_utc": "2026-08-01T12:00:00Z",
                    "invalid_after_utc": request["invalid_after_utc"],
                    "created_at_utc": "2026-08-01T12:00:00Z",
                    "updated_at_utc": "2026-08-25T12:00:00Z",
                    "record_digest": "b" * 64,
                    "available_actions": ["edit", "delete"],
                }
                if request["action"] == "edit"
                else None
            ),
            "event_id": "memory-event-1",
            "deleted": request["action"] == "delete",
        }

    def list_web_chat_mcp_connections(self, **_context):
        return []

    def list_web_chat_hosted_mcp_servers(self, **_context):
        return []

    async def list_web_chat_objectives(self, **context):
        self.objective_control_calls.append(context)
        return []

    async def list_web_chat_schedules(self, **_context):
        return []

    async def control_web_chat_objective(self, **request):
        self.objective_control_calls.append(request)
        return {
            "objective_id": request["objective_id"],
            "action": request["action"],
            "status": "paused",
            "success": True,
            "message": "objective_paused",
            "cancellation_receipts": [],
        }

    async def control_web_chat_schedule(self, **request):
        self.schedule_control_calls.append(request)
        return {
            "schedule_id": request["schedule_id"],
            "action": request["action"],
            "success": True,
        }

    async def control_web_chat_mcp_lifecycle(self, **request):
        self.mcp_control_calls.append(request)
        return {
            "resource_kind": request["resource_kind"],
            "resource_id": request["resource_id"],
            "action": request["action"],
            "status": "disabled",
            "request_digest": request["expected_digest"],
            "result_digest": "f" * 64,
            "recoverable": True,
        }


class _StatefulFakeGateway(_FakeGateway):
    def __init__(self, state_store: GatewayStateStore) -> None:
        super().__init__()
        self.state_store = state_store
        self.session_repository = state_store.session_repository
        self.request_repository = state_store.request_repository
        self.delivery_repository = state_store.delivery_repository
        self._private_authorizer = OwnershipPrivateResourceAuthorizer()

    def can_access_private_resource(self, **kwargs):
        return self._private_authorizer.can_access(**kwargs)

    def resolve_session(
        self,
        *,
        session_key=None,
        channel_name=None,
        user_id=None,
        chat_id=None,
        thread_id=None,
        canonical_user_id=None,
    ):
        existing = self.state_store.resolve_session_reference(session_key or "")
        if existing is not None:
            return existing
        return self.state_store.create_session(
            session_key=session_key,
            conversation_id="conv_created",
            manager_agent_id="manager_1",
            channel_name=channel_name,
            user_id=user_id,
            chat_id=chat_id,
            thread_id=thread_id,
            owner_canonical_user_id=canonical_user_id,
        )


class _UserTokenFakeGateway(_FakeGateway):
    def resolve_web_user_token(self, raw_token: str):
        if raw_token != "ua_user_token":
            return None
        return SimpleNamespace(
            user=SimpleNamespace(
                canonical_user_id="user_alpha",
                display_name="Alice",
            )
        )


class _UserTokenStatefulFakeGateway(_StatefulFakeGateway):
    def resolve_web_user_token(self, raw_token: str):
        if raw_token != "ua_user_token":
            return None
        return SimpleNamespace(
            user=SimpleNamespace(
                canonical_user_id="user_alpha",
                display_name="Alice",
            )
        )


class _MCPFakeGateway(_UserTokenStatefulFakeGateway):
    """Records the MCP decisions the website forwards (the real controls are in test_mcp_connections)."""

    def __init__(self, state_store: GatewayStateStore) -> None:
        super().__init__(state_store)
        self.permission_calls: list[tuple[str, dict]] = []

    def decide_web_chat_mcp_connection(self, **kwargs):
        self.permission_calls.append(("decide_mcp_connection", kwargs))
        return {
            "status": "active",
            "connection_id": kwargs["connection_id"],
            "request_digest": kwargs["expected_record_digest"],
            "record_digest": "c" * 64,
            "response_digest": "d" * 64,
            "decision": kwargs["decision"],
        }


def _config(tmp_path: Path) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="websitetest",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="America/Phoenix",
    )
    config.network.public_origin = "http://127.0.0.1"
    config.interactive_apps.internal_website.enabled = True
    config.interactive_apps.internal_website.bind_host = "127.0.0.1"
    config.interactive_apps.internal_website.bind_port = 18500
    config.interactive_apps.internal_website.public_port = 18500
    docs_root = config.instance_root_path / "user_docs" / "site"
    docs_root.mkdir(parents=True, exist_ok=True)
    (docs_root / "index.html").write_text(
        "<!doctype html><title>Universal Agents Docs</title>", encoding="utf-8"
    )
    config.interactive_apps.internal_website.docs_root = str(docs_root)
    return config


def _last_transcript_content(payload: dict) -> str:
    return str(payload["messages"][-1]["content"])


def _transient_content(payload: dict) -> str:
    return str(payload["transient"]["content"])


def _assert_sensitive_transient_timeline_item(payload: dict) -> None:
    transient = payload["transient"]
    anchor = payload["messages"][-1]
    assert transient["kind"] == "sensitive_command_result"
    assert transient["item_id"] == (f"sensitive_command_result:{anchor['message_id']}")
    assert transient["session_sequence"] == anchor["session_sequence"]
    assert transient["created_at_utc"] == anchor["created_at_utc"]


_CONFIG_USER = object()


def _write_site(
    config: GatewayInstanceConfig,
    site_id: str = "demo",
    *,
    owner: object = _CONFIG_USER,
    title: str = "Demo",
) -> Path:
    """Publish a page the way publish_single_page_site does: file in the owner's folder, then record."""

    store = resolve_internal_website_published_sites(_website_environment(config))
    person = config.user.canonical_user_id if owner is _CONFIG_USER else owner
    parts = site_folder_parts(person, site_id)
    digests = store.write_files(
        parts, {SITE_INDEX_FILENAME: f"<!doctype html><title>{title}</title>".encode()}
    )
    now = datetime.now(timezone.utc).isoformat()
    store.save(
        PublishedSiteRecordV1(
            site_id=site_id,
            folder="/".join(parts),
            owner_person_id=person,
            title=title,
            site_kind="article",
            created_at=now,
            updated_at=now,
            files=digests,
        )
    )
    return store.workspaces_dir.joinpath(*parts)


def _enable_web_chat(config: GatewayInstanceConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = (
        "WEB_CHAT_AUTH_TOKEN"
    )
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")


def _create_web_session(
    store: GatewayStateStore,
    session_key: str,
    conversation_id: str,
    owner: str,
    *,
    channel_name: str = "website",
    user_id: str | None = None,
    chat_id: str = "web-chat",
) -> None:
    store.create_session(
        session_key=session_key,
        conversation_id=conversation_id,
        manager_agent_id="manager_1",
        channel_name=channel_name,
        user_id=user_id if user_id is not None else owner,
        chat_id=chat_id,
        owner_canonical_user_id=owner,
    )


def _csrf_headers(
    client: TestClient,
    auth_payload: dict,
    cookie_headers: dict[str, str] | None = None,
) -> dict[str, str]:
    headers = {
        "Origin": str(client.make_url("/")).rstrip("/"),
        "Sec-Fetch-Site": "same-origin",
        "X-UA-Permission-CSRF": auth_payload["permission_csrf_token"],
    }
    if cookie_headers:
        return {**cookie_headers, **headers}
    return headers


async def _sign_in_full(
    client: TestClient, token: str = "uaweb_test_token"
) -> tuple[object, dict, dict[str, str], dict[str, str]]:
    response = await client.post("/api/web-chat/auth", json={"token": token})
    assert response.status == 200
    payload = await response.json()
    cookie_headers = {
        "Cookie": f"ua_web_chat_session={response.cookies['ua_web_chat_session'].value}"
    }
    return response, payload, cookie_headers, _csrf_headers(client, payload, cookie_headers)


async def _signed_in(client: TestClient, token: str = "uaweb_test_token") -> dict[str, str]:
    """Cookie header of a Web Chat session (the bootstrap token signs in as config.user)."""

    response = await client.post("/api/web-chat/auth", json={"token": token})
    assert response.status == 200
    return {"Cookie": f"ua_web_chat_session={response.cookies['ua_web_chat_session'].value}"}


@pytest.mark.asyncio
async def test_web_chat_transcript_and_reply_survive_restart_and_second_browser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _create_web_session(store, "website:web-chat:durable", "conv_durable", config.user.canonical_user_id)
    gateway = _StatefulFakeGateway(store)
    first_app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(first_app.build_app())) as first_browser:
        headers = await _signed_in(first_browser)
        request_payload = {
            "message": "Persist this on device A",
            "session_key": "website:web-chat:durable",
            "conversation_id": "conv_durable",
            "client_request_id": "device_a_request_1",
        }
        sent_response = await first_browser.post("/api/web-chat/chat", headers=headers, json=request_payload)
        sent_payload = await sent_response.json()
        retry_response = await first_browser.post("/api/web-chat/chat", headers=headers, json=request_payload)
        retry_payload = await retry_response.json()

    restarted_store = GatewayStateStore(str(tmp_path / "gateway.db"))
    restarted_gateway = _StatefulFakeGateway(restarted_store)
    replacement_app = InternalWebsiteInteractiveApp(
        config, gateway=restarted_gateway, bridge=SimpleNamespace()
    )
    async with TestClient(TestServer(replacement_app.build_app())) as second_browser:
        headers = await _signed_in(second_browser)
        sessions_response = await second_browser.get("/api/web-chat/sessions", headers=headers)
        sessions_payload = await sessions_response.json()
        history_response = await second_browser.get(
            "/api/web-chat/sessions/website:web-chat:durable/messages?limit=50", headers=headers
        )
        history_payload = await history_response.json()
        events_response = await second_browser.get("/api/web-chat/events", headers=headers)
        events_payload = await events_response.json()
        continued_response = await second_browser.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": "Continue the saved discussion",
                "session_key": sessions_payload["sessions"][0]["session_key"],
                "conversation_id": sessions_payload["sessions"][0]["conversation_id"],
                "client_request_id": "device_b_request_1",
            },
        )
        continued_payload = await continued_response.json()

    assert sent_response.status == 200
    assert retry_response.status == 200
    assert sessions_response.status == 200
    assert history_response.status == 200
    assert events_response.status == 200
    assert [message["content"] for message in sent_payload["messages"]] == [
        "Persist this on device A",
        "Reply: Persist this on device A",
    ]
    assert sent_payload["messages"][0]["client_request_id"] == "device_a_request_1"
    assert sent_payload["messages"][1]["client_request_id"] is None
    assert [message["message_id"] for message in history_payload["messages"]] == [
        message["message_id"] for message in sent_payload["messages"]
    ]
    assert history_payload["messages"][0]["client_request_id"] == ("device_a_request_1")
    assert events_payload["messages"][0]["client_request_id"] == ("device_a_request_1")
    assert [message["message_id"] for message in retry_payload["messages"]] == [
        message["message_id"] for message in sent_payload["messages"]
    ]
    assert len(gateway.sent_user_messages) == 1
    assert continued_response.status == 200
    assert continued_payload["session_key"] == "website:web-chat:durable"
    assert continued_payload["conversation_id"] == "conv_durable"
    assert len(restarted_gateway.sent_user_messages) == 1
    assert restarted_gateway.sent_user_messages[0]["session_key"] == "website:web-chat:durable"
    assert restarted_gateway.sent_user_messages[0]["conversation_id"] == "conv_durable"
    assert len(sessions_payload["sessions"]) == 1
    assert sessions_payload["event_cursor"]
    assert history_payload["event_cursor"]
    assert not sessions_payload["event_cursor"].isdigit()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message_type", "action_kind", "action_label", "safe_transcript"),
    [
        (
            "secure_credential_collection",
            "secure_credential_collection",
            "Open secure credential form",
            "Secure credential entry is ready in the trusted credential workflow.",
        ),
        (
            "tool_setup",
            "tool_setup",
            "Sign in to GitHub",
            "A setup page is ready in the trusted credential workflow.",
        ),
    ],
)
async def test_web_chat_secure_form_url_is_only_in_initial_no_store_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    message_type: str,
    action_kind: str,
    action_label: str,
    safe_transcript: str,
) -> None:
    caplog.set_level("INFO")
    form_url = "https://broker.example.test/credential-form/bearer-session-secret"
    expires_at = "2026-08-29T04:06:47+00:00"

    class CredentialGateway(_StatefulFakeGateway):
        async def send_user_message(self, text: str, **kwargs):
            self.sent_user_messages.append({"text": text, **kwargs})
            return GatewayApplicationResponse(
                text=f"Open the secure broker form: {form_url}",
                conversation_id=kwargs.get("conversation_id") or "conv_secure_form",
                correlation_id="corr_secure_form",
                task_id="task_secure_form",
                message_type=message_type,
                transcript_text=safe_transcript,
                transient_action=GatewayTransientAction(
                    kind=action_kind,
                    label=action_label,
                    description="Use the secure form below to continue.",
                    url=form_url,
                    expires_at_utc=expires_at,
                ),
            )

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _create_web_session(store, "website:web-chat:secure-form", "conv_secure_form", config.user.canonical_user_id)
    gateway = CredentialGateway(store)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    request_payload = {
        "message": "Store this credential",
        "session_key": "website:web-chat:secure-form",
        "conversation_id": "conv_secure_form",
        "client_request_id": "secure_form_request_1",
    }

    async with TestClient(TestServer(app.build_app())) as client:
        headers = await _signed_in(client)
        initial_response = await client.post("/api/web-chat/chat", headers=headers, json=request_payload)
        initial_payload = await initial_response.json()
        retry_response = await client.post("/api/web-chat/chat", headers=headers, json=request_payload)
        retry_payload = await retry_response.json()
        history_response = await client.get(
            "/api/web-chat/sessions/website:web-chat:secure-form/messages?limit=50",
            headers=headers,
        )
        history_payload = await history_response.json()
        events_response = await client.get("/api/web-chat/events", headers=headers)
        events_payload = await events_response.json()

    assert initial_response.status == 200
    assert initial_response.headers["Cache-Control"] == "no-store"
    ready_message = initial_payload["messages"][-1]
    assert initial_payload["transient"] == {
        "kind": action_kind,
        "item_id": f"{action_kind}:corr_secure_form",
        "correlation_id": "corr_secure_form",
        "session_sequence": ready_message["session_sequence"],
        "created_at_utc": ready_message["created_at_utc"],
        "content": "Use the secure form below to continue.",
        "action": {
            "label": action_label,
            "url": form_url,
            "expires_at_utc": expires_at,
        },
    }
    assert ready_message["content"] == safe_transcript
    assert "transient" not in retry_payload
    assert len(gateway.sent_user_messages) == 1
    assert form_url not in json.dumps(initial_payload["messages"], sort_keys=True)
    assert form_url not in initial_payload["transient"]["content"]
    assert form_url not in json.dumps(history_payload, sort_keys=True)
    assert form_url not in json.dumps(events_payload, sort_keys=True)
    assert form_url.encode() not in (tmp_path / "gateway.db").read_bytes()
    assert "event=web_chat_transient_action_included" in caplog.text
    assert form_url not in caplog.text


@pytest.mark.asyncio
async def test_website_app_user_bound_durable_events_filter_by_owner(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _UserTokenStatefulFakeGateway(store)
    _create_web_session(store, "website:web-chat:owned", "conv_owned", "user_alpha")
    _create_web_session(store, "website:web-chat:other", "conv_other", "user_beta")
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    for text, session_key, user_id, conv_id, sched_id, corr_id in (
        ("Owned scheduled reply", "website:web-chat:owned", "user_alpha", "conv_owned", "sched_owned", "corr_owned"),
        (
            "Other user's scheduled reply",
            "website:web-chat:other",
            "user_beta",
            "conv_other",
            "sched_other",
            "corr_other",
        ),
    ):
        await app.application.operations.emit_delivery_event(
            GatewayDeliveryEvent(
                text=text,
                session_key=session_key,
                channel_name="website",
                user_id=user_id,
                chat_id="web-chat",
                thread_id=None,
                conversation_id=conv_id,
                scheduled_job_id=sched_id,
                correlation_id=corr_id,
                original_message_id=None,
            )
        )

    async with TestClient(TestServer(app.build_app())) as client:
        events_response = await client.get(
            "/api/web-chat/events", headers=await _signed_in(client, "ua_user_token")
        )
        payload = await events_response.json()

    assert events_response.status == 200
    assert [event["content"] for event in payload["messages"]] == [
        "Owned scheduled reply"
    ]
    assert payload["next_cursor"]
    assert not payload["next_cursor"].isdigit()
    # Every live page carries the team's status for the activity mesh,
    # Settings → Team and the Tasks view (one read for all three).
    [member] = payload["team_activity"]["members"]
    assert (member["agent_id"], member["status"]["key"]) == ("agent_architect", "available")


@pytest.mark.asyncio
async def test_workspace_browser_shows_members_their_own_folder_and_renders_safe_formats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every signed-in team member may browse: members see only their own folder,
    administrators also the shared area. Roles come from the team, not the browser."""

    from ua_kernel.instance_layout import person_folder_name

    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
    workspace = config.workspace_path
    workspace.mkdir(parents=True, exist_ok=True)
    # The bootstrap token signs in as config.user, an owner here; ua_user_token as user_alpha, a member.
    admin_id = config.user.canonical_user_id
    member_folder = workspace / "users" / person_folder_name("user_alpha")
    member_folder.mkdir(parents=True)
    (member_folder / "notes.md").write_text("# Alice's notes\n", encoding="utf-8")
    (workspace / "users" / person_folder_name(admin_id)).mkdir(parents=True)
    team_folder = workspace / "team"
    team_folder.mkdir(parents=True)
    (team_folder / "guide.md").write_text("# Team Guide\n", encoding="utf-8")
    (team_folder / "report.html").write_text("<h1>Team Report</h1>", encoding="utf-8")
    (workspace / "README.md").write_text("# Rendered Markdown\n", encoding="utf-8")
    json_content = '{"name":"<script>alert(1)</script>","enabled":true}\n'
    (workspace / "settings.json").write_text(json_content, encoding="utf-8")
    html_content = (
        "<!doctype html><style>h1{color:green}</style>"
        "<h1>Rendered HTML</h1><script>window.parent.document.body.remove()</script>"
    )
    (workspace / "page.html").write_text(html_content, encoding="utf-8")
    (workspace / "archive.bin").write_bytes(b"\x00\x01")
    (workspace / "debug.env").write_text("TOKEN=secret\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (workspace / "outside-link.txt").symlink_to(outside)
    (workspace / "outside-hard-link.txt").hardlink_to(outside)
    gateway = _UserTokenFakeGateway()
    team_roles = {admin_id: ("owner",), "user_alpha": ("member",)}
    gateway.access_inbox = SimpleNamespace(
        person=lambda person_id: (
            SimpleNamespace(roles=team_roles[person_id]) if person_id in team_roles else None
        )
    )
    app = InternalWebsiteInteractiveApp(
        config,
        gateway=gateway,
        bridge=SimpleNamespace(),
    )

    async with TestClient(TestServer(app.build_app())) as client:
        unauthorized = await client.get("/api/web-chat/workspace")
        bootstrap_headers = await _signed_in(client)
        listing = await client.get("/api/web-chat/workspace", headers=bootstrap_headers)
        listing_payload = await listing.json()
        markdown = await client.get("/api/web-chat/workspace/file?path=README.md", headers=bootstrap_headers)
        markdown_payload = await markdown.json()
        json_preview = await client.get("/api/web-chat/workspace/file?path=settings.json", headers=bootstrap_headers)
        json_payload = await json_preview.json()
        html_metadata = await client.get("/api/web-chat/workspace/file?path=page.html", headers=bootstrap_headers)
        html_metadata_payload = await html_metadata.json()
        html_response = await client.get("/api/web-chat/workspace/content?path=page.html", headers=bootstrap_headers)
        html_response_text = await html_response.text()
        traversal = await client.get("/api/web-chat/workspace/file?path=..%2Foutside.txt", headers=bootstrap_headers)
        secret = await client.get("/api/web-chat/workspace/file?path=debug.env", headers=bootstrap_headers)
        symlink = await client.get("/api/web-chat/workspace/file?path=outside-link.txt", headers=bootstrap_headers)
        hard_link = await client.get(
            "/api/web-chat/workspace/file?path=outside-hard-link.txt", headers=bootstrap_headers
        )
        unsupported_content = await client.get(
            "/api/web-chat/workspace/content?path=archive.bin", headers=bootstrap_headers
        )
        admin_users = await client.get("/api/web-chat/workspace?path=users", headers=bootstrap_headers)
        admin_users_payload = await admin_users.json()
        admin_other_folder = await client.get(
            f"/api/web-chat/workspace?path=users%2F{person_folder_name('user_alpha')}",
            headers=bootstrap_headers,
        )
        member_headers = await _signed_in(client, "ua_user_token")
        member_root = await client.get("/api/web-chat/workspace", headers=member_headers)
        member_root_payload = await member_root.json()
        member_users = await client.get("/api/web-chat/workspace?path=users", headers=member_headers)
        member_users_payload = await member_users.json()
        member_own_file = await client.get(
            f"/api/web-chat/workspace/file?path=users%2F{person_folder_name('user_alpha')}%2Fnotes.md",
            headers=member_headers,
        )
        member_own_file_payload = await member_own_file.json()
        member_team_dir = await client.get("/api/web-chat/workspace?path=team", headers=member_headers)
        member_team_dir_payload = await member_team_dir.json()
        member_team_file = await client.get("/api/web-chat/workspace/file?path=team%2Fguide.md", headers=member_headers)
        member_team_file_payload = await member_team_file.json()
        member_team_html = await client.get(
            "/api/web-chat/workspace/content?path=team%2Freport.html", headers=member_headers
        )
        member_team_html_text = await member_team_html.text()
        member_shared_file = await client.get("/api/web-chat/workspace/file?path=README.md", headers=member_headers)
        member_other_folder = await client.get(
            f"/api/web-chat/workspace?path=users%2F{person_folder_name(admin_id)}",
            headers=member_headers,
        )
        team_roles.pop("user_alpha")
        former_member = await client.get("/api/web-chat/workspace", headers=member_headers)

    assert unauthorized.status == 401
    assert listing.status == 200
    assert {entry["name"] for entry in listing_payload["entries"]} == {
        "README.md",
        "archive.bin",
        "page.html",
        "settings.json",
        "team",
        "users",
    }
    # Administrators see only their own folder under users/; other people's stay private.
    assert [entry["name"] for entry in admin_users_payload["entries"]] == [
        person_folder_name(admin_id)
    ]
    assert admin_other_folder.status == 403
    # Members see users/ and team/ at the top, and only their own folder inside users/.
    assert member_root.status == 200
    assert {entry["name"] for entry in member_root_payload["entries"]} == {"team", "users"}
    assert [entry["name"] for entry in member_users_payload["entries"]] == [
        person_folder_name("user_alpha")
    ]
    assert member_own_file.status == 200
    assert member_own_file_payload["content"] == "# Alice's notes\n"
    assert member_team_dir.status == 200
    assert {entry["name"] for entry in member_team_dir_payload["entries"]} == {
        "guide.md",
        "report.html",
    }
    assert member_team_file.status == 200
    assert member_team_file_payload["content"] == "# Team Guide\n"
    assert member_team_html.status == 200
    assert member_team_html_text == "<h1>Team Report</h1>"
    assert "sandbox" in member_team_html.headers["Content-Security-Policy"]
    assert member_shared_file.status == 403
    assert member_other_folder.status == 403
    assert former_member.status == 403
    assert markdown.status == 200
    assert markdown_payload["preview_kind"] == "markdown"
    assert markdown_payload["content"] == "# Rendered Markdown\n"
    assert json_preview.status == 200
    assert json_payload["preview_kind"] == "text"
    assert json_payload["content"] == json_content
    assert json_payload["syntax_language"] == "JSON"
    assert json_payload["formatted_content"].startswith('{\n  "name":')
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in json_payload["highlighted_html"]
    assert "<script>" not in json_payload["highlighted_html"]
    assert html_metadata.status == 200
    assert html_metadata_payload["preview_kind"] == "html"
    assert "content" not in html_metadata_payload
    assert html_response.status == 200
    assert html_response.content_type == "text/html"
    assert html_response_text == html_content
    assert "sandbox" in html_response.headers["Content-Security-Policy"]
    assert "script-src 'none'" in html_response.headers["Content-Security-Policy"]
    assert html_response.headers["X-Frame-Options"] == "SAMEORIGIN"
    assert traversal.status == 403
    assert secret.status == 403
    assert symlink.status == 403
    assert hard_link.status == 403
    assert unsupported_content.status == 415


@pytest.mark.asyncio
async def test_web_chat_team_api_requires_auth_and_returns_redacted_presence(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _UserTokenStatefulFakeGateway(store)
    _create_web_session(store, "website:web-chat:team", "conv_team", "user_alpha")
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        unauthorized = await client.get("/api/web-chat/team")
        response = await client.get(
            "/api/web-chat/team?session_key=website%3Aweb-chat%3Ateam",
            headers=await _signed_in(client, "ua_user_token"),
        )
        payload = await response.json()

    assert unauthorized.status == 401
    assert response.status == 200
    assert payload == {
        "status": "ok",
        "authorization_presentation_mode": "friendly",
        "members": [
            {
                "agent_id": "agent_architect",
                "name": "Nova",
                "named_agent_type": "TeamArchitect",
                "is_team_lead": True,
                "status": {
                    "key": "available",
                    "label": "Available",
                    "tone": "success",
                },
                "available_skills": ["prototype", "runtime-operations"],
                "last_seen_at": "2026-08-11T12:00:00+00:00",
            }
        ],
        "mcp_connections": [],
        "hosted_mcp_servers": [],
    }


@pytest.mark.asyncio
async def test_web_chat_memory_api_is_scoped_csrf_protected_and_digest_bound(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _UserTokenStatefulFakeGateway(store)
    session_key = "website:web-chat:memories"
    _create_web_session(store, session_key, "conv_memories", "user_alpha")
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        unauthorized = await client.get(
            f"/api/web-chat/memories?session_key={session_key}&scope=personal"
        )
        auth_response, auth_payload, _, _ = await _sign_in_full(client, "ua_user_token")
        list_response = await client.get(
            f"/api/web-chat/memories?session_key={session_key}&scope=personal&limit=999&offset=20"
        )
        list_payload = await list_response.json()
        edit_body = {
            "session_key": session_key,
            "record_digest": "a" * 64,
            "fact_text": "Prefer focused release notes.",
            "tags": ["writing", "release"],
            "invalid_after_utc": "2026-12-31T23:59:00Z",
        }
        missing_csrf = await client.patch("/api/web-chat/memories/personal/7", json=edit_body)
        headers = _csrf_headers(client, auth_payload)
        malformed_tags = await client.patch(
            "/api/web-chat/memories/personal/7",
            headers=headers,
            json={**edit_body, "tags": "writing"},
        )
        edit_response = await client.patch(
            "/api/web-chat/memories/personal/7", headers=headers, json=edit_body
        )
        edit_payload = await edit_response.json()

        async def reject_stale_edit(**_request):
            raise WebMemoryConflictError(
                "usermem #7 changed after it was loaded. Refresh and try again."
            )

        gateway.mutate_web_chat_memory = reject_stale_edit
        stale_response = await client.patch(
            "/api/web-chat/memories/personal/7", headers=headers, json=edit_body
        )

    assert unauthorized.status == 401
    assert auth_response.status == 200
    assert list_response.status == 200
    assert list_payload["scope"] == "personal"
    assert list_payload["limit"] == 20
    assert list_payload["offset"] == 20
    assert list_payload["memories"][0]["fact_text"] == ("Prefer concise release notes.")
    assert list_payload["memories"][0]["available_actions"] == ["edit", "delete"]
    assert list_payload["memories"][0]["record_digest"] == "a" * 64
    assert missing_csrf.status == 403
    assert malformed_tags.status == 400
    assert edit_response.status == 200
    assert edit_payload["memory"]["fact_text"] == "Prefer focused release notes."
    assert stale_response.status == 409
    assert gateway.memory_calls[0][0] == "list"
    assert gateway.memory_calls[0][1]["canonical_user_id"] == "user_alpha"
    assert gateway.memory_calls[1] == (
        "mutate",
        {
            "session_key": session_key,
            "channel_name": "website",
            "user_id": "user_alpha",
            "chat_id": "web-chat",
            "canonical_user_id": "user_alpha",
            "scope": "personal",
            "memory_id": 7,
            "action": "edit",
            "expected_record_digest": "a" * 64,
            "fact_text": "Prefer focused release notes.",
            "tags": ("writing", "release"),
            "invalid_after_utc": datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc),
            "sensitivity": None,
        },
    )


@pytest.mark.asyncio
async def test_web_chat_mcp_decision_is_csrf_protected_and_digest_bound(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _MCPFakeGateway(store)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    session_key = "website:web-chat:mcp-decision"

    async with TestClient(TestServer(app.build_app())) as client:
        _, _, cookie_headers, headers = await _sign_in_full(client, "ua_user_token")
        await client.post("/api/web-chat/session-context", headers=headers, json={"session_key": session_key})
        body = {
            "session_key": session_key,
            "decision": "approve",
            "expected_record_digest": "b" * 64,
        }
        denied = await client.post(
            "/api/web-chat/mcp-connections/mcp_conn_exact/decision",
            headers=cookie_headers,
            json=body,
        )
        response = await client.post(
            "/api/web-chat/mcp-connections/mcp_conn_exact/decision",
            headers=headers,
            json=body,
        )
        payload = await response.json()

    assert denied.status == 403
    assert response.status == 200
    assert payload["request_digest"] == "b" * 64
    assert payload["response_digest"] == "d" * 64
    assert gateway.permission_calls == [
        (
            "decide_mcp_connection",
            {
                "connection_id": "mcp_conn_exact",
                "expected_record_digest": "b" * 64,
                "decision": "approve",
                "reason": "",
                "session_key": session_key,
                "channel_name": "website",
                "user_id": "user_alpha",
                "chat_id": "web-chat",
                "canonical_user_id": "user_alpha",
            },
        )
    ]


class _HostedStartFailsGateway(_MCPFakeGateway):
    """The broker could not start the hosted server's sidecar (custom_agents.providers.mcp_hosting)."""

    reason = "The hosted MCP server echo cannot start: 127.0.0.1:41000 is already in use."

    async def control_web_chat_mcp_lifecycle(self, **request):
        self.mcp_control_calls.append(request)
        raise HostedMCPStartError(self.reason)


@pytest.mark.asyncio
async def test_web_chat_shows_why_a_hosted_server_did_not_start(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _HostedStartFailsGateway(store)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    session_key = "website:web-chat:hosted-start"

    async with TestClient(TestServer(app.build_app())) as client:
        _, _, _, headers = await _sign_in_full(client, "ua_user_token")
        await client.post("/api/web-chat/session-context", headers=headers, json={"session_key": session_key})
        response = await client.post(
            "/api/web-chat/mcp/hosted_server/mcp_host_echo/control",
            headers=headers,
            json={
                "session_key": session_key,
                "action": "start",
                "expected_digest": "e" * 64,
                "expected_lifecycle": "stopped",
            },
        )
        text = await response.text()

    assert (response.status, text) == (409, _HostedStartFailsGateway.reason)
    assert gateway.mcp_control_calls[-1]["action"] == "start"


@pytest.mark.asyncio
async def test_web_chat_shell_protects_permission_ui_from_framing_and_caching(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    app = InternalWebsiteInteractiveApp(
        config, gateway=_FakeGateway(), bridge=SimpleNamespace()
    )

    async with TestClient(TestServer(app.build_app())) as client:
        response = await client.get("/webchat")
        markup = await response.text()

    assert response.status == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]
    # The chat frames the broker's card views: its public origin, nothing broader (A8).
    assert f"frame-src 'self' {config.secure_tool_broker_public_base_url}" in response.headers["Content-Security-Policy"]
    assert 'id="chat-settings-overlay"' in markup
    assert '<h2 id="settings-dialog-title">Settings</h2>' in markup
    assert 'id="settings-inbox-tab"' in markup
    assert 'id="settings-inbox-count"' in markup
    assert 'id="settings-inbox-panel"' in markup
    assert 'id="settings-access-tab"' in markup
    assert 'id="settings-access-panel"' in markup
    assert 'id="settings-access-map"' in markup
    assert 'id="settings-memories-tab"' in markup
    assert 'id="settings-memories-panel"' in markup
    assert 'id="settings-appearance-tab"' in markup
    assert 'id="settings-appearance-panel"' in markup
    assert "Choose the active theme and tune its background." in markup
    assert "Reset to Defaults" in markup
    assert "Changes apply to this browser" not in markup
    assert 'id="memory-personal-tab"' in markup
    assert 'id="memory-team-tab"' in markup
    # Settings is an ES module imported by chat.js; the old Permissions tab
    # and its classic script are gone.
    assert "permission_controls.js" not in markup
    assert 'id="settings-permissions-tab"' not in markup
    assert 'id="settings-procedures"' in markup
    assert re.search(r'src="/chat\.js\?v=[0-9a-f]{16}"', markup)
    assert re.search(r'src="/appearance\.js\?v=[0-9a-f]{16}"', markup)
    assert re.search(r'src="/appearance_customizer\.js\?v=[0-9a-f]{16}"', markup)
    assert re.search(r'src="/metallic_mesh\.js\?v=[0-9a-f]{16}"', markup)
    assert re.search(r'src="/chat_delivery\.js\?v=[0-9a-f]{16}"', markup)


class _RetentionChanges:
    """Who may change file retention: the person check's answer, switchable by the test."""

    def __init__(self) -> None:
        self.allowed: set[str] = set()

    def may_change(self, person_id, kind) -> bool:
        return person_id in self.allowed


@pytest.mark.asyncio
async def test_file_retention_is_shown_to_members_and_saved_only_by_those_who_may_change_it(
    tmp_path: Path,
) -> None:
    from assistant_gateway.file_retention import GatewayFileRetention
    from assistant_gateway.storage_capacity import StorageCapacity, StorageLevels
    from assistant_gateway.storage_usage import StorageUsageNotices
    from assistant_gateway.upload_retention import UploadRetention

    config = _config(tmp_path)
    config.gateway.users.enabled = True
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    store.identity_repository.create_gateway_user(
        canonical_user_id="user_alpha", display_name="Alice", timezone="UTC"
    )
    gateway = _UserTokenStatefulFakeGateway(store)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    changes = _RetentionChanges()
    uploads = UploadRetention(records=store, uploads_dir=config.layout.uploads_dir, retention_days=90)
    usage = StorageUsageNotices(
        team_id="team", step_gb=5, people=list, measure=dict, store=lambda: None, send_notice_once=lambda notice: True
    )
    capacity = StorageCapacity(
        disks=list, databases=list, levels=StorageLevels(tmp_path / "levels.json"),
        nearing_limit_percent=80, nearly_full_percent=95, message_storage_kind="file",
    )
    gateway.file_retention = GatewayFileRetention(
        config_path=config.config_path, person_changes=changes, uploads=uploads,
        storage_usage=usage, storage_capacity=capacity,
    )
    saved_settings = config.layout.instance_config_path
    wanted_values = {
        "upload_days": 30,
        "scratch_days": 7,
        "output_days": 60,
        "quiet_scheduled_runs_days": 21,
        "audit_history_days": 120,
        "activity_events_days": 30,
        "schedule_receipts_days": 0,
        "execution_records_days": 90,
        "person_step_gb": 10,
        "team_step_gb": 15,
        "nearing_limit_percent": 75,
        "nearly_full_percent": 90,
    }

    async with TestClient(TestServer(app.build_app())) as client:
        _, _, read_headers, write_headers = await _sign_in_full(client, "ua_user_token")
        member_view = await (await client.get("/api/web-chat/file-retention", headers=read_headers)).json()
        before = saved_settings.read_bytes()
        refused = await client.put(
            "/api/web-chat/file-retention", headers=write_headers, json=wanted_values
        )
        refused_payload = await refused.json()
        after_refusal = saved_settings.read_bytes()

        changes.allowed.add("user_alpha")
        missing_csrf = await client.put(
            "/api/web-chat/file-retention", headers=read_headers, json=wanted_values
        )
        invalid = await client.put(
            "/api/web-chat/file-retention", headers=write_headers, json={**wanted_values, "upload_days": -1}
        )
        saved = await client.put(
            "/api/web-chat/file-retention", headers=write_headers, json=wanted_values
        )
        saved_payload = await saved.json()
        admin_view = await (await client.get("/api/web-chat/file-retention", headers=read_headers)).json()
        # A page from before the saved-output and row-retention settings sends only the original two numbers.
        without_outputs = await client.put(
            "/api/web-chat/file-retention", headers=write_headers, json={"upload_days": 30, "scratch_days": 7}
        )
        without_outputs_payload = await without_outputs.json()

    assert member_view == {
        "status": "ok",
        "upload_days": 90,
        "scratch_days": 21,
        "output_days": 90,
        "quiet_scheduled_runs_days": 14,
        "audit_history_days": 90,
        "activity_events_days": 45,
        "schedule_receipts_days": 14,
        "execution_records_days": 60,
        "max_days": 3650,
        "person_step_gb": 5,
        "team_step_gb": 5,
        "nearing_limit_percent": 80,
        "nearly_full_percent": 95,
        "max_step_gb": 10_000,
        "can_change": False,
    }
    assert refused.status == 403
    assert refused_payload["error"] == "Only team administrators can change how long files are kept."
    assert after_refusal == before
    assert missing_csrf.status == 403
    assert invalid.status == 400
    assert saved.status == 200
    assert (saved_payload["upload_days"], saved_payload["scratch_days"], saved_payload["output_days"]) == (30, 7, 60)
    assert (
        saved_payload["quiet_scheduled_runs_days"],
        saved_payload["audit_history_days"],
        saved_payload["activity_events_days"],
        saved_payload["schedule_receipts_days"],
        saved_payload["execution_records_days"],
    ) == (21, 120, 30, 0, 90)
    assert admin_view["can_change"] is True
    assert (admin_view["upload_days"], admin_view["scratch_days"], admin_view["output_days"]) == (30, 7, 60)
    reloaded = type(config).load_saved(config.config_path)
    assert reloaded.interactive_apps.internal_website.attachments.retention_days == 30
    assert reloaded.tool_policy.scratch_retention_days == 7
    assert reloaded.tool_policy.output_retention_days == 60
    assert reloaded.retention.quiet_scheduled_runs_days == 21
    assert reloaded.retention.audit_history_days == 120
    assert reloaded.retention.activity_events_days == 30
    assert reloaded.agent.schedule_workers.retention_days == 0
    assert reloaded.retention.execution_records_days == 90
    assert without_outputs.status == 200 and without_outputs_payload["output_days"] == 60
    assert without_outputs_payload["audit_history_days"] == 120
    assert without_outputs_payload["schedule_receipts_days"] == 0
    assert uploads.retention_days == 30
    assert (saved_payload["person_step_gb"], saved_payload["team_step_gb"], saved_payload["nearly_full_percent"]) == (
        10, 15, 90
    )
    assert without_outputs_payload["team_step_gb"] == 15
    assert (
        reloaded.gateway.storage_warnings.person_step_gb,
        reloaded.gateway.storage_warnings.team_step_gb,
        reloaded.gateway.storage_warnings.nearing_limit_percent,
    ) == (10, 15, 75)
    assert usage.step_gb == 10 and usage.team_step_gb == 15 and capacity.nearing_limit_percent == 75


@pytest.mark.asyncio
async def test_generated_site_chat_runs_only_for_the_signed_in_page_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A page link opens the page for anyone, but its chat acts only as its owner.

    Before, the page embedded its owner's session key and needed no sign-in,
    so anyone with the link could talk to the agents in the owner's thread.
    """

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    _write_site(config, site_id="owner-guide")
    _write_site(config, site_id="maintenance-page", owner=None)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _create_web_session(
        store, "session_owner", "conv_owner", config.user.canonical_user_id,
        channel_name="telegram", user_id="user_1", chat_id="chat_1",
    )
    _create_web_session(
        store, "session_other_person", "conv_other", "user_alpha",
        channel_name="telegram", user_id="user_2", chat_id="chat_2",
    )
    gateway = _UserTokenStatefulFakeGateway(store)
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )
    message = {
        "message": "Show me my calendar.",
        "client_id": "browser_1",
        "session_key": "session_owner",
        "conversation_id": "conv_owner",
    }

    async with TestClient(TestServer(app.build_app())) as client:
        anonymous = await client.post("/api/sites/owner-guide/chat", json=message)
        anonymous_payload = await anonymous.json()
        other_person = await client.post(
            "/api/sites/owner-guide/chat",
            headers=await _signed_in(client, "ua_user_token"),
            json=message,
        )
        other_person_payload = await other_person.json()
        owner_headers = await _signed_in(client)
        maintenance_page = await client.post(
            "/api/sites/maintenance-page/chat", headers=owner_headers, json=message
        )
        foreign_thread = await client.post(
            "/api/sites/owner-guide/chat",
            headers=owner_headers,
            json={**message, "session_key": "session_other_person", "conversation_id": None},
        )
        foreign_conversation = await client.post(
            "/api/sites/owner-guide/chat",
            headers=owner_headers,
            json={**message, "session_key": "", "conversation_id": "conv_other"},
        )
        owner = await client.post(
            "/api/sites/owner-guide/chat", headers=owner_headers, json=message
        )

    assert anonymous.status == 401
    assert anonymous_payload["status"] == "sign_in_required"
    assert anonymous_payload["sign_in_url"] == "/webchat"
    assert other_person.status == 403
    assert other_person_payload["status"] == "not_page_owner"
    assert maintenance_page.status == 403
    assert foreign_thread.status == 404
    assert foreign_conversation.status == 404
    assert owner.status == 200
    # Only the owner's own message reached the gateway, sent as the owner.
    assert len(gateway.sent_user_messages) == 1
    sent = gateway.sent_user_messages[0]
    assert sent["session_key"] == "session_owner"
    assert sent["canonical_user_id"] == config.user.canonical_user_id


@pytest.mark.asyncio
async def test_generated_site_is_served_only_while_it_matches_its_record(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = _config(tmp_path)
    site_dir = _write_site(config, site_id="guide", title="Original")
    assert site_dir == config.layout.person_dir(config.user.canonical_user_id) / "sites" / "guide"
    app = InternalWebsiteInteractiveApp(
        config, gateway=_FakeGateway(), bridge=SimpleNamespace()
    )
    page = site_dir / SITE_INDEX_FILENAME

    async with TestClient(TestServer(app.build_app())) as client:
        original = await client.get("/docs/sites/guide/")
        original_text = await original.text()
        page.write_text("<!doctype html><script>steal()</script>", encoding="utf-8")
        with caplog.at_level("WARNING"):
            changed = await client.get("/docs/sites/guide/")
        page.unlink()
        page.symlink_to(config.layout.soul_path)
        linked = await client.get("/docs/sites/guide/")
        # A folder with no record is never served, whatever it holds.
        unrecorded = site_dir.parent / "unrecorded"
        unrecorded.mkdir()
        (unrecorded / SITE_INDEX_FILENAME).write_text("<p>planted</p>", encoding="utf-8")
        planted = await client.get("/docs/sites/unrecorded/")

    assert original.status == 200
    assert "Original" in original_text
    assert changed.status == 404
    assert "event=generated_site_changed site_id=guide" in caplog.text
    assert linked.status == 404
    assert planted.status == 404


@pytest.mark.asyncio
async def test_internal_website_stop_passes_authenticated_canonical_user_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    gateway = _FakeGateway()
    gateway.delivery_repository = gateway.state_store.delivery_repository
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        _, auth_payload, headers, _ = await _sign_in_full(client)
        session_payload = await (await client.post("/api/web-chat/sessions", headers=headers)).json()
        response = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": "/stop",
                "session_key": session_payload["session"]["session_key"],
                "client_request_id": "stop_request_1",
            },
        )

    assert response.status == 200
    assert (
        gateway.stop_requests[0]["canonical_user_id"]
        == auth_payload["canonical_user_id"]
    )


@pytest.mark.asyncio
async def test_authenticated_web_chat_commands_preserve_identity_with_real_gateway(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    config.manager.manager_agent_id = None
    config.gateway.users.enabled = True
    _enable_web_chat(config, monkeypatch)
    config.security_layer.mode = "broker"
    config.security_layer.broker_internal_base_url = "http://127.0.0.1:8766"
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "test-broker-token")

    broker_requests: list[dict] = []

    async def fake_call_broker_json(*, base_url, token, method, path, payload=None):
        broker_requests.append(
            {
                "base_url": base_url,
                "token": token,
                "method": method,
                "path": path,
                "payload": payload,
            }
        )
        return {"providers": {}}

    monkeypatch.setattr(
        "assistant_gateway.http_secure_broker._call_broker_json",
        fake_call_broker_json,
    )

    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = UserGateway(config, output_sink=None, state_store=store)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response, auth_payload, headers, _ = await _sign_in_full(client)
        canonical_user_id = auth_payload["canonical_user_id"]
        command_session_key = (
            await (await client.post("/api/web-chat/sessions", headers=headers)).json()
        )["session"]["session_key"]

        async def _send(
            message: str,
            req_id: str,
            *,
            session_key: str = command_session_key,
            req_headers: dict[str, str] = headers,
        ):
            resp = await client.post(
                "/api/web-chat/chat",
                headers=req_headers,
                json={"message": message, "session_key": session_key, "client_request_id": req_id},
            )
            return resp, await resp.json()

        status_response, status_payload = await _send("/user status", "command_status_1")
        newuser_help_response, newuser_help_payload = await _send("/user help", "command_user_help_1")
        invite_cmd = '/user invite --new "Alice" --label "Browser Onboarding"'
        invite_response, invite_payload = await _send(invite_cmd, "command_invite_1")
        invite_retry_response, invite_retry_payload = await _send(invite_cmd, "command_invite_1")
        direct_binding_response, direct_binding_payload = await _send(
            '/user 123456789 "Wrong surface"', "command_direct_binding_1"
        )
        link_response, link_payload = await _send("/user link AbCdEf1234", "command_link_1")
        alice = next(
            user
            for user in store.list_gateway_users(limit=100)
            if user.display_name == "Alice"
        )
        issued_alice_token = (
            gateway.application.identity.issue_web_user_enrollment_token(
                canonical_user_id=alice.canonical_user_id,
                label="Alice browser",
                pending_expires_at_utc=(
                    datetime.now(timezone.utc) + timedelta(minutes=5)
                ).isoformat(),
            )
        )
        assert issued_alice_token is not None
        activated_alice_token = (
            gateway.application.identity.activate_web_user_enrollment_token(
                canonical_user_id=alice.canonical_user_id,
                token_id=issued_alice_token.token_id,
            )
        )
        assert activated_alice_token is not None
        alice_token = issued_alice_token.raw_token
        tour_response, tour_payload = await _send("/tour", "command_tour_1")
        new_response, new_payload = await _send("/new", "command_new_1")
        auth_status_response, auth_status_payload = await _send(
            "/auth status", "command_auth_status_1", session_key=new_payload["session_key"]
        )
        stop_response, stop_payload = await _send(
            "/stop", "command_stop_1", session_key=new_payload["session_key"]
        )
        alice_auth_response, _, alice_headers, _ = await _sign_in_full(client, alice_token)
        alice_session_key = (
            await (await client.post("/api/web-chat/sessions", headers=alice_headers)).json()
        )["session"]["session_key"]
        alice_invite_response, alice_invite_payload = await _send(
            '/user invite --new "Bob"',
            "alice_command_invite_1",
            session_key=alice_session_key,
            req_headers=alice_headers,
        )

    assert auth_response.status == 200
    assert auth_payload["user_bound"] is True
    assert canonical_user_id == config.user.canonical_user_id

    assert status_response.status == 200
    assert f"Canonical user: {canonical_user_id}" in _last_transcript_content(
        status_payload
    )
    assert f"Display name: {config.user.display_name}" in _last_transcript_content(
        status_payload
    )
    assert "authenticated Web Chat principal" in _last_transcript_content(
        status_payload
    )
    assert newuser_help_response.status == 200
    assert (
        "Direct external-id registration and /user link must be run"
        in _last_transcript_content(newuser_help_payload)
    )

    assert invite_response.status == 200
    assert invite_response.headers["Cache-Control"] == "no-store"
    _assert_sensitive_transient_timeline_item(invite_payload)
    assert "Registered web-only user." in _transient_content(invite_payload)
    assert "(Alice)" in _transient_content(invite_payload)
    assert "Invite code: uainvite_" in _transient_content(invite_payload)
    assert "uainvite_" not in _last_transcript_content(invite_payload)
    assert invite_retry_response.status == 200
    assert "transient" not in invite_retry_payload
    assert [message["message_id"] for message in invite_retry_payload["messages"]] == [
        message["message_id"] for message in invite_payload["messages"]
    ]
    assert (
        sum(
            user.display_name == "Alice" for user in store.list_gateway_users(limit=100)
        )
        == 1
    )
    alice_memberships = store.list_team_memberships(
        alice.canonical_user_id,
        status="active",
    )
    assert any(
        membership.team_id == config.gateway.team_id and membership.role == "member"
        for membership in alice_memberships
    )

    assert direct_binding_response.status == 200
    assert "not available in Web Chat" in _last_transcript_content(
        direct_binding_payload
    )
    assert link_response.status == 200
    assert "not available in Web Chat" in _last_transcript_content(link_payload)
    link_transcript = store.transcript_repository.list_transcript_messages(
        owner_canonical_user_id=canonical_user_id,
        session_key=command_session_key,
        before_session_sequence=None,
        limit=100,
    )
    assert all("AbCdEf1234" not in message.content for message in link_transcript)
    assert any(
        message.content == "/user link [redacted]" for message in link_transcript
    )
    assert (
        store.get_active_channel_binding(
            channel_name="website",
            external_user_id=canonical_user_id,
        )
        is None
    )

    assert alice_auth_response.status == 200
    assert alice_invite_response.status == 200
    _assert_sensitive_transient_timeline_item(alice_invite_payload)
    assert (
        _transient_content(alice_invite_payload)
        == "Only an admin can create Web Chat invitations."
    )
    assert _last_transcript_content(alice_invite_payload) == (
        "The requested Web Chat access operation was processed. One-time material "
        "is not stored in transcript history."
    )

    assert tour_response.status == 200
    assert "not linked to a Universal Agents user" not in _last_transcript_content(
        tour_payload
    )
    tour_session = store.get_session(command_session_key)
    assert tour_session is not None
    assert tour_session.owner_canonical_user_id == canonical_user_id

    assert new_response.status == 200
    new_session = store.get_session(new_payload["session_key"])
    assert new_session is not None
    assert new_session.owner_canonical_user_id == canonical_user_id

    assert auth_status_response.status == 200
    _assert_sensitive_transient_timeline_item(auth_status_payload)
    assert _transient_content(auth_status_payload).startswith(
        "Secure broker auth status:"
    )
    assert "Secure broker auth status:" not in _last_transcript_content(
        auth_status_payload
    )
    assert broker_requests == [
        {
            "base_url": "http://127.0.0.1:8766",
            "token": "test-broker-token",
            "method": "POST",
            "path": "/v1/auth/status",
            "payload": {
                "context": {
                    "canonical_user_id": canonical_user_id,
                    "team_id": config.manager.team_id,
                    "principal_type": "user",
                }
            },
        },
        {
            "base_url": "http://127.0.0.1:8766",
            "token": "test-broker-token",
            "method": "GET",
            "path": "/v1/auth/model-keys/status",
            "payload": None,
        },
    ]

    assert stop_response.status == 200
    assert "not linked to a Universal Agents user" not in _last_transcript_content(
        stop_payload
    )


@pytest.mark.asyncio
async def test_internal_website_user_token_auth_binds_web_chat_to_canonical_user(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.save()
    gateway = _UserTokenFakeGateway()
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response, auth_payload, session_headers, _ = await _sign_in_full(client, "ua_user_token")
        session_payload = await (await client.post("/api/web-chat/sessions", headers=session_headers)).json()
        chat_response = await client.post(
            "/api/web-chat/chat",
            headers=session_headers,
            json={
                "message": "Hello from a user token",
                "session_key": session_payload["session"]["session_key"],
                "client_request_id": "msg_user_token_1",
            },
        )
        config_response = await client.get("/api/config-editor/config", headers=session_headers)
        chat_payload = await chat_response.json()

    assert auth_response.status == 200
    assert auth_payload["user_bound"] is True
    assert auth_payload["canonical_user_id"] == "user_alpha"
    assert auth_payload["display_name"] == "Alice"
    assert chat_response.status == 200
    assert _last_transcript_content(chat_payload) == "Reply: Hello from a user token"
    assert gateway.sent_user_messages[0]["user_id"] == "user_alpha"
    assert gateway.sent_user_messages[0]["canonical_user_id"] == "user_alpha"
    assert config_response.status == 403


@pytest.mark.asyncio
async def test_internal_website_invite_enrolls_permanent_token_and_disabled_user_session_is_invalidated(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.gateway.users.enabled = True
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = UserGateway(config, output_sink=None, state_store=store)
    user = store.create_gateway_user(
        canonical_user_id="user_invited",
        display_name="Invited User",
        timezone="America/Chicago",
    )
    store.create_team_membership(
        canonical_user_id=user.canonical_user_id,
        team_id=config.gateway.team_id,
        role="member",
    )
    raw_invite = "uainvite_test_single_use"
    store.create_web_user_invite(
        invite_hash=SystemGatewayIdentitySecrets().hash_secret(raw_invite),
        canonical_user_id=user.canonical_user_id,
        label="Initial browser",
        expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
        created_by_canonical_user_id=config.user.canonical_user_id,
    )
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response, auth_payload, headers, _ = await _sign_in_full(client, raw_invite)
        enrollment_session = await client.get("/api/web-chat/session", headers=headers)
        enrollment_session_payload = await enrollment_session.json()
        sessions_before_enrollment = await client.get("/api/web-chat/sessions", headers=headers)
        first_token_response = await client.post("/api/web-chat/enrollment-token", headers=headers)
        first_token_payload = await first_token_response.json()
        session_after_generation = await client.get("/api/web-chat/session", headers=headers)
        session_after_generation_payload = await session_after_generation.json()
        sessions_after_generation = await client.get("/api/web-chat/sessions", headers=headers)
        replacement_token_response = await client.post("/api/web-chat/enrollment-token", headers=headers)
        replacement_token_payload = await replacement_token_response.json()
        permanent_token = replacement_token_payload["token"]
        completion_response = await client.post("/api/web-chat/enrollment-complete", headers=headers)
        completion_payload = await completion_response.json()
        sessions_after_enrollment = await client.get("/api/web-chat/sessions", headers=headers)
        second_auth_response = await client.post("/api/web-chat/auth", json={"token": raw_invite})
        logout_response = await client.post("/api/web-chat/logout", headers=headers)
        permanent_auth_response, permanent_auth_payload, permanent_headers, _ = await _sign_in_full(
            client, permanent_token
        )
        permanent_sessions = await client.get("/api/web-chat/sessions", headers=permanent_headers)
        resolved_permanent_before_disable = (
            gateway.application.identity.authenticate_web_chat_token(permanent_token)
        )

    restarted_store = GatewayStateStore(str(tmp_path / "gateway.db"))
    restarted_gateway = UserGateway(config, output_sink=None, state_store=restarted_store)
    restarted_app = InternalWebsiteInteractiveApp(config, gateway=restarted_gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(restarted_app.build_app())) as restarted_client:
        restarted_auth_response, restarted_auth_payload, restarted_headers, _ = await _sign_in_full(
            restarted_client, permanent_token
        )
        restarted_sessions = await restarted_client.get("/api/web-chat/sessions", headers=restarted_headers)
        restarted_store.set_gateway_user_status(user.canonical_user_id, "disabled")
        sessions_after_disable = await restarted_client.get("/api/web-chat/sessions", headers=restarted_headers)

    assert auth_response.status == 200
    assert auth_payload["canonical_user_id"] == user.canonical_user_id
    assert auth_payload["credential_kind"] == "invite"
    assert auth_payload["is_bootstrap_user"] is False
    assert auth_payload["permanent_token_required"] is True
    assert auth_payload["permanent_token_status"] == "required"
    assert auth_payload["enrollment_label"] == "Initial browser"
    assert enrollment_session.status == 200
    assert enrollment_session_payload["permanent_token_status"] == "required"
    assert sessions_before_enrollment.status == 403
    assert first_token_response.status == 200
    assert first_token_payload["token"].startswith("uauser_")
    assert (
        gateway.application.identity.authenticate_web_chat_token(
            first_token_payload["token"]
        )
        is None
    )
    assert session_after_generation.status == 200
    assert (
        session_after_generation_payload["permanent_token_status"]
        == "pending_confirmation"
    )
    assert sessions_after_generation.status == 403
    assert replacement_token_response.status == 200
    assert permanent_token.startswith("uauser_")
    assert permanent_token != first_token_payload["token"]
    assert completion_response.status == 200
    assert completion_payload["permanent_token_required"] is False
    assert completion_payload["permanent_token_status"] == "complete"
    assert sessions_after_enrollment.status == 200
    assert (
        gateway.application.identity.authenticate_web_chat_token(
            first_token_payload["token"]
        )
        is None
    )
    assert resolved_permanent_before_disable is not None
    assert permanent_token.encode() not in (tmp_path / "gateway.db").read_bytes()
    assert second_auth_response.status == 401
    assert logout_response.status == 200
    assert permanent_auth_response.status == 200
    assert permanent_auth_payload["credential_kind"] == "user_token"
    assert permanent_auth_payload["permanent_token_required"] is False
    assert permanent_sessions.status == 200
    assert restarted_auth_response.status == 200
    assert restarted_auth_payload["canonical_user_id"] == user.canonical_user_id
    assert restarted_auth_payload["credential_kind"] == "user_token"
    assert restarted_sessions.status == 200
    assert sessions_after_disable.status == 401


@pytest.mark.asyncio
async def test_internal_website_web_chat_logout_and_https_cookie_security(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    config.network.public_origin = "https://agents.example.test"
    _enable_web_chat(config, monkeypatch)
    app = InternalWebsiteInteractiveApp(config, gateway=_FakeGateway(), bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response, _, headers, _ = await _sign_in_full(client)
        sessions_before_logout = await client.get("/api/web-chat/sessions", headers=headers)
        logout_response = await client.post("/api/web-chat/logout", headers=headers)
        sessions_after_logout = await client.get("/api/web-chat/sessions", headers=headers)

    auth_set_cookie = auth_response.headers.getall("Set-Cookie")
    logout_set_cookie = logout_response.headers.getall("Set-Cookie")
    assert any(
        "Secure" in header and "HttpOnly" in header and "SameSite=Strict" in header
        for header in auth_set_cookie
    )
    assert sessions_before_logout.status == 200
    assert logout_response.status == 200
    assert logout_response.headers["Cache-Control"] == "no-store"
    assert any("Max-Age=0" in header for header in logout_set_cookie)
    assert sessions_after_logout.status == 401


@pytest.mark.asyncio
async def test_internal_website_web_chat_multipart_upload_sends_task_attachments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _create_web_session(store, "website:web-chat:thread_upload", "conversation_upload", config.user.canonical_user_id)
    gateway = _StatefulFakeGateway(store)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    form = _upload_form(
        session_key="website:web-chat:thread_upload",
        conversation_id="conversation_upload",
        client_request_id="attachment_request_1",
        message="Please inspect this file.",
        files=(("notes.txt", b"hello attachment", "text/plain"),),
    )

    async with TestClient(TestServer(app.build_app())) as client:
        headers = await _signed_in(client)
        response = await client.post("/api/web-chat/chat", data=form, headers=headers)
        payload = await response.json()

        sent_attachment = gateway.sent_user_messages[0]["attachments"][0]
        attachment_response = await client.get(
            f"/api/web-chat/attachments/{sent_attachment.attachment_id}", headers=headers
        )
        client.session.cookie_jar.clear()
        unauthenticated_response = await client.get(
            f"/api/web-chat/attachments/{sent_attachment.attachment_id}"
        )
        attachment_bytes = await attachment_response.read()

    assert response.status == 200
    assert _last_transcript_content(payload) == "Reply: Please inspect this file."
    assert payload["messages"][-1]["attachments"] == []
    sent = gateway.sent_user_messages[0]
    assert sent["text"] == "Please inspect this file."
    assert len(sent["attachments"]) == 1
    assert sent_attachment.filename == "notes.txt"
    assert sent_attachment.kind == "document"
    assert not hasattr(sent_attachment, "local_path")
    assert sent_attachment.blob_ref() is not None
    # Chat uploads are kept in the instance's state/uploads folder on the gateway, outside
    # every folder agents can open directly.
    stored_record = store.get_attachment(sent_attachment.attachment_id)
    assert stored_record is not None
    assert config.layout.uploads_dir in Path(stored_record.local_path).parents
    assert Path(stored_record.local_path).read_bytes() == b"hello attachment"
    assert attachment_response.status == 200
    assert attachment_bytes == b"hello attachment"
    assert unauthenticated_response.status == 401


_NOTES_FILE = ("notes.txt", b"upload bytes", "text/plain")


def _upload_form(
    *,
    session_key: str,
    client_request_id: str,
    message: str = "Please read this.",
    conversation_id: str | None = None,
    files: tuple[tuple[str, bytes, str], ...] = (_NOTES_FILE,),
) -> FormData:
    form = FormData()
    form.add_field("message", message)
    form.add_field("session_key", session_key)
    if conversation_id is not None:
        form.add_field("conversation_id", conversation_id)
    form.add_field("client_request_id", client_request_id)
    for filename, data, content_type in files:
        form.add_field(
            "attachments[]", BytesIO(data), filename=filename, content_type=content_type
        )
    return form


def _saved_uploads(config: GatewayInstanceConfig, database: Path) -> tuple[int, int]:
    """Upload files on disk and upload records in the gateway database."""

    uploads_dir = config.layout.uploads_dir
    files = (
        sum(1 for path in uploads_dir.rglob("*") if path.is_file())
        if uploads_dir.exists()
        else 0
    )
    with sqlite3.connect(database) as conn:
        (records,) = conn.execute("SELECT COUNT(*) FROM gateway_attachments").fetchone()
    return files, records


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_key",
    ["website:web-chat:beta_thread", "website:web-chat:no_such_thread"],
    ids=["another-persons-conversation", "unknown-conversation"],
)
async def test_web_chat_upload_to_a_conversation_the_sender_does_not_own_saves_nothing(
    tmp_path: Path,
    session_key: str,
) -> None:
    """Files are saved only once the conversation is known to be the sender's.

    Before, the files were saved and recorded under the named conversation, as
    its owner's, and only then refused, so they stayed in another person's folder.
    """

    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    database = tmp_path / "gateway.db"
    store = GatewayStateStore(str(database))
    gateway = _UserTokenStatefulFakeGateway(store)
    _create_web_session(store, "website:web-chat:beta_thread", "conv_beta", "user_beta")
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        response = await client.post(
            "/api/web-chat/chat",
            headers=await _signed_in(client, "ua_user_token"),
            data=_upload_form(session_key=session_key, client_request_id="upload_1"),
        )

    assert response.status == 404
    assert gateway.sent_user_messages == []
    assert _saved_uploads(config, database) == (0, 0)


@pytest.mark.asyncio
async def test_internal_website_config_editor_auth_save_restore_download_and_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    config.user.display_name = "Original User"
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = (
        "WEB_CHAT_AUTH_TOKEN"
    )
    config_path = config.save()
    original_content = config_path.read_text(encoding="utf-8")
    for index in range(6):
        config_path.with_name(
            f"instance_config.yaml.bak.preexisting.{index}"
        ).write_text(original_content, encoding="utf-8")
    updated_content = original_content.replace(
        "display_name: Original User", "display_name: Edited User"
    )
    assert updated_content != original_content
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
    app = InternalWebsiteInteractiveApp(
        config, gateway=_UserTokenFakeGateway(), bridge=SimpleNamespace()
    )

    async with TestClient(TestServer(app.build_app())) as client:
        shell_response = await client.get("/config-editor")
        motion_response = await client.get("/mesh_motion.js")
        ui_motion_response = await client.get("/ui_motion.js")
        ui_motion_text = await ui_motion_response.text()
        activity_mesh_response = await client.get("/activity_mesh.mjs")
        activity_mesh_text = await activity_mesh_response.text()
        intro_word_response = await client.get("/intro_word.js")
        intro_word_text = await intro_word_response.text()
        glass_response = await client.get("/glass_mesh.js")
        glass_text = await glass_response.text()
        panel_motion_response = await client.get("/panel_motion.js")
        panel_motion_text = await panel_motion_response.text()
        operational_ids_response = await client.get("/operational_ids.js")
        credential_controls_response = await client.get("/credential_controls.js")
        action_feedback_response = await client.get("/action_feedback.js")
        script_response = await client.get("/config-editor.js")
        unauth_config_response = await client.get("/api/config-editor/config")
        user_auth_response, _, user_session_headers, _ = await _sign_in_full(client, "ua_user_token")
        user_config_response = await client.get("/api/config-editor/config", headers=user_session_headers)
        auth_response, _, session_headers, _ = await _sign_in_full(client)
        config_response = await client.get("/api/config-editor/config", headers=session_headers)
        config_payload = await config_response.json()
        invalid_save_response = await client.put(
            "/api/config-editor/config",
            headers=session_headers,
            json={"content": "instance_name: ["},
        )
        save_response = await client.put(
            "/api/config-editor/config",
            headers=session_headers,
            json={"content": updated_content, "revision": config_payload["revision"]},
        )
        download_response = await client.get(
            "/api/config-editor/download", headers=session_headers
        )
        save_payload = await save_response.json()
        backup_name = save_payload["backup"]["name"]
        stale_save = await client.put(
            "/api/config-editor/config", headers=session_headers,
            json={"content": original_content, "revision": config_payload["revision"]},
        )
        missing_revision = await client.put(
            "/api/config-editor/config", headers=session_headers, json={"content": original_content},
        )
        stale_restore = await client.post(
            f"/api/config-editor/backups/{backup_name}/restore", headers=session_headers,
            json={"revision": config_payload["revision"]},
        )
        assert stale_save.status == missing_revision.status == stale_restore.status == 409
        assert config_path.read_text(encoding="utf-8") == updated_content
        restore_response = await client.post(
            f"/api/config-editor/backups/{backup_name}/restore",
            headers=session_headers,
            json={"revision": save_payload["revision"]},
        )
        restart_response = await client.post(
            "/api/config-editor/restart", headers=session_headers
        )
        shell_text = await shell_response.text()
        config_payload = await config_response.json()
        invalid_save_text = await invalid_save_response.text()
        download_text = await download_response.text()
        restore_payload = await restore_response.json()
        restart_payload = await restart_response.json()

    assert shell_response.status == 200
    assert "/docs/assets/static-mesh.js" in shell_text
    assert "config-editor-highlight" in shell_text
    assert 'href="/webchat"' in shell_text
    assert motion_response.status == 200
    assert ui_motion_response.status == 200
    assert "window.UAMotion" in ui_motion_text
    assert activity_mesh_response.status == 200
    assert "export function createActivityMesh" in activity_mesh_text
    # The sign-in page plays the onboarding intro for someone new to the browser.
    assert intro_word_response.status == 200
    assert "window.UAIntroWord" in intro_word_text
    # The shared glass and the popups' opening and closing glass.
    assert glass_response.status == 200
    assert "window.UAGlass" in glass_text
    assert panel_motion_response.status == 200
    assert "window.UAPanelMotion" in panel_motion_text
    assert operational_ids_response.status == 200
    assert credential_controls_response.status == 200
    assert action_feedback_response.status == 200
    assert script_response.status == 200
    assert unauth_config_response.status == 401
    assert user_auth_response.status == 200
    assert user_config_response.status == 403
    assert auth_response.status == 200
    assert config_response.status == 200
    assert config_payload["content"] == original_content
    assert invalid_save_response.status == 400
    assert "Invalid YAML" in invalid_save_text
    assert save_response.status == 200
    assert Path(save_payload["backup"]["path"]).is_file()
    assert download_response.status == 200
    assert "Edited User" in download_text
    assert restore_response.status == 200
    assert restore_payload["restored_from"] == backup_name
    assert len(save_payload["backups"]) == 5
    assert len(restore_payload["backups"]) == 5
    assert len(list(config_path.parent.glob("instance_config.yaml.bak.*"))) == 5
    assert GatewayInstanceConfig.load(config_path).user.display_name == "Original User"
    assert restart_response.status == 200
    assert restart_payload["scope"] == "all"
    restart_requests = list(
        (config.instance_root_path / "runtime" / "restart_requests").glob(
            "restart_*.json"
        )
    )
    assert len(restart_requests) == 1
    restart_request = json.loads(restart_requests[0].read_text(encoding="utf-8"))
    assert restart_request["schema_version"] == 4
    assert restart_request["requested_by"] == "gateway_config_editor"
    assert restart_request["authority"] == {
        "mode": "authenticated_gateway_operator",
        "source": "bootstrap_config_editor_session",
        "canonical_user_id": config.user.canonical_user_id,
    }


@pytest.mark.asyncio
async def test_web_chat_objectives_require_user_session_and_use_manager_authority(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _UserTokenStatefulFakeGateway(store)
    session_key = "website:web-chat:runtime-controls"
    _create_web_session(store, session_key, "conv_runtime_controls", "user_alpha")
    observed_contexts: list[dict] = []

    async def list_objectives(**context):
        observed_contexts.append(context)
        return [
            {
                "objective_id": "objective-release",
                "record_digest": "a" * 64,
                "title": "Ship the release",
                "desired_outcome": "Publish a verified release.",
                "status": "active",
                "horizon": "finite",
                "priority": "normal",
                "current_focus": "Integration verification",
                "updated_at": "2026-08-24T12:00:00Z",
                "available_actions": ["pause", "stop", "abandon", "delete"],
            }
        ]

    gateway.list_web_chat_objectives = list_objectives
    website = InternalWebsiteInteractiveApp(
        config,
        gateway=gateway,
        bridge=SimpleNamespace(),
    )
    async with TestClient(TestServer(website.build_app())) as client:
        unauthorized = await client.get("/api/web-chat/objectives")
        auth_response = await client.post(
            "/api/web-chat/auth",
            json={"token": "ua_user_token"},
        )
        response = await client.get(
            "/api/web-chat/objectives?session_key=" + session_key
        )
        payload = await response.json()

    assert unauthorized.status == 401
    assert auth_response.status == 200
    assert response.status == 200
    assert observed_contexts[0]["canonical_user_id"] == "user_alpha"
    assert observed_contexts[0]["session_key"] == session_key
    assert payload == {
        "status": "ok",
        "schema_version": 1,
        "objectives": [
            {
                "schema_version": 1,
                "objective_id": "objective-release",
                "record_digest": "a" * 64,
                "title": "Ship the release",
                "desired_outcome": "Publish a verified release.",
                "status": "active",
                "horizon": "finite",
                "priority": "normal",
                "progress_summary": None,
                "current_focus": "Integration verification",
                "current_plan_id": None,
                "plan_summary": None,
                "subgoals": [],
                "success_criteria": [],
                "schedule_ids": [],
                "heartbeat_item_ids": [],
                "work_policy_status": None,
                "created_at": None,
                "satisfied_at": None,
                "root_conversation_id": None,
                "root_session_key": None,
                "root_session_status": None,
                "target_date": None,
                "next_scheduled_run": None,
                "needs": [],
                "measurements": [],
                "proposals": [],
                "updated_at": "2026-08-24T12:00:00Z",
                "deletion_requested_at": None,
                "deleted_at": None,
                "deletion_summary": None,
                "available_actions": ["pause", "stop", "abandon", "delete"],
            }
        ],
    }


@pytest.mark.asyncio
async def test_runtime_controls_require_csrf_and_forward_exact_resource_versions(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _UserTokenStatefulFakeGateway(store)
    session_key = "website:web-chat:runtime-mutations"
    _create_web_session(store, session_key, "conv_runtime_mutations", "user_alpha")
    website = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(website.build_app())) as client:
        _, auth_payload, _, _ = await _sign_in_full(client, "ua_user_token")
        common_payload = {"session_key": session_key}
        rejected = await client.post(
            "/api/web-chat/objectives/objective_exact/control",
            json={**common_payload, "action": "pause", "expected_record_digest": "a" * 64},
        )
        trusted_headers = _csrf_headers(client, auth_payload)
        objective_response = await client.post(
            "/api/web-chat/objectives/objective_exact/control",
            headers=trusted_headers,
            json={**common_payload, "action": "pause", "expected_record_digest": "a" * 64},
        )
        schedule_response = await client.post(
            "/api/web-chat/schedules/schedule_exact/control",
            headers=trusted_headers,
            json={**common_payload, "action": "disable", "expected_record_digest": "b" * 64},
        )
        mcp_response = await client.post(
            "/api/web-chat/mcp/connection/connection_exact/control",
            headers=trusted_headers,
            json={
                **common_payload,
                "action": "disable",
                "expected_digest": "c" * 64,
                "expected_lifecycle": "active",
            },
        )

    assert rejected.status == 403
    assert objective_response.status == 200
    assert schedule_response.status == 200
    assert mcp_response.status == 200
    assert gateway.objective_control_calls[-1]["canonical_user_id"] == "user_alpha"
    assert gateway.objective_control_calls[-1]["objective_id"] == "objective_exact"
    assert gateway.objective_control_calls[-1]["expected_record_digest"] == "a" * 64
    assert gateway.schedule_control_calls[-1]["schedule_id"] == "schedule_exact"
    assert gateway.schedule_control_calls[-1]["expected_record_digest"] == "b" * 64
    assert gateway.mcp_control_calls[-1]["resource_id"] == "connection_exact"
    assert gateway.mcp_control_calls[-1]["expected_digest"] == "c" * 64


@pytest.mark.asyncio
async def test_internal_website_web_chat_user_sessions_are_owner_scoped(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    for key, conv, owner, corr, text in (
        ("website:web-chat:alpha", "conv_alpha", "user_alpha", "corr_alpha", "Alpha request"),
        ("website:web-chat:beta", "conv_beta", "user_beta", "corr_beta", "Beta request"),
    ):
        _create_web_session(store, key, conv, owner)
        store.record_request(
            correlation_id=corr,
            session_key=key,
            request_kind="interactive",
            request_text=text,
            conversation_id=conv,
            followup_to_task_id=None,
        )
    _create_web_session(
        store, "telegram:alpha", "conv_telegram_alpha", "user_alpha",
        channel_name="telegram", chat_id="chat_alpha",
    )
    gateway = _UserTokenStatefulFakeGateway(store)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response, _, session_headers, _ = await _sign_in_full(client, "ua_user_token")
        sessions_response = await client.get("/api/web-chat/sessions", headers=session_headers)
        rename_other_response = await client.patch(
            "/api/web-chat/sessions/website:web-chat:beta",
            headers=session_headers,
            json={"session_alias": "Should Not Work"},
        )
        archive_other_response = await client.post(
            "/api/web-chat/sessions/website:web-chat:beta/archive", headers=session_headers
        )
        archive_other_channel_response = await client.post(
            "/api/web-chat/sessions/telegram:alpha/archive", headers=session_headers
        )
        post_other_response = await client.post(
            "/api/web-chat/chat",
            headers=session_headers,
            json={
                "message": "Can I use beta?",
                "session_key": "website:web-chat:beta",
                "client_request_id": "cross_owner_request_1",
            },
        )
        sessions_payload = await sessions_response.json()

    assert auth_response.status == 200
    assert sessions_response.status == 200
    assert [session["session_key"] for session in sessions_payload["sessions"]] == [
        "website:web-chat:alpha"
    ]
    assert rename_other_response.status == 404
    assert archive_other_response.status == 404
    assert archive_other_channel_response.status == 404
    assert post_other_response.status == 404
    assert store.get_session("website:web-chat:beta").status == "active"
    assert store.get_session("website:web-chat:beta").session_alias is None
    assert store.get_session("telegram:alpha").status == "active"


@pytest.mark.asyncio
async def test_web_chat_procedure_routes_list_add_and_reject_as_the_signed_in_person(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installed-procedure reviews through HTTP, the real gateway composition and the real service."""

    from assistant_gateway.gateway import UserGateway
    from assistant_gateway.interactive_apps.manager import InteractiveAppManager
    from custom_agents import access_runtime
    from tests.change_approval_support import use_signed_contexts
    from tests.test_installed_permissions import _propose, _setup

    use_signed_contexts(monkeypatch)
    config, service, specialist, handler = _setup(tmp_path)
    config.authorization.enabled = False  # any active member may review (trusted single-person mode)
    config.gateway.users.enabled = True
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = "WEB_CHAT_AUTH_TOKEN"
    config.save(config.config_path)
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_procedure_token")
    added, declined = _propose(service, specialist), _propose(service, specialist)
    gateway = UserGateway(config)
    # The shipped handler registry is empty; this service carries the test handler.
    gateway.procedures._service = lambda: service
    manager = InteractiveAppManager(config, gateway.application, include_apps=["website"])
    website = _InternalWebsiteInteractiveApp(
        config.interactive_apps.internal_website, gateway.application, runtime=manager.runtime
    )
    try:
        async with TestClient(TestServer(website.build_app())) as client:
            proposals_url = "/api/web-chat/procedures/proposals"
            assert (await client.get(proposals_url, params={"session_key": "any"})).status == 401
            auth = await client.post("/api/web-chat/auth", json={"token": "uaweb_procedure_token"})
            csrf = (await auth.json())["permission_csrf_token"]
            session_key = (await (await client.post("/api/web-chat/sessions")).json())["session"]["session_key"]
            origin = str(client.make_url("/")).rstrip("/")
            headers = {"X-UA-Permission-CSRF": csrf, "Origin": origin, "Sec-Fetch-Site": "same-origin"}
            context = await client.post("/api/web-chat/session-context", headers=headers, json={"session_key": session_key})
            assert context.status == 200, await context.text()

            listed = await client.get(proposals_url, params={"session_key": session_key})
            assert listed.status == 200, await listed.text()
            payload = await listed.json()
            assert payload["total"] == 2 and {item["administrator_installable"] for item in payload["proposals"]} == {True}
            assert (await client.get(proposals_url, params={"session_key": session_key, "offset": "-1"})).status == 400

            install_url = f"{proposals_url}/{added['proposal_id']}/install"
            body = {"session_key": session_key, "explanation": "Checked the handler."}
            assert (await client.post(install_url, json=body)).status == 403, "the write checks apply"
            assert (
                await client.post(install_url, headers={**headers, "Origin": "https://evil.example"}, json=body)
            ).status == 403
            installed = await client.post(install_url, headers=headers, json=body)
            assert installed.status == 200, await installed.text()
            result = await installed.json()
            assert result["status"] == "installed"
            assert result["receipt"]["installed_by_principal_id"] == config.user.canonical_user_id
            rejected = await client.post(
                f"{proposals_url}/{declined['proposal_id']}/reject", headers=headers, json={"session_key": session_key}
            )
            assert rejected.status == 200, await rejected.text()
            assert (await rejected.json())["proposal"]["status"] == "rejected"
            again = await client.post(install_url, headers=headers, json=body)
            assert again.status in {400, 409}, "adding twice is refused with a plain error"
            assert set((await again.json())["error"]) >= {"code", "title", "message", "recovery"}

            definitions = await (
                await client.get("/api/web-chat/procedures/installed", params={"session_key": session_key})
            ).json()
            [view] = definitions["definitions"]
            assert view["definition"]["definition_id"] == result["definition"]["definition_id"]
            assert view["handler_registration_valid"] is True
            assert handler.calls == [], "adding a procedure runs nothing"
    finally:
        await gateway.close()
        access_runtime._runtime_access.cache_clear()


@pytest.mark.asyncio
async def test_web_chat_attachment_route_sandboxes_and_enforces_inline_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    from tests.staged_attachment_helpers import staged_attachment

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    session_key = "website:web-chat:att_security"
    owner = config.user.canonical_user_id
    _create_web_session(store, session_key, "conv_att_security", owner)
    gateway = _StatefulFakeGateway(store)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    def _store_record(
        *,
        attachment_id: str,
        filename: str,
        data: bytes,
        stored_content_type: str,
        stored_kind: str,
        use_staged_copy: bool = True,
    ) -> None:
        if use_staged_copy:
            staged = staged_attachment(
                config,
                data=data,
                filename=Path(filename).name or "payload.bin",
                content_type="application/octet-stream",
            )
            local_path = staged.path
            digest = staged.sha256 or hashlib.sha256(data).hexdigest()
        else:
            upload_dir = config.layout.uploads_dir / "att_security"
            upload_dir.mkdir(parents=True, exist_ok=True)
            upload_file = upload_dir / f"{attachment_id}.bin"
            upload_file.write_bytes(data)
            local_path = str(upload_file)
            digest = hashlib.sha256(data).hexdigest()
        store.upsert_attachment(
            attachment_id=attachment_id,
            session_key=session_key,
            conversation_id="conv_att_security",
            correlation_id="corr_att_security",
            filename=filename,
            content_type=stored_content_type,
            kind=stored_kind,
            size_bytes=len(data),
            sha256=digest,
            local_path=local_path,
            owner_canonical_user_id=owner,
        )

    cases = [
        # (id, filename, body, stored_ct, stored_kind, expected_disp, expected_ct)
        (
            "att_svg",
            "vector.svg",
            b"<svg xmlns='http://www.w3.org/2000/svg' onload='alert(1)'></svg>",
            "image/svg+xml",
            "image",
            "attachment",
            "application/octet-stream",
        ),
        (
            "att_html_forged",
            "fake.png",
            b"<html><script>alert(1)</script></html>",
            "text/html; charset=utf-8",
            "image",
            "attachment",
            "application/octet-stream",
        ),
        (
            "att_js",
            "script.js",
            b"alert(1);\n",
            "text/javascript",
            "document",
            "attachment",
            "application/octet-stream",
        ),
        (
            "att_xjs",
            "legacy.js",
            b"alert(2);\n",
            "application/x-javascript",
            "document",
            "attachment",
            "application/octet-stream",
        ),
        (
            "att_css",
            "style.css",
            b"body { display: none; }\n",
            "text/css",
            "document",
            "attachment",
            "application/octet-stream",
        ),
        (
            "att_png",
            "photo.png",
            b"\x89PNG\r\n\x1a\npng-bytes",
            "image/png",
            "document",
            "inline",
            "image/png",
        ),
        (
            "att_jpg_alias",
            "photo.jpg",
            b"\xff\xd8\xff\xd9",
            "IMAGE/JPG; quality=90",
            "image",
            "inline",
            "image/jpeg",
        ),
        (
            "att_audio",
            "clip.mp3",
            b"ID3-audio-bytes",
            "audio/mpeg",
            "audio",
            "attachment",
            "audio/mpeg",
        ),
        (
            "att_video",
            "clip.mp4",
            b"ftypmp42-video-bytes",
            "video/mp4",
            "video",
            "attachment",
            "video/mp4",
        ),
        (
            "att_malformed_and_hostile_name",
            'evil\r\nX-Injected: 1\u202e"dir/a.png',
            b"raw-bytes",
            "not a media type",
            "image",
            "attachment",
            "application/octet-stream",
        ),
    ]
    for att_id, filename, body, stored_ct, stored_kind, _disp, _ct in cases:
        _store_record(
            attachment_id=att_id,
            filename=filename,
            data=body,
            stored_content_type=stored_ct,
            stored_kind=stored_kind,
            use_staged_copy=(att_id != "att_malformed_and_hostile_name"),
        )

    async with TestClient(TestServer(app.build_app())) as client:
        headers = await _signed_in(client)

        for att_id, _filename, expected_body, _stored_ct, _stored_kind, expected_disp, expected_ct in cases:
            resp = await client.get(f"/api/web-chat/attachments/{att_id}", headers=headers)
            body = await resp.read()
            assert resp.status == 200, att_id
            assert body == expected_body, att_id
            assert resp.headers["Content-Security-Policy"] == "sandbox; default-src 'none'", att_id
            assert resp.headers["X-Content-Type-Options"] == "nosniff", att_id
            assert resp.headers["Cache-Control"] == "no-store", att_id
            assert resp.headers["Cross-Origin-Resource-Policy"] == "same-origin", att_id
            assert resp.headers["Referrer-Policy"] == "no-referrer", att_id
            assert resp.headers["Content-Type"] == expected_ct, att_id
            disposition_header = resp.headers["Content-Disposition"]
            assert disposition_header.startswith(f"{expected_disp}; "), (att_id, disposition_header)
            assert "filename*=UTF-8''" in disposition_header, (att_id, disposition_header)
            assert "\r" not in disposition_header and "\n" not in disposition_header, att_id
            if att_id == "att_malformed_and_hostile_name":
                assert "\u202e" not in disposition_header
                assert "%E2%80%AE" not in disposition_header
                assert "X-Injected" not in resp.headers

        # The page module is checked after the header loop, so this test still
        # shows the header behaviour on a checkout that lacks the module.
        asset_resp = await client.get("/chat_attachments.mjs")
        assert asset_resp.status == 200
        assert "INLINE_IMAGE_CONTENT_TYPES" in await asset_resp.text()


@pytest.mark.asyncio
async def test_web_chat_workspace_content_sandboxes_image_preview_but_keeps_pdf_unrestricted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    workspace = config.workspace_path
    workspace.mkdir(parents=True, exist_ok=True)
    team_dir = workspace / "team"
    team_dir.mkdir(parents=True, exist_ok=True)
    png_bytes = b"\x89PNG\r\n\x1a\nworkspace-image"
    pdf_bytes = b"%PDF-1.4\n%workspace-pdf\n"
    (team_dir / "diagram.png").write_bytes(png_bytes)
    (team_dir / "manual.pdf").write_bytes(pdf_bytes)

    admin_id = config.user.canonical_user_id
    gateway = _UserTokenFakeGateway()
    gateway.access_inbox = SimpleNamespace(
        person=lambda person_id: (
            SimpleNamespace(roles=("owner",)) if person_id == admin_id else None
        )
    )
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        headers = await _signed_in(client)
        image_resp = await client.get(
            "/api/web-chat/workspace/content?path=team%2Fdiagram.png", headers=headers
        )
        image_body = await image_resp.read()
        pdf_resp = await client.get(
            "/api/web-chat/workspace/content?path=team%2Fmanual.pdf", headers=headers
        )
        pdf_body = await pdf_resp.read()

    assert image_resp.status == 200
    assert image_body == png_bytes
    assert image_resp.headers["Content-Type"] == "image/png"
    assert image_resp.headers["Content-Disposition"] == "inline"
    assert image_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert image_resp.headers["Content-Security-Policy"] == "sandbox; default-src 'none'"

    assert pdf_resp.status == 200
    assert pdf_body == pdf_bytes
    assert pdf_resp.headers["Content-Type"] == "application/pdf"
    assert pdf_resp.headers["Content-Disposition"] == "inline"
    assert pdf_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert "Content-Security-Policy" not in pdf_resp.headers


@pytest.mark.asyncio
async def test_web_chat_ask_knowledge_view_routes_and_cross_language_fixtures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CP 4 (A5, C02, C06, C11, C12): all 5 Web Chat routes + cross-language fixture validation."""

    from aiohttp import FormData
    from assistant_gateway.application.website_application import (
        WebChatThreadStatesV1,
        WebTranscriptEventPageV1,
        WebTranscriptMessageV1,
    )
    from custom_messages.contracts.control_v1 import (
        KnowledgeCommandAction,
        KnowledgeCommandPayload,
        KnowledgeCommandResultPayload,
        KnowledgeEditorPayload,
        KnowledgePageDetailPayload,
    )
    from custom_messages.contracts.knowledge_view_v1 import KnowledgeView

    fixture_path = Path(__file__).resolve().parent / "fixtures" / "knowledge_ask_wire.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    # C11: validate stored reply and event-stream page fixtures against real gateway Pydantic models.
    reply_msg = WebTranscriptMessageV1.model_validate(fixture["stored_reply_with_citation"])
    assert "/knowledge?space=team&page=release-process#rollback-steps" in reply_msg.content
    event_page = fixture["event_stream_page"]
    WebTranscriptEventPageV1.model_validate(
        {
            "schema_version": event_page["schema_version"],
            "messages": event_page["messages"],
            "next_cursor": event_page["next_cursor"],
            "has_more": event_page["has_more"],
        }
    )
    WebChatThreadStatesV1.model_validate(
        {
            "schema_version": event_page["schema_version"],
            "threads_revision": event_page["threads_revision"],
            "busy_session_keys": event_page["busy_session_keys"],
            "open_request_session_keys": event_page["open_request_session_keys"],
            "working": event_page["working"],
            "coordination": event_page["coordination"],
        }
    )

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    gateway = _FakeGateway()
    gateway.delivery_repository = gateway.state_store.delivery_repository
    knowledge_calls: list[tuple[str, KnowledgeCommandPayload]] = []

    class _StubKnowledge:
        enabled = True

        async def run(self, context, payload: KnowledgeCommandPayload) -> KnowledgeCommandResultPayload:
            knowledge_calls.append((str(context.canonical_user_id or ""), payload))
            return KnowledgeCommandResultPayload(
                action=KnowledgeCommandAction.READ,
                page=KnowledgePageDetailPayload(
                    space=payload.space,
                    page=payload.page,
                    title="Canonical Release Process",
                    page_type="reference",
                    summary="",
                    tags=[],
                    revision=6,
                    status="active",
                    updated_at_utc="2026-04-01T10:00:00Z",
                    body="# Rollback steps\nRun the rollback playbook.",
                    display_body="# Rollback steps\nRun the rollback playbook.",
                    created_at_utc="2026-04-01T09:00:00Z",
                    shown_revision=payload.revision,
                    last_editor=KnowledgeEditorPayload(kind="person", label="You"),
                ),
            )

    gateway.knowledge = _StubKnowledge()
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        headers = await _signed_in(client)
        created = await client.post("/api/web-chat/sessions", headers=headers)
        assert created.status == 201
        session_info = (await created.json())["session"]
        session_key = session_info["session_key"]
        conversation_id = session_info["conversation_id"]

        # Route 1: New request using exact cross-language send_ask_request fixture shape.
        assert set(fixture["send_ask_request"].keys()) == {
            "session_key",
            "client_request_id",
            "message",
            "knowledge_view",
        }
        ask_body = dict(fixture["send_ask_request"])
        ask_body["session_key"] = session_key
        resp = await client.post("/api/web-chat/chat", headers=headers, json=ask_body)
        assert resp.status == 200
        body = await resp.json()
        assert body["knowledge_view_sent"] is True
        # C02: Gateway replaced browser-supplied title with KnowledgeService.read title.
        assert body["knowledge_view"]["title"] == "Canonical Release Process"
        assert len(knowledge_calls) == 1
        assert knowledge_calls[0][1].action is KnowledgeCommandAction.READ
        assert knowledge_calls[0][1].space == "team"
        assert knowledge_calls[0][1].page == "release-process"
        assert knowledge_calls[0][1].revision == 4
        dispatched_view = gateway.sent_user_messages[-1]["knowledge_view"]
        assert isinstance(dispatched_view, KnowledgeView)
        assert dispatched_view.page == "team/release-process"
        assert dispatched_view.revision == 4
        assert dispatched_view.title == "Canonical Release Process"
        assert dispatched_view.selection is not None
        assert dispatched_view.selection.text == "Run the rollback playbook before reopening writes."

        # C12: Retry with identical client_request_id returns existing exchange WITHOUT calling KnowledgeService.read.
        retry_resp = await client.post("/api/web-chat/chat", headers=headers, json=ask_body)
        assert retry_resp.status == 200
        assert len(knowledge_calls) == 1
        assert len(gateway.sent_user_messages) == 1

        # Route 2: Slash command ignores knowledge_view and does NO knowledge read (C06).
        cmd_body = dict(ask_body)
        cmd_body["client_request_id"] = "ask-cmd-1"
        cmd_body["message"] = "/help"
        cmd_resp = await client.post("/api/web-chat/chat", headers=headers, json=cmd_body)
        assert cmd_resp.status == 200
        cmd_json = await cmd_resp.json()
        assert cmd_json["knowledge_view_sent"] is False
        assert "knowledge_view" not in cmd_json
        assert cmd_json["messages"][0]["knowledge_view_summary"] is None
        assert len(knowledge_calls) == 1

        # Route 3: Progress query "?" ignores knowledge_view and does NO knowledge read (C06).
        prog_body = dict(ask_body)
        prog_body["client_request_id"] = "ask-prog-1"
        prog_body["message"] = "?"
        prog_resp = await client.post("/api/web-chat/chat", headers=headers, json=prog_body)
        assert prog_resp.status == 200
        prog_json = await prog_resp.json()
        assert prog_json["knowledge_view_sent"] is False
        assert gateway.sent_user_messages[-1].get("knowledge_view") is None
        assert len(knowledge_calls) == 1

        # Route 4: Answer to waiting question forwards canonical knowledge_view (C06).
        async def _waiting(sk: str) -> str | None:
            return "q-pending-1" if sk == session_key else None

        gateway.waiting_question_id_for_session = _waiting  # type: ignore[assignment]
        ans_body = dict(ask_body)
        ans_body["client_request_id"] = "ask-ans-1"
        ans_body["message"] = "This rollback paragraph"
        ans_resp = await client.post("/api/web-chat/chat", headers=headers, json=ans_body)
        assert ans_resp.status == 200
        ans_json = await ans_resp.json()
        assert ans_json["knowledge_view_sent"] is True
        assert ans_json["knowledge_view"]["title"] == "Canonical Release Process"
        assert len(knowledge_calls) == 2
        assert gateway.replies_to_pending[-1]["knowledge_view"] == dispatched_view
        ans_summary = ans_json["messages"][0]["knowledge_view_summary"]
        assert ans_summary is not None
        assert ans_summary["page"] == "team/release-process"
        assert ans_summary["revision"] == 4
        assert ans_summary["title"] == "Canonical Release Process"
        assert ans_summary["selection_char_count"] == len(
            "Run the rollback playbook before reopening writes."
        )
        assert "Run the rollback playbook" not in json.dumps(ans_summary)
        # Reloading the session transcript returns the stored display-only view summary (#360).
        reloaded_resp = await client.get(
            f"/api/web-chat/sessions/{session_key}/messages", headers=headers
        )
        assert reloaded_resp.status == 200
        reloaded_json = await reloaded_resp.json()
        reloaded_ans = next(
            m for m in reloaded_json["messages"] if m.get("client_request_id") == "ask-ans-1"
        )
        assert reloaded_ans["knowledge_view_summary"] == ans_summary

        # Route 5: Multipart upload + knowledge_view JSON string succeeds and forwards view with files.
        async def _no_waiting(_sk: str) -> str | None:
            return None

        gateway.waiting_question_id_for_session = _no_waiting  # type: ignore[assignment]
        form = FormData()
        form.add_field("session_key", session_key)
        form.add_field("conversation_id", conversation_id)
        form.add_field("client_request_id", "ask-upload-1")
        form.add_field("message", "Compare this file with the section")
        form.add_field("knowledge_view", json.dumps(fixture["send_ask_request"]["knowledge_view"]))
        form.add_field("file", b"notes", filename="notes.txt", content_type="text/plain")
        mp_resp = await client.post("/api/web-chat/chat", headers=headers, data=form)
        assert mp_resp.status == 200
        mp_json = await mp_resp.json()
        assert mp_json["knowledge_view_sent"] is True
        assert len(knowledge_calls) == 3
        assert gateway.sent_user_messages[-1]["knowledge_view"] == dispatched_view
        assert len(gateway.sent_user_messages[-1]["attachments"]) == 1


@pytest.mark.asyncio
async def test_web_chat_ask_knowledge_view_refusals_block_uploads_and_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """CP 4 (A5, C02, C12): invalid or unauthorized knowledge_view refuses cleanly before storing uploads or dispatching, without logging page text."""

    import logging
    from aiohttp import FormData
    from assistant_gateway.application.knowledge_pages import GatewayKnowledgeRefused
    from assistant_gateway.application.team_commands import TeamServicesNoAnswer

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    gateway = _FakeGateway()
    gateway.delivery_repository = gateway.state_store.delivery_repository
    knowledge_calls: list[object] = []
    next_behavior: dict[str, str] = {"mode": "ok"}

    class _RefusingKnowledge:
        @property
        def enabled(self) -> bool:
            return next_behavior.get("mode") != "disabled"

        async def run(self, context, payload):
            knowledge_calls.append(payload)
            mode = next_behavior.get("mode")
            if mode == "denied":
                raise GatewayKnowledgeRefused("authorization_denied", "You do not have access to that page.")
            if mode == "not_found":
                raise GatewayKnowledgeRefused("not_found", "team/secret-page has no revision 9.")
            if mode == "no_answer":
                raise TeamServicesNoAnswer("timed out")
            if mode == "wrong_revision":
                from custom_messages.contracts.control_v1 import (
                    KnowledgeCommandAction,
                    KnowledgeCommandResultPayload,
                    KnowledgeEditorPayload,
                    KnowledgePageDetailPayload,
                )
                return KnowledgeCommandResultPayload(
                    action=KnowledgeCommandAction.READ,
                    page=KnowledgePageDetailPayload(
                        space=payload.space,
                        page=payload.page,
                        title="Actual",
                        page_type="reference",
                        summary="",
                        tags=[],
                        revision=2,
                        status="active",
                        updated_at_utc="2026-04-01T10:00:00Z",
                        body="body",
                        display_body="body",
                        created_at_utc="2026-04-01T09:00:00Z",
                        shown_revision=2,
                        last_editor=KnowledgeEditorPayload(kind="person", label="You"),
                    ),
                )
            raise AssertionError(f"unexpected mode: {mode}")

    gateway.knowledge = _RefusingKnowledge()
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    secret_selection = "PRIVATE_DIARY_SECRET_TEXT_DO_NOT_LOG"
    secret_label = "PRIVATE_BLOCK_LABEL_DO_NOT_LOG"

    def _uploads_count() -> int:
        uploads_dir = config.instance_root_path / "runtime" / "attachments"
        if not uploads_dir.exists():
            return 0
        return sum(1 for p in uploads_dir.rglob("*") if p.is_file())

    async with TestClient(TestServer(app.build_app())) as client:
        # 1. Unauthenticated request refused with 401 before touching knowledge or dispatch.
        unauth = await client.post(
            "/api/web-chat/chat",
            json={
                "session_key": "s",
                "client_request_id": "unauth-1",
                "message": "Hi",
                "knowledge_view": {"page": "team/ops", "revision": 1},
            },
        )
        assert unauth.status == 401
        assert not knowledge_calls
        assert not gateway.sent_user_messages

        headers = await _signed_in(client)
        created = await client.post("/api/web-chat/sessions", headers=headers)
        session_info = (await created.json())["session"]
        session_key = session_info["session_key"]
        conversation_id = session_info["conversation_id"]

        # 2. Malformed / out-of-bounds views WITH file upload are refused with 400 before storing files or calling KnowledgeService.
        invalid_views = [
            "not-an-object",
            {"page": "team/ops", "revision": 1, "extra_field": "bad"},
            {
                "page": "personal/diary",
                "revision": 1,
                "blocks_in_view": [{"id": f"b{i}", "label": secret_label} for i in range(21)],
            },
            {
                "page": "personal/diary",
                "revision": 1,
                "selection": {
                    "text": secret_selection + ("x" * 4000),
                    "char_count": 4050,
                    "shortened": False,
                },
            },
            {
                "page": "personal/diary",
                "revision": 1,
                "selection": {
                    "text": f"{secret_selection}\ud800",
                    "char_count": len(secret_selection) + 1,
                    "shortened": False,
                },
            },
        ]
        with caplog.at_level(logging.WARNING):
            for idx, bad_view in enumerate(invalid_views):
                form = FormData()
                form.add_field("session_key", session_key)
                form.add_field("conversation_id", conversation_id)
                form.add_field("client_request_id", f"bad-view-{idx}")
                form.add_field("message", "Explain this")
                form.add_field("knowledge_view", json.dumps(bad_view, ensure_ascii=True))
                form.add_field("file", b"secret-file", filename="evidence.txt", content_type="text/plain")
                resp = await client.post("/api/web-chat/chat", headers=headers, data=form)
                assert resp.status == 400, (idx, await resp.text())
                assert (await resp.text()).strip()

            assert not knowledge_calls
            assert not gateway.sent_user_messages
            assert _uploads_count() == 0

            # 3. KnowledgeService refusals (403, 404, wrong revision 404, 503 disabled, 503 unavailable) block uploads & dispatch.
            valid_personal_view = {
                "page": "personal/diary",
                "revision": 9,
                "blocks_in_view": [{"id": "b1", "label": secret_label}],
                "selection": {
                    "text": secret_selection,
                    "char_count": len(secret_selection),
                    "shortened": False,
                },
            }
            for mode, expected_status in (
                ("denied", 403),
                ("not_found", 404),
                ("wrong_revision", 404),
                ("disabled", 503),
                ("no_answer", 503),
            ):
                next_behavior["mode"] = mode
                form = FormData()
                form.add_field("session_key", session_key)
                form.add_field("conversation_id", conversation_id)
                form.add_field("client_request_id", f"refused-{mode}")
                form.add_field("message", "Explain this")
                form.add_field("knowledge_view", json.dumps(valid_personal_view))
                form.add_field("file", b"secret-file", filename="evidence.txt", content_type="text/plain")
                resp = await client.post("/api/web-chat/chat", headers=headers, data=form)
                assert resp.status == expected_status, (mode, resp.status, await resp.text())
                assert (await resp.text()).strip()

        assert not gateway.sent_user_messages
        assert _uploads_count() == 0
        # C02: refusal logs must never contain selection text or block label text.
        assert secret_selection not in caplog.text
        assert secret_label not in caplog.text
        assert "event=web_chat_knowledge_view_invalid" in caplog.text
        assert "event=web_chat_knowledge_view_refused" in caplog.text


@pytest.mark.asyncio
async def test_web_chat_referenced_conversation_ids_routes_and_multipart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Web Chat forwards authorized referenced_conversation_ids on JSON, multipart, and answer routes, and ignores them on /help and '?'."""
    from custom_messages.contracts.conversation_reference_v1 import ConversationReferenceV1

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    gateway = _FakeGateway()
    gateway.delivery_repository = gateway.state_store.delivery_repository
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        headers = await _signed_in(client)
        s1 = (await (await client.post("/api/web-chat/sessions", headers=headers)).json())["session"]
        s2 = (await (await client.post("/api/web-chat/sessions", headers=headers)).json())["session"]
        session_key = s1["session_key"]
        conversation_id = s1["conversation_id"]
        owned_prior_cid = s2["conversation_id"]

        # 1. JSON new request forwards authorized referenced_conversation_ids.
        req_body = {
            "session_key": session_key,
            "conversation_id": conversation_id,
            "client_request_id": "ref-req-1",
            "message": "Compare with the other thread",
            "referenced_conversation_ids": [owned_prior_cid],
        }
        resp = await client.post("/api/web-chat/chat", headers=headers, json=req_body)
        assert resp.status == 200, await resp.text()
        body = await resp.json()
        assert body["referenced_conversations_sent"] is True
        assert tuple(gateway.sent_user_messages[-1]["referenced_conversations"]) == (
            ConversationReferenceV1(conversation_id=owned_prior_cid),
        )

        # 2. Slash command ignores referenced_conversation_ids cleanly.
        cmd_resp = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "session_key": session_key,
                "conversation_id": conversation_id,
                "client_request_id": "ref-cmd-1",
                "message": "/help",
                "referenced_conversation_ids": [owned_prior_cid],
            },
        )
        assert cmd_resp.status == 200
        assert (await cmd_resp.json())["referenced_conversations_sent"] is False

        # 3. Progress query "?" ignores referenced_conversation_ids cleanly.
        prog_resp = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "session_key": session_key,
                "conversation_id": conversation_id,
                "client_request_id": "ref-prog-1",
                "message": "?",
                "referenced_conversation_ids": [owned_prior_cid],
            },
        )
        assert prog_resp.status == 200
        assert (await prog_resp.json())["referenced_conversations_sent"] is False
        assert not gateway.sent_user_messages[-1].get("referenced_conversations")

        # 4. Waiting-question answer forwards authorized referenced_conversation_ids.
        async def _waiting(sk: str) -> str | None:
            return "q-pending-ref-1" if sk == session_key else None

        gateway.waiting_question_id_for_session = _waiting  # type: ignore[assignment]
        ans_resp = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "session_key": session_key,
                "conversation_id": conversation_id,
                "client_request_id": "ref-ans-1",
                "message": "Use that thread",
                "referenced_conversation_ids": [owned_prior_cid],
            },
        )
        assert ans_resp.status == 200
        assert (await ans_resp.json())["referenced_conversations_sent"] is True
        assert tuple(gateway.replies_to_pending[-1]["referenced_conversations"]) == (
            ConversationReferenceV1(conversation_id=owned_prior_cid),
        )

        # 5. Multipart upload + referenced_conversation_ids JSON string forwards both.
        async def _no_waiting(_sk: str) -> str | None:
            return None

        gateway.waiting_question_id_for_session = _no_waiting  # type: ignore[assignment]
        form = FormData()
        form.add_field("session_key", session_key)
        form.add_field("conversation_id", conversation_id)
        form.add_field("client_request_id", "ref-mp-1")
        form.add_field("message", "Compare file with prior thread")
        form.add_field("referenced_conversation_ids", json.dumps([owned_prior_cid]))
        form.add_field("file", b"notes", filename="notes.txt", content_type="text/plain")
        mp_resp = await client.post("/api/web-chat/chat", headers=headers, data=form)
        assert mp_resp.status == 200, await mp_resp.text()
        assert (await mp_resp.json())["referenced_conversations_sent"] is True
        assert tuple(gateway.sent_user_messages[-1]["referenced_conversations"]) == (
            ConversationReferenceV1(conversation_id=owned_prior_cid),
        )
        assert len(gateway.sent_user_messages[-1]["attachments"]) == 1


@pytest.mark.asyncio
async def test_web_chat_referenced_conversation_ids_refusals_block_uploads_and_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Gateway refuses invalid (400) and unauthorized/missing/inactive (uniform 403) thread references BEFORE saving uploads or dispatching."""
    import logging

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    gateway = _FakeGateway()
    gateway.delivery_repository = gateway.state_store.delivery_repository
    # Seed a foreign user's session in the same gateway session store.
    gateway.state_store.session_repository.create_session(
        session_key="web_chat:bob-secret",
        conversation_id="conv_bob_secret",
        manager_agent_id=config.manager.manager_agent_id,
        channel_name="web_chat",
        user_id="bob_user",
        chat_id="bob_chat",
        owner_canonical_user_id="user_bob_other",
    )
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    def _uploads_count() -> int:
        uploads_dir = config.instance_root_path / "runtime" / "attachments"
        if not uploads_dir.exists():
            return 0
        return sum(1 for p in uploads_dir.rglob("*") if p.is_file())

    async with TestClient(TestServer(app.build_app())) as client:
        # 1. Unauthenticated refused with 401.
        unauth = await client.post(
            "/api/web-chat/chat",
            json={
                "session_key": "s",
                "client_request_id": "unauth-ref-1",
                "message": "Hi",
                "referenced_conversation_ids": ["conv_bob_secret"],
            },
        )
        assert unauth.status == 401

        headers = await _signed_in(client)
        s1 = (await (await client.post("/api/web-chat/sessions", headers=headers)).json())["session"]
        s2 = (await (await client.post("/api/web-chat/sessions", headers=headers)).json())["session"]
        session_key = s1["session_key"]
        conversation_id = s1["conversation_id"]
        owned_prior_cid = s2["conversation_id"]

        # 2. Invalid payloads (not a list, self-reference, duplicates, >5) -> HTTP 400 BEFORE storing uploads.
        invalid_payloads = [
            "not-a-list",
            [conversation_id],  # self-reference
            [owned_prior_cid, owned_prior_cid],  # duplicate
            ["c1", "c2", "c3", "c4", "c5", "c6"],  # >5 cap
        ]
        for idx, bad_ids in enumerate(invalid_payloads):
            form = FormData()
            form.add_field("session_key", session_key)
            form.add_field("conversation_id", conversation_id)
            form.add_field("client_request_id", f"bad-ref-{idx}")
            form.add_field("message", "Test invalid refs")
            form.add_field("referenced_conversation_ids", json.dumps(bad_ids))
            form.add_field("file", b"secret-upload", filename="evidence.txt", content_type="text/plain")
            resp = await client.post("/api/web-chat/chat", headers=headers, data=form)
            assert resp.status == 400, (idx, resp.status, await resp.text())

        # 3. Foreign thread vs nonexistent thread -> IDENTICAL HTTP 403 body (zero existence leak) + audit log + zero uploads!
        with caplog.at_level(logging.WARNING):
            foreign_form = FormData()
            foreign_form.add_field("session_key", session_key)
            foreign_form.add_field("conversation_id", conversation_id)
            foreign_form.add_field("client_request_id", "refused-foreign")
            foreign_form.add_field("message", "Read Bob's thread")
            foreign_form.add_field("referenced_conversation_ids", json.dumps(["conv_bob_secret"]))
            foreign_form.add_field("file", b"secret-upload", filename="evidence.txt", content_type="text/plain")
            foreign_resp = await client.post("/api/web-chat/chat", headers=headers, data=foreign_form)
            foreign_body = await foreign_resp.text()

            missing_form = FormData()
            missing_form.add_field("session_key", session_key)
            missing_form.add_field("conversation_id", conversation_id)
            missing_form.add_field("client_request_id", "refused-missing")
            missing_form.add_field("message", "Read missing thread")
            missing_form.add_field("referenced_conversation_ids", json.dumps(["conv_does_not_exist_999"]))
            missing_form.add_field("file", b"secret-upload", filename="evidence.txt", content_type="text/plain")
            missing_resp = await client.post("/api/web-chat/chat", headers=headers, data=missing_form)
            missing_body = await missing_resp.text()

            assert foreign_resp.status == 403
            assert missing_resp.status == 403
            assert foreign_body == missing_body
            assert "conv_bob_secret" not in foreign_body
            assert "event=referenced_conversation_access_refused" in caplog.text

            # 4. Inactive standing -> same uniform HTTP 403 BEFORE storing uploads!
            monkeypatch.setattr(app.application.identity, "is_web_chat_user_active", lambda _owner: False)
            inactive_form = FormData()
            inactive_form.add_field("session_key", session_key)
            inactive_form.add_field("conversation_id", conversation_id)
            inactive_form.add_field("client_request_id", "refused-inactive")
            inactive_form.add_field("message", "Read own thread while disabled")
            inactive_form.add_field("referenced_conversation_ids", json.dumps([owned_prior_cid]))
            inactive_form.add_field("file", b"secret-upload", filename="evidence.txt", content_type="text/plain")
            inactive_resp = await client.post("/api/web-chat/chat", headers=headers, data=inactive_form)
            assert inactive_resp.status == 403
            assert await inactive_resp.text() == foreign_body

        assert not gateway.sent_user_messages
        assert _uploads_count() == 0


@pytest.mark.asyncio
async def test_web_chat_module_assets_allowlist_covers_every_relative_import_from_chat_js(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every relative JS/MJS module imported transitively from chat.js is listed in WEB_CHAT_MODULE_ASSETS and served HTTP 200."""
    from assistant_gateway.interactive_apps.website_support import (
        ONBOARDING_ASSET_ROOT,
        WEB_CHAT_MODULE_ASSETS,
    )

    import_re = re.compile(r"""(?:from|import)\s+["']\./([^"']+\.(?:mjs|js))["']""")
    discovered: set[str] = set()
    queue: list[str] = ["chat.js"]
    visited: set[str] = set()

    while queue:
        current = queue.pop()
        if current in visited:
            continue
        visited.add(current)
        path = ONBOARDING_ASSET_ROOT / current
        assert path.exists(), f"Missing Web Chat asset referenced by import graph: {current}"
        content = path.read_text(encoding="utf-8")
        for match in import_re.finditer(content):
            imported = match.group(1)
            discovered.add(imported)
            if imported not in visited:
                queue.append(imported)

    assert "chat_thread_references.mjs" in discovered
    missing_from_allowlist = sorted(discovered - set(WEB_CHAT_MODULE_ASSETS))
    assert not missing_from_allowlist, (
        f"Web Chat module(s) imported by chat.js missing from WEB_CHAT_MODULE_ASSETS: {missing_from_allowlist}"
    )

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    gateway = _FakeGateway()
    gateway.delivery_repository = gateway.state_store.delivery_repository
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        resp = await client.get("/chat_thread_references.mjs")
        assert resp.status == 200
        body = await resp.text()
        assert "createThreadReferenceState" in body


@pytest.mark.asyncio
async def test_web_chat_ask_fixture_enforces_real_knowledge_service_permissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CP 4 (A5): real KnowledgeService read checks allow the owner's readable page/revision and refuse another person's personal page or missing revision."""

    from assistant_gateway.application.knowledge_pages import GatewayKnowledgeRefused
    from custom_messages.contracts.control_v1 import (
        KnowledgeCommandAction,
        KnowledgeCommandPayload,
        KnowledgeCommandResultPayload,
        KnowledgeEditorPayload,
        KnowledgePageDetailPayload,
    )
    from knowledge_base.service import DraftInput, KnowledgeActor, KnowledgeError, KnowledgeService
    from runtime_settings.knowledge import KnowledgeSettings
    from storage.knowledge_repository import SqliteKnowledgeRepository
    from ua_kernel.knowledge.vocabulary import ActorKind

    repo = SqliteKnowledgeRepository(str(tmp_path / "kb.db"))
    kb = KnowledgeService(repo, settings=KnowledgeSettings())
    alice = KnowledgeActor(
        kind=ActorKind.PERSON,
        actor_id="person_alice",
        team_id="team_alpha",
        work_person_id="person_alice",
    )
    bob = KnowledgeActor(
        kind=ActorKind.PERSON,
        actor_id="person_bob",
        team_id="team_alpha",
        work_person_id="person_bob",
    )

    # Seed team/release-process up to revision 4 and Alice's personal/diary at revision 1.
    created_team = kb.write(
        alice,
        "team/release-process",
        DraftInput(
            title="Release Process (Server Title)",
            body="# Rollback steps\nRun the rollback playbook before reopening writes.",
        ),
        base_revision=0,
    )
    for rev in range(1, 4):
        kb.write(
            alice,
            "team/release-process",
            DraftInput(
                title="Release Process (Server Title)",
                body=f"# Rollback steps\nRevision {rev + 1}: Run the rollback playbook before reopening writes.",
            ),
            base_revision=rev,
        )
    assert created_team.page is not None
    assert created_team.page.slug == "release-process"
    kb.write(
        alice,
        "personal/diary",
        DraftInput(
            title="Alice Private Diary",
            body="Private note for Alice only.",
        ),
        base_revision=0,
    )

    class _RealKnowledgeAdapter:
        enabled = True

        async def run(self, context, payload: KnowledgeCommandPayload) -> KnowledgeCommandResultPayload:
            person_id = str(context.canonical_user_id or "")
            actor = KnowledgeActor(
                kind=ActorKind.PERSON,
                actor_id=person_id,
                team_id="team_alpha",
                work_person_id=person_id,
            )
            try:
                view = kb.read(actor, f"{payload.space}/{payload.page}", revision=payload.revision)
            except KnowledgeError as exc:
                raise GatewayKnowledgeRefused(exc.code, exc.message) from exc
            shown_rev = view.revision.revision if view.revision is not None else view.page.revision
            shown_title = view.revision.title if view.revision is not None else view.page.title
            shown_body = view.revision.body if view.revision is not None else view.page.body
            return KnowledgeCommandResultPayload(
                action=KnowledgeCommandAction.READ,
                page=KnowledgePageDetailPayload(
                    space=view.page.space.value,
                    page=view.page.slug,
                    title=shown_title,
                    page_type=view.page.page_type,
                    summary=view.page.summary,
                    tags=list(view.page.tags),
                    revision=view.page.revision,
                    status=view.page.status.value,
                    updated_at_utc=view.page.updated_at_utc,
                    body=shown_body,
                    display_body=shown_body,
                    created_at_utc=view.page.created_at_utc,
                    shown_revision=shown_rev,
                    last_editor=KnowledgeEditorPayload(kind="person", label="You"),
                ),
            )

    config = _config(tmp_path)
    config.user.canonical_user_id = bob.work_person_id
    _enable_web_chat(config, monkeypatch)
    gateway = _FakeGateway()
    gateway.knowledge = _RealKnowledgeAdapter()
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    fixture_path = Path(__file__).resolve().parent / "fixtures" / "knowledge_ask_wire.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    async with TestClient(TestServer(app.build_app())) as client:
        headers = await _signed_in(client)
        created = await client.post("/api/web-chat/sessions", headers=headers)
        session_info = (await created.json())["session"]
        session_key = session_info["session_key"]
        conversation_id = session_info["conversation_id"]

        # 1. Bob CAN read team/release-process at revision 4; server title replaces client title.
        ok_body = dict(fixture["send_ask_request"])
        ok_body["session_key"] = session_key
        resp_ok = await client.post("/api/web-chat/chat", headers=headers, json=ok_body)
        assert resp_ok.status == 200
        ok_json = await resp_ok.json()
        assert ok_json["knowledge_view_sent"] is True
        assert ok_json["knowledge_view"]["title"] == "Release Process (Server Title)"
        assert gateway.sent_user_messages[-1]["knowledge_view"].title == "Release Process (Server Title)"

        # 2. Bob CANNOT read Alice's personal/diary page -> refused by real KnowledgeService, nothing dispatched.
        personal_body = {
            "session_key": session_key,
            "conversation_id": conversation_id,
            "client_request_id": "bob-reads-alice-diary",
            "message": "Summarize this",
            "knowledge_view": {"page": "personal/diary", "revision": 1},
        }
        resp_personal = await client.post("/api/web-chat/chat", headers=headers, json=personal_body)
        assert resp_personal.status == 404
        assert len(gateway.sent_user_messages) == 1

        # 3. Bob CANNOT reference non-existent revision 99 of team/release-process -> 404, nothing dispatched.
        bad_rev_body = {
            "session_key": session_key,
            "conversation_id": conversation_id,
            "client_request_id": "bob-bad-rev",
            "message": "Summarize rev 99",
            "knowledge_view": {"page": "team/release-process", "revision": 99},
        }
        resp_bad_rev = await client.post("/api/web-chat/chat", headers=headers, json=bad_rev_body)
        assert resp_bad_rev.status == 404
        assert "revision 99" in (await resp_bad_rev.text())
        assert len(gateway.sent_user_messages) == 1


class _MultiUserKnowledgeStatefulFakeGateway(_StatefulFakeGateway):
    """Multi-user real-store gateway test harness for Ask thread resolution (C49)."""

    def __init__(
        self,
        state_store: GatewayStateStore,
        tokens: dict[str, tuple[str, str]],
        *,
        knowledge_enabled: bool = True,
    ) -> None:
        super().__init__(state_store)
        self._tokens = dict(tokens)
        self.knowledge = SimpleNamespace(enabled=knowledge_enabled)

    def resolve_web_user_token(self, raw_token: str):
        entry = self._tokens.get(raw_token)
        if entry is None:
            return None
        canonical_user_id, display_name = entry
        return SimpleNamespace(
            user=SimpleNamespace(
                canonical_user_id=canonical_user_id,
                display_name=display_name,
            )
        )


async def _sign_in_browser_with_csrf(
    client: TestClient,
    token: str,
) -> tuple[dict[str, str], dict[str, str]]:
    """Sign in via /api/web-chat/auth and return (read_headers, write_headers)."""

    auth = await client.post("/api/web-chat/auth", json={"token": token})
    assert auth.status == 200, await auth.text()
    auth_body = await auth.json()
    cookie_val = auth.cookies["ua_web_chat_session"].value
    # Clear the shared aiohttp cookie jar so explicit per-person Cookie headers stay isolated.
    client.session.cookie_jar.clear()
    csrf = auth_body["permission_csrf_token"]
    origin = f"http://{client.host}:{client.port}"
    read_headers = {"Cookie": f"ua_web_chat_session={cookie_val}"}
    write_headers = {
        **read_headers,
        "Origin": origin,
        "Sec-Fetch-Site": "same-origin",
        "X-UA-Permission-CSRF": csrf,
    }
    return read_headers, write_headers


@pytest.mark.asyncio
async def test_knowledge_ask_thread_multi_person_archived_beyond_100_display_rename_and_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C49: real-store server-side Ask thread works per person, reopens archived, beats 100-row cap, keeps old name, and disambiguates collisions."""

    from assistant_gateway.application.website_services import knowledge_ask_thread_code

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    tokens = {
        "tok_alice_1": ("user_alice_1", "Alice"),
        "tok_alice_1_renamed": ("user_alice_1", "Alice Renamed"),
        "tok_bob": ("user_bob", "Bob"),
        "tok_alice_2": ("user_alice_2", "Alice"),
    }
    gateway = _MultiUserKnowledgeStatefulFakeGateway(store, tokens)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        alice1_read, alice1_write = await _sign_in_browser_with_csrf(client, "tok_alice_1")
        bob_read, bob_write = await _sign_in_browser_with_csrf(client, "tok_bob")
        alice2_read, alice2_write = await _sign_in_browser_with_csrf(client, "tok_alice_2")

        # 1. Read-only GET before creation returns session=None and creates no rows.
        pre_get = await client.get("/api/web-chat/knowledge/ask-thread", headers=alice1_read)
        assert pre_get.status == 200
        pre_body = await pre_get.json()
        assert pre_body["session"] is None
        assert pre_body["canonical_user_id"] == "user_alice_1"
        assert store.list_sessions(owner_canonical_user_id="user_alice_1") == []

        # 2. Person A (Alice 1) creates her Ask thread; spoofed body owner/display_name are ignored.
        a1_post = await client.post(
            "/api/web-chat/knowledge/ask-thread",
            headers=alice1_write,
            json={"owner_canonical_user_id": "user_bob", "display_name": "Spoofed"},
        )
        assert a1_post.status == 201
        a1_body = await a1_post.json()
        assert a1_body["created"] is True
        assert a1_body["reopened"] is False
        assert a1_body["canonical_user_id"] == "user_alice_1"
        a1_key = a1_body["session"]["session_key"]
        assert a1_body["session"]["session_alias"] == "Ask · Knowledge · Alice"
        assert store.get_session(a1_key).owner_canonical_user_id == "user_alice_1"

        # 3. Person B (Bob) creates his own Ask thread without conflicting with Alice 1.
        bob_post = await client.post(
            "/api/web-chat/knowledge/ask-thread",
            headers=bob_write,
            json={},
        )
        assert bob_post.status == 201
        bob_body = await bob_post.json()
        bob_key = bob_body["session"]["session_key"]
        assert bob_key != a1_key
        assert bob_body["session"]["session_alias"] == "Ask · Knowledge · Bob"
        assert store.get_session(bob_key).owner_canonical_user_id == "user_bob"

        # 4. Person C (Alice 2, same display name 'Alice') collides on base alias -> gets stable person code.
        a2_post = await client.post(
            "/api/web-chat/knowledge/ask-thread",
            headers=alice2_write,
            json={},
        )
        assert a2_post.status == 201
        a2_body = await a2_post.json()
        a2_key = a2_body["session"]["session_key"]
        expected_a2_alias = f"Ask · Knowledge · Alice · {knowledge_ask_thread_code('user_alice_2')}"
        assert a2_body["session"]["session_alias"] == expected_a2_alias
        assert a2_key not in {a1_key, bob_key}

        # Second call by Alice 2 reuses her exact suffixed thread.
        a2_again = await client.post(
            "/api/web-chat/knowledge/ask-thread",
            headers=alice2_write,
            json={},
        )
        assert a2_again.status == 200
        a2_again_body = await a2_again.json()
        assert a2_again_body["created"] is False
        assert a2_again_body["session"]["session_key"] == a2_key
        assert a2_again_body["session"]["session_alias"] == expected_a2_alias

        # 5. Archiving Alice 1's Ask thread via the real archive route: GET sees None, POST reopens it.
        archive_resp = await client.post(
            f"/api/web-chat/sessions/{a1_key}/archive",
            headers=alice1_read,
        )
        assert archive_resp.status == 200
        assert store.get_session(a1_key).status == "archived"

        after_archive_get = await client.get("/api/web-chat/knowledge/ask-thread", headers=alice1_read)
        assert after_archive_get.status == 200
        assert (await after_archive_get.json())["session"] is None

        reopen_post = await client.post(
            "/api/web-chat/knowledge/ask-thread",
            headers=alice1_write,
            json={},
        )
        assert reopen_post.status == 200
        reopen_body = await reopen_post.json()
        assert reopen_body["created"] is False
        assert reopen_body["reopened"] is True
        assert reopen_body["session"]["session_key"] == a1_key
        assert reopen_body["session"]["session_alias"] == "Ask · Knowledge · Alice"
        assert store.get_session(a1_key).status == "active"

        # 6. Beyond the 100 most recent Web Chat threads: Bob adds 105 newer sessions; Ask still finds Bob's original thread.
        for idx in range(105):
            store.create_session(
                session_key=f"website:web-chat:bob-extra-{idx:03d}",
                conversation_id=f"conv-bob-extra-{idx:03d}",
                manager_agent_id="manager_1",
                channel_name="website",
                user_id="user_bob",
                chat_id="web-chat",
                owner_canonical_user_id="user_bob",
            )
        bob_list = await client.get("/api/web-chat/sessions", headers=bob_read)
        assert bob_list.status == 200
        listed_keys = {item["session_key"] for item in (await bob_list.json())["sessions"]}
        assert len(listed_keys) == 100
        assert bob_key not in listed_keys

        bob_get_after_100 = await client.get("/api/web-chat/knowledge/ask-thread", headers=bob_read)
        assert bob_get_after_100.status == 200
        assert (await bob_get_after_100.json())["session"]["session_key"] == bob_key

        bob_post_after_100 = await client.post(
            "/api/web-chat/knowledge/ask-thread",
            headers=bob_write,
            json={},
        )
        assert bob_post_after_100.status == 200
        bob_post_after_100_body = await bob_post_after_100.json()
        assert bob_post_after_100_body["created"] is False
        assert bob_post_after_100_body["session"]["session_key"] == bob_key
        assert bob_post_after_100_body["session"]["session_alias"] == "Ask · Knowledge · Bob"

        # 7. Display name change: Alice 1 signs in as 'Alice Renamed' -> existing Ask thread keeps 'Ask · Knowledge · Alice'.
        _, alice1_renamed_write = await _sign_in_browser_with_csrf(client, "tok_alice_1_renamed")
        renamed_post = await client.post(
            "/api/web-chat/knowledge/ask-thread",
            headers=alice1_renamed_write,
            json={},
        )
        assert renamed_post.status == 200
        renamed_body = await renamed_post.json()
        assert renamed_body["created"] is False
        assert renamed_body["session"]["session_key"] == a1_key
        assert renamed_body["session"]["session_alias"] == "Ask · Knowledge · Alice"

        # GET for Alice 2 still returns only Alice 2's own thread.
        a2_get = await client.get("/api/web-chat/knowledge/ask-thread", headers=alice2_read)
        assert a2_get.status == 200
        assert (await a2_get.json())["session"]["session_key"] == a2_key


@pytest.mark.asyncio
async def test_knowledge_ask_thread_concurrent_creates_adopt_one_thread_real_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C49: concurrent POSTs hitting SQLite UNIQUE(session_alias) converge cleanly with zero orphan rows."""

    import asyncio
    import threading
    from assistant_gateway.application.website_services import knowledge_ask_thread_code

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    tokens = {
        "tok_alice": ("user_alice", "Alice"),
        "tok_clara_1": ("user_clara_1", "Clara"),
        "tok_clara_2": ("user_clara_2", "Clara"),
    }
    gateway = _MultiUserKnowledgeStatefulFakeGateway(store, tokens)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    # Synchronize the first two concurrent create_session calls right before INSERT
    # so both requests pass the pre-checks and genuinely race on SQLite's UNIQUE constraint.
    from ua_kernel.gateway_domain.sessions import SessionAliasAlreadyExistsError

    barrier_holder: dict[str, threading.Barrier | None] = {"barrier": threading.Barrier(2, timeout=5)}
    barrier_lock = threading.Lock()
    barrier_hits = {"count": 0}
    alias_conflicts = {"count": 0}
    real_create_session = store.session_repository.create_session

    def _synchronized_create_session(*args, **kwargs):
        with barrier_lock:
            active_barrier = barrier_holder["barrier"]
            should_wait = active_barrier is not None and barrier_hits["count"] < 2
            if should_wait:
                barrier_hits["count"] += 1
        if should_wait and active_barrier is not None:
            active_barrier.wait()
        try:
            return real_create_session(*args, **kwargs)
        except SessionAliasAlreadyExistsError:
            with barrier_lock:
                alias_conflicts["count"] += 1
            raise

    monkeypatch.setattr(store.session_repository, "create_session", _synchronized_create_session)

    async with TestClient(TestServer(app.build_app())) as client:
        # Subcase A1: same person (two tabs) racing on first Ask create via HTTP ->
        # per-owner lock serializes both requests cleanly to ONE thread, zero orphans (C01).
        with barrier_lock:
            barrier_holder["barrier"] = None
        _, tab1_headers = await _sign_in_browser_with_csrf(client, "tok_alice")
        _, tab2_headers = await _sign_in_browser_with_csrf(client, "tok_alice")

        r1, r2 = await asyncio.gather(
            client.post("/api/web-chat/knowledge/ask-thread", headers=tab1_headers, json={}),
            client.post("/api/web-chat/knowledge/ask-thread", headers=tab2_headers, json={}),
        )
        assert sorted([r1.status, r2.status]) == [200, 201]
        b1, b2 = await r1.json(), await r2.json()
        assert b1["session"]["session_key"] == b2["session"]["session_key"]
        assert b1["session"]["session_alias"] == "Ask · Knowledge · Alice"
        assert b2["session"]["session_alias"] == "Ask · Knowledge · Alice"
        assert sorted([b1["created"], b2["created"]]) == [False, True]
        alice_rows = store.list_sessions(owner_canonical_user_id="user_alice")
        assert len(alice_rows) == 1
        assert alice_rows[0].session_key == b1["session"]["session_key"]

        # Subcase A2: service-level race (e.g. two processes bypassing the per-owner asyncio lock)
        # still converges via SQLite UNIQUE(session_alias) with zero orphan rows (C49).
        with barrier_lock:
            barrier_holder["barrier"] = threading.Barrier(2, timeout=5)
            barrier_hits["count"] = 0
            alias_conflicts["count"] = 0

        s1, s2 = await asyncio.gather(
            asyncio.to_thread(
                app.application.sessions.find_or_create_knowledge_ask_session,
                owner_canonical_user_id="user_alice_race",
                display_name="Alice Race",
            ),
            asyncio.to_thread(
                app.application.sessions.find_or_create_knowledge_ask_session,
                owner_canonical_user_id="user_alice_race",
                display_name="Alice Race",
            ),
        )
        assert alias_conflicts["count"] == 1
        assert s1.session.session_key == s2.session.session_key
        assert sorted([s1.created, s2.created]) == [False, True]
        assert len(store.list_sessions(owner_canonical_user_id="user_alice_race")) == 1

        # Subcase B: two different people both named 'Clara' racing simultaneously -> one gets base name,
        # the other hits SQLite UNIQUE conflict, re-reads own sessions (None), and creates coded suffix.
        with barrier_lock:
            barrier_holder["barrier"] = threading.Barrier(2, timeout=5)
            barrier_hits["count"] = 0
            alias_conflicts["count"] = 0

        _, clara1_headers = await _sign_in_browser_with_csrf(client, "tok_clara_1")
        _, clara2_headers = await _sign_in_browser_with_csrf(client, "tok_clara_2")

        rc1, rc2 = await asyncio.gather(
            client.post("/api/web-chat/knowledge/ask-thread", headers=clara1_headers, json={}),
            client.post("/api/web-chat/knowledge/ask-thread", headers=clara2_headers, json={}),
        )
        assert rc1.status == 201
        assert rc2.status == 201
        assert alias_conflicts["count"] == 1
        bc1, bc2 = await rc1.json(), await rc2.json()
        assert bc1["session"]["session_key"] != bc2["session"]["session_key"]
        aliases = {
            "user_clara_1": bc1["session"]["session_alias"],
            "user_clara_2": bc2["session"]["session_alias"],
        }
        assert "Ask · Knowledge · Clara" in aliases.values()
        suffixed_user = next(u for u, a in aliases.items() if a != "Ask · Knowledge · Clara")
        assert aliases[suffixed_user] == f"Ask · Knowledge · Clara · {knowledge_ask_thread_code(suffixed_user)}"
        assert len(store.list_sessions(owner_canonical_user_id="user_clara_1")) == 1
        assert len(store.list_sessions(owner_canonical_user_id="user_clara_2")) == 1


@pytest.mark.asyncio
async def test_knowledge_ask_thread_cannot_be_blocked_by_teammate_alias_squatting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F6: Renaming into the reserved 'Ask · Knowledge' prefix is refused, and pre-claiming every deterministic candidate still lets the victim create an Ask thread."""

    from assistant_gateway.application.website_services import _knowledge_ask_alias_candidates

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _MultiUserKnowledgeStatefulFakeGateway(
        store,
        {
            "tok_mallory": ("user_mallory", "Mallory"),
            "tok_alice": ("user_alice", "Alice"),
        },
        knowledge_enabled=True,
    )
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        _, mallory_headers = await _sign_in_browser_with_csrf(client, "tok_mallory")
        _, alice_headers = await _sign_in_browser_with_csrf(client, "tok_alice")

        # 1. Mallory cannot manually rename a regular thread into the reserved Ask prefix.
        created = await client.post("/api/web-chat/sessions", headers=mallory_headers, json={})
        assert created.status in (200, 201)
        mallory_key = (await created.json())["session"]["session_key"]

        rename_resp = await client.patch(
            f"/api/web-chat/sessions/{mallory_key}",
            headers=mallory_headers,
            json={"session_alias": "Ask · Knowledge · Alice"},
        )
        assert rename_resp.status == 400
        assert "reserved" in (await rename_resp.text()).lower()

        # 2. Even if every deterministic candidate for Alice is already owned by Mallory in the store,
        # Alice's Ask thread creation falls back to an unpredictable code and succeeds.
        candidates = _knowledge_ask_alias_candidates("user_alice", "Alice")
        assert len(candidates) >= 11
        for idx, candidate in enumerate(candidates):
            store.create_session(
                session_key=f"web:squat-{idx}",
                conversation_id=f"conv-squat-{idx}",
                channel_name="website",
                user_id="user_mallory",
                chat_id="web-chat",
                thread_id=None,
                manager_agent_id="team_architect",
                owner_canonical_user_id="user_mallory",
                session_alias=candidate,
            )

        alice_resp = await client.post(
            "/api/web-chat/knowledge/ask-thread",
            headers=alice_headers,
            json={},
        )
        assert alice_resp.status == 201
        alice_body = await alice_resp.json()
        assert alice_body["created"] is True
        alice_alias = alice_body["session"]["session_alias"]
        assert alice_alias.startswith("Ask · Knowledge · Alice · ")
        assert alice_alias not in candidates

        # Subsequent GET and POST return Alice's existing Ask thread cleanly.
        alice_get = await client.get("/api/web-chat/knowledge/ask-thread", headers=alice_headers)
        assert alice_get.status == 200
        assert (await alice_get.json())["session"]["session_key"] == alice_body["session"]["session_key"]


@pytest.mark.asyncio
async def test_knowledge_ask_thread_auth_csrf_origin_and_knowledge_off_enforcement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C49: /api/web-chat/knowledge/ask-thread enforces cookie auth, CSRF/Origin on POST, registered user, and knowledge.enabled."""

    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _MultiUserKnowledgeStatefulFakeGateway(
        store,
        {"tok_alice": ("user_alice", "Alice")},
        knowledge_enabled=True,
    )
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        # 1. Unauthenticated requests -> 401.
        assert (await client.get("/api/web-chat/knowledge/ask-thread")).status == 401
        assert (await client.post("/api/web-chat/knowledge/ask-thread", json={})).status == 401

        read_headers, write_headers = await _sign_in_browser_with_csrf(client, "tok_alice")

        # 2. Missing or wrong CSRF token on POST -> 403.
        no_csrf = {k: v for k, v in write_headers.items() if k != "X-UA-Permission-CSRF"}
        assert (await client.post("/api/web-chat/knowledge/ask-thread", headers=no_csrf, json={})).status == 403
        bad_csrf = {**write_headers, "X-UA-Permission-CSRF": "wrong-token"}
        assert (await client.post("/api/web-chat/knowledge/ask-thread", headers=bad_csrf, json={})).status == 403

        # 3. Cross-origin POST -> 403.
        bad_origin = {**write_headers, "Origin": "https://evil.example"}
        assert (await client.post("/api/web-chat/knowledge/ask-thread", headers=bad_origin, json={})).status == 403

        # 4. Non-cookie Authorization header -> 403.
        auth_hdr = {**read_headers, "Authorization": "Bearer something"}
        assert (await client.get("/api/web-chat/knowledge/ask-thread", headers=auth_hdr)).status == 403

        # 5. Unbound (non-registered) bootstrap session -> 403.
        config_unbound = _config(tmp_path / "unbound")
        config_unbound.user.canonical_user_id = None
        _enable_web_chat(config_unbound, monkeypatch)
        unbound_app = InternalWebsiteInteractiveApp(config_unbound, gateway=gateway, bridge=SimpleNamespace())
        async with TestClient(TestServer(unbound_app.build_app())) as unbound_client:
            unbound_read, unbound_write = await _sign_in_browser_with_csrf(unbound_client, "uaweb_test_token")
            assert (await unbound_client.get("/api/web-chat/knowledge/ask-thread", headers=unbound_read)).status == 403
            assert (
                await unbound_client.post("/api/web-chat/knowledge/ask-thread", headers=unbound_write, json={})
            ).status == 403

        # 6. Disabled knowledge base -> 503 knowledge_off.
        gateway.knowledge.enabled = False
        off_get = await client.get("/api/web-chat/knowledge/ask-thread", headers=read_headers)
        assert off_get.status == 503
        assert (await off_get.json())["error"]["code"] == "knowledge_off"
        off_post = await client.post("/api/web-chat/knowledge/ask-thread", headers=write_headers, json={})
        assert off_post.status == 503
        assert (await off_post.json())["error"]["code"] == "knowledge_off"
        assert store.list_sessions(owner_canonical_user_id="user_alice") == []


@pytest.mark.asyncio
async def test_browser_bootstrap_attachment_route_refuses_orphaned_owned_attachment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C43: Unbound browser bootstrap session gets 404 on an orphaned attachment owned by a registered user."""

    import hashlib

    config = _config(tmp_path)
    config.user.canonical_user_id = None
    _enable_web_chat(config, monkeypatch)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _StatefulFakeGateway(store)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    uploads_dir = config.layout.uploads_dir
    uploads_dir.mkdir(parents=True, exist_ok=True)

    owned_bytes = b"owned private file"
    owned_path = uploads_dir / "owned-orphan.txt"
    owned_path.write_bytes(owned_bytes)
    store.delivery_repository.upsert_attachment(
        attachment_id="att_owned_orphan",
        session_key="website:web-chat:deleted-thread",
        conversation_id=None,
        correlation_id=None,
        filename="owned-orphan.txt",
        content_type="text/plain",
        kind="document",
        size_bytes=len(owned_bytes),
        sha256=hashlib.sha256(owned_bytes).hexdigest(),
        local_path=str(owned_path),
        expires_at=None,
        owner_canonical_user_id="user_alice",
    )

    unowned_bytes = b"legacy unowned file"
    unowned_path = uploads_dir / "unowned-orphan.txt"
    unowned_path.write_bytes(unowned_bytes)
    store.delivery_repository.upsert_attachment(
        attachment_id="att_unowned_orphan",
        session_key="website:web-chat:deleted-legacy",
        conversation_id=None,
        correlation_id=None,
        filename="unowned-orphan.txt",
        content_type="text/plain",
        kind="document",
        size_bytes=len(unowned_bytes),
        sha256=hashlib.sha256(unowned_bytes).hexdigest(),
        local_path=str(unowned_path),
        expires_at=None,
        owner_canonical_user_id=None,
    )

    async with TestClient(TestServer(app.build_app())) as client:
        bootstrap_headers = await _signed_in(client, "uaweb_test_token")
        owned_resp = await client.get(
            "/api/web-chat/attachments/att_owned_orphan",
            headers=bootstrap_headers,
        )
        unowned_resp = await client.get(
            "/api/web-chat/attachments/att_unowned_orphan",
            headers=bootstrap_headers,
        )
        unowned_body = await unowned_resp.read()

    assert owned_resp.status == 404
    assert unowned_resp.status == 200
    assert unowned_body == unowned_bytes


