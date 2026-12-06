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

from assistant_gateway.config import (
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
from mcp_control.hosting import HostedMCPStartError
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
            parallel_thread=False,
        )

    async def waiting_question_id_for_session(self, session_key: str):
        return self.waiting_question if session_key == "pending_session" else None

    async def reply_to_pending_query(
        self, *, session_key: str, task_query_id: str, response_text: str, replied_message=None, attachments=None
    ):
        self.answer_attachments.append(list(attachments or []))
        self.replies_to_pending.append(
            {
                "session_key": session_key,
                "task_query_id": task_query_id,
                "response_text": response_text,
            }
        )
        return GatewayApplicationResponse(
            text=f"Pending reply: {response_text}",
            conversation_id="conv_pending",
            correlation_id="corr_pending",
            task_id="task_pending",
        )

    async def send_user_message(self, text: str, **kwargs):
        self.sent_user_messages.append({"text": text, **kwargs})
        return SimpleNamespace(
            text=f"Reply: {text}",
            conversation_id=kwargs.get("conversation_id") or "conv_reply",
            correlation_id="corr_reply",
            task_id="task_reply",
            attachments=(),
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
    config.interactive_apps.internal_website.web_chat_enabled = True
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    owner = config.user.canonical_user_id
    store.create_session(
        session_key="website:web-chat:durable",
        conversation_id="conv_durable",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id=owner,
        chat_id="web-chat",
        owner_canonical_user_id=owner,
    )
    gateway = _StatefulFakeGateway(store)
    first_app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )

    async with TestClient(TestServer(first_app.build_app())) as first_browser:
        auth_response = await first_browser.post(
            "/api/web-chat/auth", json={"token": "uaweb_test_token"}
        )
        cookie = auth_response.cookies["ua_web_chat_session"].value
        request_payload = {
            "message": "Persist this on device A",
            "session_key": "website:web-chat:durable",
            "conversation_id": "conv_durable",
            "client_request_id": "device_a_request_1",
        }
        sent_response = await first_browser.post(
            "/api/web-chat/chat",
            headers={"Cookie": f"ua_web_chat_session={cookie}"},
            json=request_payload,
        )
        sent_payload = await sent_response.json()
        retry_response = await first_browser.post(
            "/api/web-chat/chat",
            headers={"Cookie": f"ua_web_chat_session={cookie}"},
            json=request_payload,
        )
        retry_payload = await retry_response.json()

    restarted_store = GatewayStateStore(str(tmp_path / "gateway.db"))
    restarted_gateway = _StatefulFakeGateway(restarted_store)
    replacement_app = InternalWebsiteInteractiveApp(
        config, gateway=restarted_gateway, bridge=SimpleNamespace()
    )
    async with TestClient(TestServer(replacement_app.build_app())) as second_browser:
        auth_response = await second_browser.post(
            "/api/web-chat/auth", json={"token": "uaweb_test_token"}
        )
        cookie = auth_response.cookies["ua_web_chat_session"].value
        sessions_response = await second_browser.get(
            "/api/web-chat/sessions",
            headers={"Cookie": f"ua_web_chat_session={cookie}"},
        )
        sessions_payload = await sessions_response.json()
        history_response = await second_browser.get(
            "/api/web-chat/sessions/website:web-chat:durable/messages?limit=50",
            headers={"Cookie": f"ua_web_chat_session={cookie}"},
        )
        history_payload = await history_response.json()
        events_response = await second_browser.get(
            "/api/web-chat/events",
            headers={"Cookie": f"ua_web_chat_session={cookie}"},
        )
        events_payload = await events_response.json()
        continued_response = await second_browser.post(
            "/api/web-chat/chat",
            headers={"Cookie": f"ua_web_chat_session={cookie}"},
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
    config.interactive_apps.internal_website.web_chat_enabled = True
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    owner = config.user.canonical_user_id
    store.create_session(
        session_key="website:web-chat:secure-form",
        conversation_id="conv_secure_form",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id=owner,
        chat_id="web-chat",
        owner_canonical_user_id=owner,
    )
    gateway = CredentialGateway(store)
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )
    request_payload = {
        "message": "Store this credential",
        "session_key": "website:web-chat:secure-form",
        "conversation_id": "conv_secure_form",
        "client_request_id": "secure_form_request_1",
    }

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "uaweb_test_token"}
        )
        cookie = auth_response.cookies["ua_web_chat_session"].value
        headers = {"Cookie": f"ua_web_chat_session={cookie}"}
        initial_response = await client.post(
            "/api/web-chat/chat", headers=headers, json=request_payload
        )
        initial_payload = await initial_response.json()
        retry_response = await client.post(
            "/api/web-chat/chat", headers=headers, json=request_payload
        )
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
    gateway = _StatefulFakeGateway(store)
    gateway.identity_service.resolve_web_token = lambda raw_token: (
        SimpleNamespace(
            user=SimpleNamespace(canonical_user_id="user_alpha", display_name="Alice")
        )
        if raw_token == "ua_user_token"
        else None
    )
    store.create_session(
        session_key="website:web-chat:owned",
        conversation_id="conv_owned",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id="web-chat",
        owner_canonical_user_id="user_alpha",
    )
    store.create_session(
        session_key="website:web-chat:other",
        conversation_id="conv_other",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_beta",
        chat_id="web-chat",
        owner_canonical_user_id="user_beta",
    )
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )
    await app.application.operations.emit_delivery_event(
        GatewayDeliveryEvent(
            text="Owned scheduled reply",
            session_key="website:web-chat:owned",
            channel_name="website",
            user_id="user_alpha",
            chat_id="web-chat",
            thread_id=None,
            conversation_id="conv_owned",
            scheduled_job_id="sched_owned",
            correlation_id="corr_owned",
            original_message_id=None,
        )
    )
    await app.application.operations.emit_delivery_event(
        GatewayDeliveryEvent(
            text="Other user's scheduled reply",
            session_key="website:web-chat:other",
            channel_name="website",
            user_id="user_beta",
            chat_id="web-chat",
            thread_id=None,
            conversation_id="conv_other",
            scheduled_job_id="sched_other",
            correlation_id="corr_other",
            original_message_id=None,
        )
    )

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "ua_user_token"}
        )
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        events_response = await client.get(
            "/api/web-chat/events",
            headers={"Cookie": f"ua_web_chat_session={session_cookie}"},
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

    from runtime_settings.instance_layout import person_folder_name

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
        bootstrap_auth = await client.post(
            "/api/web-chat/auth",
            json={"token": "uaweb_test_token"},
        )
        bootstrap_cookie = bootstrap_auth.cookies["ua_web_chat_session"].value
        bootstrap_headers = {
            "Cookie": f"ua_web_chat_session={bootstrap_cookie}",
        }
        listing = await client.get(
            "/api/web-chat/workspace",
            headers=bootstrap_headers,
        )
        listing_payload = await listing.json()
        markdown = await client.get(
            "/api/web-chat/workspace/file?path=README.md",
            headers=bootstrap_headers,
        )
        markdown_payload = await markdown.json()
        json_preview = await client.get(
            "/api/web-chat/workspace/file?path=settings.json",
            headers=bootstrap_headers,
        )
        json_payload = await json_preview.json()
        html_metadata = await client.get(
            "/api/web-chat/workspace/file?path=page.html",
            headers=bootstrap_headers,
        )
        html_metadata_payload = await html_metadata.json()
        html_response = await client.get(
            "/api/web-chat/workspace/content?path=page.html",
            headers=bootstrap_headers,
        )
        html_response_text = await html_response.text()
        traversal = await client.get(
            "/api/web-chat/workspace/file?path=..%2Foutside.txt",
            headers=bootstrap_headers,
        )
        secret = await client.get(
            "/api/web-chat/workspace/file?path=debug.env",
            headers=bootstrap_headers,
        )
        symlink = await client.get(
            "/api/web-chat/workspace/file?path=outside-link.txt",
            headers=bootstrap_headers,
        )
        hard_link = await client.get(
            "/api/web-chat/workspace/file?path=outside-hard-link.txt",
            headers=bootstrap_headers,
        )
        unsupported_content = await client.get(
            "/api/web-chat/workspace/content?path=archive.bin",
            headers=bootstrap_headers,
        )
        admin_users = await client.get(
            "/api/web-chat/workspace?path=users",
            headers=bootstrap_headers,
        )
        admin_users_payload = await admin_users.json()
        admin_other_folder = await client.get(
            f"/api/web-chat/workspace?path=users%2F{person_folder_name('user_alpha')}",
            headers=bootstrap_headers,
        )
        user_auth = await client.post(
            "/api/web-chat/auth",
            json={"token": "ua_user_token"},
        )
        user_cookie = user_auth.cookies["ua_web_chat_session"].value
        member_headers = {"Cookie": f"ua_web_chat_session={user_cookie}"}
        member_root = await client.get("/api/web-chat/workspace", headers=member_headers)
        member_root_payload = await member_root.json()
        member_users = await client.get(
            "/api/web-chat/workspace?path=users", headers=member_headers
        )
        member_users_payload = await member_users.json()
        member_own_file = await client.get(
            f"/api/web-chat/workspace/file?path=users%2F{person_folder_name('user_alpha')}%2Fnotes.md",
            headers=member_headers,
        )
        member_own_file_payload = await member_own_file.json()
        member_team_dir = await client.get(
            "/api/web-chat/workspace?path=team",
            headers=member_headers,
        )
        member_team_dir_payload = await member_team_dir.json()
        member_team_file = await client.get(
            "/api/web-chat/workspace/file?path=team%2Fguide.md",
            headers=member_headers,
        )
        member_team_file_payload = await member_team_file.json()
        member_team_html = await client.get(
            "/api/web-chat/workspace/content?path=team%2Freport.html",
            headers=member_headers,
        )
        member_team_html_text = await member_team_html.text()
        member_shared_file = await client.get(
            "/api/web-chat/workspace/file?path=README.md",
            headers=member_headers,
        )
        member_other_folder = await client.get(
            f"/api/web-chat/workspace?path=users%2F{person_folder_name(admin_id)}",
            headers=member_headers,
        )
        team_roles.pop("user_alpha")
        former_member = await client.get(
            "/api/web-chat/workspace", headers=member_headers
        )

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
    store.create_session(
        session_key="website:web-chat:team",
        conversation_id="conv_team",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id="web-chat",
        owner_canonical_user_id="user_alpha",
    )
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )

    async with TestClient(TestServer(app.build_app())) as client:
        unauthorized = await client.get("/api/web-chat/team")
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "ua_user_token"}
        )
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        response = await client.get(
            "/api/web-chat/team?session_key=website%3Aweb-chat%3Ateam",
            headers={"Cookie": f"ua_web_chat_session={session_cookie}"},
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
    store.create_session(
        session_key=session_key,
        conversation_id="conv_memories",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id="web-chat",
        owner_canonical_user_id="user_alpha",
    )
    app = InternalWebsiteInteractiveApp(
        config,
        gateway=gateway,
        bridge=SimpleNamespace(),
    )

    async with TestClient(TestServer(app.build_app())) as client:
        unauthorized = await client.get(
            f"/api/web-chat/memories?session_key={session_key}&scope=personal"
        )
        auth_response = await client.post(
            "/api/web-chat/auth",
            json={"token": "ua_user_token"},
        )
        auth_payload = await auth_response.json()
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
        missing_csrf = await client.patch(
            "/api/web-chat/memories/personal/7",
            json=edit_body,
        )
        headers = {
            "Origin": str(client.make_url("/")).rstrip("/"),
            "Sec-Fetch-Site": "same-origin",
            "X-UA-Permission-CSRF": auth_payload["permission_csrf_token"],
        }
        malformed_tags = await client.patch(
            "/api/web-chat/memories/personal/7",
            headers=headers,
            json={**edit_body, "tags": "writing"},
        )
        edit_response = await client.patch(
            "/api/web-chat/memories/personal/7",
            headers=headers,
            json=edit_body,
        )
        edit_payload = await edit_response.json()

        async def reject_stale_edit(**_request):
            raise WebMemoryConflictError(
                "usermem #7 changed after it was loaded. Refresh and try again."
            )

        gateway.mutate_web_chat_memory = reject_stale_edit
        stale_response = await client.patch(
            "/api/web-chat/memories/personal/7",
            headers=headers,
            json=edit_body,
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
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )
    session_key = "website:web-chat:mcp-decision"

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "ua_user_token"}
        )
        auth_payload = await auth_response.json()
        cookie = auth_response.cookies["ua_web_chat_session"].value
        origin = str(client.make_url("/")).rstrip("/")
        headers = {
            "Cookie": f"ua_web_chat_session={cookie}",
            "Origin": origin,
            "Sec-Fetch-Site": "same-origin",
            "X-UA-Permission-CSRF": auth_payload["permission_csrf_token"],
        }
        await client.post(
            "/api/web-chat/session-context",
            headers=headers,
            json={"session_key": session_key},
        )
        denied = await client.post(
            "/api/web-chat/mcp-connections/mcp_conn_exact/decision",
            headers={"Cookie": f"ua_web_chat_session={cookie}"},
            json={
                "session_key": session_key,
                "decision": "approve",
                "expected_record_digest": "b" * 64,
            },
        )
        response = await client.post(
            "/api/web-chat/mcp-connections/mcp_conn_exact/decision",
            headers=headers,
            json={
                "session_key": session_key,
                "decision": "approve",
                "expected_record_digest": "b" * 64,
            },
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
        auth_response = await client.post("/api/web-chat/auth", json={"token": "ua_user_token"})
        auth_payload = await auth_response.json()
        cookie = auth_response.cookies["ua_web_chat_session"].value
        headers = {
            "Cookie": f"ua_web_chat_session={cookie}",
            "Origin": str(client.make_url("/")).rstrip("/"),
            "Sec-Fetch-Site": "same-origin",
            "X-UA-Permission-CSRF": auth_payload["permission_csrf_token"],
        }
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
        auth_response = await client.post("/api/web-chat/auth", json={"token": "ua_user_token"})
        auth_payload = await auth_response.json()
        read_headers = {"Cookie": f"ua_web_chat_session={auth_response.cookies['ua_web_chat_session'].value}"}
        write_headers = {
            **read_headers,
            "Origin": str(client.make_url("/")).rstrip("/"),
            "Sec-Fetch-Site": "same-origin",
            "X-UA-Permission-CSRF": auth_payload["permission_csrf_token"],
        }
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
    store.create_session(
        session_key="session_owner",
        conversation_id="conv_owner",
        manager_agent_id="manager_1",
        channel_name="telegram",
        user_id="user_1",
        chat_id="chat_1",
        owner_canonical_user_id=config.user.canonical_user_id,
    )
    store.create_session(
        session_key="session_other_person",
        conversation_id="conv_other",
        manager_agent_id="manager_1",
        channel_name="telegram",
        user_id="user_2",
        chat_id="chat_2",
        owner_canonical_user_id="user_alpha",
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
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = (
        "WEB_CHAT_AUTH_TOKEN"
    )
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
    gateway = _FakeGateway()
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "uaweb_test_token"}
        )
        auth_payload = await auth_response.json()
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        headers = {"Cookie": f"ua_web_chat_session={session_cookie}"}
        session_response = await client.post(
            "/api/web-chat/sessions",
            headers=headers,
        )
        session_payload = await session_response.json()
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
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = (
        "WEB_CHAT_AUTH_TOKEN"
    )
    config.security_layer.mode = "broker"
    config.security_layer.broker_internal_base_url = "http://127.0.0.1:8766"
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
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
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "uaweb_test_token"}
        )
        auth_payload = await auth_response.json()
        canonical_user_id = auth_payload["canonical_user_id"]
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        headers = {"Cookie": f"ua_web_chat_session={session_cookie}"}
        session_response = await client.post(
            "/api/web-chat/sessions",
            headers=headers,
        )
        session_payload = await session_response.json()
        command_session_key = session_payload["session"]["session_key"]

        status_response = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": "/user status",
                "session_key": command_session_key,
                "client_request_id": "command_status_1",
            },
        )
        status_payload = await status_response.json()
        newuser_help_response = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": "/user help",
                "session_key": command_session_key,
                "client_request_id": "command_user_help_1",
            },
        )
        newuser_help_payload = await newuser_help_response.json()
        invite_response = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": ('/user invite --new "Alice" --label "Browser Onboarding"'),
                "session_key": command_session_key,
                "client_request_id": "command_invite_1",
            },
        )
        invite_payload = await invite_response.json()
        invite_retry_response = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": ('/user invite --new "Alice" --label "Browser Onboarding"'),
                "session_key": command_session_key,
                "client_request_id": "command_invite_1",
            },
        )
        invite_retry_payload = await invite_retry_response.json()
        direct_binding_response = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": '/user 123456789 "Wrong surface"',
                "session_key": command_session_key,
                "client_request_id": "command_direct_binding_1",
            },
        )
        direct_binding_payload = await direct_binding_response.json()
        link_response = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": "/user link AbCdEf1234",
                "session_key": command_session_key,
                "client_request_id": "command_link_1",
            },
        )
        link_payload = await link_response.json()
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
        tour_response = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": "/tour",
                "session_key": command_session_key,
                "client_request_id": "command_tour_1",
            },
        )
        tour_payload = await tour_response.json()
        new_response = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": "/new",
                "session_key": command_session_key,
                "client_request_id": "command_new_1",
            },
        )
        new_payload = await new_response.json()
        auth_status_response = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": "/auth status",
                "session_key": new_payload["session_key"],
                "client_request_id": "command_auth_status_1",
            },
        )
        auth_status_payload = await auth_status_response.json()
        stop_response = await client.post(
            "/api/web-chat/chat",
            headers=headers,
            json={
                "message": "/stop",
                "session_key": new_payload["session_key"],
                "client_request_id": "command_stop_1",
            },
        )
        stop_payload = await stop_response.json()
        alice_auth_response = await client.post(
            "/api/web-chat/auth", json={"token": alice_token}
        )
        alice_cookie = alice_auth_response.cookies["ua_web_chat_session"].value
        alice_headers = {"Cookie": f"ua_web_chat_session={alice_cookie}"}
        alice_session_response = await client.post(
            "/api/web-chat/sessions",
            headers=alice_headers,
        )
        alice_session_payload = await alice_session_response.json()
        alice_invite_response = await client.post(
            "/api/web-chat/chat",
            headers=alice_headers,
            json={
                "message": '/user invite --new "Bob"',
                "session_key": alice_session_payload["session"]["session_key"],
                "client_request_id": "alice_command_invite_1",
            },
        )
        alice_invite_payload = await alice_invite_response.json()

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
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "ua_user_token"}
        )
        auth_payload = await auth_response.json()
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        session_headers = {"Cookie": f"ua_web_chat_session={session_cookie}"}
        session_response = await client.post(
            "/api/web-chat/sessions",
            headers=session_headers,
        )
        session_payload = await session_response.json()
        chat_response = await client.post(
            "/api/web-chat/chat",
            headers=session_headers,
            json={
                "message": "Hello from a user token",
                "session_key": session_payload["session"]["session_key"],
                "client_request_id": "msg_user_token_1",
            },
        )
        config_response = await client.get(
            "/api/config-editor/config", headers=session_headers
        )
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
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": raw_invite}
        )
        auth_payload = await auth_response.json()
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        headers = {"Cookie": f"ua_web_chat_session={session_cookie}"}
        enrollment_session = await client.get("/api/web-chat/session", headers=headers)
        enrollment_session_payload = await enrollment_session.json()
        sessions_before_enrollment = await client.get(
            "/api/web-chat/sessions", headers=headers
        )
        first_token_response = await client.post(
            "/api/web-chat/enrollment-token", headers=headers
        )
        first_token_payload = await first_token_response.json()
        session_after_generation = await client.get(
            "/api/web-chat/session", headers=headers
        )
        session_after_generation_payload = await session_after_generation.json()
        sessions_after_generation = await client.get(
            "/api/web-chat/sessions", headers=headers
        )
        replacement_token_response = await client.post(
            "/api/web-chat/enrollment-token", headers=headers
        )
        replacement_token_payload = await replacement_token_response.json()
        permanent_token = replacement_token_payload["token"]
        completion_response = await client.post(
            "/api/web-chat/enrollment-complete", headers=headers
        )
        completion_payload = await completion_response.json()
        sessions_after_enrollment = await client.get(
            "/api/web-chat/sessions", headers=headers
        )
        second_auth_response = await client.post(
            "/api/web-chat/auth", json={"token": raw_invite}
        )
        logout_response = await client.post("/api/web-chat/logout", headers=headers)
        permanent_auth_response = await client.post(
            "/api/web-chat/auth", json={"token": permanent_token}
        )
        permanent_auth_payload = await permanent_auth_response.json()
        permanent_cookie = permanent_auth_response.cookies["ua_web_chat_session"].value
        permanent_headers = {"Cookie": f"ua_web_chat_session={permanent_cookie}"}
        permanent_sessions = await client.get(
            "/api/web-chat/sessions", headers=permanent_headers
        )
        resolved_permanent_before_disable = (
            gateway.application.identity.authenticate_web_chat_token(permanent_token)
        )

    restarted_store = GatewayStateStore(str(tmp_path / "gateway.db"))
    restarted_gateway = UserGateway(
        config, output_sink=None, state_store=restarted_store
    )
    restarted_app = InternalWebsiteInteractiveApp(
        config, gateway=restarted_gateway, bridge=SimpleNamespace()
    )
    async with TestClient(TestServer(restarted_app.build_app())) as restarted_client:
        restarted_auth_response = await restarted_client.post(
            "/api/web-chat/auth",
            json={"token": permanent_token},
        )
        restarted_auth_payload = await restarted_auth_response.json()
        restarted_cookie = restarted_auth_response.cookies["ua_web_chat_session"].value
        restarted_headers = {"Cookie": f"ua_web_chat_session={restarted_cookie}"}
        restarted_sessions = await restarted_client.get(
            "/api/web-chat/sessions",
            headers=restarted_headers,
        )
        restarted_store.set_gateway_user_status(user.canonical_user_id, "disabled")
        sessions_after_disable = await restarted_client.get(
            "/api/web-chat/sessions",
            headers=restarted_headers,
        )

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
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = (
        "WEB_CHAT_AUTH_TOKEN"
    )
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
    app = InternalWebsiteInteractiveApp(
        config, gateway=_FakeGateway(), bridge=SimpleNamespace()
    )

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "uaweb_test_token"}
        )
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        headers = {"Cookie": f"ua_web_chat_session={session_cookie}"}
        sessions_before_logout = await client.get(
            "/api/web-chat/sessions", headers=headers
        )
        logout_response = await client.post("/api/web-chat/logout", headers=headers)
        sessions_after_logout = await client.get(
            "/api/web-chat/sessions", headers=headers
        )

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
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = (
        "WEB_CHAT_AUTH_TOKEN"
    )
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    store.create_session(
        session_key="website:web-chat:thread_upload",
        conversation_id="conversation_upload",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id=config.user.canonical_user_id,
        chat_id="web-chat",
        owner_canonical_user_id=config.user.canonical_user_id,
    )
    gateway = _StatefulFakeGateway(store)
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )

    form = FormData()
    form.add_field("message", "Please inspect this file.")
    form.add_field("session_key", "website:web-chat:thread_upload")
    form.add_field("conversation_id", "conversation_upload")
    form.add_field("client_request_id", "attachment_request_1")
    form.add_field(
        "attachments[]",
        BytesIO(b"hello attachment"),
        filename="notes.txt",
        content_type="text/plain",
    )

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "uaweb_test_token"}
        )
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        headers = {"Cookie": f"ua_web_chat_session={session_cookie}"}
        response = await client.post("/api/web-chat/chat", data=form, headers=headers)
        payload = await response.json()

        sent_attachment = gateway.sent_user_messages[0]["attachments"][0]
        attachment_response = await client.get(
            f"/api/web-chat/attachments/{sent_attachment.attachment_id}",
            headers=headers,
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
    gateway = _StatefulFakeGateway(store)
    gateway.identity_service.resolve_web_token = lambda raw_token: (
        SimpleNamespace(
            user=SimpleNamespace(canonical_user_id="user_alpha", display_name="Alice")
        )
        if raw_token == "ua_user_token"
        else None
    )
    store.create_session(
        session_key="website:web-chat:beta_thread",
        conversation_id="conv_beta",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_beta",
        chat_id="web-chat",
        owner_canonical_user_id="user_beta",
    )
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )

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
        user_auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "ua_user_token"}
        )
        user_session_cookie = user_auth_response.cookies["ua_web_chat_session"].value
        user_session_headers = {"Cookie": f"ua_web_chat_session={user_session_cookie}"}
        user_config_response = await client.get(
            "/api/config-editor/config", headers=user_session_headers
        )
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "uaweb_test_token"}
        )
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        session_headers = {"Cookie": f"ua_web_chat_session={session_cookie}"}
        config_response = await client.get(
            "/api/config-editor/config", headers=session_headers
        )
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
    store.create_session(
        session_key=session_key,
        conversation_id="conv_runtime_controls",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id="web-chat",
        owner_canonical_user_id="user_alpha",
    )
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
    store.create_session(
        session_key=session_key,
        conversation_id="conv_runtime_mutations",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id="web-chat",
        owner_canonical_user_id="user_alpha",
    )
    website = InternalWebsiteInteractiveApp(
        config,
        gateway=gateway,
        bridge=SimpleNamespace(),
    )
    async with TestClient(TestServer(website.build_app())) as client:
        auth_response = await client.post(
            "/api/web-chat/auth",
            json={"token": "ua_user_token"},
        )
        auth_payload = await auth_response.json()
        common_payload = {"session_key": session_key}
        rejected = await client.post(
            "/api/web-chat/objectives/objective_exact/control",
            json={
                **common_payload,
                "action": "pause",
                "expected_record_digest": "a" * 64,
            },
        )
        trusted_headers = {
            "Origin": str(client.make_url("/")).rstrip("/"),
            "Sec-Fetch-Site": "same-origin",
            "X-UA-Permission-CSRF": auth_payload["permission_csrf_token"],
        }
        objective_response = await client.post(
            "/api/web-chat/objectives/objective_exact/control",
            headers=trusted_headers,
            json={
                **common_payload,
                "action": "pause",
                "expected_record_digest": "a" * 64,
            },
        )
        schedule_response = await client.post(
            "/api/web-chat/schedules/schedule_exact/control",
            headers=trusted_headers,
            json={
                **common_payload,
                "action": "disable",
                "expected_record_digest": "b" * 64,
            },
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
    store.create_session(
        session_key="website:web-chat:alpha",
        conversation_id="conv_alpha",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id="web-chat",
        owner_canonical_user_id="user_alpha",
    )
    store.record_request(
        correlation_id="corr_alpha",
        session_key="website:web-chat:alpha",
        request_kind="interactive",
        request_text="Alpha request",
        conversation_id="conv_alpha",
        followup_to_task_id=None,
    )
    store.create_session(
        session_key="website:web-chat:beta",
        conversation_id="conv_beta",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_beta",
        chat_id="web-chat",
        owner_canonical_user_id="user_beta",
    )
    store.record_request(
        correlation_id="corr_beta",
        session_key="website:web-chat:beta",
        request_kind="interactive",
        request_text="Beta request",
        conversation_id="conv_beta",
        followup_to_task_id=None,
    )
    store.create_session(
        session_key="telegram:alpha",
        conversation_id="conv_telegram_alpha",
        manager_agent_id="manager_1",
        channel_name="telegram",
        user_id="user_alpha",
        chat_id="chat_alpha",
        owner_canonical_user_id="user_alpha",
    )
    gateway = _UserTokenStatefulFakeGateway(store)
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "ua_user_token"}
        )
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        session_headers = {"Cookie": f"ua_web_chat_session={session_cookie}"}
        sessions_response = await client.get(
            "/api/web-chat/sessions", headers=session_headers
        )
        rename_other_response = await client.patch(
            "/api/web-chat/sessions/website:web-chat:beta",
            headers=session_headers,
            json={"session_alias": "Should Not Work"},
        )
        archive_other_response = await client.post(
            "/api/web-chat/sessions/website:web-chat:beta/archive",
            headers=session_headers,
        )
        archive_other_channel_response = await client.post(
            "/api/web-chat/sessions/telegram:alpha/archive",
            headers=session_headers,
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
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = (
        "WEB_CHAT_AUTH_TOKEN"
    )
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    session_key = "website:web-chat:att_security"
    owner = config.user.canonical_user_id
    store.create_session(
        session_key=session_key,
        conversation_id="conv_att_security",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id=owner,
        chat_id="web-chat",
        owner_canonical_user_id=owner,
    )
    gateway = _StatefulFakeGateway(store)
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )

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
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "uaweb_test_token"}
        )
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        headers = {"Cookie": f"ua_web_chat_session={session_cookie}"}

        for att_id, _filename, expected_body, _stored_ct, _stored_kind, expected_disp, expected_ct in cases:
            resp = await client.get(
                f"/api/web-chat/attachments/{att_id}",
                headers=headers,
            )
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
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = (
        "WEB_CHAT_AUTH_TOKEN"
    )
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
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
    app = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )

    async with TestClient(TestServer(app.build_app())) as client:
        auth_response = await client.post(
            "/api/web-chat/auth", json={"token": "uaweb_test_token"}
        )
        session_cookie = auth_response.cookies["ua_web_chat_session"].value
        headers = {"Cookie": f"ua_web_chat_session={session_cookie}"}

        image_resp = await client.get(
            "/api/web-chat/workspace/content?path=team%2Fdiagram.png",
            headers=headers,
        )
        image_body = await image_resp.read()

        pdf_resp = await client.get(
            "/api/web-chat/workspace/content?path=team%2Fmanual.pdf",
            headers=headers,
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
