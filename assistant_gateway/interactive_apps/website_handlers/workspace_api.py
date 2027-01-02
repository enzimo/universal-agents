"""External workspace HTTP API (/api/workspace/*) over bearer-scoped handlers.

This module exposes a clean, predictable JSON and SSE API for an external
workspace server while reusing ``WebsiteAccessInboxHandlers``,
``WebsiteAccessMapHandlers``, ``WebsiteConversationHandlers``, and
``WebsiteControlsHandlers`` through dedicated bearer-scoped operations so
browser ``/api/web-chat/*`` cookie, Origin, and CSRF checks stay untouched.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import json
import logging
import re
from typing import Any, get_args

from aiohttp import web

from assistant_gateway.application.website_application import (
    WebObjectiveControlRequestV1,
    WebsiteGatewayApplication,
)
from assistant_gateway.interactive_apps.host_ports import (
    InteractiveAppRuntimeContext,
    InternalWebsiteHostEnvironment,
)
from assistant_gateway.interactive_apps.website_handlers import operations
from assistant_gateway.interactive_apps.website_handlers.access import (
    WebsiteAccessHandlers,
)
from assistant_gateway.interactive_apps.website_handlers.access_inbox import (
    WebsiteAccessInboxHandlers,
)
from assistant_gateway.interactive_apps.website_handlers.access_map import (
    WebsiteAccessMapHandlers,
)
from assistant_gateway.interactive_apps.website_handlers.controls import (
    WebsiteControlsHandlers,
)
from assistant_gateway.interactive_apps.website_handlers.conversation import (
    WebsiteConversationHandlers,
)
from assistant_gateway.interactive_apps.website_handlers.workspace_auth import (
    WORKSPACE_API_PREFIX,
    WorkspaceAuthSupport,
    WorkspaceSessionCapacityError,
)
from assistant_gateway.interactive_apps.website_support import WebChatSession
from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
    DOMAIN_INBOX,
    DOMAIN_OBJECTIVES,
    DOMAIN_TASKS,
    DOMAIN_THREAD_STATUS,
    WorkspaceEventBroker,
    stream_workspace_events,
)
from custom_messages.contracts.common_v1 import contract_sha256
from runtime_settings.interactive_apps import InternalWebsiteAppSettings

LOGGER = logging.getLogger(__name__)

_STATUS_ERROR_CODES: dict[int, str] = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    410: "gone",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "unprocessable_entity",
    500: "internal_error",
    503: "service_unavailable",
    504: "timeout",
}

_EMPTY_TASK_INVENTORY_DIGEST = contract_sha256({"tasks": []})
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_VALID_OBJECTIVE_ACTIONS = frozenset(
    str(action)
    for action in get_args(WebObjectiveControlRequestV1.model_fields["action"].annotation)
)
# Restricted non-privileged slash-command allowlist for /api/workspace/chat (F1):
# excludes /user, /access, /auth, /link, /accounts, /setup, /mcp, /disable, /upgrade
# so a derived 12h bearer session cannot mint permanent tokens or alter access/platform rules.
WORKSPACE_CHAT_ALLOWED_COMMANDS: frozenset[str] = frozenset(
    {
        "/help",
        "/docs",
        "/tour",
        "/new",
        "/objectives",
        "/pause",
        "/resume",
        "/stop",
        "/abandon",
        "/delete",
        "/schedules",
    }
)
_REBUILT_RESPONSE_DROP_HEADERS = frozenset(
    {"content-type", "content-length", "content-encoding", "cache-control", "pragma"}
)


class WorkspaceApiError(Exception):
    """Structured HTTP error serialized as JSON by ``workspace_error_middleware``."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = str(code)
        self.message = str(message)


def workspace_json_response(
    payload: dict[str, Any],
    *,
    status: int = 200,
) -> web.Response:
    response = web.json_response(payload, status=status)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return response


def _copy_preserved_headers(source: web.Response, target: web.Response) -> web.Response:
    """Preserve non-body headers such as Allow (405) or Retry-After when rebuilding an error response (C24)."""

    for header_name, header_value in source.headers.items():
        if header_name.lower() in _REBUILT_RESPONSE_DROP_HEADERS:
            continue
        target.headers.add(header_name, header_value)
    return target


def _normalize_error_response(response: web.Response) -> web.Response:
    """Normalize any >=400 response from a reused handler into {status:'error', code, message}."""

    default_code = _STATUS_ERROR_CODES.get(response.status, "error")
    raw_text = (response.text or "").strip()
    if response.content_type == "application/json" and raw_text:
        try:
            body = json.loads(raw_text)
        except json.JSONDecodeError:
            body = None
        if isinstance(body, dict):
            if (
                body.get("status") == "error"
                and isinstance(body.get("code"), str)
                and isinstance(body.get("message"), str)
            ):
                response.headers["Cache-Control"] = "no-store"
                response.headers["Pragma"] = "no-cache"
                return response
            err_field = body.get("error")
            code = str(body.get("code") or "").strip()
            message = ""
            if isinstance(err_field, dict):
                code = code or str(err_field.get("code") or "").strip()
                message = str(err_field.get("message") or "").strip()
            elif isinstance(err_field, str):
                message = err_field.strip()
            if not code:
                status_word = str(body.get("status") or "").strip().lower()
                code = status_word if status_word in {"refused", "not_found"} else default_code
            if not message:
                message = str(body.get("message") or response.reason or "Request failed.").strip()
            envelope: dict[str, Any] = {
                "status": "error",
                "code": code,
                "message": message,
            }
            for extra_key in ("saved_knowledge_page", "saved_knowledge_url"):
                if extra_key in body:
                    envelope[extra_key] = body[extra_key]
            return _copy_preserved_headers(
                response,
                workspace_json_response(envelope, status=response.status),
            )
    message = raw_text or str(response.reason or "Request failed.").strip()
    return _copy_preserved_headers(
        response,
        workspace_json_response(
            {"status": "error", "code": default_code, "message": message},
            status=response.status,
        ),
    )


def workspace_error_middleware() -> Any:
    """Normalize every >=400 error and unexpected exception into JSON for /api/workspace/* only."""

    @web.middleware
    async def middleware(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        if not request.path.startswith(WORKSPACE_API_PREFIX):
            return await handler(request)
        try:
            response = await handler(request)
        except WorkspaceApiError as exc:
            return workspace_json_response(
                {"status": "error", "code": exc.code, "message": exc.message},
                status=exc.status,
            )
        except web.HTTPException as exc:
            if exc.status < 400:
                raise
            return _normalize_error_response(exc)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception(
                "Unhandled error on external workspace API route. "
                "event=workspace_api_unhandled_error path=%r",
                request.path,
            )
            return workspace_json_response(
                {
                    "status": "error",
                    "code": "internal_error",
                    "message": "Internal server error.",
                },
                status=500,
            )
        if isinstance(response, web.Response):
            if response.status >= 400:
                return _normalize_error_response(response)
            response.headers.setdefault("Cache-Control", "no-store")
            response.headers.setdefault("Pragma", "no-cache")
        return response

    return middleware


class _WorkspaceRequestProxy:
    """Thin request proxy supplying default query/JSON values and verified session to reused handlers."""

    def __init__(
        self,
        inner: web.Request,
        *,
        verified_session: WebChatSession,
        query_overrides: dict[str, str] | None = None,
        json_override: dict[str, Any] | None = None,
    ) -> None:
        self._inner = inner
        self.verified_session = verified_session
        self._query = (
            {**dict(inner.query), **query_overrides}
            if query_overrides
            else inner.query
        )
        self._json_override = json_override

    @property
    def query(self) -> Any:
        return self._query

    def get(self, key: Any, default: Any = None) -> Any:
        return self._inner.get(key, default)

    def __getitem__(self, key: Any) -> Any:
        return self._inner[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._inner[key] = value

    def __delitem__(self, key: Any) -> None:
        del self._inner[key]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class WebsiteWorkspaceApiHandlers:
    """Own /api/workspace/* endpoints by composing bearer auth, SSE broker, and reused handlers."""

    def __init__(
        self,
        *,
        application: WebsiteGatewayApplication,
        access: WebsiteAccessHandlers,
        config: InternalWebsiteAppSettings,
        environment: InternalWebsiteHostEnvironment,
        runtime: InteractiveAppRuntimeContext | None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.application = application
        self._access = access
        self.settings = config
        self.environment = environment
        self.runtime = runtime
        self._logger = logger or LOGGER

        self.auth = WorkspaceAuthSupport(
            application=application,
            logger=self._logger,
        )
        self.broker = WorkspaceEventBroker(
            application=application,
            auth=self.auth,
            logger=self._logger,
        )
        self.auth._on_session_revoked = self.broker.notify

        workspace_signed_in = operations.WebsiteSignedInHandlersOperations(
            _json_payload=self._read_json_payload,
            _permission_json_response=workspace_json_response,
            _require_permission_browser_session=self.auth.require_workspace_session,
            _require_permission_write_authority=self.auth.require_workspace_session,
        )
        self.inbox = WebsiteAccessInboxHandlers(
            application=application,
            operations=workspace_signed_in,
        )
        self.access_map = WebsiteAccessMapHandlers(
            application=application,
            operations=workspace_signed_in,
        )
        self.conversation = WebsiteConversationHandlers(
            application=application,
            config=config,
            logger=self._logger,
            runtime=runtime,
            normalize_session_id=True,
            allowed_commands=WORKSPACE_CHAT_ALLOWED_COMMANDS,
            refuse_disallowed_commands_with_403=True,
            require_web_chat_channel=True,
            allow_recipient_lead=True,
        )
        self.conversation.operations = operations.WebsiteConversationHandlersOperations(
            _json_payload=self._read_json_payload,
            _require_web_chat_session=self.auth.require_workspace_session,
            _required_web_chat_owner=access._required_web_chat_owner,
            _web_session_owner_scope=access._web_session_owner_scope,
        )
        self.controls = WebsiteControlsHandlers(
            application=application,
            runtime=runtime,
        )
        self.controls.operations = operations.WebsiteControlsHandlersOperations(
            _authorization_error_response=access._authorization_error_response,
            _json_payload=self._read_json_payload,
            _permission_api_context=self.auth.permission_api_context,
            _permission_json_response=workspace_json_response,
            _require_permission_browser_session=self._require_controls_session,
            _require_permission_write_authority=self._require_controls_session,
        )

    def _require_controls_session(self, request: web.Request) -> WebChatSession:
        """Reuse the already-authenticated session carried by _WorkspaceRequestProxy (C21)."""

        if isinstance(request, _WorkspaceRequestProxy):
            return request.verified_session
        return self.auth.require_workspace_session(request)

    async def _read_json_payload(self, request: web.Request) -> dict[str, Any]:
        if isinstance(request, _WorkspaceRequestProxy) and request._json_override is not None:
            return dict(request._json_override)
        return await self._access._json_payload(request)

    def routes(self, *, enabled: bool) -> list[tuple[str, str, Any]]:
        """Return aiohttp routes for /api/workspace/* (gated off by default per C02)."""

        if not enabled:
            return [("*", "/api/workspace/{tail:.*}", self.handle_disabled)]
        return [
            ("POST", "/api/workspace/auth", self.handle_auth),
            ("GET", "/api/workspace/session", self.handle_session),
            ("POST", "/api/workspace/logout", self.handle_logout),
            ("GET", "/api/workspace/inbox", self.handle_inbox_list),
            ("GET", "/api/workspace/inbox/counts", self.handle_inbox_counts),
            (
                "GET",
                "/api/workspace/inbox/requests/{request_id}",
                self.handle_inbox_review,
            ),
            (
                "POST",
                "/api/workspace/inbox/requests/{request_id}/decision",
                self.handle_inbox_decide,
            ),
            (
                "POST",
                "/api/workspace/inbox/notices/read",
                self.handle_inbox_notices_read,
            ),
            ("GET", "/api/workspace/access-map", self.handle_access_map),
            ("GET", "/api/workspace/sessions", self.handle_sessions_list),
            ("POST", "/api/workspace/sessions", self.handle_session_create),
            ("PATCH", "/api/workspace/sessions/{session_id}", self.handle_session_update),
            (
                "POST",
                "/api/workspace/sessions/{session_id}/archive",
                self.handle_session_archive,
            ),
            (
                "POST",
                "/api/workspace/sessions/{session_id}/restore",
                self.handle_session_restore,
            ),
            (
                "GET",
                "/api/workspace/sessions/{session_id}/messages",
                self.handle_session_messages,
            ),
            (
                "GET",
                "/api/workspace/sessions/{session_id}/live-progress",
                self.handle_session_live_progress,
            ),
            (
                "GET",
                "/api/workspace/attachments/{attachment_id}",
                self.handle_attachment_download,
            ),
            ("POST", "/api/workspace/chat", self.handle_chat),
            ("GET", "/api/workspace/objectives", self.handle_objectives_list),
            (
                "POST",
                "/api/workspace/objectives/{objective_id}/control",
                self.handle_objective_control,
            ),
            ("GET", "/api/workspace/tasks", self.handle_tasks_list),
            ("POST", "/api/workspace/tasks/control", self.handle_tasks_control),
            ("GET", "/api/workspace/events/stream", self.handle_events_stream),
        ]

    # -- disabled gate ----------------------------------------------------------

    async def handle_disabled(self, request: web.Request) -> web.Response:
        _ = request
        raise WorkspaceApiError(
            404,
            "workspace_api_disabled",
            "External workspace API is disabled on this gateway.",
        )

    # -- auth & session ---------------------------------------------------------

    def _capabilities(self) -> dict[str, bool]:
        """Describe which workspace API capabilities this server offers (informational only; never grants access)."""

        return {
            "thread_rename": True,
            "thread_archive": True,
            "thread_restore": True,
            "thread_pin": True,
            "thread_live_progress": True,
            "attachment_download": self.runtime is not None,
            "objective_tracking": True,
            "thread_archived_list": True,
            "chat_recipient_lead": True,
        }

    async def handle_auth(self, request: web.Request) -> web.Response:
        payload = await self._access._json_payload(request)
        token = str(payload.get("token") or "").strip()
        if not token:
            self._logger.info(
                "Rejected external workspace sign-in with missing token. "
                "event=workspace_api_auth_rejected reason=missing_token"
            )
            raise WorkspaceApiError(
                401,
                "unauthorized",
                "Invalid, expired, or revoked Web Chat user token.",
            )
        identity = await asyncio.to_thread(
            self.application.identity.authenticate_workspace_token, token
        )
        if identity is None:
            self._logger.info(
                "Rejected external workspace sign-in with invalid token. "
                "event=workspace_api_auth_rejected reason=invalid_token"
            )
            raise WorkspaceApiError(
                401,
                "unauthorized",
                "Invalid, expired, or revoked Web Chat user token.",
            )
        if (
            identity.credential_kind == "bootstrap_token"
            or identity.auth_kind != "user"
            or identity.enrollment_required
            or not identity.canonical_user_id
        ):
            self._logger.warning(
                "Rejected non-user bootstrap token on external workspace sign-in. "
                "event=workspace_api_auth_rejected reason=bootstrap_token"
            )
            raise WorkspaceApiError(
                403,
                "bootstrap_token_refused",
                "External workspace sign-in requires a registered user Web Chat token; "
                "bootstrap tokens are not permitted.",
            )
        if not identity.source_token_id:
            self._logger.warning(
                "Rejected workspace sign-in lacking source token binding. "
                "event=workspace_api_auth_rejected reason=missing_source_token_id"
            )
            raise WorkspaceApiError(
                401,
                "unauthorized",
                "Invalid, expired, or revoked Web Chat user token.",
            )
        canonical_user_id = identity.canonical_user_id
        roles = await asyncio.to_thread(self.auth.resolve_roles, canonical_user_id)
        try:
            bearer_token, session = self.auth.sessions.issue(
                canonical_user_id=canonical_user_id,
                display_name=identity.display_name,
                source_token_id=identity.source_token_id,
            )
        except WorkspaceSessionCapacityError as exc:
            raise WorkspaceApiError(
                503,
                "session_capacity_exceeded",
                str(exc),
            ) from exc
        self._logger.info(
            "Issued external workspace bearer session. "
            "event=workspace_api_auth_succeeded canonical_user_id=%s",
            canonical_user_id,
        )
        return workspace_json_response(
            {
                "status": "ok",
                "access_token": bearer_token,
                "token_type": "Bearer",
                "expires_at": int(session.expires_at),
                "canonical_user_id": session.canonical_user_id,
                "display_name": session.display_name,
                "roles": list(roles),
                "assistant_name": self.environment.assistant_display_name,
                "capabilities": self._capabilities(),
            }
        )

    async def handle_session(self, request: web.Request) -> web.Response:
        web_session = self.auth.require_workspace_session(request)
        owner = str(web_session.canonical_user_id or "").strip()
        roles = await asyncio.to_thread(self.auth.resolve_roles, owner)
        return workspace_json_response(
            {
                "status": "ok",
                "canonical_user_id": owner,
                "display_name": web_session.display_name,
                "roles": list(roles),
                "expires_at": int(web_session.expires_at),
                "assistant_name": self.environment.assistant_display_name,
                "capabilities": self._capabilities(),
            }
        )

    async def handle_logout(self, request: web.Request) -> web.Response:
        web_session = self.auth.require_workspace_session(request)
        owner = str(web_session.canonical_user_id or "").strip()
        raw_token = self.auth.extract_bearer_token(request)
        self.auth.sessions.revoke(raw_token)
        self.broker.notify(owner)
        self._logger.info(
            "Revoked external workspace bearer session on logout. "
            "event=workspace_api_logout canonical_user_id=%s",
            owner,
        )
        return workspace_json_response({"status": "ok"})

    # -- inbox & access map -----------------------------------------------------

    async def handle_inbox_list(self, request: web.Request) -> web.Response:
        return await self.inbox.list(request)

    async def handle_inbox_counts(self, request: web.Request) -> web.Response:
        return await self.inbox.counts(request)

    @staticmethod
    def _validated_request_id(request: web.Request) -> str:
        raw_id = str(request.match_info.get("request_id") or "")
        if _CONTROL_CHAR_RE.search(raw_id) or not raw_id.strip():
            raise WorkspaceApiError(
                400,
                "bad_request",
                "request_id must not be empty or contain control characters.",
            )
        return raw_id.strip()

    async def handle_inbox_review(self, request: web.Request) -> web.Response:
        self.auth.require_workspace_session(request)
        self._validated_request_id(request)
        return await self.inbox.review(request)

    async def handle_inbox_decide(self, request: web.Request) -> web.Response:
        web_session = self.auth.require_workspace_session(request)
        request_id = self._validated_request_id(request)
        owner = str(web_session.canonical_user_id or "").strip()
        response = await self.inbox.decide(request)
        if response.status == 200:
            self._logger.info(
                "Access Inbox decision applied through external workspace API. "
                "event=workspace_api_inbox_decision_applied source=workspace_api "
                "canonical_user_id=%r request_id=%r",
                owner,
                request_id,
            )
            if owner:
                self.broker.notify(owner, domains=(DOMAIN_INBOX,))
        else:
            self._logger.warning(
                "Access Inbox decision refused through external workspace API. "
                "event=workspace_api_inbox_decision_refused source=workspace_api "
                "canonical_user_id=%r request_id=%r status=%d",
                owner,
                request_id,
                response.status,
            )
        return response

    async def handle_inbox_notices_read(self, request: web.Request) -> web.Response:
        owner = self.auth.session_person(request) or ""
        response = await self.inbox.mark_notices_read(request)
        if response.status == 200 and owner:
            self.broker.notify(owner, domains=(DOMAIN_INBOX,))
        return response

    async def handle_access_map(self, request: web.Request) -> web.Response:
        return await self.access_map.view(request)

    # -- sessions & chat --------------------------------------------------------

    async def handle_sessions_list(self, request: web.Request) -> web.Response:
        view = str(request.query.get("view") or "").strip().lower()
        if view == "archived":
            return await self.conversation._handle_web_chat_archived_sessions(
                request, include_truncated=True
            )
        if view not in {"", "active"}:
            raise WorkspaceApiError(
                400,
                "bad_request",
                "view must be 'active' or 'archived'.",
            )
        return await self.conversation._handle_web_chat_sessions(
            request, include_truncated=True
        )

    async def handle_session_create(self, request: web.Request) -> web.Response:
        owner = self.auth.session_person(request) or ""
        response = await self.conversation._handle_web_chat_new_session(request)
        if response.status in {200, 201} and owner:
            self.broker.notify(owner, domains=(DOMAIN_THREAD_STATUS,))
        return response

    async def handle_session_update(self, request: web.Request) -> web.Response:
        owner = self.auth.session_person(request) or ""
        response = await self.conversation._handle_web_chat_update_session(request)
        if response.status == 200 and owner:
            self.broker.notify(owner, domains=(DOMAIN_THREAD_STATUS,))
        return response

    async def handle_session_archive(self, request: web.Request) -> web.Response:
        owner = self.auth.session_person(request) or ""
        response = await self.conversation._handle_web_chat_archive_session(request)
        if response.status == 200 and owner:
            self.broker.notify(
                owner,
                domains=(DOMAIN_THREAD_STATUS, DOMAIN_OBJECTIVES, DOMAIN_TASKS),
            )
        return response

    async def handle_session_restore(self, request: web.Request) -> web.Response:
        owner = self.auth.session_person(request) or ""
        response = await self.conversation._handle_web_chat_restore_session(request)
        if response.status == 200 and owner:
            self.broker.notify(
                owner,
                domains=(DOMAIN_THREAD_STATUS, DOMAIN_OBJECTIVES, DOMAIN_TASKS),
            )
        return response

    async def handle_session_messages(self, request: web.Request) -> web.StreamResponse:
        return await self.conversation._handle_web_chat_messages(request)

    async def handle_session_live_progress(self, request: web.Request) -> web.Response:
        return await self.conversation._handle_web_chat_live_progress(request)

    async def handle_attachment_download(
        self, request: web.Request
    ) -> web.StreamResponse:
        return await self.conversation._handle_web_chat_attachment(request)

    async def handle_chat(self, request: web.Request) -> web.Response:
        owner = self.auth.session_person(request) or ""
        response = await self.conversation._handle_web_chat_message(request)
        if response.status == 200 and owner:
            self.broker.notify(owner, domains=(DOMAIN_THREAD_STATUS,))
        return response

    # -- objectives & tasks (thin wrappers over WebsiteControlsHandlers) --------

    async def _default_task_agent_id(self) -> str | None:
        team = await asyncio.to_thread(
            lambda: self.application.operations.list_web_chat_team_members(
                presence_only=True
            )
        )
        members = list(team.model_dump(mode="json").get("members", ()))
        for member in members:
            if isinstance(member, dict) and member.get("is_team_lead"):
                agent_id = str(member.get("agent_id") or "").strip()
                if agent_id:
                    return agent_id
        for member in members:
            if isinstance(member, dict):
                agent_id = str(member.get("agent_id") or "").strip()
                if agent_id:
                    return agent_id
        return None

    async def handle_objectives_list(self, request: web.Request) -> web.Response:
        session_key = str(request.query.get("session_key") or "").strip()
        if session_key:
            return await self.controls._handle_web_chat_objectives(request)
        web_session = self.auth.require_workspace_session(request)
        owner = str(web_session.canonical_user_id or "").strip()
        resolved_key = await asyncio.to_thread(self.auth.default_session_key, owner)
        if resolved_key is None:
            return workspace_json_response(
                {"status": "ok", "schema_version": 1, "objectives": []}
            )
        proxied = _WorkspaceRequestProxy(
            request,
            verified_session=web_session,
            query_overrides={"session_key": resolved_key},
        )
        return await self.controls._handle_web_chat_objectives(proxied)  # type: ignore[arg-type]

    async def handle_objective_control(self, request: web.Request) -> web.Response:
        web_session = self.auth.require_workspace_session(request)
        owner = str(web_session.canonical_user_id or "").strip()
        payload = await self._access._json_payload(request)
        raw_action = str(payload.get("action") or "").strip().lower()
        if raw_action not in _VALID_OBJECTIVE_ACTIONS:
            raise WorkspaceApiError(
                400,
                "bad_request",
                "action must be one of pause, resume, stop, abandon, or delete.",
            )
        digest = str(payload.get("expected_record_digest") or "").strip()
        if not _DIGEST_RE.fullmatch(digest):
            raise WorkspaceApiError(
                400,
                "bad_request",
                "expected_record_digest must be a 64-character lowercase hex digest.",
            )
        session_key = str(payload.get("session_key") or "").strip()
        if session_key:
            await asyncio.to_thread(
                self.auth.permission_api_context,
                request,
                web_session,
                session_key=session_key,
            )
        else:
            resolved_key = await asyncio.to_thread(self.auth.default_session_key, owner)
            if resolved_key is None:
                raise WorkspaceApiError(
                    409,
                    "no_thread",
                    "Create a Web Chat thread first or specify session_key.",
                )
            session_key = resolved_key
        normalized_payload = {
            **payload,
            "session_key": session_key,
            "action": raw_action,
            "expected_record_digest": digest,
        }
        proxied = _WorkspaceRequestProxy(
            request,
            verified_session=web_session,
            json_override=normalized_payload,
        )
        response = await self.controls._handle_web_chat_objective_control(proxied)  # type: ignore[arg-type]
        if response.status == 200:
            self.broker.notify(owner, domains=(DOMAIN_OBJECTIVES, DOMAIN_TASKS))
        return response

    async def handle_tasks_list(self, request: web.Request) -> web.Response:
        web_session = self.auth.require_workspace_session(request)
        owner = str(web_session.canonical_user_id or "").strip()
        session_key = str(request.query.get("session_key") or "").strip()
        if session_key:
            # Always validate explicit session_key ownership & Web Chat channel even if no agent is observed (F2/F11).
            await asyncio.to_thread(
                self.auth.permission_api_context,
                request,
                web_session,
                session_key=session_key,
            )
        agent_id = str(request.query.get("agent_id") or "").strip()
        if not agent_id:
            agent_id = (await self._default_task_agent_id()) or ""
        if not session_key:
            resolved_key = await asyncio.to_thread(self.auth.default_session_key, owner)
            if resolved_key is None:
                return workspace_json_response(
                    {
                        "status": "ok",
                        "agent_id": agent_id or None,
                        "tasks": [],
                        "total": 0,
                        "queued_count": 0,
                        "current_count": 0,
                        "inventory_digest": _EMPTY_TASK_INVENTORY_DIGEST,
                    }
                )
            session_key = resolved_key
        if not agent_id:
            return workspace_json_response(
                {
                    "status": "ok",
                    "agent_id": None,
                    "tasks": [],
                    "total": 0,
                    "queued_count": 0,
                    "current_count": 0,
                    "inventory_digest": _EMPTY_TASK_INVENTORY_DIGEST,
                }
            )
        proxied = _WorkspaceRequestProxy(
            request,
            verified_session=web_session,
            query_overrides={"session_key": session_key, "agent_id": agent_id},
        )
        return await self.controls._handle_web_chat_tasks(proxied)  # type: ignore[arg-type]

    async def handle_tasks_control(self, request: web.Request) -> web.Response:
        web_session = self.auth.require_workspace_session(request)
        owner = str(web_session.canonical_user_id or "").strip()
        payload = await self._access._json_payload(request)
        raw_action = str(payload.get("action") or "").strip().lower()
        if raw_action not in {"cancel", "remove", "purge"}:
            raise WorkspaceApiError(
                400,
                "bad_request",
                "action must be one of cancel, remove, or purge.",
            )
        normalized_action = "remove" if raw_action == "cancel" else raw_action
        digest = str(payload.get("inventory_digest") or "").strip()
        if not _DIGEST_RE.fullmatch(digest):
            raise WorkspaceApiError(
                400,
                "bad_request",
                "inventory_digest must be a 64-character lowercase hex digest.",
            )
        raw_task_id = payload.get("task_id")
        task_id: str | None = None
        if raw_task_id is not None:
            if not isinstance(raw_task_id, str) or not raw_task_id.strip():
                raise WorkspaceApiError(
                    400,
                    "bad_request",
                    "task_id must be a non-empty string when provided.",
                )
            task_id = raw_task_id.strip()
        if normalized_action == "remove" and not task_id:
            raise WorkspaceApiError(
                400,
                "bad_request",
                "task_id is required when action is cancel or remove.",
            )
        session_key = str(payload.get("session_key") or "").strip()
        if session_key:
            await asyncio.to_thread(
                self.auth.permission_api_context,
                request,
                web_session,
                session_key=session_key,
            )
        else:
            resolved_key = await asyncio.to_thread(self.auth.default_session_key, owner)
            if resolved_key is None:
                raise WorkspaceApiError(
                    409,
                    "no_thread",
                    "Create a Web Chat thread first or specify session_key.",
                )
            session_key = resolved_key
        agent_id = str(payload.get("agent_id") or "").strip()
        if not agent_id:
            agent_id = (await self._default_task_agent_id()) or ""
            if not agent_id:
                raise WorkspaceApiError(
                    409,
                    "conflict",
                    "No active team agent is available for task control.",
                )
        updated_payload = {
            **payload,
            "session_key": session_key,
            "agent_id": agent_id,
            "action": normalized_action,
            "task_id": task_id,
            "inventory_digest": digest,
        }
        proxied = _WorkspaceRequestProxy(
            request,
            verified_session=web_session,
            json_override=updated_payload,
        )
        response = await self.controls._handle_web_chat_tasks(proxied)  # type: ignore[arg-type]
        if response.status == 200:
            self.broker.notify(owner, domains=(DOMAIN_TASKS,))
        return response

    # -- live event stream ------------------------------------------------------

    async def handle_events_stream(self, request: web.Request) -> web.StreamResponse:
        return await stream_workspace_events(
            request,
            auth=self.auth,
            broker=self.broker,
        )


__all__ = [
    "WebsiteWorkspaceApiHandlers",
    "WorkspaceApiError",
    "workspace_error_middleware",
    "workspace_json_response",
]
