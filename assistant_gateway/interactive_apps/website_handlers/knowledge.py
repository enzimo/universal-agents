"""HTTP routes of the Web Chat Knowledge page (``/webchat?view=knowledge``).

Every route needs the signed-in browser session; changes also need the write
checks every Settings change uses (same origin, fetch metadata and the CSRF
header). Requests name the browser's own Web Chat thread (``session_key``),
which must belong to the signed-in person (``_permission_api_context``). The
person is always the session's user; the browser never names one.

Like the other Web Chat routes, these have no tool catalog entries: they are
people's own controls, protected by the session, the write checks and the
ownership rule (``access_control.knowledge_access``), not agent operations.

What a request may do is decided by the team services' knowledge service; a
refusal comes back with its stable code, plain words, and, for content held
for review or never stored, where it is (never the text itself).

When a request was not sent (the person is not in the team, their copy could
not be made current), the browser gets the gateway's plain reason. When the team
services give no answer, even to the gateway's second try under the same id, or
refuse the request itself (contract README "Refused requests"), the browser gets
plain words and the code goes to the log: ``handler_failed`` means the handler
started and its result is unknown, so a change may have been saved; every other
refusal came before the handler ran, so nothing was changed. A change whose
result is unknown asks the person to refresh before trying again, because trying
again sends a new command.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Coroutine
from typing import Any, Mapping, TypeVar

from aiohttp import web
from pydantic import ValidationError

from assistant_gateway.application.ask_conversation_service import (
    AskConversationSaveRefused,
    GatewayAskConversationService,
)
from assistant_gateway.application.team_commands import (
    TeamCommandRefused,
    TeamServicesNoAnswer,
)
from ua_kernel.team_services_errors import TeamServicesUnavailable
from assistant_gateway.application.knowledge_health import (
    HISTORY_NOT_SUPPORTED_TEXT,
    GatewayKnowledgeHealthAndExport,
    KnowledgeExportBusyError,
)
from assistant_gateway.application.knowledge_pages import (
    KNOWLEDGE_OFF_TEXT,
    GatewayKnowledgeRefused,
)
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.website_application import (
    WEB_CHAT_CHAT_ID,
    GatewaySessionAliasConflict,
    WebsiteGatewayApplication,
)
from custom_messages.contracts.runtime_v1 import DELIVERY_CHANNEL_WEBSITE
from assistant_gateway.interactive_apps.website_handlers.operations import WebsiteKnowledgeHandlersOperations
from assistant_gateway.interactive_apps.website_handlers.workspace_download import (
    build_content_disposition,
    download_security_headers,
)
from assistant_gateway.interactive_apps.website_support import WebChatSession
from custom_messages.contracts.control_v1 import (
    KNOWLEDGE_READ_ACTIONS,
    KnowledgeCommandAction,
    KnowledgeCommandPayload,
    KnowledgeCommandResultPayload,
)
from custom_messages.wire.refusals import HANDLER_FAILED
from knowledge_base.exporter import (
    ExportFormat,
    ExportSizeLimitError,
    ExportSpace,
    KnowledgeExportError,
)

LOGGER = logging.getLogger(__name__)

# HTTP status for each Knowledge page refusal code (application.knowledge_wire.REFUSAL_CODES).
REFUSAL_STATUS = {
    "authorization_denied": 403,
    "conflict": 409,
    "request_open": 409,
    "delivery_pending": 409,
    "conversation_changed": 409,
    "page_exists": 409,
    "merged": 409,
    "review_required": 409,
    "sensitive_content": 422,
    "ask_save_failed": 422,
    "not_found": 404,
    "invalid_request": 400,
    "export_too_large": 413,
    "export_failed": 422,
    "export_busy": 429,
    "unexpected_error": 500,
    "knowledge_off": 503,
    "runtime_error": 503,
}
# The browser's change routes (`.../pages/{space}/{page}/{change}`), as knowledge actions.
PAGE_CHANGES = {
    "save": KnowledgeCommandAction.WRITE,
    "notes": KnowledgeCommandAction.ADD_NOTE,
    "archive": KnowledgeCommandAction.ARCHIVE,
    "revert": KnowledgeCommandAction.REVERT,
    "mark": KnowledgeCommandAction.MARK,
}
CONTRIBUTION_DECISIONS = {
    "publish": KnowledgeCommandAction.PUBLISH_CONTRIBUTION,
    "withdraw": KnowledgeCommandAction.WITHDRAW_CONTRIBUTION,
}
# What a change request's body may set; everything else comes from the route or the session.
CHANGE_FIELDS = (
    "title", "summary", "body", "tags", "topic_path", "note", "confirm_review", "base_revision", "revision", "edited",
    "sensitivity", "record_digest",
)
# Creating a new page may also supply an explicit slug (`page`, e.g. from a red link).
CREATE_FIELDS = (*CHANGE_FIELDS, "page")
# A decision may also name the page a proposed new page is published under (the
# editor's Page name field); existing-page routes take the page from the address instead.
DECISION_FIELDS = (*CHANGE_FIELDS, "page")
NOT_VALID_TEXT = (
    "Nothing was saved because the request was not valid (a value is missing, too long or of the wrong kind). "
    "Check the fields and try again."
)
TEAM_SERVICES_SILENT_TEXT = (
    "The team services did not answer, so the result is unknown. Refresh to see whether the change was saved."
)
TEAM_SERVICES_SILENT_READ_TEXT = "The team services did not answer. Try again in a moment."
CHANGE_UNKNOWN_TEXT = (
    "The team services could not finish this request, so the result is unknown. Refresh to see whether the change "
    "was saved before you try again."
)
READ_FAILED_TEXT = (
    "The team services could not answer this request. Try again; if it keeps failing, an administrator can find the "
    "reason in the team services' log."
)
REQUEST_REFUSED_TEXT = (
    "The team services turned this request down before running it, so nothing was changed. Try again in a moment; "
    "if it keeps happening, an administrator can find the reason in the gateway's log."
)
NOT_ALLOWED_TEXT = "You cannot open or change this. Only the person whose pages or proposals these are can."
EXPORT_UNEXPECTED_TEXT = "The knowledge export could not be built. Try again in a moment."
EXPORT_RENDER_FAILED_TEXT = (
    "This knowledge export could not be rendered. An administrator can check the gateway log for details."
)
HEALTH_UNEXPECTED_TEXT = "Wiki Health could not be computed right now. Try again in a moment."

_DISCONNECT_POLL_SECONDS = 0.25
_T = TypeVar("_T")

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _client_disconnected(request: web.Request) -> bool:
    transport = request.transport
    if transport is None:
        return True
    is_closing = getattr(transport, "is_closing", None)
    return callable(is_closing) and is_closing() is True


async def _run_with_disconnect_cancel(
    request: web.Request,
    coro: Coroutine[Any, Any, _T],
    *,
    poll_interval: float = _DISCONNECT_POLL_SECONDS,
) -> _T:
    """Cancel a long-running handler coroutine when the HTTP client closes its connection (C40)."""

    if _client_disconnected(request):
        coro.close()
        raise asyncio.CancelledError()
    task = asyncio.create_task(coro)
    try:
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=poll_interval)
            if done:
                break
            if _client_disconnected(request):
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                raise asyncio.CancelledError()
        return task.result()
    except asyncio.CancelledError:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        raise


def _parse_bool_query(raw: str | None, *, default: bool) -> bool | None:
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    return None


def _parse_space_query(raw: str | None) -> ExportSpace | None:
    if raw is None or not raw.strip():
        return ExportSpace.TEAM
    try:
        return ExportSpace(raw.strip().lower())
    except ValueError:
        return None


def _parse_format_query(raw: str | None) -> ExportFormat | None:
    if raw is None or not raw.strip():
        return ExportFormat.MARKDOWN
    try:
        return ExportFormat(raw.strip().lower())
    except ValueError:
        return None


def _ask_thread_session_payload(session: Any) -> dict[str, Any] | None:
    if session is None:
        return None
    return {
        "session_key": session.session_key,
        "session_alias": session.session_alias,
        "conversation_id": session.conversation_id,
        "updated_at": session.updated_at,
        "parallel_thread": session.parallel_thread,
    }


class WebsiteKnowledgeHandlers:
    """The Knowledge page's routes (module docstring)."""

    def __init__(
        self,
        *,
        application: WebsiteGatewayApplication,
        operations: WebsiteKnowledgeHandlersOperations,
        workspace_service: GatewayKnowledgeHealthAndExport | None = None,
    ) -> None:
        self.application = application
        self.operations = operations
        self.workspace_service = workspace_service or GatewayKnowledgeHealthAndExport(
            knowledge_provider=lambda: self.application.knowledge
        )
        self.ask_service = GatewayAskConversationService(
            application=application,
            on_saved_personal_page=lambda person_id: self.workspace_service.invalidate_health_cache(
                person_id=person_id,
                space="personal",
            ),
        )

    async def access(self, request: web.Request) -> web.Response:
        """Whether the knowledge base is on, so the Settings rail shows the Knowledge link only then."""

        self._signed_in(request)
        return self.operations._permission_json_response(
            {"status": "ok", "enabled": self.application.knowledge.enabled}
        )

    @staticmethod
    def _registered_owner(web_session: WebChatSession) -> str:
        owner = str(web_session.canonical_user_id or "").strip()
        if not owner:
            raise web.HTTPForbidden(
                text="Sign in with a registered user account to use the Knowledge Base."
            )
        return owner

    def _read_ask_thread_sync(self, owner: str) -> tuple[Any, str]:
        session = self.application.sessions.find_knowledge_ask_session(
            owner_canonical_user_id=owner,
        )
        event_cursor = self.application.transcripts.snapshot_cursor()
        return session, event_cursor

    async def _optional_json_object(self, request: web.Request) -> dict[str, Any]:
        raw = await request.read()
        if not raw or not raw.strip():
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise web.HTTPBadRequest(text="Request body must be JSON.") from exc
        if not isinstance(parsed, dict):
            raise web.HTTPBadRequest(text="Request body must be a JSON object.")
        return parsed

    async def get_ask_thread(self, request: web.Request) -> web.Response:
        """Find the signed-in person's active Knowledge Ask thread without creating or reopening one."""

        web_session = self._signed_in(request)
        owner = self._registered_owner(web_session)
        if not self.application.knowledge.enabled:
            return self._refused("knowledge_off", KNOWLEDGE_OFF_TEXT)
        session, event_cursor = await asyncio.to_thread(self._read_ask_thread_sync, owner)
        return self.operations._permission_json_response(
            {
                "status": "ok",
                "canonical_user_id": owner,
                "session": _ask_thread_session_payload(session),
                "event_cursor": event_cursor,
            }
        )

    async def ensure_ask_thread(self, request: web.Request) -> web.Response:
        """Find, reopen if archived, or create the signed-in person's Knowledge Ask thread.

        Owner and display name come strictly from the signed-in browser session,
        never from the request body. Protected by cookie session, Origin,
        Sec-Fetch-Site, and X-UA-Permission-CSRF write checks.
        """

        web_session = self.operations._require_permission_write_authority(request)
        owner = self._registered_owner(web_session)
        if not self.application.knowledge.enabled:
            return self._refused("knowledge_off", KNOWLEDGE_OFF_TEXT)
        try:
            result, event_cursor = await self.ask_service.ensure_ask_thread(
                owner=owner,
                display_name=web_session.display_name,
            )
        except GatewaySessionAliasConflict as exc:
            raise web.HTTPConflict(
                text="Could not create an Ask thread right now. Try again."
            ) from exc
        return self.operations._permission_json_response(
            {
                "status": "ok",
                "canonical_user_id": owner,
                "session": _ask_thread_session_payload(result.session),
                "created": result.created,
                "reopened": result.reopened,
                "event_cursor": event_cursor,
            },
            status=201 if result.created else 200,
        )

    async def new_ask_conversation(self, request: web.Request) -> web.Response:
        """Save the signed-in person's Ask thread as a read-only personal knowledge page, lock it, and start fresh."""

        web_session = self.operations._require_permission_write_authority(request)
        owner = self._registered_owner(web_session)
        if not self.application.knowledge.enabled:
            return self._refused("knowledge_off", KNOWLEDGE_OFF_TEXT)
        body = await self._optional_json_object(request)
        raw_session_key = body.get("session_key")
        if raw_session_key is not None and not isinstance(raw_session_key, str):
            return self._refused("invalid_request", NOT_VALID_TEXT)
        requested_session_key = raw_session_key.strip() if isinstance(raw_session_key, str) else None
        try:
            outcome = await self.ask_service.start_new_ask_conversation(
                owner=owner,
                display_name=web_session.display_name,
                requested_session_key=requested_session_key or None,
            )
        except GatewayKnowledgeRefused as refused:
            context = GatewayRouteContextV1(
                session_key=requested_session_key or f"web-ask-new:{owner}",
                channel_name=DELIVERY_CHANNEL_WEBSITE,
                user_id=owner,
                chat_id=WEB_CHAT_CHAT_ID,
                canonical_user_id=owner,
            )
            return self._refused_gateway(
                refused, context=context, action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION.value
            )
        except PermissionError:
            return self._refused("authorization_denied", NOT_ALLOWED_TEXT)
        except (TeamCommandRefused, TeamServicesUnavailable) as exc:
            return self._not_decided(
                owner,
                KnowledgeCommandPayload(action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION),
                exc,
            )
        except GatewaySessionAliasConflict as exc:
            raise web.HTTPConflict(
                text="Could not start a new Ask thread right now. Try again."
            ) from exc

        if isinstance(outcome, AskConversationSaveRefused):
            details: dict[str, Any] = {}
            if outcome.reason_code:
                details["reason_code"] = outcome.reason_code
            if outcome.available_after:
                details["available_after"] = outcome.available_after
            return self.operations._permission_json_response(
                {
                    "status": "refused",
                    "error": {"code": outcome.code, "message": outcome.message},
                    **details,
                },
                status=outcome.status,
            )
        return self.operations._permission_json_response(
            {
                "status": "ok",
                "canonical_user_id": owner,
                "saved": outcome.saved,
                "already_saved": outcome.already_saved,
                "saved_page": outcome.saved_page,
                "saved_page_slug": outcome.saved_page_slug,
                "saved_page_url": outcome.saved_page_url,
                "previous_session_key": outcome.previous_session_key,
                "part_count": outcome.part_count,
                "message_count": outcome.message_count,
                "redacted_count": outcome.redacted_count,
                "session": _ask_thread_session_payload(outcome.session),
                "event_cursor": outcome.event_cursor,
            }
        )

    async def list_ask_history(self, request: web.Request) -> web.Response:
        """List the signed-in person's newest 25 saved Ask conversations from their personal knowledge space."""

        web_session = self._signed_in(request)
        owner = self._registered_owner(web_session)
        if not self.application.knowledge.enabled:
            return self._refused("knowledge_off", KNOWLEDGE_OFF_TEXT)
        session_key = str(request.query.get("session_key") or "").strip()
        if session_key:
            context = await self._require_session_context(request, web_session, session_key)
        else:
            context = GatewayRouteContextV1(
                session_key=f"web-ask-history:{owner}",
                channel_name=DELIVERY_CHANNEL_WEBSITE,
                user_id=owner,
                chat_id=WEB_CHAT_CHAT_ID,
                canonical_user_id=owner,
            )
        try:
            history = await self.ask_service.list_ask_history(context)
        except GatewayKnowledgeRefused as refused:
            return self._refused_gateway(refused, context=context, action="ask_history")
        except PermissionError:
            return self._refused("authorization_denied", NOT_ALLOWED_TEXT)
        except (TeamCommandRefused, TeamServicesUnavailable) as exc:
            return self._not_decided(
                owner,
                KnowledgeCommandPayload(action=KnowledgeCommandAction.LIST),
                exc,
            )
        return self.operations._permission_json_response(
            {
                "status": "ok",
                "items": [item.to_payload() for item in history.items],
                "total": history.total,
            }
        )

    async def list_pages(self, request: web.Request) -> web.Response:
        query = request.query
        return await self._read(
            request,
            {
                "action": KnowledgeCommandAction.LIST,
                "space": query.get("space", "team"),
                "status": query.get("status", "active"),
                "query": query.get("query", ""),
                "offset": query.get("offset", "0"),
            },
        )

    async def read_page(self, request: web.Request) -> web.Response:
        fields = {"action": KnowledgeCommandAction.READ, **_page_route(request)}
        if request.query.get("revision"):
            fields["revision"] = request.query["revision"]
        return await self._read(request, fields)

    async def history(self, request: web.Request) -> web.Response:
        return await self._read(request, {"action": KnowledgeCommandAction.HISTORY, **_page_route(request)})

    async def list_contributions(self, request: web.Request) -> web.Response:
        return await self._read(
            request,
            {"action": KnowledgeCommandAction.LIST_CONTRIBUTIONS, "offset": request.query.get("offset", "0")},
        )

    async def counts(self, request: web.Request) -> web.Response:
        """How many proposals wait for the signed-in person: the My proposals,
        Knowledge link and cog badges (ui/DESIGN.md, "Attention counts")."""

        web_session = self._signed_in(request)
        session_key = str(request.query.get("session_key") or "")
        fields = {"action": KnowledgeCommandAction.COUNT_CONTRIBUTIONS}
        result = await self._answer(request, web_session, session_key, fields)
        if isinstance(result, web.Response):
            return result
        return self.operations._permission_json_response({"status": "ok", "pending_proposals": result.total})

    async def read_contribution(self, request: web.Request) -> web.Response:
        return await self._read(
            request,
            {
                "action": KnowledgeCommandAction.READ_CONTRIBUTION,
                "contribution_id": request.match_info.get("contribution_id", ""),
            },
        )

    async def create_page(self, request: web.Request) -> web.Response:
        route = {"action": KnowledgeCommandAction.WRITE, "space": request.match_info.get("space", "")}
        return await self._change(request, route, new_page=True, allowed=CREATE_FIELDS)

    async def change_page(self, request: web.Request) -> web.Response:
        action = PAGE_CHANGES.get(request.match_info.get("change", ""))
        if action is None:
            raise web.HTTPNotFound(text="There is no such change.")
        return await self._change(request, {"action": action, **_page_route(request)})

    async def decide_contribution(self, request: web.Request) -> web.Response:
        action = CONTRIBUTION_DECISIONS.get(request.match_info.get("decision", ""))
        if action is None:
            raise web.HTTPNotFound(text="There is no such decision.")
        route = {"action": action, "contribution_id": request.match_info.get("contribution_id", "")}
        return await self._change(request, route, allowed=DECISION_FIELDS)

    async def health(self, request: web.Request) -> web.Response:
        """Compute Wiki Health (broken links, orphans, stale pages, open notes, frozen pages)."""

        web_session = self._signed_in(request)
        context = await self._require_session_context(
            request, web_session, str(request.query.get("session_key") or "")
        )
        space = _parse_space_query(request.query.get("space"))
        refresh = _parse_bool_query(request.query.get("refresh"), default=False)
        if space is None or refresh is None:
            return self._refused("invalid_request", NOT_VALID_TEXT)
        try:
            report = await _run_with_disconnect_cancel(
                request,
                self.workspace_service.health(context, space=space, refresh=refresh),
            )
        except GatewayKnowledgeRefused as refused:
            return self._refused_gateway(refused, context=context, action="health")
        except PermissionError:
            return self._refused("authorization_denied", NOT_ALLOWED_TEXT)
        except (TeamCommandRefused, TeamServicesUnavailable) as exc:
            return self._not_decided(
                str(context.canonical_user_id or ""),
                KnowledgeCommandPayload(action=KnowledgeCommandAction.LIST),
                exc,
            )
        except Exception:
            LOGGER.exception(
                "Unexpected error computing Wiki Health. event=web_knowledge_health_unexpected_error "
                "person_id=%s space=%s",
                context.canonical_user_id,
                space.value,
            )
            return self._refused("unexpected_error", HEALTH_UNEXPECTED_TEXT)
        return self.operations._permission_json_response(report)

    async def export(self, request: web.Request) -> web.Response:
        """Build and stream an authenticated Knowledge Base ZIP archive (Markdown vault or static HTML)."""

        web_session = self._signed_in(request)
        context = await self._require_session_context(
            request, web_session, str(request.query.get("session_key") or "")
        )
        fmt = _parse_format_query(request.query.get("format"))
        space = _parse_space_query(request.query.get("space"))
        include_archived = _parse_bool_query(request.query.get("include_archived"), default=False)
        include_notes = _parse_bool_query(request.query.get("include_notes"), default=True)
        include_history = _parse_bool_query(request.query.get("include_history"), default=False)
        if (
            fmt is None
            or space is None
            or include_archived is None
            or include_notes is None
            or include_history is None
        ):
            return self._refused("invalid_request", NOT_VALID_TEXT)
        if include_history:
            return self._refused("invalid_request", HISTORY_NOT_SUPPORTED_TEXT)
        try:
            result = await _run_with_disconnect_cancel(
                request,
                self.workspace_service.build_export_zip(
                    context,
                    fmt=fmt,
                    space=space,
                    include_archived=include_archived,
                    include_notes=include_notes,
                ),
            )
        except Exception as exc:
            return self._export_error_response(exc, context=context, fmt=fmt, space=space)

        headers = {
            **download_security_headers(),
            "Content-Disposition": build_content_disposition(
                result.filename, disposition="attachment"
            ),
            "X-Knowledge-Export-Scope": result.scope,
            "X-Knowledge-Export-Format": result.format,
            "X-Knowledge-Export-Page-Count": str(result.page_count),
            "X-Knowledge-Export-Truncated": "true" if result.truncated else "false",
            "X-Knowledge-Export-Incomplete": "true" if result.incomplete else "false",
            "X-Knowledge-Export-Page-Limit": str(result.page_limit),
            "X-Knowledge-Export-Total-Available": str(result.total_available_pages),
            "X-Knowledge-Export-Failed-Reads": str(result.failed_reads),
        }
        return web.Response(
            body=result.zip_bytes,
            content_type="application/zip",
            headers=headers,
        )

    def _export_error_response(
        self,
        exc: Exception,
        *,
        context: GatewayRouteContextV1,
        fmt: ExportFormat,
        space: ExportSpace,
    ) -> web.Response:
        if isinstance(exc, GatewayKnowledgeRefused):
            return self._refused_gateway(exc, context=context, action="export")
        if isinstance(exc, PermissionError):
            return self._refused("authorization_denied", NOT_ALLOWED_TEXT)
        if isinstance(exc, (TeamCommandRefused, TeamServicesUnavailable)):
            return self._not_decided(
                str(context.canonical_user_id or ""),
                KnowledgeCommandPayload(action=KnowledgeCommandAction.LIST),
                exc,
            )
        if isinstance(exc, KnowledgeExportBusyError):
            response = self._refused("export_busy", str(exc))
            response.headers["Retry-After"] = "5"
            return response
        if isinstance(exc, ExportSizeLimitError):
            limit_mb = max(1, (exc.limit_bytes + (1024 * 1024) - 1) // (1024 * 1024))
            return self._refused(
                "export_too_large",
                f"This export is larger than {limit_mb} MiB. Export one space, leave out archived pages, "
                "or ask an administrator for an offline export.",
            )
        if isinstance(exc, KnowledgeExportError):
            if exc.page_ref:
                return self._refused(
                    "export_failed",
                    f"Could not render {exc.page_ref} for export. "
                    "An administrator can check the gateway log for details.",
                )
            LOGGER.warning(
                "Knowledge export refused by exporter. event=web_knowledge_export_failed "
                "person_id=%s format=%s space=%s reason=%s",
                context.canonical_user_id,
                fmt.value,
                space.value,
                exc,
            )
            return self._refused("export_failed", EXPORT_RENDER_FAILED_TEXT)
        LOGGER.exception(
            "Unexpected error building knowledge export. event=web_knowledge_export_unexpected_error "
            "person_id=%s format=%s space=%s",
            context.canonical_user_id,
            fmt.value,
            space.value,
        )
        return self._refused("unexpected_error", EXPORT_UNEXPECTED_TEXT)

    # -- shared --------------------------------------------------------------------

    def _signed_in(self, request: web.Request) -> WebChatSession:
        return self.operations._require_permission_browser_session(request)

    async def _read(self, request: web.Request, fields: dict[str, Any]) -> web.Response:
        web_session = self._signed_in(request)
        return await self._run(request, web_session, str(request.query.get("session_key") or ""), fields)

    async def _change(
        self,
        request: web.Request,
        route: dict[str, Any],
        *,
        new_page: bool = False,
        allowed: tuple[str, ...] = CHANGE_FIELDS,
    ) -> web.Response:
        web_session = self.operations._require_permission_write_authority(request)
        body = await self.operations._json_payload(request)
        fields = {name: body[name] for name in allowed if name in body}
        if new_page:
            # A new page is always created, never an edit of one with the same name.
            fields["base_revision"] = 0
        return await self._run(request, web_session, str(body.get("session_key") or ""), {**fields, **route})

    async def _run(
        self, request: web.Request, web_session: WebChatSession, session_key: str, fields: Mapping[str, Any]
    ) -> web.Response:
        result = await self._answer(request, web_session, session_key, fields)
        if isinstance(result, web.Response):
            return result
        return self.operations._permission_json_response({"status": "ok", **result.model_dump(mode="json")})

    async def _require_session_context(
        self, request: web.Request, web_session: WebChatSession, session_key: str
    ) -> GatewayRouteContextV1:
        cleaned = session_key.strip()
        if not cleaned:
            raise web.HTTPBadRequest(text="session_key is required.")
        # Checking that the thread is the person's reads the sessions (website_handlers.off_loop).
        return await asyncio.to_thread(
            self.operations._permission_api_context, request, web_session, session_key=cleaned
        )

    def _refused_gateway(
        self,
        refused: GatewayKnowledgeRefused,
        *,
        context: GatewayRouteContextV1,
        action: str,
    ) -> web.Response:
        LOGGER.info(
            "A Knowledge page request was refused. event=web_knowledge_refused person_id=%s action=%s code=%s",
            context.canonical_user_id,
            action,
            refused.code,
        )
        return self._refused(
            refused.code,
            refused.message,
            review_flags=[flag.model_dump(mode="json") for flag in refused.review_flags],
            current_revision=refused.current_revision,
            merged_into=refused.merged_into,
        )

    async def _answer(
        self, request: web.Request, web_session: WebChatSession, session_key: str, fields: Mapping[str, Any]
    ) -> KnowledgeCommandResultPayload | web.Response:
        """The team services' result for one request, or the refusal to send the browser."""

        context = await self._require_session_context(request, web_session, session_key)
        try:
            payload = KnowledgeCommandPayload.model_validate(dict(fields))
        except ValidationError as exc:
            LOGGER.info(
                "A Knowledge page request was not valid. event=web_knowledge_invalid person_id=%s errors=%s",
                context.canonical_user_id,
                [".".join(str(part) for part in error["loc"]) for error in exc.errors()],
            )
            return self._refused("invalid_request", NOT_VALID_TEXT)
        try:
            result = await self.application.knowledge.run(context, payload)
        except GatewayKnowledgeRefused as refused:
            return self._refused_gateway(refused, context=context, action=payload.action.value)
        except PermissionError:
            return self._refused("authorization_denied", NOT_ALLOWED_TEXT)
        except (TeamCommandRefused, TeamServicesUnavailable) as exc:
            return self._not_decided(str(context.canonical_user_id or ""), payload, exc)
        if payload.action not in KNOWLEDGE_READ_ACTIONS:
            self.workspace_service.invalidate_health_cache(
                person_id=str(context.canonical_user_id or ""),
                space=str(payload.space or "") or None,
            )
        return result

    def _not_decided(
        self, person_id: str, payload: KnowledgeCommandPayload, exc: TeamCommandRefused | TeamServicesUnavailable
    ) -> web.Response:
        """The team services refused the request itself or did not answer (module docstring)."""

        reads = payload.action in KNOWLEDGE_READ_ACTIONS
        if isinstance(exc, TeamServicesNoAnswer):
            LOGGER.warning(
                "The team services did not answer a Knowledge page request. event=web_knowledge_unanswered "
                "person_id=%s action=%s reason=%s", person_id, payload.action.value, exc,
            )
            return self._refused("runtime_error", TEAM_SERVICES_SILENT_READ_TEXT if reads else TEAM_SERVICES_SILENT_TEXT)
        if isinstance(exc, TeamServicesUnavailable):
            # Not sent: the gateway's own words say why and that nothing changed.
            LOGGER.warning(
                "A Knowledge page request was not sent to the team services. event=web_knowledge_not_sent "
                "person_id=%s action=%s reason=%s", person_id, payload.action.value, exc,
            )
            return self._refused("runtime_error", str(exc))
        LOGGER.warning(
            "The team services refused a Knowledge page request itself. event=web_knowledge_request_refused "
            "person_id=%s action=%s code=%s", person_id, payload.action.value, exc.code,
        )
        if exc.code != HANDLER_FAILED:
            return self._refused("runtime_error", REQUEST_REFUSED_TEXT)
        return self._refused("runtime_error", READ_FAILED_TEXT if reads else CHANGE_UNKNOWN_TEXT)

    def _refused(self, code: str, message: str, **details: Any) -> web.Response:
        return self.operations._permission_json_response(
            {"status": "refused", "error": {"code": code, "message": message}, **details},
            status=REFUSAL_STATUS.get(code, 400),
        )


def _page_route(request: web.Request) -> dict[str, str]:
    return {"space": request.match_info.get("space", ""), "page": request.match_info.get("page", "")}


__all__ = ["WebsiteKnowledgeHandlers"]
