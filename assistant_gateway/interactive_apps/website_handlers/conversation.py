from __future__ import annotations
import asyncio
from collections.abc import Mapping
import json
import logging
import re
from typing import Any
from aiohttp import web
from assistant_gateway.interactive_apps.website_support import require_website_runtime
from assistant_gateway.application.ask_conversation_pages import saved_knowledge_page_url
from assistant_gateway.application.knowledge_pages import (
    KNOWLEDGE_OFF_TEXT,
    GatewayKnowledgeRefused,
)
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.team_commands import (
    TeamCommandRefused,
    TeamServicesNoAnswer,
)
from ua_kernel.team_services_errors import TeamServicesUnavailable
from assistant_gateway.attachment_media import (
    attachment_disposition_for_content_type,
    attachment_response_content_type,
)
from assistant_gateway.attachments import StagedAttachmentUnavailable
from assistant_gateway.application.command_help import (
    build_web_chat_help,
)
from assistant_gateway.application.transient_presentation import GatewayTransientAction
from assistant_gateway.application.commands.account_link import ACCOUNT_LINK_COMMAND
from secure_tools.broker_pages import card_view_url
from custom_messages.contracts.chat_commands import UPGRADE_COMMAND
from ua_kernel.gateway_domain.message_types import (
    ACCOUNT_LINK_COMMAND_MESSAGE_TYPE,
    AUTH_COMMAND_MESSAGE_TYPE,
    COMMAND_REPLY_MESSAGE_TYPE,
    SENSITIVE_USER_COMMAND_MESSAGE_TYPE,
    TEAM_EXPORT_COMMAND_MESSAGE_TYPE,
)
from assistant_gateway.application.gateway_application import (
    GatewayApplicationResponse,
    GatewaySession,
)
from assistant_gateway.application.transcript_service import (
    TranscriptCursorError,
    record_sent_knowledge_view_summary,
)
from assistant_gateway.application.web_chat_threads import (
    InvalidThreadPlacement,
    saved_ask_thread_payload,
    thread_list_payload,
)
from ua_kernel.gateway_domain.sessions import SavedAskSessionLockedError
from assistant_gateway.application.website_application import (
    WEB_CHAT_CHAT_ID,
    WEB_CHAT_THREAD_ACTION_REFUSAL,
    WEB_CHAT_THREAD_LIST_LIMIT,
    ArchivedThreadCursorError,
    GatewayReservedSessionAliasError,
    GatewaySessionAliasConflict,
    WebChatParallelSettingResult,
    WebChatThreadAction,
    WebChatThreadPlacementResult,
    WebTranscriptMessageV1,
    WebsiteGatewayApplication,
    web_chat_threads_revision,
)
from runtime_settings.interactive_apps import InternalWebsiteAppSettings
from assistant_gateway.inbound_attachments import (
    AttachmentValidationError,
    attachment_debug_summary,
)
from assistant_gateway.interactive_apps.host_ports import (
    InteractiveAppRuntimeContext,
)
from custom_messages.contracts.control_v1 import (
    KnowledgeCommandAction,
    KnowledgeCommandPayload,
)
from custom_messages.contracts.conversation_reference_v1 import (
    ConversationReferenceV1,
    ConversationReferenceValidationError,
    parse_referenced_conversations,
)
from custom_messages.contracts.knowledge_view_v1 import (
    KNOWLEDGE_VIEW_PAGE_PATTERN,
    KNOWLEDGE_VIEW_TITLE_MAX_CHARS,
    KnowledgeView,
    KnowledgeViewValidationError,
    encode_knowledge_view,
    parse_knowledge_view,
)
from custom_messages.contracts.runtime_v1 import (
    DELIVERY_CHANNEL_WEBSITE,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from assistant_gateway.interactive_apps.website_support import (
    LOGGER,
    _CLIENT_ID_PATTERN,
    _WEB_CHAT_ALLOWED_COMMANDS,
    _WEB_CHAT_COMMAND_NOT_AVAILABLE,
)
from .knowledge import REFUSAL_STATUS
from .off_loop import off_loop
from .operations import WebsiteConversationHandlersOperations
from .event_stream import stream_events
from .workspace_download import (
    build_content_disposition,
    download_security_headers,
)


_KNOWLEDGE_VIEW_PAGE_RE = re.compile(KNOWLEDGE_VIEW_PAGE_PATTERN)
_CONTROL_OR_WHITESPACE_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\s]+")
_RECIPIENT_LEAD = "lead"

_KNOWLEDGE_VIEW_HTTP_ERRORS: dict[int, type[web.HTTPException]] = {
    400: web.HTTPBadRequest,
    403: web.HTTPForbidden,
    404: web.HTTPNotFound,
    409: web.HTTPConflict,
    422: web.HTTPUnprocessableEntity,
    500: web.HTTPInternalServerError,
    503: web.HTTPServiceUnavailable,
}


def _safe_knowledge_view_log_summary(raw_view: Any) -> tuple[str, str, int, int]:
    """Return safe log metadata (page, revision, block_count, selection_len); never logs page text (C02)."""

    if isinstance(raw_view, KnowledgeView):
        sel_len = len(raw_view.selection.text) if raw_view.selection is not None else 0
        return raw_view.page, str(raw_view.revision), len(raw_view.blocks_in_view), sel_len
    if not isinstance(raw_view, Mapping):
        return "<invalid>", "<invalid>", 0, 0
    raw_page = raw_view.get("page")
    page = raw_page if isinstance(raw_page, str) and _KNOWLEDGE_VIEW_PAGE_RE.fullmatch(raw_page) else "<invalid>"
    raw_rev = raw_view.get("revision")
    revision = (
        str(raw_rev)
        if isinstance(raw_rev, int) and not isinstance(raw_rev, bool)
        else "<invalid>"
    )
    raw_blocks = raw_view.get("blocks_in_view")
    block_count = len(raw_blocks) if isinstance(raw_blocks, list) else 0
    raw_sel = raw_view.get("selection")
    selection_len = (
        len(raw_sel["text"])
        if isinstance(raw_sel, Mapping) and isinstance(raw_sel.get("text"), str)
        else 0
    )
    return page, revision, block_count, selection_len


def _sanitize_knowledge_title(raw_title: str | None) -> str | None:
    cleaned = _CONTROL_OR_WHITESPACE_RE.sub(" ", str(raw_title or "")).strip()
    if not cleaned:
        return None
    return cleaned[:KNOWLEDGE_VIEW_TITLE_MAX_CHARS].strip() or None


def _raise_knowledge_view_http_error(status: int, message: str) -> None:
    exc_cls = _KNOWLEDGE_VIEW_HTTP_ERRORS.get(status, web.HTTPBadRequest)
    raise exc_cls(text=message)


def transient_action_fields(action: GatewayTransientAction) -> dict[str, Any]:
    """The browser's view of a memory-only action: its label, address and expiry.

    A broker page also gets ``frame_url``, its card view, which Web Chat shows
    inside the conversation in a sandboxed frame (assets/broker_card.js); ``url``
    stays the full page for "Open in its own tab" and for every other link.
    """

    fields: dict[str, Any] = {
        "label": action.label,
        "url": action.url,
        "expires_at_utc": action.expires_at_utc,
    }
    if action.broker_page and action.url:
        fields["frame_url"] = card_view_url(action.url)
    return fields

def read_owner_threads_for_states(
    application: WebsiteGatewayApplication,
    owner: str,
) -> tuple[list[Any], list[tuple[str, str]]]:
    """Read an owner's listed threads and archived saved-Ask refs (synchronous DB read)."""

    listed = application.sessions.list_web_chat_threads(
        owner_canonical_user_id=owner,
    )
    list_saved_refs = getattr(
        application.sessions, "list_saved_ask_session_refs", None
    )
    saved_ask_refs = (
        list_saved_refs(
            owner_canonical_user_id=owner,
            limit=WEB_CHAT_THREAD_LIST_LIMIT,
        )
        if callable(list_saved_refs)
        else []
    )
    return listed, saved_ask_refs


async def build_owner_thread_states(
    application: WebsiteGatewayApplication,
    *,
    owner: str,
    listed: list[Any],
    saved_ask_refs: list[tuple[str, str]],
) -> Any:
    """Schedule coordination refresh for active threads and build live thread states."""

    has_active = any(
        getattr(thread, "running_task_id", None)
        or getattr(thread, "has_open_request", False)
        for thread in listed
    )
    schedule_refresh = getattr(
        application.sessions, "schedule_thread_coordination_refresh", None
    )
    if has_active and callable(schedule_refresh):
        schedule_refresh(owner_canonical_user_id=owner, has_active=True)
    build_states = getattr(application.sessions, "build_thread_states", None)
    if callable(build_states):
        return build_states(
            owner_canonical_user_id=owner,
            threads=listed,
            saved_ask_refs=saved_ask_refs,
        )
    return await asyncio.to_thread(
        application.sessions.web_chat_thread_states,
        owner_canonical_user_id=owner,
    )


class WebsiteConversationHandlers:
    """Own conversation HTTP behavior with explicit state and bound operations."""

    def __init__(
        self,
        *,
        application: WebsiteGatewayApplication,
        config: InternalWebsiteAppSettings,
        logger: logging.Logger | None,
        runtime: InteractiveAppRuntimeContext | None,
        normalize_session_id: bool = False,
        allowed_commands: frozenset[str] | None = None,
        refuse_disallowed_commands_with_403: bool = False,
        require_web_chat_channel: bool = False,
        allow_recipient_lead: bool = False,
    ) -> None:
        self.operations: WebsiteConversationHandlersOperations
        self._logger = logger or LOGGER
        self.application = application
        self.channel_name = DELIVERY_CHANNEL_WEBSITE
        self.runtime = runtime
        self.settings = config
        self._normalize_session_id = normalize_session_id
        self._allowed_commands = (
            allowed_commands
            if allowed_commands is not None
            else frozenset(_WEB_CHAT_ALLOWED_COMMANDS)
        )
        self._refuse_disallowed_commands_with_403 = refuse_disallowed_commands_with_403
        self._require_web_chat_channel = require_web_chat_channel
        self._allow_recipient_lead = allow_recipient_lead

    def _saved_ask_locked_response(
        self,
        *,
        session_key: str,
        saved_knowledge_page: str | None,
        message: str,
    ) -> web.Response:
        page_ref = saved_knowledge_page
        if page_ref is None:
            details = self.application.sessions.get_session_details(session_key)
            if details is not None:
                page_ref = details.saved_knowledge_page
        payload: dict[str, Any] = {
            "status": "refused",
            "code": "thread_saved",
            "error": {"code": "thread_saved", "message": message},
            "saved_knowledge_page": page_ref,
            "saved_knowledge_url": saved_knowledge_page_url(page_ref),
        }
        return web.json_response(payload, status=409, headers={"Cache-Control": "no-store"})

    async def _handle_web_chat_sessions(
        self,
        request: web.Request,
        *,
        include_truncated: bool = False,
    ) -> web.Response:
        owner, event_cursor, listed, archived_listed, truncated = await asyncio.to_thread(
            self._read_web_chat_sessions_sync,
            request,
            check_truncated=include_truncated,
        )
        has_active = any(thread.running_task_id or thread.has_open_request for thread in listed)
        schedule_refresh = getattr(self.application.sessions, "schedule_thread_coordination_refresh", None)
        if has_active and callable(schedule_refresh):
            schedule_refresh(owner_canonical_user_id=owner, has_active=True)
        sessions = [thread_list_payload(thread) for thread in listed]
        archived_sessions = [saved_ask_thread_payload(thread) for thread in archived_listed]
        saved_ask_refs = [
            (thread.session_key, thread.saved_knowledge_page)
            for thread in archived_listed
            if thread.saved_knowledge_page
        ]
        payload: dict[str, Any] = {
            "status": "ok",
            "sessions": sessions,
            "archived_sessions": archived_sessions,
            "event_cursor": event_cursor,
            # Event pages carry the same revision; a mismatch means reload.
            "threads_revision": web_chat_threads_revision(
                listed, saved_ask_refs=saved_ask_refs
            ),
        }
        if include_truncated:
            payload["truncated"] = bool(truncated)
        return web.json_response(payload)

    def _read_web_chat_sessions_sync(
        self,
        request: web.Request,
        *,
        check_truncated: bool = False,
    ) -> tuple[str, str, list[Any], list[Any], bool]:
        web_session = self.operations._require_web_chat_session(request)
        owner = self.operations._required_web_chat_owner(web_session)
        event_cursor = self.application.transcripts.snapshot_cursor()
        # The live read lists the same number of threads (one constant), so
        # both give the same revision.
        listed = self.application.sessions.list_web_chat_threads(
            owner_canonical_user_id=owner,
            limit=WEB_CHAT_THREAD_LIST_LIMIT,
            include_last_message=True,
        )
        truncated = False
        if check_truncated and len(listed) >= max(1, WEB_CHAT_THREAD_LIST_LIMIT - 2):
            more_listed = self.application.sessions.list_web_chat_threads(
                owner_canonical_user_id=owner,
                limit=WEB_CHAT_THREAD_LIST_LIMIT + 3,
                include_last_message=False,
            )
            truncated = len(more_listed) > len(listed)
        list_archived = getattr(self.application.sessions, "list_archived_saved_ask_threads", None)
        archived_listed = (
            list_archived(
                owner_canonical_user_id=owner,
                limit=WEB_CHAT_THREAD_LIST_LIMIT,
            )
            if callable(list_archived)
            else []
        )
        return owner, event_cursor, listed, archived_listed, truncated

    async def _handle_web_chat_archived_sessions(
        self,
        request: web.Request,
        *,
        include_truncated: bool = False,
    ) -> web.Response:
        listed, next_before = await asyncio.to_thread(
            self._read_web_chat_archived_sessions_sync, request
        )
        payload: dict[str, Any] = {
            "status": "ok",
            "sessions": [thread_list_payload(thread) for thread in listed],
            "next_before": next_before,
        }
        if include_truncated:
            payload["truncated"] = next_before is not None
        return web.json_response(payload)

    def _read_web_chat_archived_sessions_sync(
        self, request: web.Request
    ) -> tuple[list[Any], str | None]:
        web_session = self.operations._require_web_chat_session(request)
        owner = self.operations._required_web_chat_owner(web_session)
        before_cursor = str(request.query.get("before") or "").strip() or None
        raw_limit = str(request.query.get("limit") or "50").strip()
        try:
            limit = int(raw_limit)
        except ValueError as exc:
            raise web.HTTPBadRequest(text="limit must be a positive integer.") from exc
        if limit < 1:
            raise web.HTTPBadRequest(text="limit must be a positive integer.")
        limit = min(limit, WEB_CHAT_THREAD_LIST_LIMIT)
        try:
            return self.application.sessions.list_archived_web_chat_threads(
                owner_canonical_user_id=owner,
                limit=limit,
                before_cursor=before_cursor,
                include_last_message=True,
            )
        except ArchivedThreadCursorError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc

    async def _handle_web_chat_new_session(
        self,
        request: web.Request,
    ) -> web.Response:
        web_session = self.operations._require_web_chat_session(request)
        owner = self.operations._required_web_chat_owner(web_session)
        # A new thread starts with Run concurrently on; the person can turn it
        # off with the switch (``_set_web_chat_session_parallel``).
        session = self.application.start_new_session(
            channel_name=self.channel_name,
            user_id=owner,
            chat_id=WEB_CHAT_CHAT_ID,
            thread_id=None,
            canonical_user_id=owner,
        )
        return web.json_response(
            {
                "status": "ok",
                "session": {
                    "session_key": session.session_key,
                    "session_alias": session.session_alias,
                    "conversation_id": session.conversation_id,
                    "title": None,
                    "updated_at": session.updated_at,
                    "parallel_thread": session.parallel_thread,
                },
                "event_cursor": self.application.transcripts.snapshot_cursor(),
            },
            status=201,
        )

    @off_loop
    def _handle_web_chat_messages(self, request: web.Request) -> web.Response:
        web_session = self.operations._require_web_chat_session(request)
        owner = self.operations._required_web_chat_owner(web_session)
        session_key = str(
            request.match_info.get("session_key")
            or request.match_info.get("session_id")
            or ""
        ).strip()
        before_cursor = str(request.query.get("before") or "").strip() or None
        try:
            limit = int(str(request.query.get("limit") or "50"))
        except ValueError as exc:
            raise web.HTTPBadRequest(text="limit must be an integer.") from exc
        try:
            page = self.application.transcripts.list_messages(
                owner_canonical_user_id=owner,
                session_key=session_key,
                before_cursor=before_cursor,
                limit=limit,
            )
        except TranscriptCursorError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if page is None:
            raise web.HTTPNotFound(text="Thread not found.")
        extra: dict[str, Any] = {}
        # Only the thread list's hover preview asks for the thread's turn
        # count: it reads every row, so ordinary history pages skip it.
        if str(request.query.get("turn_count") or "") == "1":
            extra["turn_count"] = self.application.transcripts.count_turns(
                owner_canonical_user_id=owner, session_key=session_key
            )
        session_details = self.application.sessions.get_session_details(session_key)
        if session_details is not None:
            extra["session_status"] = session_details.status
            if session_details.conversation_id:
                extra["conversation_id"] = session_details.conversation_id
            title_reader = getattr(self.application.sessions, "get_web_chat_session_title", None)
            title = (
                title_reader(session_key)
                if callable(title_reader)
                else (session_details.session_alias or None)
            )
            if title:
                extra["session_title"] = title
            if session_details.saved_knowledge_page is not None:
                extra["saved_knowledge_page"] = session_details.saved_knowledge_page
                extra["saved_knowledge_url"] = saved_knowledge_page_url(
                    session_details.saved_knowledge_page
                )
        return web.json_response(
            {
                "status": "ok",
                **page.model_dump(mode="json"),
                **extra,
                "event_cursor": self.application.transcripts.snapshot_cursor(),
            }
        )

    async def _handle_web_chat_live_progress(self, request: web.Request) -> web.Response:
        """Return owner-scoped live TeamLead working/thinking and delegation progress."""

        web_session = self.operations._require_web_chat_session(request)
        owner = self.operations._required_web_chat_owner(web_session)
        session_key = str(
            request.match_info.get("session_key")
            or request.match_info.get("session_id")
            or ""
        ).strip()
        if not session_key:
            raise web.HTTPNotFound(text="Thread not found.")
        progress = await self.application.live_progress.get_progress(
            session_key=session_key,
            owner_canonical_user_id=owner,
        )
        if progress is None:
            raise web.HTTPNotFound(text="Thread not found.")
        return web.json_response(
            {
                "status": "ok",
                **progress.model_dump(mode="json"),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def _handle_web_chat_events(self, request: web.Request) -> web.Response:
        return await self._web_chat_events_response_async(
            request, str(request.query.get("after") or "").strip() or None
        )

    async def _handle_web_chat_event_stream(self, request: web.Request) -> web.StreamResponse:
        async def _read_page(cursor: str | None) -> web.Response:
            return await self._web_chat_events_response_async(request, cursor)

        return await stream_events(request, _read_page)

    async def _web_chat_events_response_async(
        self, request: web.Request, after_cursor: str | None
    ) -> web.Response:
        sync_result = await asyncio.to_thread(
            self._read_web_chat_events_sync, request, after_cursor
        )
        if isinstance(sync_result, web.Response):
            return sync_result
        owner, web_session, page, actions, listed, saved_ask_refs = sync_result
        thread_states = await build_owner_thread_states(
            self.application,
            owner=owner,
            listed=listed,
            saved_ask_refs=saved_ask_refs,
        )
        return web.json_response(
            {
                "status": "ok",
                **page.model_dump(mode="json"),
                **thread_states.model_dump(mode="json"),
                "team_activity": self._team_activity(web_session),
                "transient_actions": [
                    {
                        "session_key": item.session_key,
                        "kind": item.action.kind,
                        "item_id": f"{item.action.kind}:{item.request_id}",
                        "request_id": item.request_id,
                        "correlation_id": item.correlation_id,
                        "session_sequence": item.anchor.session_sequence,
                        "created_at_utc": item.anchor.created_at_utc,
                        "content": item.action.description,
                        "action": transient_action_fields(item.action),
                    }
                    for item in actions
                ],
            },
            headers={"Cache-Control": "no-store"},
        )

    def _read_web_chat_events_sync(
        self, request: web.Request, after_cursor: str | None
    ) -> web.Response | tuple[str, Any, Any, Any, list[Any], list[tuple[str, str]]]:
        web_session = self.operations._require_web_chat_session(request)
        owner = self.operations._required_web_chat_owner(web_session)
        try:
            limit = int(str(request.query.get("limit") or "100"))
        except ValueError as exc:
            raise web.HTTPBadRequest(text="limit must be an integer.") from exc
        try:
            page = self.application.transcripts.list_events(
                owner_canonical_user_id=owner,
                after_cursor=after_cursor,
                limit=limit,
            )
        except TranscriptCursorError as exc:
            self._logger.warning(
                "event=web_chat_transcript_cursor_reset error_category=invalid_cursor"
            )
            return web.json_response(
                {
                    "status": "cursor_reset_required",
                    "message": str(exc),
                    "event_cursor": self.application.transcripts.snapshot_cursor(),
                },
                status=409,
            )
        # Live credential actions are deliberately outside the durable page.
        # Never cache a response containing a bearer form URL.
        actions = self.application.transcripts.list_credential_actions(
            owner_canonical_user_id=owner
        )
        # Thread renames, archives, new threads and running tasks write no
        # transcript row, so every read also carries live thread-list state.
        listed, saved_ask_refs = read_owner_threads_for_states(self.application, owner)
        return owner, web_session, page, actions, listed, saved_ask_refs

    def _team_activity(self, web_session: Any) -> dict[str, Any] | None:
        """The team's live status for every live page (registered people only, as on /api/web-chat/team).

        The sidebar activity mesh, Settings → Team and the Tasks view all read
        this one copy, so an open page asks the gateway once every live page
        (two seconds) instead of once per view. Presence is kept in memory,
        so adding it to the page costs no database read.
        """

        if not web_session.canonical_user_id:
            return None
        team = self.application.operations.list_web_chat_team_members(presence_only=True)
        return {"members": team.model_dump(mode="json")["members"]}

    async def _handle_web_chat_attachment(
        self, request: web.Request
    ) -> web.StreamResponse:
        web_session = self.operations._require_web_chat_session(request)
        attachment_id = str(request.match_info.get("attachment_id") or "").strip()
        if not attachment_id:
            raise web.HTTPNotFound(text="Attachment not found.")

        record = await asyncio.to_thread(
            self.application.sessions.get_web_chat_attachment,
            attachment_id=attachment_id,
            owner_canonical_user_id=self.operations._web_session_owner_scope(
                web_session
            ),
            allow_missing_session=(
                web_session.auth_kind != "user" and not self._require_web_chat_channel
            ),
            require_web_chat_channel=self._require_web_chat_channel,
        )
        if record is None:
            raise web.HTTPNotFound(text="Attachment not found.")
        # Serve exactly the bytes recorded when the file was staged or
        # uploaded: a copy that was cleaned up, replaced by a link, or changed
        # since then is "gone" rather than served from the Web Chat origin.
        try:
            data = await asyncio.to_thread(
                require_website_runtime(self.runtime).outgoing_attachments.read_bytes,
                record.storage_reference,
                record.sha256,
            )
        except StagedAttachmentUnavailable as exc:
            self._logger.info(
                "A Web Chat attachment is no longer available. "
                "event=web_chat_attachment_gone attachment_id=%s reason=%s",
                record.attachment_id,
                exc.reason,
            )
            raise web.HTTPGone(text="This attachment is no longer available.") from exc
        disposition = attachment_disposition_for_content_type(record.content_type)
        response_content_type = attachment_response_content_type(record.content_type)
        headers = {
            **download_security_headers(),
            "Content-Disposition": build_content_disposition(
                record.filename,
                disposition=disposition,
            ),
        }
        return web.Response(
            body=data,
            content_type=response_content_type,
            headers=headers,
        )

    async def _handle_web_chat_archive_session(
        self, request: web.Request
    ) -> web.Response:
        web_session = self.operations._require_web_chat_session(request)
        session_key = str(
            request.match_info.get("session_key")
            or request.match_info.get("session_id")
            or ""
        ).strip()
        try:
            archived = self.application.sessions.archive_web_chat_session(
                session_key=session_key,
                owner_canonical_user_id=self.operations._web_session_owner_scope(
                    web_session
                ),
            )
        except SavedAskSessionLockedError as exc:
            return self._saved_ask_locked_response(
                session_key=session_key,
                saved_knowledge_page=exc.saved_knowledge_page,
                message=str(exc),
            )
        if not archived:
            raise web.HTTPNotFound(text="Thread not found.")
        return web.json_response({"status": "ok"})

    async def _handle_web_chat_restore_session(
        self, request: web.Request
    ) -> web.Response:
        web_session = self.operations._require_web_chat_session(request)
        session_key = str(
            request.match_info.get("session_key")
            or request.match_info.get("session_id")
            or ""
        ).strip()
        try:
            restored = await asyncio.to_thread(
                self.application.sessions.restore_web_chat_session,
                session_key=session_key,
                owner_canonical_user_id=self.operations._web_session_owner_scope(
                    web_session
                ),
            )
        except SavedAskSessionLockedError as exc:
            return self._saved_ask_locked_response(
                session_key=session_key,
                saved_knowledge_page=exc.saved_knowledge_page,
                message=str(exc),
            )
        if not restored:
            raise web.HTTPNotFound(text="Thread not found.")
        return web.json_response({"status": "ok"})

    async def _handle_web_chat_update_session(
        self, request: web.Request
    ) -> web.Response:
        """Change one thing about a thread: its name, its Run concurrently setting, or its place in the list."""

        web_session = self.operations._require_web_chat_session(request)
        session_key = str(
            request.match_info.get("session_key")
            or request.match_info.get("session_id")
            or ""
        ).strip()
        payload = await self.operations._json_payload(request)
        changes: list[str] = [key for key in ("thread_action", "parallel_thread") if key in payload]
        if "session_alias" in payload or "title" in payload:
            changes.append("name")
        if len(changes) > 1:
            raise web.HTTPBadRequest(text="Change one thing about a thread at a time.")
        if "thread_action" in payload:
            return self._set_web_chat_thread_placement(web_session, session_key, payload)
        if "parallel_thread" in payload:
            return self._set_web_chat_session_parallel(web_session, session_key, payload)
        return self._rename_web_chat_session(web_session, session_key, payload)

    def _set_web_chat_thread_placement(
        self, web_session: Any, session_key: str, payload: dict[str, Any]
    ) -> web.Response:
        """Pin, unpin, snooze, dismiss or restore a thread (the thread list's menu), or clear its Woke mark.

        The same route and checks as a rename; the service checks the owner
        before the snooze time or sequence, so another person's thread reads
        as not found whatever the payload holds.
        """

        try:
            action = WebChatThreadAction(str(payload.get("thread_action") or ""))
        except ValueError as exc:
            raise web.HTTPBadRequest(text=WEB_CHAT_THREAD_ACTION_REFUSAL) from exc
        snooze_until = payload.get("snooze_until")
        seen_sequence = payload.get("seen_sequence")
        try:
            outcome = self.application.sessions.set_web_chat_thread_placement(
                session_key=session_key,
                action=action,
                owner_canonical_user_id=self.operations._web_session_owner_scope(web_session),
                snooze_until=snooze_until if isinstance(snooze_until, str) else None,
                seen_sequence=seen_sequence if isinstance(seen_sequence, int) else None,
            )
        except InvalidThreadPlacement as refused:
            raise web.HTTPBadRequest(text=str(refused)) from refused
        except SavedAskSessionLockedError as exc:
            return self._saved_ask_locked_response(
                session_key=session_key,
                saved_knowledge_page=exc.saved_knowledge_page,
                message=str(exc),
            )
        if outcome is WebChatThreadPlacementResult.NOT_FOUND:
            raise web.HTTPNotFound(text="Thread not found.")
        return web.json_response({"status": "ok", "session_key": session_key, "thread_action": action.value})

    def _set_web_chat_session_parallel(
        self, web_session: Any, session_key: str, payload: dict[str, Any]
    ) -> web.Response:
        """Save the switch below Send; refused while a request is open in the thread."""

        parallel_thread = payload.get("parallel_thread")
        if not isinstance(parallel_thread, bool):
            raise web.HTTPBadRequest(text="parallel_thread must be true or false.")
        conversation_id = str(payload.get("conversation_id") or "").strip()
        if not conversation_id:
            raise web.HTTPBadRequest(text="conversation_id is required.")
        try:
            outcome = self.application.sessions.set_web_chat_session_parallel(
                session_key=session_key,
                conversation_id=conversation_id,
                parallel_thread=parallel_thread,
                owner_canonical_user_id=self.operations._web_session_owner_scope(web_session),
            )
        except SavedAskSessionLockedError as exc:
            return self._saved_ask_locked_response(
                session_key=session_key,
                saved_knowledge_page=exc.saved_knowledge_page,
                message=str(exc),
            )
        if outcome is WebChatParallelSettingResult.NOT_FOUND:
            raise web.HTTPNotFound(text="Thread not found.")
        if outcome is WebChatParallelSettingResult.REQUEST_OPEN:
            raise web.HTTPConflict(
                text="This chat is working on a request. You can change Run concurrently after it replies."
            )
        if outcome is WebChatParallelSettingResult.CONVERSATION_CHANGED:
            raise web.HTTPConflict(text="This chat moved to another conversation. Reload it and try again.")
        return web.json_response(
            {
                "status": "ok",
                "session_key": session_key,
                "conversation_id": conversation_id,
                "parallel_thread": parallel_thread,
            }
        )

    def _rename_web_chat_session(
        self, web_session: Any, session_key: str, payload: dict[str, Any]
    ) -> web.Response:
        session_alias = str(
            payload.get("session_alias") or payload.get("title") or ""
        ).strip()
        if not session_alias:
            raise web.HTTPBadRequest(text="Thread name is required.")
        if len(session_alias) > 80:
            raise web.HTTPBadRequest(text="Thread name must be 80 characters or fewer.")
        try:
            session = self.application.sessions.rename_web_chat_session(
                session_key=session_key,
                session_alias=session_alias,
                owner_canonical_user_id=self.operations._web_session_owner_scope(
                    web_session
                ),
            )
        except GatewayReservedSessionAliasError:
            raise web.HTTPBadRequest(
                text="Thread names starting with 'Ask · Knowledge' are reserved for the Knowledge Ask window."
            )
        except GatewaySessionAliasConflict:
            raise web.HTTPConflict(text=f"Thread name already exists: {session_alias}")
        except SavedAskSessionLockedError as exc:
            return self._saved_ask_locked_response(
                session_key=session_key,
                saved_knowledge_page=exc.saved_knowledge_page,
                message=str(exc),
            )
        if session is None:
            raise web.HTTPNotFound(text="Thread not found.")
        return web.json_response(
            {
                "status": "ok",
                "session_key": session.session_key,
                "session_alias": session_alias,
            }
        )

    async def _handle_web_chat_message(self, request: web.Request) -> web.Response:
        web_session = self.operations._require_web_chat_session(request)
        owner = self.operations._required_web_chat_owner(web_session)
        # Files are read here and saved only after every check below passes, so
        # a refused, resent or misaddressed send leaves no file behind, least of
        # all in another person's conversation.
        payload, uploads = await self._web_chat_payload_and_uploads(request)
        recipient = self._validated_recipient(payload)
        text = str(payload.get("message") or "").strip()
        if not text and not uploads:
            raise web.HTTPBadRequest(text="message is required.")
        client_request_id = self._required_client_request_id(payload)
        session_key, existing_session = self._senders_web_chat_session(
            payload, owner=owner
        )
        # Refuse locked saved Ask threads before slash commands, knowledge_view reads,
        # or storing any uploads (A4, C04, C12).
        if existing_session.saved_knowledge_page is not None:
            return self._saved_ask_locked_response(
                session_key=existing_session.session_key,
                saved_knowledge_page=existing_session.saved_knowledge_page,
                message=(
                    "This Ask conversation was saved to a knowledge page and can no longer receive messages."
                ),
            )
        if existing_session.status != "active":
            return web.json_response(
                {
                    "status": "refused",
                    "code": "thread_archived",
                    "error": {
                        "code": "thread_archived",
                        "message": "This chat is archived and can no longer receive messages.",
                    },
                },
                status=409,
                headers={"Cache-Control": "no-store"},
            )
        conversation_id = existing_session.conversation_id
        task_text = text or "User sent attachment(s)."

        try:
            early_response = await self._web_chat_early_response(
                owner=owner,
                session_key=session_key,
                conversation_id=conversation_id,
                client_request_id=client_request_id,
                text=text,
                has_attachments=bool(uploads),
            )
        except SavedAskSessionLockedError as exc:
            return self._saved_ask_locked_response(
                session_key=existing_session.session_key,
                saved_knowledge_page=exc.saved_knowledge_page,
                message=str(exc),
            )
        if early_response is not None:
            return early_response

        # A "?" with files is an ordinary message, not a progress question.
        is_progress_query = (
            not uploads and self.application.is_task_progress_status_request(text)
        )
        # Commands (handled above) and "?" progress checks ignore knowledge_view
        # and referenced_conversation_ids without reading those stores.
        # All other routes validate and authorize BEFORE storing uploads or dispatching work.
        validated_knowledge_view: KnowledgeView | None = None
        if not is_progress_query and payload.get("knowledge_view") is not None:
            validated_knowledge_view = await self._validate_and_authorize_knowledge_view(
                owner=owner,
                session_key=session_key,
                raw_view=payload["knowledge_view"],
            )
        validated_referenced_conversations: tuple[ConversationReferenceV1, ...] = ()
        if not is_progress_query and payload.get("referenced_conversation_ids") is not None:
            validated_referenced_conversations = (
                self._validate_and_authorize_referenced_conversations(
                    owner=owner,
                    session_key=session_key,
                    current_conversation_id=conversation_id,
                    raw_ids=payload["referenced_conversation_ids"],
                )
            )
        waiting_question_id = (
            None
            if is_progress_query or recipient == _RECIPIENT_LEAD
            else await self.application.waiting_question_id(session_key)
        )
        # Saved under the checked conversation's own key, which names its owner
        # (the browser may name the conversation by an alias).
        attachments = self._store_web_chat_uploads(
            uploads,
            session_key=existing_session.session_key,
            conversation_id=conversation_id,
        )
        if attachments:
            attachment_summary = [
                {
                    key: value
                    for key, value in item.items()
                    if key not in {"local_path", "local_exists", "local_size_bytes"}
                }
                for item in attachment_debug_summary(attachments)
            ]
            self._logger.info(
                "Web Chat inbound to manager: user_id=%s session=%s "
                "conversation=%s attachment_count=%d attachment_summary=%s",
                owner,
                session_key,
                conversation_id or "-",
                len(attachments),
                json.dumps(attachment_summary, sort_keys=True),
            )
        try:
            submission = await self._submit_web_chat_turn(
                owner=owner,
                session_key=session_key,
                conversation_id=conversation_id,
                client_request_id=client_request_id,
                text=text,
                task_text=task_text,
                attachments=attachments,
                waiting_question_id=waiting_question_id,
                knowledge_view=validated_knowledge_view,
                referenced_conversations=validated_referenced_conversations,
            )
        except SavedAskSessionLockedError as exc:
            return self._saved_ask_locked_response(
                session_key=existing_session.session_key,
                saved_knowledge_page=exc.saved_knowledge_page,
                message=str(exc),
            )
        except TimeoutError as exc:
            raise web.HTTPGatewayTimeout(text=str(exc)) from exc
        if isinstance(submission, web.Response):
            return submission
        response, messages = submission
        knowledge_view_sent = bool(getattr(response, "knowledge_view_sent", False))
        referenced_conversations_sent = bool(
            getattr(response, "referenced_conversations_sent", False)
        )
        response_payload: dict[str, Any] = {
            "status": "ok",
            "session_key": session_key,
            "conversation_id": response.conversation_id,
            "messages": [
                self._transcript_message_payload(message) for message in messages
            ],
            "event_cursor": self.application.transcripts.snapshot_cursor(),
            "knowledge_view_sent": knowledge_view_sent,
            "referenced_conversations_sent": referenced_conversations_sent,
        }
        if knowledge_view_sent and validated_knowledge_view is not None:
            response_payload["knowledge_view"] = encode_knowledge_view(
                validated_knowledge_view
            )
        transient_payload = self._transient_action_payload(response, messages=messages)
        if transient_payload is not None:
            response_payload["transient"] = transient_payload
            self._log_transient_action_included(
                response,
                session_key=session_key,
            )
        web_response = web.json_response(response_payload)
        web_response.headers["Cache-Control"] = "no-store"
        return web_response

    def _senders_web_chat_session(
        self,
        payload: dict[str, Any],
        *,
        owner: str,
    ) -> tuple[str, GatewaySession]:
        """The conversation a send names, as named and as stored, when it is the sender's."""

        session_key = str(payload.get("session_key") or "").strip()
        if not session_key:
            raise web.HTTPBadRequest(
                text="session_key is required; create a Web Chat session first."
            )
        existing_session = self.application.sessions.get_session_details(session_key)
        if (
            existing_session is None
            or (
                self._require_web_chat_channel
                and (
                    existing_session.channel_name != self.channel_name
                    or existing_session.chat_id != WEB_CHAT_CHAT_ID
                )
            )
            or not self.application.sessions.can_access_web_chat_session(
                session_key=session_key,
                owner_canonical_user_id=owner,
            )
        ):
            raise web.HTTPNotFound(text="Thread not found.")
        requested_conversation_id = (
            str(payload.get("conversation_id") or "").strip() or None
        )
        if (
            requested_conversation_id
            and existing_session.conversation_id
            and requested_conversation_id != existing_session.conversation_id
        ):
            raise web.HTTPConflict(
                text="conversation_id does not match the server session."
            )
        return session_key, existing_session

    async def _validate_and_authorize_knowledge_view(
        self,
        *,
        owner: str,
        session_key: str,
        raw_view: Any,
    ) -> KnowledgeView:
        """Strictly validate ``knowledge_view`` and verify person read access to the named page and revision."""

        try:
            parsed = parse_knowledge_view(raw_view)
        except KnowledgeViewValidationError as exc:
            page, revision, block_count, selection_len = _safe_knowledge_view_log_summary(
                raw_view
            )
            self._logger.warning(
                "Refused Web Chat message with invalid knowledge_view. "
                "event=web_chat_knowledge_view_invalid owner=%s session_key=%s "
                "page=%s revision=%s block_count=%d selection_len=%d",
                owner,
                session_key,
                page,
                revision,
                block_count,
                selection_len,
            )
            raise web.HTTPBadRequest(text=str(exc)) from exc

        knowledge = getattr(self.application, "knowledge", None)
        if knowledge is None or not getattr(knowledge, "enabled", False):
            page, revision, block_count, selection_len = _safe_knowledge_view_log_summary(
                parsed
            )
            self._logger.warning(
                "Refused Web Chat knowledge_view because the knowledge base is unavailable. "
                "event=web_chat_knowledge_view_refused owner=%s session_key=%s "
                "page=%s revision=%s code=knowledge_off block_count=%d selection_len=%d",
                owner,
                session_key,
                page,
                revision,
                block_count,
                selection_len,
            )
            raise web.HTTPServiceUnavailable(text=KNOWLEDGE_OFF_TEXT)

        context = GatewayRouteContextV1(
            session_key=session_key,
            channel_name=self.channel_name,
            user_id=owner,
            chat_id=WEB_CHAT_CHAT_ID,
            canonical_user_id=owner,
        )
        read_payload = KnowledgeCommandPayload(
            action=KnowledgeCommandAction.READ,
            space=parsed.space.value,
            page=parsed.slug,
            revision=parsed.revision,
        )
        page_ref, revision_str, block_count, selection_len = _safe_knowledge_view_log_summary(
            parsed
        )
        try:
            result = await knowledge.run(context, read_payload)
        except GatewayKnowledgeRefused as refused:
            status = REFUSAL_STATUS.get(refused.code, 400)
            self._logger.warning(
                "Refused Web Chat knowledge_view after KnowledgeService read refusal. "
                "event=web_chat_knowledge_view_refused owner=%s session_key=%s "
                "page=%s revision=%s code=%s block_count=%d selection_len=%d",
                owner,
                session_key,
                page_ref,
                revision_str,
                refused.code,
                block_count,
                selection_len,
            )
            message = (refused.message or "").strip() or (
                "You cannot share that knowledge page view with this message."
            )
            _raise_knowledge_view_http_error(status, message)
        except PermissionError as exc:
            self._logger.warning(
                "Refused Web Chat knowledge_view because person lacks permission. "
                "event=web_chat_knowledge_view_refused owner=%s session_key=%s "
                "page=%s revision=%s code=authorization_denied block_count=%d selection_len=%d",
                owner,
                session_key,
                page_ref,
                revision_str,
                block_count,
                selection_len,
            )
            raise web.HTTPForbidden(
                text="You do not have permission to read that knowledge page."
            ) from exc
        except (TeamServicesNoAnswer, TeamServicesUnavailable, TeamCommandRefused) as exc:
            self._logger.warning(
                "Refused Web Chat knowledge_view because team services could not verify page access. "
                "event=web_chat_knowledge_view_refused owner=%s session_key=%s "
                "page=%s revision=%s code=runtime_error block_count=%d selection_len=%d",
                owner,
                session_key,
                page_ref,
                revision_str,
                block_count,
                selection_len,
            )
            raise web.HTTPServiceUnavailable(
                text="The team services could not verify access to that knowledge page right now. Try again in a moment."
            ) from exc

        page_detail = getattr(result, "page", None)
        actual_revision = (
            int(page_detail.shown_revision or page_detail.revision)
            if page_detail is not None
            else 0
        )
        if page_detail is None or actual_revision != parsed.revision:
            self._logger.warning(
                "Refused Web Chat knowledge_view because returned revision did not match request. "
                "event=web_chat_knowledge_view_refused owner=%s session_key=%s "
                "page=%s revision=%s code=not_found block_count=%d selection_len=%d",
                owner,
                session_key,
                page_ref,
                revision_str,
                block_count,
                selection_len,
            )
            raise web.HTTPNotFound(
                text=f"{parsed.page} has no revision {parsed.revision}."
            )

        updates: dict[str, Any] = {
            "title": _sanitize_knowledge_title(getattr(page_detail, "title", None)),
        }
        resolved_space = str(getattr(page_detail, "space", "") or "").strip()
        resolved_slug = str(getattr(page_detail, "page", "") or "").strip()
        if resolved_space and resolved_slug:
            canonical_ref = f"{resolved_space}/{resolved_slug}"
            if _KNOWLEDGE_VIEW_PAGE_RE.fullmatch(canonical_ref):
                updates["page"] = canonical_ref
        return parse_knowledge_view(parsed.model_copy(update=updates))

    def _validate_and_authorize_referenced_conversations(
        self,
        *,
        owner: str,
        session_key: str,
        current_conversation_id: str | None,
        raw_ids: Any,
    ) -> tuple[ConversationReferenceV1, ...]:
        """Strictly validate ``referenced_conversation_ids`` and fail-closed authorize ownership & standing."""
        if not isinstance(raw_ids, list):
            raise web.HTTPBadRequest(
                text="referenced_conversation_ids must be a JSON array of conversation IDs."
            )
        if not raw_ids:
            return ()
        items: list[dict[str, str]] = []
        for entry in raw_ids:
            if not isinstance(entry, str) or not entry.strip():
                raise web.HTTPBadRequest(
                    text="Every entry in referenced_conversation_ids must be a non-empty string."
                )
            cid = entry.strip()
            if current_conversation_id and cid == current_conversation_id:
                raise web.HTTPBadRequest(
                    text="Cannot reference the current conversation."
                )
            items.append({"conversation_id": cid})
        try:
            parsed = parse_referenced_conversations(items)
        except ConversationReferenceValidationError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc

        if not self.application.identity.is_web_chat_user_active(owner):
            self._logger.warning(
                "Refused Web Chat referenced_conversation_ids because user standing is not active. "
                "event=referenced_conversation_access_refused owner=%s session_key=%s "
                "count=%d reason=standing_not_active",
                owner,
                session_key,
                len(parsed),
            )
            raise web.HTTPForbidden(
                text="You do not have permission to reference one or more selected conversations."
            )

        for ref in parsed:
            if not self.application.sessions.can_reference_conversation(
                conversation_id=ref.conversation_id,
                owner_canonical_user_id=owner,
            ):
                self._logger.warning(
                    "Refused Web Chat referenced_conversation_ids due to ownership check failure. "
                    "event=referenced_conversation_access_refused owner=%s session_key=%s "
                    "conversation_id=%s reason=not_allowed",
                    owner,
                    session_key,
                    ref.conversation_id,
                )
                raise web.HTTPForbidden(
                    text="You do not have permission to reference one or more selected conversations."
                )
        return parsed

    async def _submit_web_chat_turn(
        self,
        *,
        owner: str,
        session_key: str,
        conversation_id: str | None,
        client_request_id: str,
        text: str,
        task_text: str,
        attachments: list[UserTaskAttachment],
        waiting_question_id: str | None,
        knowledge_view: KnowledgeView | None = None,
        referenced_conversations: tuple[ConversationReferenceV1, ...] = (),
    ) -> (
        tuple[GatewayApplicationResponse, tuple[WebTranscriptMessageV1, ...]]
        | web.Response
    ):
        if waiting_question_id is None:
            send_kwargs: dict[str, Any] = {
                "session_key": session_key,
                "conversation_id": conversation_id,
                "channel_name": self.channel_name,
                "user_id": owner,
                "chat_id": WEB_CHAT_CHAT_ID,
                "thread_id": None,
                "original_message_id": client_request_id,
                "canonical_user_id": owner,
                "attachments": attachments,
                # Web Chat is one signed-in person's own page.
                "private_chat": True,
            }
            if knowledge_view is not None:
                send_kwargs["knowledge_view"] = knowledge_view
            if referenced_conversations:
                send_kwargs["referenced_conversations"] = referenced_conversations
            response = await self.application.send_user_message(
                task_text,
                **send_kwargs,
            )
            exchange = self.application.transcripts.get_exchange(
                owner_canonical_user_id=owner,
                session_key=session_key,
                client_request_id=client_request_id,
            )
            if exchange is None:
                raise RuntimeError(
                    "Accepted Web Chat exchange was not present in the transcript."
                )
            return response, tuple(
                message for message in exchange if message is not None
            )
        # An answer keeps its files on the person's message; knowledge_view_summary is
        # recorded only after reply_to_pending_query confirms the view was sent.
        acceptance = self.application.transcripts.record_local_user_message(
            owner_canonical_user_id=owner,
            session_key=session_key,
            conversation_id=conversation_id,
            client_request_id=client_request_id,
            user_text=text,
            attachments=attachments,
        )
        if acceptance is None:
            raise web.HTTPNotFound(text="Thread not found.")
        accepted, created = acceptance
        if not created:
            exchange = self.application.transcripts.get_exchange(
                owner_canonical_user_id=owner,
                session_key=session_key,
                client_request_id=client_request_id,
            )
            if exchange is None:
                raise RuntimeError(
                    "Accepted Web Chat query reply was not present in the transcript."
                )
            return self._existing_exchange_response(
                session_key=session_key,
                conversation_id=conversation_id,
                exchange=exchange,
            )
        # The answer names the question found before the send was accepted,
        # and brings the files sent with it (files alone answer with task_text).
        reply_kwargs: dict[str, Any] = {
            "session_key": session_key,
            "task_query_id": waiting_question_id,
            "response_text": task_text,
            "attachments": attachments,
        }
        if knowledge_view is not None:
            reply_kwargs["knowledge_view"] = knowledge_view
        if referenced_conversations:
            reply_kwargs["referenced_conversations"] = referenced_conversations
        reply_recorded = False
        reply: Any = None
        view_recorded = False

        def _record_answer_view_summary(resp: Any) -> None:
            nonlocal accepted, view_recorded
            if view_recorded or not (getattr(resp, "knowledge_view_sent", False) and knowledge_view is not None):
                return
            sent_view = knowledge_view
            updated = record_sent_knowledge_view_summary(
                lambda: self.application.transcripts.record_knowledge_view_summary(
                    owner_canonical_user_id=owner,
                    session_key=session_key,
                    message_id=accepted.message_id,
                    knowledge_view=sent_view,
                ),
                message_id=accepted.message_id,
                session_key=session_key,
                correlation_id=getattr(resp, "correlation_id", None) or waiting_question_id,
                logger=self._logger,
            )
            if updated is not None:
                accepted = updated
            view_recorded = True

        def _commit_clarification_terminal_response(
            terminal_response: Any,
            finish_request: Any,
        ) -> None:
            nonlocal reply, reply_recorded
            _record_answer_view_summary(terminal_response)
            reply = self.application.transcripts.record_local_response(
                owner_canonical_user_id=owner,
                session_key=session_key,
                client_request_id=client_request_id,
                response=terminal_response,
                finalize_request=finish_request,
                lock_request_correlation_id=getattr(terminal_response, "correlation_id", None),
            )
            reply_recorded = True

        reply_kwargs["commit_terminal_response"] = _commit_clarification_terminal_response
        response = await self.application.reply_to_pending_query(**reply_kwargs)
        _record_answer_view_summary(response)
        if not reply_recorded:
            # Record the reply before this code next pauses (no await in between):
            # messages still queued when the answer's reply wait closed are passed
            # on only after that pause (reply_leftovers), so the history keeps the
            # team lead's order.
            reply = self.application.transcripts.record_local_response(
                owner_canonical_user_id=owner,
                session_key=session_key,
                client_request_id=client_request_id,
                response=response,
            )
        return response, tuple(
            message for message in (accepted, reply) if message is not None
        )

    async def _web_chat_early_response(
        self,
        *,
        owner: str,
        session_key: str,
        conversation_id: str | None,
        client_request_id: str,
        text: str,
        has_attachments: bool,
    ) -> web.Response | None:
        if has_attachments and text.startswith("/"):
            raise web.HTTPBadRequest(text="Slash commands cannot include attachments.")
        existing_exchange = self.application.transcripts.get_exchange(
            owner_canonical_user_id=owner,
            session_key=session_key,
            client_request_id=client_request_id,
        )
        if existing_exchange is not None:
            return self._existing_exchange_response(
                session_key=session_key,
                conversation_id=conversation_id,
                exchange=existing_exchange,
            )
        return await self._web_chat_command_response(
            owner=owner,
            session_key=session_key,
            conversation_id=conversation_id,
            client_request_id=client_request_id,
            text=text,
        )

    async def _web_chat_command_response(
        self,
        *,
        owner: str,
        session_key: str,
        conversation_id: str | None,
        client_request_id: str,
        text: str,
    ) -> web.Response | None:
        if not text.startswith("/"):
            return None
        command_name = text.split(maxsplit=1)[0].strip().lower()
        if (
            self._refuse_disallowed_commands_with_403
            and command_name not in self._allowed_commands
        ):
            raise web.HTTPForbidden(
                text="This slash command is not permitted via the external workspace API."
            )
        if command_name == "/reply":
            return self._local_exchange_response(
                owner=owner,
                session_key=session_key,
                conversation_id=conversation_id,
                client_request_id=client_request_id,
                user_text=text,
                response_text="The /reply command is available only in the local CLI.",
                response_message_type=COMMAND_REPLY_MESSAGE_TYPE,
            )
        if command_name not in self._allowed_commands:
            return self._local_exchange_response(
                owner=owner,
                session_key=session_key,
                conversation_id=conversation_id,
                client_request_id=client_request_id,
                user_text=text,
                response_text=_WEB_CHAT_COMMAND_NOT_AVAILABLE,
                response_message_type=COMMAND_REPLY_MESSAGE_TYPE,
            )
        acceptance = self.application.transcripts.record_local_user_message(
            owner_canonical_user_id=owner,
            session_key=session_key,
            conversation_id=conversation_id,
            client_request_id=client_request_id,
            user_text=self._safe_command_transcript_text(text),
        )
        if acceptance is None:
            raise web.HTTPNotFound(text="Thread not found.")
        accepted, created = acceptance
        if not created:
            exchange = self.application.transcripts.get_exchange(
                owner_canonical_user_id=owner,
                session_key=session_key,
                client_request_id=client_request_id,
            )
            if exchange is None:
                raise RuntimeError(
                    "Accepted Web Chat command was not present in the transcript."
                )
            return self._existing_exchange_response(
                session_key=session_key,
                conversation_id=conversation_id,
                exchange=exchange,
            )
        try:
            command_result = await self.application.execute_interactive_command(
                raw_text=text,
                current_session_key=session_key,
                channel_name=self.channel_name,
                user_id=owner,
                chat_id=WEB_CHAT_CHAT_ID,
                thread_id=None,
                canonical_user_id=owner,
                help_text=self._web_chat_help(),
                enable_debug_commands=False,
                enable_reply_command=False,
                enable_channel_binding_commands=False,
                correlation_id=client_request_id,
                # Web Chat threads belong to the signed-in person alone.
                private_chat=True,
            )
        except PermissionError as exc:
            raise web.HTTPNotFound(text="Thread not found.") from exc
        if not command_result.handled:
            command_text = _WEB_CHAT_COMMAND_NOT_AVAILABLE
        else:
            command_text = command_result.text or ""
        response_message_type = self._command_message_type(text)
        action = command_result.transient_action
        reply = self.application.transcripts.record_local_response(
            owner_canonical_user_id=owner,
            session_key=session_key,
            client_request_id=client_request_id,
            response=GatewayApplicationResponse(
                text=command_text,
                conversation_id=conversation_id,
                correlation_id=client_request_id,
                message_type=response_message_type,
                # A card's own secret-free line replaces the reply in history.
                transcript_text=action.receipt if action is not None else None,
            ),
        )
        if reply is None:
            raise RuntimeError("Web Chat command response was not persisted.")
        return self._recorded_exchange_response(
            session_key=(command_result.session_key or reply.session_key or session_key),
            conversation_id=(reply.conversation_id or conversation_id),
            exchange=(accepted, reply),
            response_text=command_text,
            response_message_type=response_message_type,
            transient_action=command_result.transient_action,
        )

    def _existing_exchange_response(
        self,
        *,
        session_key: str,
        conversation_id: str | None,
        exchange: tuple[WebTranscriptMessageV1, WebTranscriptMessageV1 | None],
    ) -> web.Response:
        messages = tuple(message for message in exchange if message is not None)
        return web.json_response(
            {
                "status": "ok" if exchange[1] is not None else "processing",
                "session_key": session_key,
                "conversation_id": conversation_id,
                "messages": [
                    self._transcript_message_payload(message) for message in messages
                ],
                "event_cursor": self.application.transcripts.snapshot_cursor(),
            }
        )

    def _local_exchange_response(
        self,
        *,
        owner: str,
        session_key: str,
        conversation_id: str | None,
        client_request_id: str,
        user_text: str,
        response_text: str,
        response_message_type: str,
        response_session_key: str | None = None,
    ) -> web.Response:
        exchange = self.application.transcripts.record_local_exchange(
            owner_canonical_user_id=owner,
            session_key=session_key,
            conversation_id=conversation_id,
            client_request_id=client_request_id,
            user_text=user_text,
            response_text=response_text,
            response_message_type=response_message_type,
        )
        if exchange is None:
            raise web.HTTPNotFound(text="Thread not found.")
        return self._recorded_exchange_response(
            session_key=response_session_key or session_key,
            conversation_id=conversation_id,
            exchange=exchange,
            response_text=response_text,
            response_message_type=response_message_type,
        )

    def _recorded_exchange_response(
        self,
        *,
        session_key: str,
        conversation_id: str | None,
        exchange: tuple[WebTranscriptMessageV1, WebTranscriptMessageV1],
        response_text: str,
        response_message_type: str,
        transient_action: GatewayTransientAction | None = None,
    ) -> web.Response:
        payload: dict[str, Any] = {
            "status": "ok",
            "session_key": session_key,
            "conversation_id": conversation_id,
            "messages": [
                self._transcript_message_payload(message) for message in exchange
            ],
            "event_cursor": self.application.transcripts.snapshot_cursor(),
            "knowledge_view_sent": False,
            "referenced_conversations_sent": False,
        }
        if response_message_type in {
            AUTH_COMMAND_MESSAGE_TYPE,
            ACCOUNT_LINK_COMMAND_MESSAGE_TYPE,
            TEAM_EXPORT_COMMAND_MESSAGE_TYPE,
            SENSITIVE_USER_COMMAND_MESSAGE_TYPE,
        }:
            response_message = exchange[-1]
            payload["transient"] = {
                "kind": "sensitive_command_result",
                "item_id": f"sensitive_command_result:{response_message.message_id}",
                "session_sequence": response_message.session_sequence,
                "created_at_utc": response_message.model_dump(mode="json")[
                    "created_at_utc"
                ],
                "content": response_text,
            }
            if transient_action is not None:
                # Keep bearer links in the initiating response only, never history.
                payload["transient"] = self._transient_action_payload(
                    GatewayApplicationResponse(
                        text="",
                        conversation_id=conversation_id,
                        correlation_id=response_message.correlation_id,
                        message_type=response_message_type,
                        transient_action=transient_action,
                    ),
                    messages=exchange,
                )
        response = web.json_response(payload)
        response.headers["Cache-Control"] = "no-store"
        return response

    @staticmethod
    def _command_message_type(command: str) -> str:
        tokens = str(command or "").strip().lower().split()
        if tokens and tokens[0] == "/auth":
            return AUTH_COMMAND_MESSAGE_TYPE
        if tokens and tokens[0] == ACCOUNT_LINK_COMMAND:
            # The reply holds a one-time form link; keep it out of history.
            return ACCOUNT_LINK_COMMAND_MESSAGE_TYPE
        if tokens and tokens[0] == UPGRADE_COMMAND:
            # The reply holds the export page's link; keep it out of history.
            return TEAM_EXPORT_COMMAND_MESSAGE_TYPE
        if (
            tokens
            and tokens[0] == "/user"
            and any(token in {"token", "invite", "code"} for token in tokens[1:])
        ):
            return SENSITIVE_USER_COMMAND_MESSAGE_TYPE
        return COMMAND_REPLY_MESSAGE_TYPE

    @staticmethod
    def _safe_command_transcript_text(command: str) -> str:
        tokens = str(command or "").strip().split()
        normalized = [token.lower() for token in tokens]
        if len(normalized) >= 2 and normalized[:2] == ["/user", "link"]:
            suffix = " --replace" if "--replace" in normalized[2:] else ""
            return f"/user link [redacted]{suffix}"
        return command

    @staticmethod
    def _transcript_message_payload(
        message: WebTranscriptMessageV1,
    ) -> dict[str, Any]:
        return message.model_dump(mode="json")

    def _transient_action_payload(
        self,
        response: GatewayApplicationResponse,
        *,
        messages: tuple[WebTranscriptMessageV1, ...],
    ) -> dict[str, Any] | None:
        action = response.transient_action
        if action is None:
            return None
        correlation_id = str(response.correlation_id or "").strip()
        anchor = next(
            (
                message
                for message in reversed(messages)
                if message.correlation_id == correlation_id
                and message.message_type == response.message_type
            ),
            None,
        )
        if not correlation_id or anchor is None:
            self._logger.error(
                "Web Chat memory-only action omitted because its durable timeline "
                "position was unavailable. "
                "event=web_chat_transient_action_position_missing "
                "correlation_id=%s action_kind=%s",
                correlation_id or "-",
                action.kind,
            )
            return None
        payload: dict[str, Any] = {
            "kind": action.kind,
            "item_id": f"{action.kind}:{action.request_id or correlation_id}",
            "correlation_id": correlation_id,
            "session_sequence": anchor.session_sequence,
            "created_at_utc": anchor.model_dump(mode="json")["created_at_utc"],
            "content": action.description,
            "action": transient_action_fields(action),
        }
        if action.request_id:
            payload["request_id"] = action.request_id
        return payload

    def _log_transient_action_included(
        self,
        response: GatewayApplicationResponse,
        *,
        session_key: str,
    ) -> None:
        action = response.transient_action
        if action is None:
            return
        self._logger.info(
            "Web Chat response includes a memory-only action. "
            "event=web_chat_transient_action_included "
            "correlation_id=%s session_key=%s action_kind=%s expires_at=%s",
            response.correlation_id,
            session_key,
            action.kind,
            action.expires_at_utc,
        )

    @staticmethod
    def _required_client_request_id(payload: dict[str, Any]) -> str:
        client_request_id = str(payload.get("client_request_id") or "").strip()
        if not client_request_id or not _CLIENT_ID_PATTERN.match(client_request_id):
            raise web.HTTPBadRequest(
                text=(
                    "client_request_id must contain 1-128 letters, digits, or "
                    "the characters . _ : -."
                )
            )
        return client_request_id

    async def _web_chat_payload_and_uploads(
        self,
        request: web.Request,
    ) -> tuple[dict[str, Any], list[Any]]:
        """The send's fields and its uploaded file parts, read but not saved."""

        if not request.content_type.startswith("multipart/"):
            payload = await self.operations._json_payload(request)
            return self._normalize_chat_payload(payload), []

        if not getattr(getattr(self.settings, "attachments", None), "enabled", True):
            raise web.HTTPBadRequest(text="Web Chat attachments are disabled.")
        form = await request.post()
        payload = {}
        uploads: list[Any] = []
        recipient_seen = False
        for key, value in form.items():
            key_name = str(key)
            if self._allow_recipient_lead and key_name == "recipient":
                if hasattr(value, "file") and hasattr(value, "filename"):
                    raise web.HTTPBadRequest(
                        text="recipient must be a text field with value 'lead'."
                    )
                if recipient_seen:
                    raise web.HTTPBadRequest(
                        text="recipient must be specified at most once."
                    )
                recipient_seen = True
                payload["recipient"] = str(value)
                continue
            if hasattr(value, "file") and hasattr(value, "filename"):
                uploads.append(value)
            elif key_name == "knowledge_view":
                raw_text = str(value).strip()
                if raw_text:
                    try:
                        payload["knowledge_view"] = json.loads(raw_text)
                    except json.JSONDecodeError as exc:
                        raise web.HTTPBadRequest(
                            text="Knowledge view must be a JSON object."
                        ) from exc
            elif key_name == "referenced_conversation_ids":
                raw_text = str(value).strip()
                if raw_text:
                    try:
                        payload["referenced_conversation_ids"] = json.loads(raw_text)
                    except json.JSONDecodeError as exc:
                        raise web.HTTPBadRequest(
                            text="referenced_conversation_ids must be a JSON array."
                        ) from exc
            else:
                payload[key_name] = str(value)
        return self._normalize_chat_payload(payload), uploads

    def _validated_recipient(self, payload: Mapping[str, Any]) -> str | None:
        """Validate optional workspace chat ``recipient``; only ``'lead'`` is allowed."""

        if not self._allow_recipient_lead or "recipient" not in payload:
            return None
        raw_recipient = payload["recipient"]
        if not isinstance(raw_recipient, str) or raw_recipient != _RECIPIENT_LEAD:
            raise web.HTTPBadRequest(text="recipient must be 'lead' when provided.")
        return _RECIPIENT_LEAD

    def _normalize_chat_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Accept ``session_id`` as an alias for ``session_key`` on workspace chat routes."""

        if not self._normalize_session_id or "session_id" not in payload:
            return payload
        session_key = str(payload.get("session_key") or "").strip()
        session_id = str(payload.get("session_id") or "").strip()
        if session_key and session_id and session_key != session_id:
            raise web.HTTPBadRequest(
                text="session_key and session_id must match when both are provided."
            )
        if not session_key and session_id:
            return {**payload, "session_key": session_id}
        return payload

    def _store_web_chat_uploads(
        self,
        uploads: list[Any],
        *,
        session_key: str,
        conversation_id: str | None,
    ) -> list[UserTaskAttachment]:
        """Save and record the files of a send that passed every check.

        Every file is checked before any is saved, so a refused file leaves the
        send's other files unsaved too. A whole send is at most one file's size
        limit plus 2 MB (the app's ``client_max_size``), so holding its files in
        memory is bounded.
        """

        if not uploads:
            return []
        store = require_website_runtime(self.runtime).attachments
        try:
            files = [_upload_file(upload) for upload in uploads]
            for data, filename, content_type in files:
                store.check_bytes(data=data, filename=filename, content_type=content_type)
            return [
                store.store_bytes(
                    data=data,
                    filename=filename,
                    content_type=content_type,
                    session_key=session_key,
                    conversation_id=conversation_id,
                    origin="web_chat",
                ).attachment
                for data, filename, content_type in files
            ]
        except AttachmentValidationError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc

    def _web_chat_help(self) -> str:
        return build_web_chat_help()


def _upload_file(upload: Any) -> tuple[bytes, str, str]:
    """An uploaded file part's bytes, name and content type."""

    filename = str(getattr(upload, "filename", None) or "attachment")
    source = getattr(upload, "file", None)
    if source is None:
        raise AttachmentValidationError(f"{filename} did not include file bytes.")
    return source.read(), filename, str(getattr(upload, "content_type", "") or "")
