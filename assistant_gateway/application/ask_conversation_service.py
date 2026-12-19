"""Application orchestration for saving Knowledge Ask conversations and listing Ask history.

Coordinates per-owner serialization between ``POST /api/web-chat/knowledge/ask-thread``
and ``POST /api/web-chat/knowledge/ask-thread/new`` (C01), full transcript loading
(C14), multi-round ``sensitive_content`` retry with one-time metadata-scrubbing
fallback (C06, C32), last-to-first part persistence (C09), and conditional thread
locking with ``SEQUENCE_ADVANCED`` retry (C02, C04).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from typing import Any

from assistant_gateway.application.ask_conversation_pages import (
    AskConversationBuildError,
    BuiltAskConversation,
    build_ask_conversation_pages,
    find_message_ids_for_blocked_lines,
    saved_knowledge_page_url,
)
from assistant_gateway.application.gateway_application import GatewaySession
from assistant_gateway.application.knowledge_pages import (
    KNOWLEDGE_OFF_TEXT,
    GatewayKnowledgeRefused,
)
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.website_application import (
    WEB_CHAT_CHAT_ID,
    AskSessionSnapshotV1,
    AskTranscriptMessageSnapshotV1,
    KnowledgeAskSessionResult,
    WebSavedAskSessionLockOutcome,
    WebsiteGatewayApplication,
)
from custom_messages.contracts.control_v1 import (
    KnowledgeCommandAction,
    KnowledgeCommandPayload,
    KnowledgePageSummaryPayload,
)
from custom_messages.contracts.runtime_v1 import DELIVERY_CHANNEL_WEBSITE
from ua_kernel.gateway_domain.sessions import SessionRecord
from ua_kernel.gateway_domain.transcript import (
    GatewayTranscriptMessage,
    TranscriptAttachmentReference,
    TranscriptKnowledgeViewSummary,
)
from ua_kernel.knowledge.limits import KnowledgeWriteLimits
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules
from visual_language.ask_conversation import ASK_CONVERSATION_TAG

LOGGER = logging.getLogger(__name__)

ASK_HISTORY_LIMIT = 25
_ASK_HISTORY_PAGE_SIZE = 50
_ASK_HISTORY_MAX_SCAN_PAGES = 20
_MAX_SEQUENCE_ADVANCE_ATTEMPTS = 3

REQUEST_OPEN_TEXT = "Wait for the current reply to finish before starting a new conversation."
SAVED_COPY_KEPT_SUFFIX = (
    " A saved copy of the conversation so far was kept and will be updated when you try again."
)
DELIVERY_PENDING_TEXT = (
    "A scheduled message for this conversation is waiting for quiet hours to end. "
    "You can start a new conversation after it arrives."
)
NOT_ASK_THREAD_TEXT = "Only Knowledge Ask conversations can be saved here."
THREAD_NOT_FOUND_TEXT = "Thread not found."
CONVERSATION_CHANGED_TEXT = (
    "New messages arrived while saving this conversation."
    + SAVED_COPY_KEPT_SUFFIX
)
SENSITIVE_UNRECOVERABLE_TEXT = (
    "This conversation could not be saved because the knowledge base refused part of it as "
    "sensitive information. Nothing was locked; your conversation is still usable. Ask an "
    "administrator to check the team's blocked patterns if this was unexpected."
)


@dataclass(frozen=True)
class AskConversationSaveResult:
    """Successful outcome of ``POST /api/web-chat/knowledge/ask-thread/new``."""

    saved: bool
    already_saved: bool
    saved_page: str | None
    saved_page_slug: str | None
    saved_page_url: str | None
    previous_session_key: str | None
    part_count: int
    message_count: int
    redacted_count: int
    session: GatewaySession | AskSessionSnapshotV1
    event_cursor: str


@dataclass(frozen=True)
class AskConversationSaveRefused:
    """Application-level refusal leaving the Ask thread unlocked and usable."""

    code: str
    message: str
    status: int
    reason_code: str | None = None
    available_after: str | None = None


@dataclass(frozen=True)
class AskHistoryItem:
    """One row returned by ``GET /api/web-chat/knowledge/ask-history``."""

    space: str
    page: str
    page_ref: str
    url: str
    title: str
    started_at: str | None
    ended_at: str | None
    updated_at_utc: str
    message_count: int | None
    part: int | None
    part_count: int | None
    last_page_title: str | None

    def to_payload(self) -> dict[str, Any]:
        return {
            "space": self.space,
            "page": self.page,
            "page_ref": self.page_ref,
            "url": self.url,
            "title": self.title,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "updated_at_utc": self.updated_at_utc,
            "message_count": self.message_count,
            "part": self.part,
            "part_count": self.part_count,
            "last_page_title": self.last_page_title,
        }


@dataclass(frozen=True)
class AskHistoryResult:
    """Newest saved Ask conversations for the signed-in person."""

    items: tuple[AskHistoryItem, ...]
    total: int


@dataclass
class _OwnerLockEntry:
    lock: asyncio.Lock
    waiters: int = 0


def _to_session_record(snapshot: AskSessionSnapshotV1) -> SessionRecord:
    return SessionRecord(
        session_key=snapshot.session_key,
        session_alias=snapshot.session_alias,
        conversation_id=snapshot.conversation_id,
        last_task_id=None,
        manager_agent_id="",
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        user_id=None,
        chat_id=WEB_CHAT_CHAT_ID,
        thread_id=None,
        status="archived" if snapshot.saved_knowledge_page else "active",
        created_at=snapshot.created_at,
        updated_at=snapshot.updated_at,
        parallel_thread=snapshot.parallel_thread,
        saved_knowledge_page=snapshot.saved_knowledge_page,
    )


def _to_transcript_message(snapshot: AskTranscriptMessageSnapshotV1) -> GatewayTranscriptMessage:
    view = snapshot.knowledge_view_summary
    return GatewayTranscriptMessage(
        schema_version=1,
        message_id=snapshot.message_id,
        session_key=snapshot.session_key,
        conversation_id=snapshot.conversation_id,
        owner_canonical_user_id=snapshot.owner_canonical_user_id,
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        chat_id=WEB_CHAT_CHAT_ID,
        session_sequence=snapshot.session_sequence,
        event_sequence=snapshot.event_sequence,
        role=snapshot.role,
        content=snapshot.content,
        message_type=snapshot.message_type,
        message_level=snapshot.message_level,
        correlation_id=snapshot.correlation_id,
        source_kind="client_request" if snapshot.role == "user" else "gateway_response",
        source_id=snapshot.message_id,
        idempotency_key=snapshot.message_id,
        attachment_references=tuple(
            TranscriptAttachmentReference(
                attachment_id=att.attachment_id,
                filename=att.filename,
                content_type=att.content_type,
                kind=att.kind,
                size_bytes=att.size_bytes,
                sha256=att.sha256,
                caption=att.caption,
            )
            for att in snapshot.attachments
        ),
        delivery_status="presented",
        reply_to_message_id=snapshot.reply_to_message_id,
        created_at_utc=snapshot.created_at_utc,
        knowledge_view_summary=(
            TranscriptKnowledgeViewSummary(
                page=view.page,
                revision=view.revision,
                title=view.title,
                section_heading=view.section_heading,
                section_slug=view.section_slug,
                section_pinned=view.section_pinned,
                block_count=view.block_count,
                selection_char_count=view.selection_char_count,
            )
            if view is not None
            else None
        ),
    )


def _slug_from_page_ref(page_ref: str | None) -> str | None:
    cleaned = str(page_ref or "").strip()
    if "/" not in cleaned:
        return None
    _space, slug = cleaned.split("/", 1)
    return slug or None


def _history_item_from_summary(page: KnowledgePageSummaryPayload) -> AskHistoryItem:
    ask = page.ask_conversation
    page_ref = f"{page.space}/{page.page}"
    return AskHistoryItem(
        space=page.space,
        page=page.page,
        page_ref=page_ref,
        url=saved_knowledge_page_url(page_ref) or f"/knowledge?space={page.space}&page={page.page}",
        title=page.title,
        started_at=ask.started_at if ask is not None else None,
        ended_at=ask.ended_at if ask is not None else None,
        updated_at_utc=page.updated_at_utc,
        message_count=ask.message_count if ask is not None else None,
        part=ask.part if ask is not None else None,
        part_count=ask.part_count if ask is not None else None,
        last_page_title=ask.last_page_title if ask is not None else None,
    )


class GatewayAskConversationService:
    """Serialize Ask thread creation/saving per person and orchestrate save -> lock -> fresh thread."""

    def __init__(
        self,
        *,
        application: WebsiteGatewayApplication,
        on_saved_personal_page: Callable[[str], None] | None = None,
    ) -> None:
        self._application = application
        self._on_saved_personal_page = on_saved_personal_page
        self._owner_locks: dict[str, _OwnerLockEntry] = {}

    @asynccontextmanager
    async def _owner_lock(self, owner: str) -> AsyncIterator[None]:
        entry = self._owner_locks.get(owner)
        if entry is None:
            entry = _OwnerLockEntry(lock=asyncio.Lock(), waiters=0)
            self._owner_locks[owner] = entry
        entry.waiters += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.waiters -= 1
            if entry.waiters <= 0 and self._owner_locks.get(owner) is entry:
                self._owner_locks.pop(owner, None)

    async def ensure_ask_thread(
        self,
        *,
        owner: str,
        display_name: str | None,
    ) -> tuple[KnowledgeAskSessionResult, str]:
        """Find, reopen (if archived and unlocked), or create the person's Ask thread under the owner lock."""

        async with self._owner_lock(owner):
            return await asyncio.to_thread(self._ensure_ask_thread_sync, owner, display_name)

    def _ensure_ask_thread_sync(
        self, owner: str, display_name: str | None
    ) -> tuple[KnowledgeAskSessionResult, str]:
        result = self._application.sessions.find_or_create_knowledge_ask_session(
            owner_canonical_user_id=owner,
            display_name=display_name,
        )
        event_cursor = self._application.transcripts.snapshot_cursor()
        return result, event_cursor

    def _create_fresh_ask_thread_sync(
        self, owner: str, display_name: str | None
    ) -> tuple[KnowledgeAskSessionResult, str]:
        try:
            result = self._application.sessions.find_or_create_knowledge_ask_session(
                owner_canonical_user_id=owner,
                display_name=display_name,
                allow_reopen_archived=False,
            )
        except TypeError:
            result = self._application.sessions.find_or_create_knowledge_ask_session(
                owner_canonical_user_id=owner,
                display_name=display_name,
            )
        event_cursor = self._application.transcripts.snapshot_cursor()
        return result, event_cursor

    @staticmethod
    def _history_sort_key(item: AskHistoryItem) -> tuple[float, float, str]:
        def _ts(raw: str | None) -> float:
            text = str(raw or "").strip()
            if not text:
                return 0.0
            try:
                normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
                parsed = datetime.fromisoformat(normalized)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return parsed.timestamp()
            except ValueError:
                return 0.0

        return (_ts(item.ended_at or item.updated_at_utc), _ts(item.updated_at_utc), item.page)

    async def list_ask_history(self, context: GatewayRouteContextV1) -> AskHistoryResult:
        """List the person's newest 25 saved Ask conversations sorted by conversation end time (F10, F20)."""

        collected: list[AskHistoryItem] = []
        seen_slugs: set[str] = set()
        offset = 0
        for _ in range(_ASK_HISTORY_MAX_SCAN_PAGES):
            result = await self._application.knowledge.run(
                context,
                KnowledgeCommandPayload(
                    action=KnowledgeCommandAction.LIST,
                    space="personal",
                    status="active",
                    tag=ASK_CONVERSATION_TAG,
                    offset=offset,
                    limit=_ASK_HISTORY_PAGE_SIZE,
                ),
            )
            if not result.pages:
                break
            for page in result.pages:
                # Only genuine saved Ask pages carry a validated ask_conversation summary (F20).
                if page.ask_conversation is None or page.page in seen_slugs:
                    continue
                seen_slugs.add(page.page)
                collected.append(_history_item_from_summary(page))
            offset += len(result.pages)
            if offset >= int(result.total) or len(result.pages) < _ASK_HISTORY_PAGE_SIZE:
                break
        collected.sort(key=self._history_sort_key, reverse=True)
        return AskHistoryResult(
            items=tuple(collected[:ASK_HISTORY_LIMIT]),
            total=len(collected),
        )

    async def start_new_ask_conversation(
        self,
        *,
        owner: str,
        display_name: str | None,
        requested_session_key: str | None = None,
    ) -> AskConversationSaveResult | AskConversationSaveRefused:
        """Save the person's Ask thread to personal knowledge, lock it, and start a fresh Ask thread."""

        if not self._application.knowledge.enabled:
            return AskConversationSaveRefused(
                code="knowledge_off",
                message=KNOWLEDGE_OFF_TEXT,
                status=503,
            )
        async with self._owner_lock(owner):
            return await self._start_new_under_lock(
                owner=owner,
                display_name=display_name,
                requested_session_key=requested_session_key,
            )

    async def _start_new_under_lock(
        self,
        *,
        owner: str,
        display_name: str | None,
        requested_session_key: str | None,
    ) -> AskConversationSaveResult | AskConversationSaveRefused:
        target = await asyncio.to_thread(
            self._application.sessions.get_ask_session_for_save,
            owner_canonical_user_id=owner,
            session_key=requested_session_key,
        )
        if target.status == "not_ask_thread":
            return AskConversationSaveRefused(
                code="invalid_request",
                message=NOT_ASK_THREAD_TEXT,
                status=400,
            )
        if target.status == "not_found" or target.session is None:
            if (requested_session_key or "").strip():
                return AskConversationSaveRefused(
                    code="not_found",
                    message=THREAD_NOT_FOUND_TEXT,
                    status=404,
                )
            fresh, cursor = await asyncio.to_thread(
                self._create_fresh_ask_thread_sync, owner, display_name
            )
            return AskConversationSaveResult(
                saved=False,
                already_saved=False,
                saved_page=None,
                saved_page_slug=None,
                saved_page_url=None,
                previous_session_key=None,
                part_count=0,
                message_count=0,
                redacted_count=0,
                session=fresh.session,
                event_cursor=cursor,
            )

        session = target.session
        if session.saved_knowledge_page is not None:
            return await self._already_saved_result(
                owner=owner,
                display_name=display_name,
                session=session,
                saved_page=session.saved_knowledge_page,
            )
        if target.busy_reason is not None:
            return self._busy_refusal(
                target.busy_reason,
                available_after=target.delivery_available_after,
            )

        return await self._save_and_lock_loop(
            owner=owner,
            display_name=display_name,
            session=session,
        )

    async def _already_saved_result(
        self,
        *,
        owner: str,
        display_name: str | None,
        session: AskSessionSnapshotV1,
        saved_page: str,
    ) -> AskConversationSaveResult:
        fresh, cursor = await asyncio.to_thread(
            self._ensure_ask_thread_sync, owner, display_name
        )
        return AskConversationSaveResult(
            saved=True,
            already_saved=True,
            saved_page=saved_page,
            saved_page_slug=_slug_from_page_ref(saved_page),
            saved_page_url=saved_knowledge_page_url(saved_page),
            previous_session_key=session.session_key,
            part_count=0,
            message_count=0,
            redacted_count=0,
            session=fresh.session,
            event_cursor=cursor,
        )

    @staticmethod
    def _format_delivery_pending_message(available_after: str | None) -> str:
        raw = str(available_after or "").strip()
        if not raw:
            return DELIVERY_PENDING_TEXT
        try:
            normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return DELIVERY_PENDING_TEXT
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        when_utc = parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        return (
            f"A scheduled message for this conversation is waiting for quiet hours to end "
            f"(at {when_utc}). You can start a new conversation after it arrives."
        )

    @classmethod
    def _busy_refusal(
        cls,
        reason: str,
        *,
        available_after: str | None = None,
        saved_copy_kept: bool = False,
    ) -> AskConversationSaveRefused:
        suffix = SAVED_COPY_KEPT_SUFFIX if saved_copy_kept else ""
        if reason == "delivery_pending":
            return AskConversationSaveRefused(
                code="delivery_pending",
                message=cls._format_delivery_pending_message(available_after) + suffix,
                status=409,
                reason_code="delivery_pending",
                available_after=available_after,
            )
        return AskConversationSaveRefused(
            code="request_open",
            message=REQUEST_OPEN_TEXT + suffix,
            status=409,
            reason_code="request_open",
        )

    async def _finish_locked_save(
        self,
        *,
        owner: str,
        display_name: str | None,
        session: AskSessionSnapshotV1,
        built: BuiltAskConversation,
        lock_result: Any,
    ) -> AskConversationSaveResult:
        saved_page = lock_result.saved_knowledge_page or built.primary_page_ref
        if self._on_saved_personal_page is not None:
            self._on_saved_personal_page(owner)
        cursor = await asyncio.to_thread(self._application.transcripts.snapshot_cursor)
        fresh_session = lock_result.fresh_session
        if fresh_session is None:
            fresh, cursor = await asyncio.to_thread(
                self._create_fresh_ask_thread_sync, owner, display_name
            )
            fresh_session = fresh.session
        already_locked = lock_result.outcome is WebSavedAskSessionLockOutcome.ALREADY_LOCKED
        LOGGER.info(
            "Saved Ask conversation and started a fresh thread. "
            "event=web_knowledge_ask_conversation_saved person_id=%s session_key=%s "
            "fresh_session_key=%s saved_page=%s parts=%s messages=%s redacted=%s already_locked=%s",
            owner,
            session.session_key,
            fresh_session.session_key,
            saved_page,
            len(built.parts),
            built.ordinary_message_count,
            len(built.redacted_message_ids),
            already_locked,
        )
        return AskConversationSaveResult(
            saved=True,
            already_saved=already_locked,
            saved_page=saved_page,
            saved_page_slug=_slug_from_page_ref(saved_page),
            saved_page_url=saved_knowledge_page_url(saved_page),
            previous_session_key=session.session_key,
            part_count=len(built.parts),
            message_count=built.ordinary_message_count,
            redacted_count=len(built.redacted_message_ids),
            session=fresh_session,
            event_cursor=cursor,
        )

    async def _empty_conversation_result(self, session: AskSessionSnapshotV1) -> AskConversationSaveResult:
        cursor = await asyncio.to_thread(self._application.transcripts.snapshot_cursor)
        return AskConversationSaveResult(
            saved=False,
            already_saved=False,
            saved_page=None,
            saved_page_slug=None,
            saved_page_url=None,
            previous_session_key=None,
            part_count=0,
            message_count=0,
            redacted_count=0,
            session=session,
            event_cursor=cursor,
        )

    def _lock_refusal(
        self,
        outcome: WebSavedAskSessionLockOutcome,
        *,
        available_after: str | None = None,
        saved_copy_kept: bool = False,
    ) -> AskConversationSaveRefused:
        if outcome is WebSavedAskSessionLockOutcome.REQUEST_OPEN:
            return self._busy_refusal("request_open", saved_copy_kept=saved_copy_kept)
        if outcome is WebSavedAskSessionLockOutcome.DELIVERY_PENDING:
            return self._busy_refusal(
                "delivery_pending",
                available_after=available_after,
                saved_copy_kept=saved_copy_kept,
            )
        return AskConversationSaveRefused(
            code="not_found",
            message=THREAD_NOT_FOUND_TEXT,
            status=404,
        )

    async def _save_and_lock_loop(
        self,
        *,
        owner: str,
        display_name: str | None,
        session: AskSessionSnapshotV1,
    ) -> AskConversationSaveResult | AskConversationSaveRefused:
        context = GatewayRouteContextV1(
            session_key=session.session_key,
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            user_id=owner,
            chat_id=WEB_CHAT_CHAT_ID,
            canonical_user_id=owner,
        )
        extra_redacted: set[str] = set()
        scrub_metadata = False

        for attempt in range(1, _MAX_SEQUENCE_ADVANCE_ATTEMPTS + 1):
            messages = await asyncio.to_thread(
                self._application.transcripts.list_all_messages,
                owner_canonical_user_id=owner,
                session_key=session.session_key,
            )
            if messages is None:
                return AskConversationSaveRefused(
                    code="not_found",
                    message=THREAD_NOT_FOUND_TEXT,
                    status=404,
                )
            built_or_refused, scrub_metadata = await self._save_parts_with_retry(
                context=context,
                owner=owner,
                session=session,
                messages=messages,
                extra_redacted=extra_redacted,
                scrub_metadata=scrub_metadata,
            )
            if isinstance(built_or_refused, AskConversationSaveRefused):
                return built_or_refused
            if built_or_refused is None:
                if session.status != "active":
                    fresh, cursor = await asyncio.to_thread(
                        self._create_fresh_ask_thread_sync, owner, display_name
                    )
                    return AskConversationSaveResult(
                        saved=False,
                        already_saved=False,
                        saved_page=None,
                        saved_page_slug=None,
                        saved_page_url=None,
                        previous_session_key=None,
                        part_count=0,
                        message_count=0,
                        redacted_count=0,
                        session=fresh.session,
                        event_cursor=cursor,
                    )
                return await self._empty_conversation_result(session)
            built = built_or_refused
            lock_result = await asyncio.to_thread(
                self._application.sessions.lock_saved_ask_session,
                session_key=session.session_key,
                saved_knowledge_page=built.primary_page_ref,
                expected_last_session_sequence=built.last_session_sequence,
                owner_canonical_user_id=owner,
                display_name=display_name,
            )
            if lock_result.outcome in {
                WebSavedAskSessionLockOutcome.LOCKED,
                WebSavedAskSessionLockOutcome.ALREADY_LOCKED,
            }:
                return await self._finish_locked_save(
                    owner=owner,
                    display_name=display_name,
                    session=session,
                    built=built,
                    lock_result=lock_result,
                )
            if lock_result.outcome is WebSavedAskSessionLockOutcome.SEQUENCE_ADVANCED:
                LOGGER.info(
                    "Ask transcript advanced while saving; rebuilding before lock. "
                    "event=web_knowledge_ask_save_sequence_advanced person_id=%s session_key=%s "
                    "attempt=%s saved_seq=%s latest_seq=%s",
                    owner,
                    session.session_key,
                    attempt,
                    built.last_session_sequence,
                    lock_result.latest_session_sequence,
                )
                continue
            return self._lock_refusal(
                lock_result.outcome,
                available_after=lock_result.delivery_available_after,
                saved_copy_kept=True,
            )

        LOGGER.warning(
            "Ask conversation could not be locked because messages kept arriving. "
            "event=web_knowledge_ask_save_failed person_id=%s session_key=%s reason_code=sequence_advanced",
            owner,
            session.session_key,
        )
        return AskConversationSaveRefused(
            code="conversation_changed",
            message=CONVERSATION_CHANGED_TEXT,
            status=409,
            reason_code="sequence_advanced",
        )

    def _knowledge_limits(self) -> KnowledgeWriteLimits:
        configured = getattr(self._application.knowledge, "write_limits", None)
        return configured if isinstance(configured, KnowledgeWriteLimits) else KnowledgeWriteLimits()

    def _knowledge_sensitive_rules(self) -> SensitiveContentRules:
        configured = getattr(self._application.knowledge, "sensitive_rules", None)
        return (
            configured
            if isinstance(configured, SensitiveContentRules)
            else SensitiveContentRules()
        )

    async def _save_parts_with_retry(
        self,
        *,
        context: GatewayRouteContextV1,
        owner: str,
        session: AskSessionSnapshotV1,
        messages: tuple[AskTranscriptMessageSnapshotV1, ...],
        extra_redacted: set[str],
        scrub_metadata: bool,
    ) -> tuple[BuiltAskConversation | AskConversationSaveRefused | None, bool]:
        """Build and persist all parts last-to-first, retrying on ``sensitive_content`` per C32."""

        limits = self._knowledge_limits()
        sensitive_rules = self._knowledge_sensitive_rules()
        max_attempts = len(messages) + 3
        session_record = _to_session_record(session)
        transcript_messages = tuple(_to_transcript_message(msg) for msg in messages)

        for _ in range(max_attempts):
            try:
                built = build_ask_conversation_pages(
                    session=session_record,
                    messages=transcript_messages,
                    limits=limits,
                    sensitive_rules=sensitive_rules,
                    extra_redacted_message_ids=extra_redacted,
                    scrub_free_text_metadata=scrub_metadata,
                )
            except AskConversationBuildError as exc:
                LOGGER.warning(
                    "Could not format Ask conversation for saving. "
                    "event=web_knowledge_ask_save_failed person_id=%s session_key=%s reason_code=%s",
                    owner,
                    session.session_key,
                    exc.reason_code,
                )
                return (
                    AskConversationSaveRefused(
                        code="ask_save_failed",
                        message=f"{exc} Nothing was locked; your conversation is still usable.",
                        status=422,
                        reason_code=exc.reason_code,
                    ),
                    scrub_metadata,
                )
            if built is None:
                return None, scrub_metadata

            refusal = await self._persist_built_parts(context, built)
            if refusal is None:
                return built, scrub_metadata

            failed_part, refused_exc = refusal
            newly_flagged = (
                find_message_ids_for_blocked_lines(failed_part, refused_exc.review_flags)
                - extra_redacted
            )
            if newly_flagged:
                extra_redacted.update(newly_flagged)
                LOGGER.info(
                    "Retrying Ask conversation save after redacting sensitive messages. "
                    "event=web_knowledge_ask_save_sensitive_retry person_id=%s session_key=%s "
                    "newly_redacted=%s total_redacted=%s",
                    owner,
                    session.session_key,
                    len(newly_flagged),
                    len(extra_redacted),
                )
                continue
            if not scrub_metadata:
                scrub_metadata = True
                LOGGER.info(
                    "Retrying Ask conversation save with fixed metadata text after unmapped sensitive refusal. "
                    "event=web_knowledge_ask_save_metadata_scrub_retry person_id=%s session_key=%s",
                    owner,
                    session.session_key,
                )
                continue
            LOGGER.warning(
                "Ask conversation save refused for sensitive content even after redaction and metadata scrub. "
                "event=web_knowledge_ask_save_failed person_id=%s session_key=%s "
                "reason_code=sensitive_content_unrecoverable",
                owner,
                session.session_key,
            )
            return (
                AskConversationSaveRefused(
                    code="sensitive_content",
                    message=SENSITIVE_UNRECOVERABLE_TEXT,
                    status=422,
                    reason_code="sensitive_content_unrecoverable",
                ),
                scrub_metadata,
            )

        LOGGER.warning(
            "Ask conversation save exceeded sensitive-content retry bound. "
            "event=web_knowledge_ask_save_failed person_id=%s session_key=%s "
            "reason_code=sensitive_content_retry_exhausted",
            owner,
            session.session_key,
        )
        return (
            AskConversationSaveRefused(
                code="sensitive_content",
                message=SENSITIVE_UNRECOVERABLE_TEXT,
                status=422,
                reason_code="sensitive_content_retry_exhausted",
            ),
            scrub_metadata,
        )

    async def _persist_built_parts(
        self,
        context: GatewayRouteContextV1,
        built: BuiltAskConversation,
    ) -> tuple[Any, GatewayKnowledgeRefused] | None:
        """Save every part last-to-first; return ``(part, exc)`` on ``sensitive_content`` refusal."""

        for part in built.parts_in_save_order():
            payload = KnowledgeCommandPayload(
                action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION,
                space="personal",
                page=part.slug,
                title=part.title,
                summary=part.summary,
                tags=list(part.tags),
                body=part.body,
            )
            try:
                await self._application.knowledge.run(context, payload)
            except GatewayKnowledgeRefused as refused:
                if refused.code == "sensitive_content":
                    return part, refused
                raise
        return None


__all__ = [
    "ASK_HISTORY_LIMIT",
    "AskConversationSaveRefused",
    "AskConversationSaveResult",
    "AskHistoryItem",
    "AskHistoryResult",
    "GatewayAskConversationService",
]
