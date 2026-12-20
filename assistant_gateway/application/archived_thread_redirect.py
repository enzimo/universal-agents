"""Redirect deliveries targeting archived Web Chat threads to the owner's Updates thread."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from urllib.parse import quote

from assistant_gateway.application.ports import GatewayIdGenerator
from assistant_gateway.application.proactive_delivery import proactive_session_key
from assistant_gateway.application.web_chat_threads import (
    ATTACHMENT_TITLE,
    DELIVERY_THREAD_NAMES,
    TITLE_MAX_CHARACTERS,
    thread_kind,
)
from id_generation import new_id
from ua_kernel.gateway_domain.repositories import SessionRepository
from ua_kernel.gateway_domain.sessions import SessionRecord

_LOGGER = logging.getLogger(__name__)

WEB_CHAT_CHANNEL_NAME = "website"
WEB_CHAT_CHAT_ID = "web-chat"
ARCHIVED_CHAT_LINK_PATH = "/webchat"
ARCHIVED_CHAT_LINK_PARAM = "session"
ARCHIVED_CHAT_FALLBACK_LABEL = "View archived chat"
ARCHIVED_CHAT_LABEL_MAX_CHARS = 80
_LABEL_UNSAFE_MARKDOWN_RE = re.compile(r"[\[\]()*_`<>\\]+")


@dataclass(frozen=True)
class ArchivedWebChatRedirect:
    """Resolved active Web Chat Updates target for a delivery aimed at an archived thread."""

    target_session: SessionRecord
    origin_session_key: str | None = None
    origin_title: str | None = None


def is_web_chat_session(session: SessionRecord | None) -> bool:
    """Return True when ``session`` is a Web Chat session."""

    return bool(
        session is not None
        and session.channel_name == WEB_CHAT_CHANNEL_NAME
        and session.chat_id == WEB_CHAT_CHAT_ID
    )


def is_archived_web_chat_session(session: SessionRecord | None) -> bool:
    """Return True when ``session`` is a user-archived (non-saved-Ask) Web Chat session."""

    return bool(
        is_web_chat_session(session)
        and session is not None
        and session.status == "archived"
        and getattr(session, "saved_knowledge_page", None) is None
    )


def archived_web_chat_url(session_key: str) -> str:
    """Return the root-relative Web Chat link that opens an archived chat read-only."""

    encoded = quote(str(session_key or "").strip(), safe="")
    return f"{ARCHIVED_CHAT_LINK_PATH}?{ARCHIVED_CHAT_LINK_PARAM}={encoded}"


def sanitize_archived_chat_label(title: str | None) -> str:
    """Make a thread title safe and concise as Markdown link text."""

    collapsed = " ".join(str(title or "").split())
    cleaned = _LABEL_UNSAFE_MARKDOWN_RE.sub(" ", collapsed)
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return ARCHIVED_CHAT_FALLBACK_LABEL
    if len(cleaned) <= ARCHIVED_CHAT_LABEL_MAX_CHARS:
        return cleaned
    return cleaned[: ARCHIVED_CHAT_LABEL_MAX_CHARS - 1].rstrip() + "…"


def append_archived_chat_footer(
    text: str,
    *,
    archived_session_key: str | None,
    archived_title: str | None = None,
) -> str:
    """Append an idempotent italic link back to the archived chat at the end of ``text``."""

    key = str(archived_session_key or "").strip()
    if not key:
        return text
    url = archived_web_chat_url(key)
    body = str(text or "")
    if url in body:
        return body
    label = sanitize_archived_chat_label(archived_title)
    footer = f"*From archived chat: [{label}]({url})*"
    stripped = body.rstrip()
    return f"{stripped}\n\n{footer}" if stripped else footer


def _shortened_title(text: str) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= TITLE_MAX_CHARACTERS:
        return collapsed
    return collapsed[: TITLE_MAX_CHARACTERS - 1].rstrip() + "…"


def _first_attachment_title(attachments_json: str | None) -> str | None:
    import json

    if not attachments_json:
        return None
    try:
        refs = json.loads(attachments_json)
    except json.JSONDecodeError:
        return ATTACHMENT_TITLE
    if not refs:
        return None
    first = refs[0] if isinstance(refs[0], dict) else {}
    return str(first.get("filename") or "").strip() or ATTACHMENT_TITLE


def resolve_web_chat_session_title(
    sessions: SessionRepository,
    session: SessionRecord,
    *,
    proactive_base_session_key: str = "",
) -> str | None:
    """Compute a Web Chat session's display title using the same rule as the thread list."""

    alias = str(session.session_alias or "").strip()
    if alias:
        return alias
    if proactive_base_session_key:
        kind = thread_kind(
            session.session_key,
            proactive_session_key=proactive_base_session_key,
        )
        fixed = DELIVERY_THREAD_NAMES.get(kind)
        if fixed:
            return fixed
    first_reader = getattr(sessions, "get_session_first_ordinary_user_message", None)
    if not callable(first_reader):
        return None
    first_text, first_attachments_json = first_reader(session.session_key)
    text = str(first_text or "").strip()
    if text:
        return _shortened_title(text)
    attachment_name = _first_attachment_title(first_attachments_json)
    return _shortened_title(attachment_name) if attachment_name else None


def _reactivate_session(sessions: SessionRepository, session: SessionRecord) -> SessionRecord:
    if session.status == "active":
        return session
    set_status = getattr(sessions, "set_session_status", None)
    if callable(set_status):
        set_status(session.session_key, "active")
    return sessions.get_session(session.session_key) or session


def _resolve_or_create_web_updates_session(
    sessions: SessionRepository,
    *,
    archived: SessionRecord,
    owner: str,
    base_key: str,
    web_key: str,
    ids: GatewayIdGenerator | None,
    log: logging.Logger,
) -> SessionRecord | None:
    target_key = base_key
    candidate = sessions.get_session(base_key)
    if candidate is not None and not is_web_chat_session(candidate):
        target_key = web_key
        candidate = sessions.get_session(web_key)

    if candidate is not None:
        if candidate.owner_canonical_user_id and candidate.owner_canonical_user_id != owner:
            log.warning(
                "Refused archived Web Chat redirect because the Updates session belongs to another person. "
                "event=gateway_archived_web_chat_redirect_owner_mismatch "
                "archived_session_key=%s target_session_key=%s person_id=%s target_owner=%s",
                archived.session_key,
                candidate.session_key,
                owner,
                candidate.owner_canonical_user_id,
            )
            return None
        return _reactivate_session(sessions, candidate)

    create_session = getattr(sessions, "create_session", None)
    if not callable(create_session):
        return None
    conversation_id = (
        ids.new_conversation_id() if ids is not None else new_id("conversation_id")
    )
    return create_session(
        session_key=target_key,
        conversation_id=conversation_id,
        manager_agent_id=archived.manager_agent_id,
        channel_name=WEB_CHAT_CHANNEL_NAME,
        user_id=archived.user_id or owner,
        chat_id=WEB_CHAT_CHAT_ID,
        thread_id=None,
        status="active",
        owner_canonical_user_id=owner,
    )


def resolve_archived_web_chat_updates_session(
    sessions: SessionRepository,
    archived: SessionRecord,
    *,
    proactive_base_session_key: str,
    default_owner_canonical_user_id: str | None = None,
    ids: GatewayIdGenerator | None = None,
    logger: logging.Logger | None = None,
) -> ArchivedWebChatRedirect | None:
    """Resolve or activate the owner's Web Chat Updates session for an archived Web Chat thread.

    - If the archived session *is* the owner's own Updates session, reactivate it without
      adding a self-referential archived-chat link.
    - If the owner's base proactive session is bound to another channel (such as Telegram),
      keep that channel session untouched and use ``<base>:web-chat`` (still recognized as
      Updates by ``is_proactive_session_key``).
    - Never crosses owners: if a candidate session belongs to another person, fail closed.
    """

    log = logger or _LOGGER
    if not is_archived_web_chat_session(archived):
        return None
    owner = str(archived.owner_canonical_user_id or "").strip()
    base_proactive = str(proactive_base_session_key or "").strip()
    if not owner or not base_proactive:
        return None
    default_owner = str(default_owner_canonical_user_id or "").strip() or owner
    base_key = proactive_session_key(base_proactive, owner=owner, default_owner=default_owner)
    web_key = f"{base_key}:{WEB_CHAT_CHAT_ID}"

    if archived.session_key in {base_key, web_key}:
        refreshed = _reactivate_session(sessions, archived)
        log.info(
            "Reactivated archived Web Chat Updates session for an incoming delivery. "
            "event=gateway_archived_updates_session_reactivated session_key=%s person_id=%s",
            refreshed.session_key,
            owner,
        )
        return ArchivedWebChatRedirect(
            target_session=refreshed,
            origin_session_key=None,
            origin_title=None,
        )

    target_session = _resolve_or_create_web_updates_session(
        sessions,
        archived=archived,
        owner=owner,
        base_key=base_key,
        web_key=web_key,
        ids=ids,
        log=log,
    )
    if target_session is None:
        return None

    origin_title = resolve_web_chat_session_title(
        sessions,
        archived,
        proactive_base_session_key=base_proactive,
    )
    log.info(
        "Redirected delivery for an archived Web Chat thread to the owner's Updates thread. "
        "event=gateway_archived_web_chat_redirected_to_updates "
        "old_session_key=%s new_session_key=%s person_id=%s",
        archived.session_key,
        target_session.session_key,
        owner,
    )
    return ArchivedWebChatRedirect(
        target_session=target_session,
        origin_session_key=archived.session_key,
        origin_title=origin_title,
    )


__all__ = [
    "ARCHIVED_CHAT_FALLBACK_LABEL",
    "ARCHIVED_CHAT_LABEL_MAX_CHARS",
    "ARCHIVED_CHAT_LINK_PARAM",
    "ARCHIVED_CHAT_LINK_PATH",
    "ArchivedWebChatRedirect",
    "WEB_CHAT_CHANNEL_NAME",
    "WEB_CHAT_CHAT_ID",
    "append_archived_chat_footer",
    "archived_web_chat_url",
    "is_archived_web_chat_session",
    "is_web_chat_session",
    "resolve_archived_web_chat_updates_session",
    "resolve_web_chat_session_title",
    "sanitize_archived_chat_label",
]
