"""Shared redirect helper when a non-user message targets a locked saved Ask thread."""

from __future__ import annotations

import logging
import secrets
import uuid

from assistant_gateway.application.ports import GatewayIdGenerator
from ua_kernel.gateway_domain.repositories import SessionRepository
from ua_kernel.gateway_domain.sessions import (
    SessionAliasAlreadyExistsError,
    SessionRecord,
)
from ua_kernel.knowledge.vocabulary import KNOWLEDGE_ASK_THREAD_PREFIX

_LOGGER = logging.getLogger(__name__)
_FRESH_ALIAS_ATTEMPTS = 8


def resolve_unlocked_saved_ask_redirect(
    sessions: SessionRepository,
    locked: SessionRecord,
    *,
    ids: GatewayIdGenerator | None = None,
    logger: logging.Logger | None = None,
    create_if_missing: bool = True,
) -> SessionRecord | None:
    """Resolve an unlocked replacement session for a locked saved Ask thread.

    Order:
    1. Owner's active unlocked Knowledge Ask thread.
    2. Owner's active unlocked session on the same channel/chat/thread.
    3. Owner's archived unlocked Knowledge Ask thread.
    4. Allocate a fresh active unlocked Knowledge Ask thread for the owner so
       replies and deliveries that already exist are never dropped or written
       into a locked thread.
    """

    log = logger or _LOGGER
    owner = locked.owner_canonical_user_id
    replacement: SessionRecord | None = None

    if owner and locked.channel_name and locked.chat_id:
        find_ask = getattr(sessions, "find_web_chat_session_by_alias_prefix", None)
        if callable(find_ask):
            replacement = find_ask(
                owner_canonical_user_id=owner,
                channel_name=locked.channel_name,
                chat_id=locked.chat_id,
                alias_prefix=KNOWLEDGE_ASK_THREAD_PREFIX,
                include_archived=False,
                exclude_saved_ask=True,
            )

    if replacement is None and locked.channel_name and locked.user_id and locked.chat_id:
        get_active = getattr(sessions, "get_active_session_for_channel", None)
        if callable(get_active):
            active = get_active(
                channel_name=locked.channel_name,
                user_id=locked.user_id,
                chat_id=locked.chat_id,
                thread_id=locked.thread_id,
            )
            if (
                active is not None
                and getattr(active, "saved_knowledge_page", None) is None
                and (not owner or active.owner_canonical_user_id == owner)
            ):
                replacement = active

    if replacement is None and owner and locked.channel_name and locked.chat_id:
        find_ask = getattr(sessions, "find_web_chat_session_by_alias_prefix", None)
        if callable(find_ask):
            replacement = find_ask(
                owner_canonical_user_id=owner,
                channel_name=locked.channel_name,
                chat_id=locked.chat_id,
                alias_prefix=KNOWLEDGE_ASK_THREAD_PREFIX,
                include_archived=True,
                exclude_saved_ask=True,
            )

    if replacement is None and create_if_missing and owner and locked.channel_name and locked.chat_id:
        create_session = getattr(sessions, "create_session", None)
        if callable(create_session):
            replacement = _create_fresh_unlocked_ask_session(
                sessions,
                locked,
                owner=owner,
                ids=ids,
                logger=log,
            )

    return replacement


def _create_fresh_unlocked_ask_session(
    sessions: SessionRepository,
    locked: SessionRecord,
    *,
    owner: str,
    ids: GatewayIdGenerator | None,
    logger: logging.Logger,
) -> SessionRecord | None:
    user_id = locked.user_id or owner
    for _ in range(_FRESH_ALIAS_ATTEMPTS):
        suffix = secrets.token_hex(4)
        session_key = f"{locked.channel_name}:{owner}:{secrets.token_hex(8)}"
        conversation_id = (
            ids.new_conversation_id() if ids is not None else f"conv-{uuid.uuid4().hex}"
        )
        alias = f"{KNOWLEDGE_ASK_THREAD_PREFIX} · {owner} ({suffix})"
        try:
            created = sessions.create_session(
                session_key=session_key,
                conversation_id=conversation_id,
                manager_agent_id=locked.manager_agent_id,
                session_alias=alias,
                channel_name=locked.channel_name,
                user_id=user_id,
                chat_id=locked.chat_id,
                thread_id=locked.thread_id,
                status="active",
                owner_canonical_user_id=owner,
            )
            logger.info(
                "Allocated a fresh unlocked Ask thread for a redirected delivery/reply. "
                "event=gateway_locked_ask_redirect_session_created "
                "old_session_key=%s new_session_key=%s person_id=%s",
                locked.session_key,
                created.session_key,
                owner,
            )
            return created
        except SessionAliasAlreadyExistsError:
            continue
    return None
