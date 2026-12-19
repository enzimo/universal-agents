"""Shared Knowledge Ask alias rules and redirect helper for locked saved Ask threads."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import logging
import re
import secrets

from assistant_gateway.application.ports import GatewayIdGenerator
from assistant_gateway.application.website_application import (
    KNOWLEDGE_ASK_THREAD_SEPARATOR,
    WEB_CHAT_SESSION_ALIAS_MAX_CHARS,
)
from id_generation import new_id
from ua_kernel.gateway_domain.repositories import SessionRepository
from ua_kernel.gateway_domain.sessions import (
    SessionAliasAlreadyExistsError,
    SessionRecord,
)
from ua_kernel.knowledge.vocabulary import KNOWLEDGE_ASK_THREAD_PREFIX

_LOGGER = logging.getLogger(__name__)
_KNOWLEDGE_ASK_NAME_WS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\s]+")
_KNOWLEDGE_ASK_HEX_CODE_RE = re.compile(r"^[0-9a-f]{6,8}$")
_KNOWLEDGE_ASK_CODE_CHARS = 6
_KNOWLEDGE_ASK_MAX_COLLISION_RETRIES = 10
_KNOWLEDGE_ASK_RANDOM_FALLBACK_RETRIES = 16
_KNOWLEDGE_ASK_RANDOM_CODE_BYTES = 4


def is_reserved_knowledge_ask_alias(alias: str) -> bool:
    """Return True when ``alias`` falls inside the reserved Knowledge Ask prefix."""

    lowered = str(alias or "").strip().lower()
    prefix_lower = KNOWLEDGE_ASK_THREAD_PREFIX.lower()
    return lowered == prefix_lower or lowered.startswith(
        f"{prefix_lower}{KNOWLEDGE_ASK_THREAD_SEPARATOR}"
    )


def knowledge_ask_thread_code(owner_canonical_user_id: str, *, attempt: int = 1) -> str:
    """Return a short stable disambiguation code derived from a person's canonical ID."""

    seed = owner_canonical_user_id if attempt <= 1 else f"{owner_canonical_user_id}:{attempt}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:_KNOWLEDGE_ASK_CODE_CHARS]


def clean_knowledge_ask_name(
    owner_canonical_user_id: str,
    display_name: str | None,
) -> str:
    """Normalize a person's display name for Knowledge Ask thread aliases."""

    clean_name = _KNOWLEDGE_ASK_NAME_WS_RE.sub(" ", str(display_name or "")).strip()
    if not clean_name:
        clean_name = (
            _KNOWLEDGE_ASK_NAME_WS_RE.sub(" ", str(owner_canonical_user_id or "")).strip()
            or "user"
        )
    return clean_name


def format_knowledge_ask_alias(clean_name: str, code: str | None = None) -> str:
    """Format one ``Ask · Knowledge · <name>[ · <code>]`` alias within the 80-char limit."""

    prefix_with_sep = f"{KNOWLEDGE_ASK_THREAD_PREFIX}{KNOWLEDGE_ASK_THREAD_SEPARATOR}"
    if code is None:
        max_base_name = WEB_CHAT_SESSION_ALIAS_MAX_CHARS - len(prefix_with_sep)
        base_name = clean_name[:max_base_name].rstrip() or "user"
        return f"{prefix_with_sep}{base_name}"
    suffix = f"{KNOWLEDGE_ASK_THREAD_SEPARATOR}{code}"
    max_coded_name = WEB_CHAT_SESSION_ALIAS_MAX_CHARS - len(prefix_with_sep) - len(suffix)
    coded_name = clean_name[:max_coded_name].rstrip() or "user"
    return f"{prefix_with_sep}{coded_name}{suffix}"


def knowledge_ask_alias_candidates(
    owner_canonical_user_id: str,
    display_name: str | None,
) -> tuple[str, ...]:
    """Build ordered deterministic candidate aliases for a new Knowledge Ask thread (<= 80 chars)."""

    clean_name = clean_knowledge_ask_name(owner_canonical_user_id, display_name)
    candidates: list[str] = [format_knowledge_ask_alias(clean_name)]

    for attempt in range(1, _KNOWLEDGE_ASK_MAX_COLLISION_RETRIES + 1):
        code = knowledge_ask_thread_code(owner_canonical_user_id, attempt=attempt)
        candidates.append(format_knowledge_ask_alias(clean_name, code))
    return tuple(dict.fromkeys(candidates))


def knowledge_ask_all_alias_candidates(
    owner_canonical_user_id: str,
    display_name: str | None,
) -> list[str]:
    """Deterministic candidates followed by random hex disambiguators, shared by all Ask allocators."""

    clean_name = clean_knowledge_ask_name(owner_canonical_user_id, display_name)
    candidates = list(knowledge_ask_alias_candidates(owner_canonical_user_id, display_name))
    for _ in range(_KNOWLEDGE_ASK_RANDOM_FALLBACK_RETRIES):
        candidates.append(
            format_knowledge_ask_alias(
                clean_name, secrets.token_hex(_KNOWLEDGE_ASK_RANDOM_CODE_BYTES)
            )
        )
    return candidates


def knowledge_ask_display_name_from_alias(alias: str | None) -> str | None:
    """Extract the human display name from an existing ``Ask · Knowledge · <name>[ · <code>]`` alias."""

    text = str(alias or "").strip()
    prefix_with_sep = f"{KNOWLEDGE_ASK_THREAD_PREFIX}{KNOWLEDGE_ASK_THREAD_SEPARATOR}"
    if not text.lower().startswith(prefix_with_sep.lower()):
        return None
    rest = text[len(prefix_with_sep) :].strip()
    if not rest:
        return None
    parts = [part.strip() for part in rest.split(KNOWLEDGE_ASK_THREAD_SEPARATOR) if part.strip()]
    if len(parts) >= 2 and _KNOWLEDGE_ASK_HEX_CODE_RE.fullmatch(parts[-1]):
        parts = parts[:-1]
    extracted = KNOWLEDGE_ASK_THREAD_SEPARATOR.join(parts).strip()
    return extracted or None


def resolve_unlocked_saved_ask_redirect(
    sessions: SessionRepository,
    locked: SessionRecord,
    *,
    ids: GatewayIdGenerator | None = None,
    resolve_display_name: Callable[[str], str | None] | None = None,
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
                resolve_display_name=resolve_display_name,
                logger=log,
            )

    return replacement


def _create_fresh_unlocked_ask_session(
    sessions: SessionRepository,
    locked: SessionRecord,
    *,
    owner: str,
    ids: GatewayIdGenerator | None,
    resolve_display_name: Callable[[str], str | None] | None,
    logger: logging.Logger,
) -> SessionRecord | None:
    user_id = locked.user_id or owner
    display_name = resolve_display_name(owner) if resolve_display_name is not None else None
    if not display_name:
        display_name = knowledge_ask_display_name_from_alias(locked.session_alias)
    get_by_alias = getattr(sessions, "get_session_by_alias", None)
    for alias in knowledge_ask_all_alias_candidates(owner, display_name):
        if callable(get_by_alias) and get_by_alias(alias) is not None:
            continue
        session_key = ids.new_session_key() if ids is not None else new_id("session")
        conversation_id = (
            ids.new_conversation_id() if ids is not None else new_id("conversation_id")
        )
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
