"""Scoped bearer session store and authorization helpers for /api/workspace/*.

Workspace bearer sessions are strictly isolated from browser Web Chat sessions
(``WebsiteAccessHandlers._web_chat_sessions``):

- Tokens are stored keyed only by SHA-256 digest so raw bearer secrets never sit
  in dictionary keys, tracebacks, or logs.
- Each user is capped independently (``MAX_SESSIONS_PER_USER``); hitting a
  user's cap evicts only that user's oldest session, and hitting the global cap
  (``MAX_WORKSPACE_SESSIONS``) refuses new issuance with 503 instead of evicting
  other users.
- Every workspace session requires a non-empty ``source_token_id`` tying it to
  the issuing UA Web Chat token (fail-closed). Underlying token standing is
  checked off the asyncio event loop by ``check_request_standing`` (invoked from
  the ``check_signed_in_person`` middleware) on ``GET /api/workspace/session``
  and at a bounded interval on regular calls; ``require_workspace_session``
  consumes that middleware answer without touching the database on the loop.
- Calling ``require_workspace_session`` without a prior middleware check (for
  example on subsequent ticks of a long-lived SSE stream) performs synchronous
  database I/O and MUST run in a worker thread (``asyncio.to_thread``).
- Route contexts always use ``chat_id=WEB_CHAT_CHAT_ID`` ('web-chat') over an
  existing owner-verified Web Chat thread and never fabricate synthetic session
  keys.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
import hashlib
import logging
import secrets
import threading
import time
from typing import Any

from aiohttp import web

from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.website_application import (
    WEB_CHAT_CHAT_ID,
    WEB_CHAT_THREAD_LIST_LIMIT,
    WebsiteGatewayApplication,
)
from assistant_gateway.interactive_apps.website_support import (
    WebChatSession,
    _WEB_CHAT_SESSION_TTL_SECONDS,
)
from custom_messages.contracts.runtime_v1 import DELIVERY_CHANNEL_WEBSITE

LOGGER = logging.getLogger(__name__)

WORKSPACE_API_PREFIX = "/api/workspace/"
WORKSPACE_BEARER_PREFIX = "uaws_"
WORKSPACE_SESSION_TTL_SECONDS = _WEB_CHAT_SESSION_TTL_SECONDS
MAX_WORKSPACE_SESSIONS = 1024
MAX_SESSIONS_PER_USER = 16
DEFAULT_TOKEN_RECHECK_INTERVAL_SECONDS = 60.0
WORKSPACE_SESSION_PATH = "/api/workspace/session"
# Dedicated request key holding (token_digest, standing_ok) written only by
# workspace_standing_middleware after running check_request_standing off the loop.
WORKSPACE_STANDING_KEY = web.RequestKey("ua_workspace_checked_standing", tuple)


class WorkspaceSessionCapacityError(RuntimeError):
    """Raised when the global workspace session store has reached capacity."""


@dataclass(frozen=True)
class WorkspaceSession:
    """In-memory bearer session issued for an authenticated UA Web Chat user."""

    canonical_user_id: str
    display_name: str | None
    expires_at: float
    created_at: float
    source_token_id: str
    last_token_check_at: float = 0.0


def _token_digest(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def take_workspace_standing(request: web.Request, token_digest: str) -> bool | None:
    """Consume the workspace middleware's standing verdict for ``token_digest``, once."""

    checked = request.get(WORKSPACE_STANDING_KEY)
    if checked is None or len(checked) != 2 or checked[0] != token_digest:
        return None
    del request[WORKSPACE_STANDING_KEY]
    return bool(checked[1])


def workspace_standing_middleware(auth: WorkspaceAuthSupport) -> Any:
    """Middleware: run workspace user+token standing checks off-loop for /api/workspace/*."""

    @web.middleware
    async def middleware(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        if request.path.startswith(WORKSPACE_API_PREFIX):
            raw_token = auth.extract_bearer_token(request)
            if raw_token and auth.sessions.lookup(raw_token) is not None:
                digest = _token_digest(raw_token)
                ok = await asyncio.to_thread(auth.check_request_standing, request)
                request[WORKSPACE_STANDING_KEY] = (digest, ok)
        return await handler(request)

    return middleware


class WorkspaceSessionStore:
    """Thread-safe, bounded, SHA-256-keyed store for external workspace bearer tokens."""

    def __init__(
        self,
        *,
        ttl_seconds: int = WORKSPACE_SESSION_TTL_SECONDS,
        max_sessions: int = MAX_WORKSPACE_SESSIONS,
        max_sessions_per_user: int = MAX_SESSIONS_PER_USER,
        clock: Callable[[], float] = time.time,
        logger: logging.Logger | None = None,
    ) -> None:
        self._ttl_seconds = max(1, int(ttl_seconds))
        self._max_sessions = max(1, int(max_sessions))
        self._max_sessions_per_user = max(1, int(max_sessions_per_user))
        self._clock = clock
        self._logger = logger or LOGGER
        self._lock = threading.Lock()
        self._sessions: dict[str, WorkspaceSession] = {}

    def issue(
        self,
        *,
        canonical_user_id: str,
        display_name: str | None,
        source_token_id: str,
    ) -> tuple[str, WorkspaceSession]:
        """Issue a new bearer token, enforcing non-empty source_token_id and session caps."""

        normalized_user = str(canonical_user_id or "").strip()
        normalized_source_token = str(source_token_id or "").strip()
        if not normalized_user:
            raise ValueError("Workspace sessions require a canonical_user_id.")
        if not normalized_source_token:
            raise ValueError("Workspace sessions require a non-empty source_token_id.")
        now = float(self._clock())
        raw_token = f"{WORKSPACE_BEARER_PREFIX}{secrets.token_urlsafe(32)}"
        digest = _token_digest(raw_token)
        session = WorkspaceSession(
            canonical_user_id=normalized_user,
            display_name=display_name,
            expires_at=float(int(now) + self._ttl_seconds),
            created_at=now,
            source_token_id=normalized_source_token,
            last_token_check_at=now,
        )
        with self._lock:
            self._prune_locked(now)
            user_digests = [
                (item.created_at, key)
                for key, item in self._sessions.items()
                if item.canonical_user_id == normalized_user
            ]
            if len(user_digests) >= self._max_sessions_per_user:
                user_digests.sort()
                evict_count = len(user_digests) - self._max_sessions_per_user + 1
                for _, old_digest in user_digests[:evict_count]:
                    self._sessions.pop(old_digest, None)
            if len(self._sessions) >= self._max_sessions:
                self._logger.warning(
                    "Workspace session capacity reached; refusing new session without "
                    "evicting other users. event=workspace_api_session_capacity_exceeded "
                    "canonical_user_id=%s active_sessions=%d max_sessions=%d",
                    normalized_user,
                    len(self._sessions),
                    self._max_sessions,
                )
                raise WorkspaceSessionCapacityError(
                    "Workspace session capacity reached. Retry after closing an unused session."
                )
            self._sessions[digest] = session
        return raw_token, session

    def lookup(self, raw_token: str) -> WorkspaceSession | None:
        """Return the active WorkspaceSession for ``raw_token``, or None if missing/expired."""

        if not raw_token:
            return None
        digest = _token_digest(raw_token)
        now = float(self._clock())
        with self._lock:
            session = self._sessions.get(digest)
            if session is None:
                return None
            if session.expires_at <= now:
                self._sessions.pop(digest, None)
                return None
            return session

    def touch_token_check(
        self, raw_token: str, *, checked_at: float | None = None
    ) -> None:
        """Record when the underlying UA Web Chat token was last verified active."""

        if not raw_token:
            return
        digest = _token_digest(raw_token)
        now = float(self._clock() if checked_at is None else checked_at)
        with self._lock:
            session = self._sessions.get(digest)
            if session is not None:
                self._sessions[digest] = replace(session, last_token_check_at=now)

    def revoke(self, raw_token: str) -> WorkspaceSession | None:
        """Revoke one bearer session and return it if present."""

        if not raw_token:
            return None
        digest = _token_digest(raw_token)
        with self._lock:
            return self._sessions.pop(digest, None)

    def revoke_source_token(
        self, canonical_user_id: str, source_token_id: str
    ) -> int:
        """Revoke every workspace session issued from a revoked UA Web Chat token."""

        if not canonical_user_id or not source_token_id:
            return 0
        with self._lock:
            stale = [
                digest
                for digest, session in self._sessions.items()
                if session.canonical_user_id == canonical_user_id
                and session.source_token_id == source_token_id
            ]
            for digest in stale:
                self._sessions.pop(digest, None)
            return len(stale)

    def revoke_user(self, canonical_user_id: str) -> int:
        """Revoke every workspace session belonging to a disabled or removed user."""

        if not canonical_user_id:
            return 0
        with self._lock:
            stale = [
                digest
                for digest, session in self._sessions.items()
                if session.canonical_user_id == canonical_user_id
            ]
            for digest in stale:
                self._sessions.pop(digest, None)
            return len(stale)

    def prune(self) -> int:
        """Drop expired sessions and return how many were removed."""

        now = float(self._clock())
        with self._lock:
            return self._prune_locked(now)

    def count(self) -> int:
        """Return the number of currently stored sessions (for diagnostics/tests)."""

        with self._lock:
            return len(self._sessions)

    def _prune_locked(self, now: float) -> int:
        expired = [
            digest
            for digest, session in self._sessions.items()
            if session.expires_at <= now
        ]
        for digest in expired:
            self._sessions.pop(digest, None)
        return len(expired)


class WorkspaceAuthSupport:
    """Authenticate and scope /api/workspace/* requests over isolated bearer sessions."""

    def __init__(
        self,
        *,
        application: WebsiteGatewayApplication,
        sessions: WorkspaceSessionStore | None = None,
        token_recheck_interval_seconds: float = DEFAULT_TOKEN_RECHECK_INTERVAL_SECONDS,
        on_session_revoked: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.time,
        logger: logging.Logger | None = None,
    ) -> None:
        self.application = application
        self.sessions = sessions or WorkspaceSessionStore(clock=clock, logger=logger)
        self._token_recheck_interval_seconds = max(
            0.0, float(token_recheck_interval_seconds)
        )
        self._on_session_revoked = on_session_revoked
        self._clock = clock
        self._logger = logger or LOGGER
        self.channel_name = DELIVERY_CHANNEL_WEBSITE

    @staticmethod
    def extract_bearer_token(request: web.Request) -> str:
        """Extract only an Authorization: Bearer token; ignore cookies and browser headers."""

        auth_header = str(request.headers.get("Authorization") or "").strip()
        if not auth_header.lower().startswith("bearer "):
            return ""
        return auth_header[7:].strip()

    def session_person(self, request: web.Request) -> str | None:
        """In-memory person lookup for check_signed_in_person middleware (no DB I/O)."""

        token = self.extract_bearer_token(request)
        if not token:
            return None
        session = self.sessions.lookup(token)
        if session is None:
            return None
        return session.canonical_user_id

    def check_request_standing(
        self,
        request: web.Request,
        *,
        force_token_recheck: bool = False,
    ) -> bool:
        """Run the combined user + token standing DB check (designed to run off the event loop).

        Invoked inside a worker thread by the ``check_signed_in_person`` middleware
        before every ``/api/workspace/*`` handler so async handlers perform zero
        database I/O on the asyncio loop.
        """

        raw_token = self.extract_bearer_token(request)
        session = self.sessions.lookup(raw_token)
        if session is None:
            return False
        return self._verify_standing_sync(
            raw_token=raw_token,
            session=session,
            force_token_recheck=(
                force_token_recheck or request.path == WORKSPACE_SESSION_PATH
            ),
        )

    def require_workspace_session(
        self,
        request: web.Request,
        *,
        allow_enrollment_pending: bool = False,
        force_token_recheck: bool = False,
    ) -> WebChatSession:
        """Validate bearer session using the middleware's off-loop check when available.

        NOTE: When no middleware verdict is present on ``request`` (for example on
        later ticks of an SSE stream after the initial verdict was consumed) or when
        ``force_token_recheck=True``, this method performs synchronous database I/O
        and MUST be called from a worker thread (``asyncio.to_thread``).
        """

        _ = allow_enrollment_pending
        raw_token = self.extract_bearer_token(request)
        session = self.sessions.lookup(raw_token)
        if session is None:
            raise web.HTTPUnauthorized(
                text="Workspace bearer session is missing, invalid, or expired."
            )
        if not str(session.source_token_id or "").strip():
            self.sessions.revoke(raw_token)
            raise web.HTTPUnauthorized(
                text="Workspace bearer session has no issuing token binding."
            )
        checked_active = take_workspace_standing(request, _token_digest(raw_token))
        if checked_active is False:
            # Middleware already ran standing checks (or a test injected False);
            # ensure any remaining user sessions are cleared without extra DB I/O.
            self._invalidate_user(session.canonical_user_id)
            raise web.HTTPUnauthorized(
                text="Workspace user or issuing Web Chat token is no longer active."
            )
        if checked_active is None or force_token_recheck:
            ok = self._verify_standing_sync(
                raw_token=raw_token,
                session=session,
                force_token_recheck=force_token_recheck,
            )
            if not ok:
                raise web.HTTPUnauthorized(
                    text="Workspace user or issuing Web Chat token is no longer active."
                )
        return WebChatSession(
            expires_at=session.expires_at,
            auth_kind="user",
            permission_csrf_token="",
            canonical_user_id=session.canonical_user_id,
            display_name=session.display_name,
            credential_kind="user_token",
            enrollment_required=False,
            enrollment_label="",
        )

    def _verify_standing_sync(
        self,
        *,
        raw_token: str,
        session: WorkspaceSession,
        force_token_recheck: bool,
    ) -> bool:
        if not str(session.source_token_id or "").strip():
            self.sessions.revoke(raw_token)
            return False
        now = float(self._clock())
        needs_token_check = force_token_recheck or (
            (now - session.last_token_check_at) >= self._token_recheck_interval_seconds
        )
        if needs_token_check:
            if not self.application.identity.is_workspace_token_active(
                session.canonical_user_id,
                session.source_token_id,
            ):
                self._invalidate_source_token(
                    session.canonical_user_id, session.source_token_id
                )
                return False
            self.sessions.touch_token_check(raw_token, checked_at=now)
            return True
        if not self.application.identity.is_web_chat_user_active(
            session.canonical_user_id
        ):
            self._invalidate_user(session.canonical_user_id)
            return False
        return True

    def resolve_roles(self, canonical_user_id: str) -> tuple[str, ...]:
        """Look up the user's current active team roles on every call (never cached)."""

        person = self.application.access_inbox.person(canonical_user_id)
        if person is None:
            return ()
        return tuple(str(role) for role in person.roles)

    def resolve_owned_web_chat_session_key(
        self, owner: str, session_key: str
    ) -> str | None:
        """Resolve ``session_key`` (or thread alias) to its canonical Web Chat session_key if owned by ``owner``."""

        normalized = str(session_key or "").strip()
        if not normalized or not self.application.sessions.can_access_web_chat_session(
            session_key=normalized,
            owner_canonical_user_id=owner,
            allow_missing=False,
        ):
            return None
        details = self.application.sessions.get_session_details(normalized)
        if details is None:
            return None
        if (
            details.channel_name != self.channel_name
            or details.chat_id != WEB_CHAT_CHAT_ID
        ):
            return None
        canonical_key = str(getattr(details, "session_key", "") or "").strip()
        return canonical_key or normalized

    def _is_owned_web_chat_session(self, owner: str, session_key: str) -> bool:
        """Verify ``session_key`` is an existing Web Chat session (website/web-chat) owned by ``owner`` (F2)."""

        return self.resolve_owned_web_chat_session_key(owner, session_key) is not None

    def default_session_key(self, owner: str) -> str | None:
        """Return the owner's most recent existing Web Chat thread without creating one.

        Checks active Web Chat threads first; if none exist, falls back to the
        owner's newest ordinary archived Web Chat thread so archiving the last
        open thread never makes Objectives or Tasks appear removed. Returns None
        only when the owner has neither.
        """

        threads = self.application.sessions.list_web_chat_threads(
            owner_canonical_user_id=owner,
            limit=WEB_CHAT_THREAD_LIST_LIMIT,
            include_last_message=False,
        )
        for thread in threads:
            candidate = str(getattr(thread, "session_key", "") or "").strip()
            if candidate and self._is_owned_web_chat_session(owner, candidate):
                return candidate
        list_archived = getattr(
            self.application.sessions, "list_archived_web_chat_threads", None
        )
        if callable(list_archived):
            archived, _ = list_archived(
                owner_canonical_user_id=owner,
                limit=1,
                include_last_message=False,
            )
            for thread in archived:
                candidate = str(getattr(thread, "session_key", "") or "").strip()
                if candidate and self._is_owned_web_chat_session(owner, candidate):
                    return candidate
        return None

    def permission_api_context(
        self,
        request: web.Request,
        web_session: WebChatSession,
        *,
        session_key: str,
    ) -> GatewayRouteContextV1:
        """Build an owner-checked route context over an existing Web Chat thread."""

        _ = request
        owner = str(web_session.canonical_user_id or "").strip()
        if not owner:
            raise web.HTTPForbidden(
                text="Sign in with a registered user account to use this endpoint."
            )
        normalized_key = str(session_key or "").strip()
        canonical_key = self.resolve_owned_web_chat_session_key(owner, normalized_key)
        if canonical_key is None:
            raise web.HTTPNotFound(text="Thread not found.")
        return GatewayRouteContextV1(
            session_key=canonical_key,
            channel_name=self.channel_name,
            user_id=owner,
            chat_id=WEB_CHAT_CHAT_ID,
            canonical_user_id=owner,
        )

    def _invalidate_source_token(
        self, canonical_user_id: str, source_token_id: str
    ) -> None:
        revoked = self.sessions.revoke_source_token(canonical_user_id, source_token_id)
        self._logger.info(
            "Revoked workspace sessions after issuing token became inactive. "
            "event=workspace_api_source_token_revoked canonical_user_id=%s revoked_count=%d",
            canonical_user_id,
            revoked,
        )
        if self._on_session_revoked is not None:
            self._on_session_revoked(canonical_user_id)

    def _invalidate_user(self, canonical_user_id: str) -> None:
        revoked = self.sessions.revoke_user(canonical_user_id)
        self._logger.info(
            "Revoked workspace sessions after user became inactive. "
            "event=workspace_api_user_revoked canonical_user_id=%s revoked_count=%d",
            canonical_user_id,
            revoked,
        )
        if self._on_session_revoked is not None:
            self._on_session_revoked(canonical_user_id)


__all__ = [
    "DEFAULT_TOKEN_RECHECK_INTERVAL_SECONDS",
    "MAX_SESSIONS_PER_USER",
    "MAX_WORKSPACE_SESSIONS",
    "WORKSPACE_API_PREFIX",
    "WORKSPACE_BEARER_PREFIX",
    "WORKSPACE_SESSION_PATH",
    "WORKSPACE_SESSION_TTL_SECONDS",
    "WORKSPACE_STANDING_KEY",
    "WorkspaceAuthSupport",
    "WorkspaceSession",
    "WorkspaceSessionCapacityError",
    "WorkspaceSessionStore",
    "take_workspace_standing",
    "workspace_standing_middleware",
]
