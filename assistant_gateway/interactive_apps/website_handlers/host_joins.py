"""Administrator-only Gateway Inbox HTTP routes for remote host joins, invites, and retirement (Decision 125)."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable, Optional

from aiohttp import web

from ua_kernel.person_roles import is_administrator
from assistant_gateway.host_joins_client import HostJoinsAuthorityClient
from assistant_gateway.interactive_apps.website_handlers.access_inbox import SignedInAccessHandlers
from ua_kernel.protocol_features import REMOTE_HOSTS_INACTIVE_MESSAGE, remote_hosts_active

LOGGER = logging.getLogger(__name__)
ADMIN_ONLY_TEXT = "Only an administrator can review remote host joins, create invites, or retire hosts."
UNAVAILABLE_TEXT = "The installation authority connection is unavailable on this gateway."


def _parse_positive_ttl(raw: Any, *, default: int = 3600) -> int:
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        raise web.HTTPBadRequest(text="ttl_seconds must be a positive integer.")
    if isinstance(raw, int):
        value = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text.isascii() or not text.isdigit():
            raise web.HTTPBadRequest(text="ttl_seconds must be a positive integer.")
        value = int(text)
    else:
        raise web.HTTPBadRequest(text="ttl_seconds must be a positive integer.")
    if value < 1:
        raise web.HTTPBadRequest(text="ttl_seconds must be a positive integer.")
    return value


class WebsiteHostJoinsHandlers(SignedInAccessHandlers):
    """Administrator-only routes forwarding signed Protocol 1.1 calls to the installation authority."""

    refusal_event = "web_host_joins_refused"

    def __init__(
        self,
        *,
        application: Any,
        operations: Any,
        authority_client_fn: Optional[Callable[[], Optional[HostJoinsAuthorityClient]]] = None,
        is_admin_fn: Optional[Callable[[str], bool]] = None,
    ) -> None:
        super().__init__(application=application, operations=operations)
        self._authority_client_fn = authority_client_fn
        self._is_admin_fn = is_admin_fn

    def _is_administrator_sync(self, person_id: str) -> bool:
        if self._is_admin_fn is not None:
            return bool(self._is_admin_fn(person_id))
        roles: tuple[str, ...] = ()
        people_fn = getattr(self.application, "person_roles", None)
        if callable(people_fn):
            roles = tuple(people_fn(person_id) or ())
        else:
            access_inbox = getattr(self.application, "access_inbox", None)
            person_fn = getattr(access_inbox, "person", None)
            if callable(person_fn):
                person = person_fn(person_id)
                if person is not None and getattr(person, "active", True):
                    roles = tuple(person.roles)
        return is_administrator(roles)

    async def _require_admin(self, request: web.Request, *, write: bool) -> str:
        person_id = self._person(request, write=write)
        if not await asyncio.to_thread(self._is_administrator_sync, person_id):
            raise web.HTTPForbidden(text=ADMIN_ONLY_TEXT)
        return person_id

    async def _read_json_object(self, request: web.Request, *, allow_empty: bool = False) -> dict[str, Any]:
        if allow_empty:
            raw = await request.read()
            if not raw or not raw.strip():
                return {}
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise web.HTTPBadRequest(text="Request body must be JSON.") from exc
            if not isinstance(payload, dict):
                raise web.HTTPBadRequest(text="Request body must be a JSON object.")
            return payload
        json_payload = getattr(self.operations, "_json_payload", None)
        if callable(json_payload):
            return await json_payload(request)
        try:
            payload = await request.json()
        except Exception as exc:
            raise web.HTTPBadRequest(text="Request body must be JSON.") from exc
        if not isinstance(payload, dict):
            raise web.HTTPBadRequest(text="Request body must be a JSON object.")
        return payload

    def _client(self) -> HostJoinsAuthorityClient:
        client = self._authority_client_fn() if self._authority_client_fn is not None else None
        if client is None:
            getter = getattr(self.application, "host_joins_authority_client", None)
            if callable(getter):
                client = getter()
        if client is None:
            raise web.HTTPServiceUnavailable(text=UNAVAILABLE_TEXT)
        return client

    @staticmethod
    def _status_for_outcome(reply: dict[str, Any]) -> int:
        outcome = str(reply.get("outcome") or "")
        if outcome == "ok":
            return 200
        if outcome == "not_found":
            return 404
        if outcome == "not_allowed":
            return 403
        if outcome in {"already_decided", "already_used", "already_retired"}:
            return 409
        if outcome == "invalid_scope":
            return 400
        return 502

    async def list_joins(self, request: web.Request) -> web.Response:
        await self._require_admin(request, write=False)
        raw_states = str(request.query.get("states") or request.query.get("state") or request.query.get("status") or "").strip()
        states = [s.strip() for s in raw_states.split(",") if s.strip()] or None
        reply = await self._client().list_joins(states=states)
        return self.operations._permission_json_response(reply, status=self._status_for_outcome(reply))

    async def decide_join(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        join_id = str(request.match_info.get("join_id") or "").strip()
        if not join_id:
            raise web.HTTPBadRequest(text="join_id is required.")
        payload = await self._read_json_object(request)
        decision = str(payload.get("decision") or "").strip()
        if decision not in {"approve", "deny"}:
            raise web.HTTPBadRequest(text="decision must be 'approve' or 'deny'.")
        if decision == "approve" and not remote_hosts_active():
            return self.operations._permission_json_response(
                {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE},
                status=403,
            )
        approved_scope = payload.get("approved_scope")
        if approved_scope is not None and not isinstance(approved_scope, dict):
            raise web.HTTPBadRequest(text="approved_scope must be an object when provided.")
        note = str(payload.get("note") or "").strip() or None
        reply = await self._client().decide_join(
            join_id=join_id,
            decision=decision,
            actor_person_id=person_id,
            approved_scope=approved_scope,
            note=note,
        )
        return self.operations._permission_json_response(reply, status=self._status_for_outcome(reply))

    async def list_invites(self, request: web.Request) -> web.Response:
        await self._require_admin(request, write=False)
        raw_states = str(request.query.get("states") or request.query.get("state") or request.query.get("status") or "").strip()
        states = [s.strip() for s in raw_states.split(",") if s.strip()] or None
        reply = await self._client().list_invites(states=states)
        return self.operations._permission_json_response(reply, status=self._status_for_outcome(reply))

    async def create_invite(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        if not remote_hosts_active():
            return self.operations._permission_json_response(
                {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE},
                status=403,
            )
        payload = await self._read_json_object(request)
        if not isinstance(payload.get("scope"), dict):
            raise web.HTTPBadRequest(text="scope object is required.")
        ttl_seconds = _parse_positive_ttl(payload.get("ttl_seconds"), default=3600)
        pinned = str(payload.get("pinned_public_key_sha256") or "").strip() or None
        note = str(payload.get("note") or "").strip() or None
        reply = await self._client().create_invite(
            scope=payload["scope"],
            ttl_seconds=ttl_seconds,
            actor_person_id=person_id,
            pinned_public_key_sha256=pinned,
            note=note,
        )
        return self.operations._permission_json_response(reply, status=self._status_for_outcome(reply))

    async def revoke_invite(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        invite_id = str(request.match_info.get("invite_id") or "").strip()
        if not invite_id:
            raise web.HTTPBadRequest(text="invite_id is required.")
        reply = await self._client().revoke_invite(invite_id=invite_id, actor_person_id=person_id)
        return self.operations._permission_json_response(reply, status=self._status_for_outcome(reply))

    async def retire_host(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        runtime = str(request.match_info.get("runtime") or "").strip()
        if not runtime:
            raise web.HTTPBadRequest(text="runtime is required.")
        payload = await self._read_json_object(request, allow_empty=True)
        reason = str(payload.get("reason") or "decommissioned").strip()
        reply = await self._client().retire_host(
            runtime=runtime,
            reason=reason,
            actor_person_id=person_id,
        )
        return self.operations._permission_json_response(reply, status=self._status_for_outcome(reply))


__all__ = ["ADMIN_ONLY_TEXT", "UNAVAILABLE_TEXT", "WebsiteHostJoinsHandlers"]
