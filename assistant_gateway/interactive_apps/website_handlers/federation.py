"""Administrator-only Gateway Inbox HTTP handlers for federation, team links, and external peers."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

from aiohttp import web

from ua_kernel.person_roles import is_administrator
from assistant_gateway.federation_client import FederationAuthorityClient
from assistant_gateway.interactive_apps.website_handlers.access_inbox import SignedInAccessHandlers
from ua_kernel.protocol_features import FEDERATION_INACTIVE_MESSAGE, federation_active

LOGGER = logging.getLogger(__name__)
ADMIN_ONLY_TEXT = "Administrator role is required to manage federation, team links, and external peers."
UNAVAILABLE_TEXT = "The installation authority connection is unavailable on this gateway."


def _parse_positive_int(raw: Any, *, field_name: str, default: int | None = None) -> int:
    if raw is None:
        if default is not None:
            return default
        raise web.HTTPBadRequest(text=f"{field_name} must be a positive integer.")
    if isinstance(raw, bool):
        raise web.HTTPBadRequest(text=f"{field_name} must be a positive integer.")
    if isinstance(raw, int):
        value = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text.isascii() or not text.isdigit():
            raise web.HTTPBadRequest(text=f"{field_name} must be a positive integer.")
        value = int(text)
    else:
        raise web.HTTPBadRequest(text=f"{field_name} must be a positive integer.")
    if value < 1:
        raise web.HTTPBadRequest(text=f"{field_name} must be a positive integer.")
    return value


def _parse_string_list(raw: Any, *, field_name: str, default_empty: bool = False) -> list[str]:
    if raw is None and default_empty:
        return []
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise web.HTTPBadRequest(text=f"{field_name} must be an array of strings.")
    return list(raw)


class WebsiteFederationHandlers(SignedInAccessHandlers):
    """Administrator-only routes forwarding signed Protocol 1.2 calls to the installation authority."""

    refusal_event = "web_federation_refused"

    def __init__(
        self,
        *,
        application: Any,
        operations: Any,
        authority_client_fn: Optional[Callable[[], Optional[FederationAuthorityClient]]] = None,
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

    def _client(self) -> FederationAuthorityClient:
        client = self._authority_client_fn() if self._authority_client_fn is not None else None
        if client is None:
            getter = getattr(self.application, "federation_authority_client", None)
            if callable(getter):
                client = getter()
        if client is None:
            raise web.HTTPServiceUnavailable(text=UNAVAILABLE_TEXT)
        return client

    @staticmethod
    def _json_response(result: dict[str, Any]) -> web.Response:
        outcome = str(result.get("outcome", "runtime_error"))
        status = 200 if outcome == "ok" else 400
        if outcome == "not_found":
            status = 404
        elif outcome == "not_allowed":
            status = 403
        elif outcome in {"already_decided", "already_used"}:
            status = 409
        elif outcome == "runtime_error":
            status = 502
        return web.json_response(
            result,
            status=status,
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        )

    async def list_pairings(self, request: web.Request) -> web.Response:
        await self._require_admin(request, write=False)
        raw_states = request.query.get("states", "").strip()
        states = [s.strip() for s in raw_states.split(",") if s.strip()] or None
        raw_limit = request.query.get("limit")
        limit = (
            _parse_positive_int(raw_limit, field_name="limit")
            if raw_limit is not None and raw_limit.strip() != ""
            else None
        )
        return self._json_response(await self._client().list_pairings(states=states, limit=limit))

    async def propose_pairing(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        if not federation_active():
            return self._json_response({"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE})
        payload = await self.operations._json_payload(request)
        return self._json_response(
            await self._client().propose_pairing(
                peer=str(payload.get("peer", "")).strip(),
                peer_endpoint=str(payload.get("peer_endpoint", "")).strip(),
                authority_keys=payload.get("authority_keys") or [],
                scope=payload.get("scope") or {},
                contract_sha256=payload.get("contract_sha256"),
                invite=payload.get("invite"),
                actor_person_id=person_id,
                note=payload.get("note"),
            )
        )

    async def decide_pairing(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        pairing_id = request.match_info["pairing_id"]
        payload = await self.operations._json_payload(request)
        decision = str(payload.get("decision", "")).strip()
        if decision not in {"approve", "deny"}:
            raise web.HTTPBadRequest(text="decision must be 'approve' or 'deny'.")
        if decision == "approve" and not federation_active():
            return self._json_response({"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE})
        return self._json_response(
            await self._client().decide_pairing(
                pairing_id=pairing_id,
                decision=decision,
                actor_person_id=person_id,
                approved_scope=payload.get("approved_scope"),
                note=payload.get("note"),
            )
        )

    async def revoke_peer(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        peer = request.match_info["peer"]
        payload = await self.operations._json_payload(request)
        return self._json_response(
            await self._client().revoke_peer(
                peer=peer,
                actor_person_id=person_id,
                reason=payload.get("reason"),
            )
        )

    async def list_invites(self, request: web.Request) -> web.Response:
        await self._require_admin(request, write=False)
        raw_states = request.query.get("states", "").strip()
        states = [s.strip() for s in raw_states.split(",") if s.strip()] or None
        return self._json_response(await self._client().list_invites(states=states))

    async def create_invite(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        if not federation_active():
            return self._json_response({"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE})
        payload = await self.operations._json_payload(request)
        ttl_seconds = _parse_positive_int(
            payload.get("ttl_seconds"), field_name="ttl_seconds", default=3600
        )
        return self._json_response(
            await self._client().create_invite(
                actor_person_id=person_id,
                scope=payload.get("scope") or {},
                ttl_seconds=ttl_seconds,
                pinned_public_key_sha256=payload.get("pinned_public_key_sha256"),
                note=payload.get("note"),
            )
        )

    async def revoke_invite(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        invite_id = request.match_info["invite_id"]
        payload = await self.operations._json_payload(request)
        return self._json_response(
            await self._client().revoke_invite(
                invite_id=invite_id,
                actor_person_id=person_id,
                note=payload.get("note"),
            )
        )

    async def list_team_links(self, request: web.Request) -> web.Response:
        await self._require_admin(request, write=False)
        return self._json_response(await self._client().list_team_links())

    async def set_team_link(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        payload = await self.operations._json_payload(request)
        kinds = _parse_string_list(payload.get("kinds"), field_name="kinds", default_empty=True)
        ttl_seconds = _parse_positive_int(
            payload.get("ttl_seconds"), field_name="ttl_seconds", default=86400
        )
        return self._json_response(
            await self._client().set_team_link(
                from_team=str(payload.get("from_team", "")).strip(),
                to_team=str(payload.get("to_team", "")).strip(),
                kinds=kinds,
                ttl_seconds=ttl_seconds,
                actor_person_id=person_id,
                quotas=payload.get("quotas"),
                note=payload.get("note"),
            )
        )

    async def revoke_team_link(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        payload = await self.operations._json_payload(request)
        return self._json_response(
            await self._client().revoke_team_link(
                from_team=str(payload.get("from_team", "")).strip(),
                to_team=str(payload.get("to_team", "")).strip(),
                actor_person_id=person_id,
                note=payload.get("note"),
            )
        )

    async def list_external_peers(self, request: web.Request) -> web.Response:
        await self._require_admin(request, write=False)
        raw_states = request.query.get("states", "").strip()
        states = [s.strip() for s in raw_states.split(",") if s.strip()] or None
        return self._json_response(await self._client().list_external_peers(states=states))

    async def propose_external_peer(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        if not federation_active():
            return self._json_response({"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE})
        payload = await self.operations._json_payload(request)
        teams = _parse_string_list(payload.get("teams"), field_name="teams", default_empty=True)
        return self._json_response(
            await self._client().propose_external_peer(
                adapter_id=str(payload.get("adapter_id", "")).strip(),
                protocol=str(payload.get("protocol", "a2a")).strip(),
                display_name=str(payload.get("display_name", "")).strip(),
                agent_card_url=str(payload.get("agent_card_url", "")).strip(),
                agent_card_sha256=str(payload.get("agent_card_sha256", "")).strip(),
                direction=str(payload.get("direction", "bidirectional")).strip(),
                teams=teams,
                standing_tools=payload.get("standing_tools"),
                actor_person_id=person_id,
                note=payload.get("note"),
            )
        )

    async def decide_external_peer(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        peer_id = request.match_info["peer_id"]
        payload = await self.operations._json_payload(request)
        decision = str(payload.get("decision", "")).strip()
        if decision not in {"approve", "deny"}:
            raise web.HTTPBadRequest(text="decision must be 'approve' or 'deny'.")
        if decision == "approve" and not federation_active():
            return self._json_response({"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE})
        return self._json_response(
            await self._client().decide_external_peer(
                peer_id=peer_id,
                decision=decision,
                actor_person_id=person_id,
                teams=payload.get("teams"),
                standing_tools=payload.get("standing_tools"),
                note=payload.get("note"),
            )
        )

    async def revoke_external_peer(self, request: web.Request) -> web.Response:
        person_id = await self._require_admin(request, write=True)
        peer_id = request.match_info["peer_id"]
        payload = await self.operations._json_payload(request)
        return self._json_response(
            await self._client().revoke_external_peer(
                peer_id=peer_id,
                actor_person_id=person_id,
                note=payload.get("note"),
            )
        )


__all__ = ["WebsiteFederationHandlers"]
