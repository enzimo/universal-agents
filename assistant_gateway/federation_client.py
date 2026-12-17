"""Typed Protocol 1.2 client for federation, team-link, and external-peer operations.

Used by Gateway Inbox HTTP handlers, ``assistant_cli``, and TeamLead's read-only
``recommend_federation_link`` tool.
"""

from __future__ import annotations

import secrets
from typing import Any, Mapping, Optional, Sequence

from custom_messages.wire.frame import wire_dump
from custom_messages.wire.kinds import INSTALLATION_SCOPE
from custom_messages.wire.models import WireModel
from custom_transport.protocol1.joining import AUTHORITY_SERVICE_ID
from custom_transport.protocol1.live import LiveHost


class FederationAuthorityClient:
    """Protocol 1.2 client for ``federation.*``, ``federation_invites.*``, ``team_links.*``, and ``external_peers.*``."""

    def __init__(self, live: LiveHost, *, timeout_seconds: float = 10.0) -> None:
        self._live = live
        self._timeout = float(timeout_seconds)

    async def _call(self, kind: str, body: Mapping[str, Any]) -> dict[str, Any]:
        identity = self._live.identity
        audience = {
            "installation": identity.installation,
            "team": INSTALLATION_SCOPE,
            "target": "installation_service",
            "id": AUTHORITY_SERVICE_ID,
        }
        verified = await self._live.request(
            kind,
            team=INSTALLATION_SCOPE,
            audience=audience,
            body=dict(body),
            timeout=self._timeout,
        )
        return wire_dump(verified.require_body(WireModel))

    # -- Federation pairings ---------------------------------------------------------------------

    async def list_pairings(
        self,
        *,
        states: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if states:
            body["states"] = list(states)
        if limit is not None:
            body["limit"] = int(limit)
        return await self._call("federation.list", body)

    async def propose_pairing(
        self,
        *,
        peer: str,
        peer_endpoint: str,
        authority_keys: Sequence[Mapping[str, Any]],
        scope: Mapping[str, Any],
        contract_sha256: Optional[str] = None,
        invite: Optional[Mapping[str, Any]] = None,
        actor_person_id: Optional[str] = None,
        note: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "peer": peer,
            "peer_endpoint": peer_endpoint,
            "authority_keys": [dict(k) for k in authority_keys],
            "scope": dict(scope),
        }
        if contract_sha256:
            body["contract_sha256"] = contract_sha256
        if invite is not None:
            body["invite"] = dict(invite)
        if actor_person_id:
            body["actor_person_id"] = actor_person_id
        if note:
            body["note"] = note
        return await self._call("federation.propose", body)

    async def decide_pairing(
        self,
        *,
        pairing_id: str,
        decision: str,
        actor_person_id: str,
        approved_scope: Optional[Mapping[str, Any]] = None,
        note: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "pairing_id": pairing_id,
            "decision": decision,
            "actor_person_id": actor_person_id,
        }
        if approved_scope is not None:
            body["approved_scope"] = dict(approved_scope)
        if note:
            body["note"] = note
        return await self._call("federation.decide", body)

    async def recommend_pairing(
        self,
        *,
        pairing_id: str,
        suggested_decision: str,
        summary: str,
        notes: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "pairing_id": pairing_id,
            "suggested_decision": suggested_decision,
            "summary": summary,
        }
        if notes:
            body["notes"] = notes
        return await self._call("federation.recommend", body)

    async def revoke_peer(
        self,
        *,
        peer: str,
        actor_person_id: str,
        reason: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "peer": peer,
            "actor_person_id": actor_person_id,
        }
        if reason:
            body["reason"] = reason
        return await self._call("federation.revoke", body)

    # -- Federation invites ----------------------------------------------------------------------

    async def create_invite(
        self,
        *,
        actor_person_id: str,
        scope: Mapping[str, Any],
        ttl_seconds: int = 3600,
        pinned_public_key_sha256: Optional[str] = None,
        note: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "actor_person_id": actor_person_id,
            "scope": dict(scope),
            "ttl_seconds": int(ttl_seconds),
        }
        if pinned_public_key_sha256:
            body["pinned_public_key_sha256"] = pinned_public_key_sha256
        if note:
            body["note"] = note
        return await self._call("federation_invites.create", body)

    async def list_invites(
        self,
        *,
        states: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if states:
            body["states"] = list(states)
        if limit is not None:
            body["limit"] = int(limit)
        return await self._call("federation_invites.list", body)

    async def revoke_invite(
        self,
        *,
        invite_id: str,
        actor_person_id: str,
        note: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "invite_id": invite_id,
            "actor_person_id": actor_person_id,
        }
        if note:
            body["note"] = note
        return await self._call("federation_invites.revoke", body)

    # -- Team links ------------------------------------------------------------------------------

    async def set_team_link(
        self,
        *,
        from_team: str,
        to_team: str,
        kinds: Sequence[str],
        ttl_seconds: int,
        actor_person_id: str,
        quotas: Optional[Mapping[str, Any]] = None,
        note: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "from_team": from_team,
            "to_team": to_team,
            "kinds": list(kinds),
            "ttl_seconds": int(ttl_seconds),
            "actor_person_id": actor_person_id,
        }
        if quotas is not None:
            body["quotas"] = dict(quotas)
        if note:
            body["note"] = note
        return await self._call("team_links.set", body)

    async def list_team_links(
        self,
        *,
        states: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if states:
            body["states"] = list(states)
        if limit is not None:
            body["limit"] = int(limit)
        return await self._call("team_links.list", body)

    async def revoke_team_link(
        self,
        *,
        from_team: str,
        to_team: str,
        actor_person_id: str,
        note: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "from_team": from_team,
            "to_team": to_team,
            "actor_person_id": actor_person_id,
        }
        if note:
            body["note"] = note
        return await self._call("team_links.revoke", body)

    # -- External peers (A2A / ACP) --------------------------------------------------------------

    async def list_external_peers(
        self,
        *,
        states: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if states:
            body["states"] = list(states)
        if limit is not None:
            body["limit"] = int(limit)
        return await self._call("external_peers.list", body)

    async def propose_external_peer(
        self,
        *,
        adapter_id: str,
        protocol: str,
        display_name: str,
        agent_card_url: str,
        agent_card_sha256: str,
        direction: str,
        teams: Sequence[str],
        standing_tools: Optional[Sequence[str]] = None,
        actor_person_id: Optional[str] = None,
        note: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "adapter_id": adapter_id,
            "protocol": protocol,
            "display_name": display_name,
            "agent_card_url": agent_card_url,
            "agent_card_sha256": agent_card_sha256,
            "direction": direction,
            "teams": list(teams),
        }
        if standing_tools is not None:
            body["standing_tools"] = list(standing_tools)
        if actor_person_id:
            body["actor_person_id"] = actor_person_id
        if note:
            body["note"] = note
        return await self._call("external_peers.propose", body)

    async def decide_external_peer(
        self,
        *,
        peer_id: str,
        decision: str,
        actor_person_id: str,
        teams: Optional[Sequence[str]] = None,
        standing_tools: Optional[Sequence[str]] = None,
        note: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "peer_id": peer_id,
            "decision": decision,
            "actor_person_id": actor_person_id,
        }
        if teams is not None:
            body["teams"] = list(teams)
        if standing_tools is not None:
            body["standing_tools"] = list(standing_tools)
        if note:
            body["note"] = note
        return await self._call("external_peers.decide", body)

    async def recommend_external_peer(
        self,
        *,
        peer_id: str,
        suggested_decision: str,
        summary: str,
        notes: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "peer_id": peer_id,
            "suggested_decision": suggested_decision,
            "summary": summary,
        }
        if notes:
            body["notes"] = notes
        return await self._call("external_peers.recommend", body)

    async def revoke_external_peer(
        self,
        *,
        peer_id: str,
        actor_person_id: str,
        note: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": request_id or f"req_{secrets.token_hex(8)}",
            "peer_id": peer_id,
            "actor_person_id": actor_person_id,
        }
        if note:
            body["note"] = note
        return await self._call("external_peers.revoke", body)


__all__ = ["FederationAuthorityClient"]
