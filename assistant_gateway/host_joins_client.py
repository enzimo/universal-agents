"""Signed Protocol 1.1 client for installation-authority host join, invite, and retirement RPCs.

Sends requests over ``_install.{sender}.svc`` to ``installation_service:authority`` using
the caller's ``LiveHost`` (gateway for admin operations, lead_host for read-only
``host_joins.recommend``).
"""

from __future__ import annotations

import secrets
from typing import Any, Mapping, Optional, Sequence

from custom_messages.wire.frame import wire_dump
from custom_messages.wire.kinds import INSTALLATION_SCOPE
from custom_messages.wire.models import WireModel
from custom_transport.protocol1.joining import AUTHORITY_SERVICE_ID
from custom_transport.protocol1.live import LiveHost


def _request_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


class HostJoinsAuthorityClient:
    """Calls the installation authority's Protocol 1.1 host-join management operations."""

    def __init__(self, live: LiveHost, *, timeout: float = 15.0) -> None:
        self._live = live
        self._timeout = float(timeout)

    def _audience(self) -> dict[str, str]:
        return {
            "installation": self._live.identity.installation,
            "team": INSTALLATION_SCOPE,
            "target": "installation_service",
            "id": AUTHORITY_SERVICE_ID,
        }

    async def _call(self, kind: str, body: Mapping[str, Any]) -> dict[str, Any]:
        reply = await self._live.request(
            kind,
            team=INSTALLATION_SCOPE,
            audience=self._audience(),
            body=dict(body),
            timeout=self._timeout,
        )
        return wire_dump(reply.require_body(WireModel))

    async def list_joins(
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
        return await self._call("host_joins.list", body)

    async def decide_join(
        self,
        *,
        join_id: str,
        decision: str,
        actor_person_id: str,
        approved_scope: Optional[Mapping[str, Any]] = None,
        note: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": _request_id("hj_dec"),
            "join_id": join_id,
            "decision": decision,
            "actor_person_id": actor_person_id,
        }
        if approved_scope is not None:
            body["approved_scope"] = dict(approved_scope)
        if note:
            body["note"] = str(note)
        return await self._call("host_joins.decide", body)

    async def recommend_join(
        self,
        *,
        join_id: str,
        suggested_decision: str,
        summary: str,
        notes: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": _request_id("hj_rec"),
            "join_id": join_id,
            "suggested_decision": suggested_decision,
            "summary": summary,
        }
        if notes:
            body["notes"] = str(notes)
        return await self._call("host_joins.recommend", body)

    async def create_invite(
        self,
        *,
        scope: Mapping[str, Any],
        ttl_seconds: int,
        actor_person_id: str,
        pinned_public_key_sha256: Optional[str] = None,
        note: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": _request_id("hi_new"),
            "scope": dict(scope),
            "ttl_seconds": int(ttl_seconds),
            "actor_person_id": actor_person_id,
        }
        if pinned_public_key_sha256:
            body["pinned_public_key_sha256"] = pinned_public_key_sha256
        if note:
            body["note"] = str(note)
        return await self._call("host_invites.create", body)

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
        return await self._call("host_invites.list", body)

    async def revoke_invite(
        self,
        *,
        invite_id: str,
        actor_person_id: str,
        note: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": _request_id("hi_rev"),
            "invite_id": invite_id,
            "actor_person_id": actor_person_id,
        }
        if note:
            body["note"] = str(note)
        return await self._call("host_invites.revoke", body)

    async def retire_host(
        self,
        *,
        runtime: str,
        actor_person_id: str,
        reason: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": _request_id("h_ret"),
            "runtime": runtime,
            "actor_person_id": actor_person_id,
        }
        if reason:
            body["reason"] = str(reason)
        return await self._call("hosts.retire", body)


__all__ = ["HostJoinsAuthorityClient"]
