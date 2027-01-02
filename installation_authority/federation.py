"""Protocol 1.2 federation pairings, single-use invites, team links, and external peer store.

Persists state in ``trust/authority/federation.json`` (mode ``0600``) under an exclusive
advisory file lock so authority restarts preserve pending pairings, active agreements,
single-use invites, same-installation team links, and pinned external (A2A/ACP) peers.

Security invariants:
- ``derive_federation_code`` is symmetric across both installations: sorting
  ``((inst_a, key_a), (inst_b, key_b))`` plus the canonical request digest guarantees both
  gateways display the exact same 8-character Crockford Base32 code out of band.
- Only administrators (via Gateway Inbox or ``assistant_cli``) may approve, narrow, deny,
  create/revoke invites, or revoke agreements/links/external peers.
- TeamLead recommendations (``federation.recommend`` / ``external_peers.recommend``) are
  strictly read-only metadata and can never alter keys, endpoints, or scope.
- Single-use invite secrets are stored only as SHA-256 digests and verified in constant time.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.kinds import BETWEEN_INSTALLATIONS, KINDS
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.private_files import exclusive_file_lock, write_private_file
from installation_authority.joins import public_key_fingerprint_sha256

logger = logging.getLogger(__name__)

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # matches ^[A-Z2-9]{8}$ in common.schema.json
_INSTALLATION_LOCAL_ACCESS_KINDS = frozenset({"access.request", "access.decision"})

DEFAULT_QUOTAS: dict[str, int] = {
    "messages_per_hour": 500,
    "max_queued_bytes": 10 * 1024 * 1024,
    "max_dead_letter_copies": 100,
}


def _code_from_digest(digest: bytes) -> str:
    """Map 8 bytes of SHA-256 into an 8-character code matching ``^[A-Z2-9]{8}$``."""

    chars = []
    for i in range(8):
        chars.append(_CODE_ALPHABET[digest[i] % len(_CODE_ALPHABET)])
    return "".join(chars)


def derive_federation_code(
    inst_a: str,
    key_a: str,
    inst_b: str,
    key_b: str,
    request_digest: str,
) -> str:
    """Symmetric 8-character matching code for interactive UA-to-UA federation pairing.

    Sorting the two ``(installation, authority_public_key)`` pairs ensures both sides
    derive the exact same code regardless of which side initiated the pairing.
    """

    pair = sorted(((inst_a, key_a), (inst_b, key_b)))
    material = (
        f"ua-federation-pair-v1|{pair[0][0]}|{pair[0][1]}|"
        f"{pair[1][0]}|{pair[1][1]}|{request_digest}"
    ).encode("utf-8")
    return _code_from_digest(hashlib.sha256(material).digest())


def derive_external_peer_code(installation: str, adapter_id: str, agent_card_sha256: str) -> str:
    """Deterministic 8-character verification code for pinning an external A2A/ACP peer."""

    material = f"ua-external-peer-v1|{installation}|{adapter_id}|{agent_card_sha256}".encode("utf-8")
    return _code_from_digest(hashlib.sha256(material).digest())


def _hash_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def validate_federation_kinds(kinds: Sequence[str]) -> Optional[str]:
    if not kinds:
        return "At least one durable message kind is required."
    if len(set(kinds)) != len(kinds):
        return "Kinds list must not contain duplicates."
    for kind in kinds:
        if kind in _INSTALLATION_LOCAL_ACCESS_KINDS:
            return f"Kind {kind!r} stays inside one installation and cannot be federated."
        spec = KINDS.get(kind)
        if spec is None:
            return f"Unknown message kind {kind!r}."
        if spec.delivery_class not in BETWEEN_INSTALLATIONS:
            return f"Kind {kind!r} is not a durable inter-team/inter-installation kind."
    return None


def validate_quotas(quotas: Mapping[str, Any]) -> Optional[str]:
    try:
        mph = int(quotas["messages_per_hour"])
        mqb = int(quotas["max_queued_bytes"])
        mdl = int(quotas["max_dead_letter_copies"])
    except (KeyError, TypeError, ValueError):
        return "Quotas must specify integer messages_per_hour, max_queued_bytes, and max_dead_letter_copies."
    if not (1 <= mph <= 1_000_000):
        return "messages_per_hour must be between 1 and 1000000."
    if not (1024 <= mqb <= 107_374_182_400):
        return "max_queued_bytes must be between 1024 and 107374182400."
    if not (1 <= mdl <= 100_000):
        return "max_dead_letter_copies must be between 1 and 100000."
    return None


def validate_federation_scope(scope: Mapping[str, Any], *, known_teams: Optional[frozenset[str]] = None) -> Optional[str]:
    teams = scope.get("teams")
    if not isinstance(teams, list) or not teams:
        return "Scope must name at least one local team."
    if known_teams is not None:
        unknown = [t for t in teams if t not in known_teams]
        if unknown:
            return f"Unknown local team(s): {', '.join(unknown)}."
    kind_err = validate_federation_kinds(scope.get("kinds") or [])
    if kind_err is not None:
        return kind_err
    quota_err = validate_quotas(scope.get("quotas") or {})
    if quota_err is not None:
        return quota_err
    return None


def validate_narrowed_federation_scope(
    requested: Mapping[str, Any],
    approved: Mapping[str, Any],
    *,
    known_teams: Optional[frozenset[str]] = None,
) -> Optional[str]:
    err = validate_federation_scope(approved, known_teams=known_teams)
    if err is not None:
        return err
    if not set(approved["teams"]).issubset(set(requested["teams"])):
        return "Approved teams must be a subset of requested teams."
    if not set(approved["kinds"]).issubset(set(requested["kinds"])):
        return "Approved kinds must be a subset of requested kinds."
    req_pt = requested.get("peer_teams")
    app_pt = approved.get("peer_teams")
    if req_pt:
        if not isinstance(app_pt, list) or not app_pt or not set(app_pt).issubset(set(req_pt)):
            return "Approved peer_teams must be a non-empty subset of requested peer_teams."
    req_q = requested["quotas"]
    app_q = approved["quotas"]
    for field in ("messages_per_hour", "max_queued_bytes", "max_dead_letter_copies"):
        if int(app_q[field]) > int(req_q[field]):
            return f"Approved quota {field} cannot exceed requested quota."
    return None


def _pairing_request_digest(
    peer: str,
    peer_endpoint: str,
    authority_keys: Sequence[Mapping[str, Any]],
    scope: Mapping[str, Any],
) -> str:
    canonical = json.dumps(
        {
            "peer": peer,
            "peer_endpoint": peer_endpoint,
            "authority_keys": list(authority_keys),
            "teams": sorted(scope.get("teams", [])),
            "peer_teams": sorted(scope.get("peer_teams", [])),
            "kinds": sorted(scope.get("kinds", [])),
            "quotas": scope.get("quotas", {}),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class FederationStore:
    """Durable file-backed store for federation pairings, invites, team links, and external peers."""

    def __init__(
        self,
        path: Path,
        *,
        installation: str,
        local_authority_public_key: str,
    ) -> None:
        self._path = path
        self._lock_path = path.with_suffix(".lock")
        self._installation = installation
        self._local_authority_public_key = local_authority_public_key
        self._state: dict[str, Any] = self._load()

    def _empty_state(self) -> dict[str, Any]:
        return {
            "version": 1,
            "pairings": {},
            "invites": {},
            "team_links": {},
            "external_peers": {},
            "sequences": {},
        }

    def _load(self) -> dict[str, Any]:
        if not self._path.exists():
            return self._empty_state()
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                base = self._empty_state()
                base.update(raw)
                return base
        except Exception as exc:
            logger.warning(
                "Could not read federation store; starting empty. event=federation_store_load_failed path=%s error=%s",
                self._path,
                exc,
            )
        return self._empty_state()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with exclusive_file_lock(self._lock_path, purpose="federation_store"):
            write_private_file(self._path, json.dumps(self._state, indent=2, sort_keys=True).encode("utf-8"))

    def next_sequence(self, key: str, *, now: datetime) -> int:
        ms = int(now.timestamp() * 1000)
        prev = int(self._state["sequences"].get(key, 0))
        seq = max(ms, prev + 1)
        self._state["sequences"][key] = seq
        self._save()
        return seq

    # -- Federation pairings & invites -----------------------------------------------------------

    def _expire_invites(self, now: datetime) -> None:
        changed = False
        for inv in self._state["invites"].values():
            if inv["state"] in {"active", "pending_confirm"} and parse_timestamp(inv["expires_at"]) <= now:
                inv["state"] = "expired"
                changed = True
        if changed:
            self._save()

    @staticmethod
    def _public_invite(inv: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in inv.items() if k != "secret_sha256"}

    def create_invite(
        self,
        *,
        scope: Mapping[str, Any],
        ttl_seconds: int,
        actor_person_id: str,
        now: datetime,
        pinned_public_key_sha256: Optional[str] = None,
        note: Optional[str] = None,
    ) -> tuple[dict[str, Any], str]:
        invite_id = f"finv_{secrets.token_hex(8)}"
        secret = f"uafed_{secrets.token_urlsafe(24)}"
        record: dict[str, Any] = {
            "invite_id": invite_id,
            "scope": dict(scope),
            "state": "active",
            "created_by": actor_person_id,
            "created_at": format_timestamp(now),
            "expires_at": format_timestamp(now + timedelta(seconds=ttl_seconds)),
            "secret_sha256": _hash_secret(secret),
        }
        if pinned_public_key_sha256:
            record["pinned_public_key_sha256"] = pinned_public_key_sha256
        if note:
            record["note"] = note
        self._state["invites"][invite_id] = record
        self._save()
        return self._public_invite(record), secret

    def list_invites(
        self,
        *,
        states: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
        now: datetime,
    ) -> list[dict[str, Any]]:
        self._expire_invites(now)
        items = [self._public_invite(inv) for inv in self._state["invites"].values()]
        if states:
            allowed = set(states)
            items = [i for i in items if i["state"] in allowed]
        items.sort(key=lambda i: i["created_at"], reverse=True)
        return items[:limit] if limit is not None else items

    def revoke_invite(
        self,
        invite_id: str,
        *,
        actor_person_id: str,
        now: datetime,
        note: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        self._expire_invites(now)
        inv = self._state["invites"].get(invite_id)
        if inv is None:
            return "not_found", None, f"Federation invite {invite_id!r} not found."
        if inv["state"] == "used":
            return "already_used", None, f"Federation invite {invite_id!r} was already used."
        inv["state"] = "revoked"
        if note:
            inv["note"] = note
        self._save()
        return "ok", self._public_invite(inv), ""

    def propose_pairing(
        self,
        *,
        peer: str,
        peer_endpoint: str,
        authority_keys: Sequence[Mapping[str, Any]],
        scope: Mapping[str, Any],
        now: datetime,
        known_teams: Optional[frozenset[str]] = None,
        contract_sha256: Optional[str] = None,
        invite: Optional[Mapping[str, Any]] = None,
        actor_person_id: Optional[str] = None,
        note: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        self._expire_invites(now)
        if peer == self._installation:
            return "invalid_scope", None, "Cannot federate an installation with itself."
        if not peer_endpoint.startswith("tls://"):
            return "invalid_scope", None, "peer_endpoint must use TLS (tls://)."
        if not authority_keys:
            return "invalid_scope", None, "At least one peer authority key is required."
        try:
            presented_fps = {public_key_fingerprint_sha256(str(k["public_key"])) for k in authority_keys}
        except (KeyError, TypeError, ValueError):
            return "invalid_scope", None, "Peer authority_keys must contain valid base64url public keys."
        scope_err = validate_federation_scope(scope, known_teams=known_teams)
        if scope_err is not None:
            return "invalid_scope", None, scope_err

        auto_approve = False
        invite_id: Optional[str] = None
        effective_scope = dict(scope)
        if invite is not None:
            inv_id = str(invite.get("invite_id", ""))
            inv_secret = str(invite.get("secret", ""))
            stored = self._state["invites"].get(inv_id)
            if stored is None or not hmac.compare_digest(stored["secret_sha256"], _hash_secret(inv_secret)):
                return "invite_invalid", None, "Federation invite identifier or secret is invalid."
            if stored["state"] == "expired":
                return "invite_expired", None, "Federation invite has expired."
            if stored["state"] in {"used", "revoked", "pending_confirm"}:
                return "invite_used", None, f"Federation invite is already {stored['state']}."
            invite_id = inv_id
            effective_scope = dict(stored["scope"])
            pinned_fp = stored.get("pinned_public_key_sha256")
            if pinned_fp:
                if pinned_fp not in presented_fps:
                    return "invite_invalid", None, "Presented authority key does not match the invite's pinned key."
                auto_approve = True
                stored["state"] = "used"
            else:
                # Unpinned invites NEVER auto-admit; they bind the peer and open a confirmation card in Inbox.
                stored["state"] = "pending_confirm"
            stored["bound_peer"] = peer

        pairing_id = f"fpair_{secrets.token_hex(8)}"
        req_digest = _pairing_request_digest(peer, peer_endpoint, authority_keys, effective_scope)
        matching_code = derive_federation_code(
            self._installation,
            self._local_authority_public_key,
            peer,
            str(authority_keys[0]["public_key"]),
            req_digest,
        )
        now_s = format_timestamp(now)
        record: dict[str, Any] = {
            "pairing_id": pairing_id,
            "peer": peer,
            "peer_endpoint": peer_endpoint,
            "authority_keys": [dict(k) for k in authority_keys],
            "scope": effective_scope,
            "matching_code": matching_code,
            "state": "active" if auto_approve else "pending",
            "created_at": now_s,
            "updated_at": now_s,
        }
        if contract_sha256:
            record["contract_sha256"] = contract_sha256
        if invite_id:
            record["invite_id"] = invite_id
            self._state["invites"][invite_id]["bound_pairing_id"] = pairing_id
        if auto_approve:
            record["agreement_id"] = f"agr_{peer}_{secrets.token_hex(6)}"
            record["approved_scope"] = effective_scope
            if actor_person_id:
                record["decided_by"] = actor_person_id
            elif invite_id and self._state["invites"][invite_id].get("created_by"):
                record["decided_by"] = self._state["invites"][invite_id]["created_by"]
            if note:
                record["decision_note"] = note
        self._state["pairings"][pairing_id] = record
        self._save()
        return "ok", dict(record), ""

    def list_pairings(
        self,
        *,
        states: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        items = [dict(p) for p in self._state["pairings"].values()]
        if states:
            allowed = set(states)
            items = [p for p in items if p["state"] in allowed]
        items.sort(key=lambda p: p["created_at"], reverse=True)
        return items[:limit] if limit is not None else items

    def decide_pairing(
        self,
        pairing_id: str,
        *,
        decision: str,
        actor_person_id: str,
        now: datetime,
        known_teams: Optional[frozenset[str]] = None,
        approved_scope: Optional[Mapping[str, Any]] = None,
        note: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        record = self._state["pairings"].get(pairing_id)
        if record is None:
            return "not_found", None, f"Federation pairing {pairing_id!r} not found."
        if record["state"] != "pending":
            return "already_decided", None, f"Federation pairing {pairing_id!r} is already {record['state']}."
        if decision not in {"approve", "deny"}:
            return "invalid_scope", None, f"Unknown decision {decision!r}."
        now_s = format_timestamp(now)
        if decision == "approve":
            chosen = dict(approved_scope) if approved_scope is not None else dict(record["scope"])
            err = validate_narrowed_federation_scope(record["scope"], chosen, known_teams=known_teams)
            if err is not None:
                return "invalid_scope", None, err
            record["state"] = "active"
            record["approved_scope"] = chosen
            record["agreement_id"] = f"agr_{record['peer']}_{secrets.token_hex(6)}"
            if record.get("invite_id") and record["invite_id"] in self._state["invites"]:
                self._state["invites"][record["invite_id"]]["state"] = "used"
        else:
            record["state"] = "denied"
            if record.get("invite_id") and record["invite_id"] in self._state["invites"]:
                self._state["invites"][record["invite_id"]]["state"] = "revoked"
        record["decided_by"] = actor_person_id
        record["updated_at"] = now_s
        if note:
            record["decision_note"] = note
        self._save()
        return "ok", dict(record), ""

    def recommend_pairing(
        self,
        pairing_id: str,
        *,
        suggested_decision: str,
        recommended_by_runtime: str,
        summary: str,
        now: datetime,
        notes: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        record = self._state["pairings"].get(pairing_id)
        if record is None:
            return "not_found", None, f"Federation pairing {pairing_id!r} not found."
        if record["state"] != "pending":
            return "already_decided", None, f"Federation pairing {pairing_id!r} is already {record['state']}."
        rec: dict[str, Any] = {
            "suggested_decision": suggested_decision,
            "summary": summary,
            "recommended_by_runtime": recommended_by_runtime,
            "recommended_at": format_timestamp(now),
        }
        if notes:
            rec["notes"] = notes
        record["recommendation"] = rec
        record["updated_at"] = format_timestamp(now)
        self._save()
        return "ok", dict(record), ""

    def revoke_peer(
        self,
        peer: str,
        *,
        actor_person_id: str,
        now: datetime,
        reason: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        active = [p for p in self._state["pairings"].values() if p["peer"] == peer and p["state"] == "active"]
        if not active:
            return "not_found", None, f"No active federation agreement for peer {peer!r}."
        now_s = format_timestamp(now)
        latest = active[-1]
        for rec in active:
            rec["state"] = "revoked"
            rec["decided_by"] = actor_person_id
            rec["updated_at"] = now_s
            if reason:
                rec["decision_note"] = reason
        self._save()
        return "ok", dict(latest), ""

    # -- Same-installation team links ------------------------------------------------------------

    def set_team_link(
        self,
        *,
        from_team: str,
        to_team: str,
        kinds: Sequence[str],
        ttl_seconds: int,
        actor_person_id: str,
        now: datetime,
        quotas: Optional[Mapping[str, Any]] = None,
        known_teams: Optional[frozenset[str]] = None,
        note: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        if from_team == to_team:
            return "invalid_scope", None, "from_team and to_team must be distinct teams."
        if known_teams is not None and (from_team not in known_teams or to_team not in known_teams):
            return "invalid_scope", None, "Both from_team and to_team must belong to this installation."
        if isinstance(ttl_seconds, bool) or int(ttl_seconds) <= 0:
            return "invalid_scope", None, "ttl_seconds must be a positive integer."
        kind_err = validate_federation_kinds(kinds)
        if kind_err is not None:
            return "invalid_scope", None, kind_err
        if quotas is not None:
            q_err = validate_quotas(quotas)
            if q_err is not None:
                return "invalid_scope", None, q_err
        slot = f"{from_team}->{to_team}"
        record: dict[str, Any] = {
            "link_id": f"tlink_{secrets.token_hex(8)}",
            "from_team": from_team,
            "to_team": to_team,
            "kinds": list(kinds),
            "state": "active",
            "issued_at": format_timestamp(now),
            "expires_at": format_timestamp(now + timedelta(seconds=ttl_seconds)),
            "decided_by": actor_person_id,
        }
        if quotas is not None:
            record["quotas"] = dict(quotas)
        if note:
            record["note"] = note
        self._state["team_links"][slot] = record
        self._save()
        return "ok", dict(record), ""

    def list_team_links(
        self,
        *,
        states: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
        now: datetime,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for rec in self._state["team_links"].values():
            copy = dict(rec)
            if copy["state"] == "active" and parse_timestamp(copy["expires_at"]) <= now:
                copy["state"] = "expired"
            items.append(copy)
        if states:
            allowed = set(states)
            items = [i for i in items if i["state"] in allowed]
        items.sort(key=lambda i: i["issued_at"], reverse=True)
        return items[:limit] if limit is not None else items

    def revoke_team_link(
        self,
        *,
        from_team: str,
        to_team: str,
        actor_person_id: str,
        now: datetime,
        note: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        slot = f"{from_team}->{to_team}"
        rec = self._state["team_links"].get(slot)
        if rec is None:
            return "not_found", None, f"Team link {slot!r} not found."
        rec["state"] = "revoked"
        rec["decided_by"] = actor_person_id
        rec["expires_at"] = format_timestamp(now)
        if note:
            rec["note"] = note
        self._save()
        return "ok", dict(rec), ""

    # -- External (A2A / ACP) peers --------------------------------------------------------------

    def propose_external_peer(
        self,
        *,
        adapter_id: str,
        protocol: str,
        display_name: str,
        agent_card_url: str,
        agent_card_sha256: str,
        direction: str,
        teams: Sequence[str],
        now: datetime,
        standing_tools: Optional[Sequence[str]] = None,
        known_teams: Optional[frozenset[str]] = None,
        note: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        if protocol not in {"a2a", "acp"}:
            return "invalid_scope", None, f"Unsupported external peer protocol {protocol!r}."
        if not teams:
            return "invalid_scope", None, "External peer must name at least one local team."
        if known_teams is not None:
            unknown = [t for t in teams if t not in known_teams]
            if unknown:
                return "invalid_scope", None, f"Unknown local team(s): {', '.join(unknown)}."
        peer_id = f"ext_{protocol}_{secrets.token_hex(6)}"
        now_s = format_timestamp(now)
        record: dict[str, Any] = {
            "peer_id": peer_id,
            "adapter_id": adapter_id,
            "protocol": protocol,
            "display_name": display_name,
            "agent_card_url": agent_card_url,
            "agent_card_sha256": agent_card_sha256,
            "direction": direction,
            "teams": list(teams),
            "matching_code": derive_external_peer_code(self._installation, adapter_id, agent_card_sha256),
            "state": "pending",
            "created_at": now_s,
            "updated_at": now_s,
        }
        if standing_tools is not None:
            record["standing_tools"] = list(standing_tools)
        if note:
            record["decision_note"] = note
        self._state["external_peers"][peer_id] = record
        self._save()
        return "ok", dict(record), ""

    def list_external_peers(
        self,
        *,
        states: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        items = [dict(p) for p in self._state["external_peers"].values()]
        if states:
            allowed = set(states)
            items = [p for p in items if p["state"] in allowed]
        items.sort(key=lambda p: p["created_at"], reverse=True)
        return items[:limit] if limit is not None else items

    def decide_external_peer(
        self,
        peer_id: str,
        *,
        decision: str,
        actor_person_id: str,
        now: datetime,
        teams: Optional[Sequence[str]] = None,
        standing_tools: Optional[Sequence[str]] = None,
        note: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        rec = self._state["external_peers"].get(peer_id)
        if rec is None:
            return "not_found", None, f"External peer {peer_id!r} not found."
        if rec["state"] != "pending":
            return "already_decided", None, f"External peer {peer_id!r} is already {rec['state']}."
        if decision not in {"approve", "deny"}:
            return "invalid_scope", None, f"Unknown decision {decision!r}."
        if decision == "approve":
            if teams is not None:
                if not teams or not set(teams).issubset(set(rec["teams"])):
                    return "invalid_scope", None, "Approved teams must be a non-empty subset of requested teams."
                rec["teams"] = list(teams)
            if standing_tools is not None:
                req_tools = set(rec.get("standing_tools") or [])
                if not set(standing_tools).issubset(req_tools):
                    return "invalid_scope", None, "Approved standing_tools must be a subset of requested tools."
                rec["standing_tools"] = list(standing_tools)
            rec["state"] = "active"
        else:
            rec["state"] = "denied"
        rec["decided_by"] = actor_person_id
        rec["updated_at"] = format_timestamp(now)
        if note:
            rec["decision_note"] = note
        self._save()
        return "ok", dict(rec), ""

    def recommend_external_peer(
        self,
        peer_id: str,
        *,
        suggested_decision: str,
        recommended_by_runtime: str,
        summary: str,
        now: datetime,
        notes: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        rec = self._state["external_peers"].get(peer_id)
        if rec is None:
            return "not_found", None, f"External peer {peer_id!r} not found."
        if rec["state"] != "pending":
            return "already_decided", None, f"External peer {peer_id!r} is already {rec['state']}."
        recommendation: dict[str, Any] = {
            "suggested_decision": suggested_decision,
            "summary": summary,
            "recommended_by_runtime": recommended_by_runtime,
            "recommended_at": format_timestamp(now),
        }
        if notes:
            recommendation["notes"] = notes
        rec["recommendation"] = recommendation
        rec["updated_at"] = format_timestamp(now)
        self._save()
        return "ok", dict(rec), ""

    def revoke_external_peer(
        self,
        peer_id: str,
        *,
        actor_person_id: str,
        now: datetime,
        note: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        rec = self._state["external_peers"].get(peer_id)
        if rec is None:
            return "not_found", None, f"External peer {peer_id!r} not found."
        rec["state"] = "revoked"
        rec["decided_by"] = actor_person_id
        rec["updated_at"] = format_timestamp(now)
        if note:
            rec["decision_note"] = note
        self._save()
        return "ok", dict(rec), ""

    def active_external_peer(self, peer_id: str) -> Optional[dict[str, Any]]:
        rec = self._state["external_peers"].get(peer_id)
        if rec is None or rec.get("state") != "active":
            return None
        return dict(rec)


__all__ = [
    "DEFAULT_QUOTAS",
    "FederationStore",
    "derive_external_peer_code",
    "derive_federation_code",
    "validate_federation_kinds",
    "validate_federation_scope",
    "validate_narrowed_federation_scope",
    "validate_quotas",
]
