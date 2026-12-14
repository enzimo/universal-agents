"""Durable store for remote host join approvals, single-use invites, and retirement (Decision 125).

Persists under ``InstanceLayout.trust_authority_dir / "host-joins.json"`` (mode 0600,
locked via ``exclusive_file_lock`` and written atomically via ``write_private_file``) so
the installation authority remains completely database-free while keeping durable state
across restarts.

Security invariants:
- Single-use invite secrets are stored only as salted SHA-256 hashes (never plaintext) and
  compared with ``hmac.compare_digest``.
- Administrator approval may only narrow a host's requested scope (never widen ``teams``,
  ``roles``, ``agent_types``, ``session_limit``, or ``tools``, and never change
  ``connection_class`` or ``deployment``).
- TeamLead recommendations (``host_joins.recommend``) are strictly read-only metadata
  attached to a pending join; they can never approve, deny, or mutate keys or scopes.
- Deterministic 8-character matching review codes (``^[A-Z2-9]{8}$``) derive from
  ``(installation, runtime, key_id, public_key)`` so both the joining machine and the
  administrator's Inbox display the exact same code.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from custom_messages.wire.encoding import b64url, b64url_decode, format_timestamp
from custom_messages.wire.kinds import PROTOCOL, SINGLE_TEAM_ROLES
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.private_files import (
    ensure_private_folder,
    exclusive_file_lock,
    write_private_file,
)

_LOGGER = logging.getLogger(__name__)

HOST_JOINS_FILENAME = "host-joins.json"
DEFAULT_PENDING_JOIN_TTL_SECONDS = 24 * 60 * 60
DEFAULT_RETRY_AFTER_SECONDS = 15
_REVIEW_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # 32 unambiguous chars in [A-Z2-9]
_ALLOWED_REMOTE_ROLES = frozenset({"lead_host", "worker_host", "gateway", "edge_adapter"})
_SUGGESTED_DECISIONS = frozenset({"approve", "narrow", "deny"})


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def public_key_fingerprint_sha256(public_key_b64url: str) -> str:
    """Return unpadded base64url SHA-256 of the raw 32-byte Ed25519 application public key."""

    raw_bytes = b64url_decode(public_key_b64url)
    return b64url(hashlib.sha256(raw_bytes).digest())


def derive_review_code(installation: str, runtime: str, key_id: str, public_key: str) -> str:
    """Derive a deterministic 8-character matching review code (``^[A-Z2-9]{8}$``)."""

    material = f"ua-host-join-code-v1\0{installation}\0{runtime}\0{key_id}\0{public_key}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return "".join(_REVIEW_CODE_ALPHABET[digest[i] % len(_REVIEW_CODE_ALPHABET)] for i in range(8))


def _hash_invite_secret(salt: str, secret: str) -> str:
    return hashlib.sha256(f"{salt}:{secret}".encode("utf-8")).hexdigest()


def _normalize_scope(raw: Mapping[str, Any]) -> dict[str, Any]:
    scope: dict[str, Any] = {
        "teams": list(raw.get("teams") or ()),
        "roles": list(raw.get("roles") or ()),
        "agent_types": list(raw.get("agent_types") or ()),
        "session_limit": int(raw.get("session_limit") or 0),
        "connection_class": str(raw.get("connection_class") or "connected"),
        "deployment": str(raw.get("deployment") or "operator_managed"),
    }
    if "tools" in raw and raw["tools"] is not None:
        scope["tools"] = list(raw["tools"])
    return scope


def validate_scope_bounds(scope: Mapping[str, Any], *, known_teams: frozenset[str]) -> Optional[str]:
    """Return an error string if ``scope`` violates installation bounds; ``None`` if valid."""

    teams = list(scope.get("teams") or ())
    roles = list(scope.get("roles") or ())
    if not teams:
        return "At least one team is required."
    if not set(teams).issubset(known_teams):
        return "One or more requested teams are not served by this installation."
    if not roles:
        return "At least one host role is required."
    if not set(roles).issubset(_ALLOWED_REMOTE_ROLES):
        return "Remote host joins cannot request installation_authority, team_services, or scheduler roles."
    if set(roles) & set(SINGLE_TEAM_ROLES) and len(set(teams)) > 1:
        return "Single-team host roles may serve only one team per runtime."
    if int(scope.get("session_limit") or 0) < 0:
        return "session_limit must be non-negative."
    return None


def scope_fits_within(requested: Mapping[str, Any], ceiling: Mapping[str, Any]) -> Optional[str]:
    """Return an error string if ``requested`` exceeds ``ceiling`` (narrowing-only rule)."""

    if not set(requested.get("teams") or ()).issubset(set(ceiling.get("teams") or ())):
        return "Requested teams exceed the allowed scope."
    if not set(requested.get("roles") or ()).issubset(set(ceiling.get("roles") or ())):
        return "Requested roles exceed the allowed scope."
    if not set(requested.get("agent_types") or ()).issubset(set(ceiling.get("agent_types") or ())):
        return "Requested agent_types exceed the allowed scope."
    if int(requested.get("session_limit") or 0) > int(ceiling.get("session_limit") or 0):
        return "Requested session_limit exceeds the allowed scope."
    if str(requested.get("connection_class") or "") != str(ceiling.get("connection_class") or ""):
        return "connection_class does not match the allowed scope."
    if str(requested.get("deployment") or "") != str(ceiling.get("deployment") or ""):
        return "deployment does not match the allowed scope."
    if "tools" in ceiling and ceiling["tools"] is not None:
        if "tools" not in requested or requested["tools"] is None:
            return "Requested host must declare a tools list within the allowed scope."
        if not set(requested["tools"]).issubset(set(ceiling["tools"])):
            return "Requested tools exceed the allowed scope."
    return None


@dataclass(frozen=True)
class InviteCheckResult:
    status: str  # "ok_pinned" | "ok_unpinned" | "invite_invalid" | "invite_expired" | "invite_used"
    invite: Optional[dict[str, Any]] = None
    message: str = ""


class HostJoinStore:
    """Durable installation-authority store for host joins, invites, and retirements."""

    def __init__(self, path: Path, installation: str, *, logger: logging.Logger = _LOGGER) -> None:
        self._path = Path(path)
        self._installation = installation
        self._logger = logger
        self._joins: dict[str, dict[str, Any]] = {}
        self._invites: dict[str, dict[str, Any]] = {}
        self._retired: dict[str, dict[str, Any]] = {}
        self._approved_hosts: dict[str, dict[str, Any]] = {}
        self._load()

    @classmethod
    def open(cls, folder: Path, installation: str, *, logger: logging.Logger = _LOGGER) -> "HostJoinStore":
        return cls(Path(folder) / HOST_JOINS_FILENAME, installation, logger=logger)

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self._logger.warning(
                "Could not read host-joins store; starting empty. event=host_joins_load_failed path=%s error=%s",
                self._path,
                exc,
            )
            return
        if not isinstance(data, Mapping) or data.get("installation") != self._installation:
            return
        self._joins = {str(k): dict(v) for k, v in (data.get("joins") or {}).items() if isinstance(v, Mapping)}
        self._invites = {str(k): dict(v) for k, v in (data.get("invites") or {}).items() if isinstance(v, Mapping)}
        self._retired = {str(k): dict(v) for k, v in (data.get("retired") or {}).items() if isinstance(v, Mapping)}
        self._approved_hosts = {
            str(k): dict(v) for k, v in (data.get("approved_hosts") or {}).items() if isinstance(v, Mapping)
        }

    def _save(self) -> None:
        ensure_private_folder(self._path.parent)
        payload = {
            "schema_version": 1,
            "installation": self._installation,
            "joins": self._joins,
            "invites": self._invites,
            "retired": self._retired,
            "approved_hosts": self._approved_hosts,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        with exclusive_file_lock(self._path, purpose="host join approvals store"):
            write_private_file(self._path, raw)

    def _expire_stale(self, now: datetime) -> bool:
        now_utc = _utc(now)
        changed = False
        for join in self._joins.values():
            if join.get("state") == "pending" and join.get("expires_at"):
                if parse_timestamp(str(join["expires_at"])) <= now_utc:
                    join["state"] = "expired"
                    join["updated_at"] = format_timestamp(now_utc)
                    changed = True
        for invite in self._invites.values():
            if invite.get("state") == "active" and parse_timestamp(str(invite["expires_at"])) <= now_utc:
                invite["state"] = "expired"
                changed = True
        return changed

    # -- retirement ---------------------------------------------------------------------------------

    def is_retired(self, runtime: str) -> bool:
        return runtime in self._retired

    def mark_host_retired(
        self,
        runtime: str,
        *,
        actor_person_id: str,
        reason: str,
        now: datetime,
    ) -> bool:
        """Mark ``runtime`` retired and drop any approved remote grant; returns False if already retired."""

        if runtime in self._retired:
            return False
        now_utc = _utc(now)
        ts = format_timestamp(now_utc)
        self._retired[runtime] = {
            "runtime": runtime,
            "retired_at": ts,
            "retired_by": actor_person_id,
            "reason": reason,
        }
        self._approved_hosts.pop(runtime, None)
        for join in self._joins.values():
            if join.get("runtime") == runtime and join.get("state") == "pending":
                join["state"] = "denied"
                join["updated_at"] = ts
                join["decided_by"] = actor_person_id
                join["decision_note"] = f"Host retired ({reason})."
        self._save()
        return True

    # -- approved remote hosts (for post-approval join & renewal) -----------------------------------

    def record_approved_host(
        self,
        *,
        runtime: str,
        key_id: str,
        public_key: str,
        scope: Mapping[str, Any],
        now: datetime,
        invite_id: Optional[str] = None,
        approved_by: str,
    ) -> None:
        self._approved_hosts[runtime] = {
            "runtime": runtime,
            "key_id": key_id,
            "public_key": public_key,
            "scope": _normalize_scope(scope),
            "approved_at": format_timestamp(_utc(now)),
            "approved_by": approved_by,
            "invite_id": invite_id,
        }
        self._save()

    def approved_host(self, runtime: str) -> Optional[dict[str, Any]]:
        if runtime in self._retired:
            return None
        entry = self._approved_hosts.get(runtime)
        return dict(entry) if entry is not None else None

    # -- invites ------------------------------------------------------------------------------------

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
        """Create a single-use invite; returns ``(wire_record, plaintext_secret)``."""

        now_utc = _utc(now)
        invite_id = f"inv_{secrets.token_hex(12)}"
        secret = b64url(secrets.token_bytes(32))
        salt = secrets.token_hex(16)
        expires_at = now_utc + timedelta(seconds=int(ttl_seconds))
        stored: dict[str, Any] = {
            "invite_id": invite_id,
            "secret_salt": salt,
            "secret_hash": _hash_invite_secret(salt, secret),
            "scope": _normalize_scope(scope),
            "created_by": actor_person_id,
            "created_at": format_timestamp(now_utc),
            "expires_at": format_timestamp(expires_at),
            "state": "active",
        }
        if pinned_public_key_sha256:
            stored["pinned_public_key_sha256"] = pinned_public_key_sha256
        if note:
            stored["note"] = note[:500]
        self._invites[invite_id] = stored
        self._save()
        return self._public_invite(stored), secret

    @staticmethod
    def _public_invite(stored: Mapping[str, Any]) -> dict[str, Any]:
        """Return a Protocol 1.1 ``host_invite_record`` (never carries the secret)."""

        out: dict[str, Any] = {
            "invite_id": str(stored["invite_id"]),
            "scope": _normalize_scope(stored["scope"]),
            "state": str(stored["state"]),
            "created_at": str(stored["created_at"]),
            "expires_at": str(stored["expires_at"]),
        }
        for opt in (
            "pinned_public_key_sha256",
            "created_by",
            "note",
            "bound_runtime",
            "bound_join_id",
            "used_at",
            "revoked_at",
        ):
            if stored.get(opt) is not None:
                out[opt] = stored[opt]
        return out

    def list_invites(
        self,
        *,
        states: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
        now: datetime,
    ) -> list[dict[str, Any]]:
        if self._expire_stale(now):
            self._save()
        allowed = set(states) if states else None
        items = [
            self._public_invite(inv)
            for inv in self._invites.values()
            if allowed is None or inv.get("state") in allowed
        ]
        items.sort(key=lambda item: item["created_at"], reverse=True)
        if limit is not None:
            items = items[: int(limit)]
        return items

    def revoke_invite(
        self,
        invite_id: str,
        *,
        actor_person_id: str,
        now: datetime,
        note: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]]]:
        """Revoke an active invite; returns ``(outcome, wire_invite)``."""

        if self._expire_stale(now):
            self._save()
        stored = self._invites.get(invite_id)
        if stored is None:
            return "not_found", None
        if stored["state"] == "used":
            return "already_used", self._public_invite(stored)
        if stored["state"] in {"active", "pending_confirm"}:
            stored["state"] = "revoked"
            stored["revoked_at"] = format_timestamp(_utc(now))
            stored["revoked_by"] = actor_person_id
            if note:
                stored["note"] = note[:500]
            self._save()
        return "ok", self._public_invite(stored)

    def verify_invite_for_join(
        self,
        *,
        invite_id: str,
        secret: str,
        runtime: str,
        public_key: str,
        requested_scope: Mapping[str, Any],
        now: datetime,
    ) -> InviteCheckResult:
        """Verify an invite presented on ``host.join`` without yet consuming it."""

        if self._expire_stale(now):
            self._save()
        stored = self._invites.get(invite_id)
        if stored is None:
            return InviteCheckResult("invite_invalid", message="The invite id is not recognized.")
        expected_hash = str(stored["secret_hash"])
        actual_hash = _hash_invite_secret(str(stored["secret_salt"]), secret)
        if not hmac.compare_digest(expected_hash, actual_hash):
            return InviteCheckResult("invite_invalid", message="The invite secret is invalid.")
        state = str(stored["state"])
        if state == "expired":
            return InviteCheckResult("invite_expired", message="This host invite has expired.")
        if state == "pending_confirm":
            # Allow idempotent retry from the exact same pending join bound to this invite.
            if stored.get("bound_runtime") == runtime and stored.get("bound_public_key") == public_key:
                for join in self._joins.values():
                    if join.get("invite_id") == invite_id and join.get("runtime") == runtime:
                        if join.get("state") == "pending":
                            return InviteCheckResult("ok_unpinned", invite=stored)
            return InviteCheckResult("invite_used", message="This single-use host invite is already bound to a host.")
        if state == "used":
            return InviteCheckResult("invite_used", message="This single-use host invite has already been used.")
        if state != "active":
            return InviteCheckResult("invite_invalid", message="This host invite has been revoked.")

        scope_error = scope_fits_within(requested_scope, stored["scope"])
        if scope_error is not None:
            return InviteCheckResult("invite_invalid", message=scope_error)

        pinned = stored.get("pinned_public_key_sha256")
        if pinned:
            presented_fp = public_key_fingerprint_sha256(public_key)
            if not hmac.compare_digest(str(pinned), presented_fp):
                return InviteCheckResult(
                    "invite_invalid",
                    message="Presented application public key does not match the invite's pinned fingerprint.",
                )
            return InviteCheckResult("ok_pinned", invite=stored)
        return InviteCheckResult("ok_unpinned", invite=stored)

    def mark_invite_pending_confirm(
        self,
        invite_id: str,
        *,
        runtime: str,
        public_key: str,
        join_id: str,
    ) -> None:
        stored = self._invites.get(invite_id)
        if stored is None:
            return
        if stored["state"] == "active":
            stored["state"] = "pending_confirm"
            stored["bound_runtime"] = runtime
            stored["bound_join_id"] = join_id
            stored["bound_public_key"] = public_key
            self._save()

    def mark_invite_used(
        self,
        invite_id: str,
        *,
        runtime: str,
        public_key: str,
        now: datetime,
        join_id: Optional[str] = None,
    ) -> None:
        stored = self._invites.get(invite_id)
        if stored is None:
            return
        if stored["state"] != "used":
            stored["state"] = "used"
            stored["used_at"] = format_timestamp(_utc(now))
            stored["bound_runtime"] = runtime
            stored["bound_public_key"] = public_key
            if join_id:
                stored["bound_join_id"] = join_id
            self._save()

    # -- pending joins & decisions ------------------------------------------------------------------

    @staticmethod
    def _public_join(stored: Mapping[str, Any]) -> dict[str, Any]:
        """Return a Protocol 1.1 ``host_join_record``."""

        req = _normalize_scope(stored["requested"])
        out: dict[str, Any] = {
            "join_id": str(stored["join_id"]),
            "runtime": str(stored["runtime"]),
            "teams": list(req["teams"]),
            "roles": list(req["roles"]),
            "agent_types": list(req["agent_types"]),
            "session_limit": int(req["session_limit"]),
            "connection_class": str(req["connection_class"]),
            "deployment": str(req["deployment"]),
            "application_key": dict(stored["application_key"]),
            "nats_public_key": str(stored["nats_public_key"]),
            "protocol": str(stored.get("protocol") or PROTOCOL),
            "contract_sha256": str(stored["contract_sha256"]),
            "profile_sha256": str(stored["profile_sha256"]),
            "review_code": str(stored["review_code"]),
            "state": str(stored["state"]),
            "created_at": str(stored["created_at"]),
            "updated_at": str(stored["updated_at"]),
        }
        if "tools" in req and req["tools"] is not None:
            out["tools"] = list(req["tools"])
        for opt in ("invite_id", "expires_at", "decided_by", "decision_note"):
            if stored.get(opt) is not None:
                out[opt] = stored[opt]
        if stored.get("approved_scope") is not None:
            out["approved_scope"] = _normalize_scope(stored["approved_scope"])
        if stored.get("recommendation") is not None:
            out["recommendation"] = dict(stored["recommendation"])
        if stored.get("software") is not None:
            out["software"] = dict(stored["software"])
        return out

    def find_join_for_presentation(
        self,
        *,
        runtime: str,
        key_id: str,
        public_key: str,
        now: datetime,
    ) -> Optional[dict[str, Any]]:
        if self._expire_stale(now):
            self._save()
        matches = [
            join
            for join in self._joins.values()
            if join.get("runtime") == runtime
            and join.get("application_key", {}).get("key_id") == key_id
            and join.get("application_key", {}).get("public_key") == public_key
            and join.get("state") in {"pending", "approved", "denied"}
        ]
        if not matches:
            return None
        matches.sort(key=lambda j: j["created_at"], reverse=True)
        return matches[0]

    def open_or_reuse_pending_join(
        self,
        *,
        join_id: str,
        runtime: str,
        application_key: Mapping[str, str],
        nats_public_key: str,
        requested_scope: Mapping[str, Any],
        protocol: str,
        contract_sha256: str,
        profile_sha256: str,
        now: datetime,
        software: Optional[Mapping[str, Any]] = None,
        invite_id: Optional[str] = None,
        ttl_seconds: int = DEFAULT_PENDING_JOIN_TTL_SECONDS,
    ) -> dict[str, Any]:
        """Open a pending join record or reuse an existing pending record for the exact same key."""

        now_utc = _utc(now)
        key_id = str(application_key["key_id"])
        public_key = str(application_key["public_key"])
        existing = self.find_join_for_presentation(
            runtime=runtime,
            key_id=key_id,
            public_key=public_key,
            now=now_utc,
        )
        if existing is not None and existing["state"] == "pending":
            return self._public_join(existing)

        record_id = join_id if join_id not in self._joins else f"{join_id}_{secrets.token_hex(4)}"
        review_code = derive_review_code(self._installation, runtime, key_id, public_key)
        ts = format_timestamp(now_utc)
        stored: dict[str, Any] = {
            "join_id": record_id,
            "runtime": runtime,
            "application_key": {"key_id": key_id, "public_key": public_key},
            "nats_public_key": nats_public_key,
            "protocol": str(protocol),
            "contract_sha256": str(contract_sha256),
            "profile_sha256": str(profile_sha256),
            "review_code": review_code,
            "requested": _normalize_scope(requested_scope),
            "state": "pending",
            "created_at": ts,
            "updated_at": ts,
            "expires_at": format_timestamp(now_utc + timedelta(seconds=ttl_seconds)),
        }
        if software is not None:
            stored["software"] = dict(software)
        if invite_id:
            stored["invite_id"] = invite_id
        self._joins[record_id] = stored
        self._save()
        return self._public_join(stored)

    def list_joins(
        self,
        *,
        states: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
        now: datetime,
    ) -> list[dict[str, Any]]:
        if self._expire_stale(now):
            self._save()
        allowed = set(states) if states else None
        items = [
            self._public_join(join)
            for join in self._joins.values()
            if allowed is None or join.get("state") in allowed
        ]
        items.sort(key=lambda item: item["created_at"], reverse=True)
        if limit is not None:
            items = items[: int(limit)]
        return items

    def decide_join(
        self,
        join_id: str,
        *,
        decision: str,
        actor_person_id: str,
        known_teams: frozenset[str],
        now: datetime,
        approved_scope: Optional[Mapping[str, Any]] = None,
        note: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        """Approve (with optional narrowing) or deny a pending join."""

        if self._expire_stale(now):
            self._save()
        stored = self._joins.get(join_id)
        if stored is None:
            return "not_found", None, f"Host join {join_id!r} was not found."
        if stored["state"] != "pending":
            return "already_decided", self._public_join(stored), f"Host join {join_id!r} is already {stored['state']}."

        now_utc = _utc(now)
        ts = format_timestamp(now_utc)
        if decision == "approve":
            final_scope = _normalize_scope(approved_scope) if approved_scope is not None else _normalize_scope(stored["requested"])
            bounds_err = validate_scope_bounds(final_scope, known_teams=known_teams)
            if bounds_err is not None:
                return "invalid_scope", None, bounds_err
            narrow_err = scope_fits_within(final_scope, stored["requested"])
            if narrow_err is not None:
                return "invalid_scope", None, f"Approved scope cannot widen requested scope: {narrow_err}"
            stored["state"] = "approved"
            stored["approved_scope"] = final_scope
            stored["updated_at"] = ts
            stored["decided_by"] = actor_person_id
            if note:
                stored["decision_note"] = note[:500]
            self._approved_hosts[str(stored["runtime"])] = {
                "runtime": str(stored["runtime"]),
                "key_id": str(stored["application_key"]["key_id"]),
                "public_key": str(stored["application_key"]["public_key"]),
                "scope": final_scope,
                "approved_at": ts,
                "approved_by": actor_person_id,
                "invite_id": stored.get("invite_id"),
            }
            if stored.get("invite_id"):
                inv = self._invites.get(str(stored["invite_id"]))
                if inv is not None and inv.get("state") == "pending_confirm":
                    inv["state"] = "used"
                    inv["used_at"] = ts
            self._save()
            return "ok", self._public_join(stored), ""

        if decision == "deny":
            stored["state"] = "denied"
            stored["updated_at"] = ts
            stored["decided_by"] = actor_person_id
            if note:
                stored["decision_note"] = note[:500]
            if stored.get("invite_id"):
                inv = self._invites.get(str(stored["invite_id"]))
                if inv is not None and inv.get("state") == "pending_confirm":
                    inv["state"] = "used"
                    inv["used_at"] = ts
            self._save()
            return "ok", self._public_join(stored), ""

        return "invalid_scope", None, f"Unknown decision {decision!r}."

    def recommend_join(
        self,
        join_id: str,
        *,
        suggested_decision: str,
        recommended_by_runtime: str,
        summary: str,
        now: datetime,
        notes: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], str]:
        """Attach a read-only TeamLead recommendation to a pending join (cannot alter scope/keys)."""

        if self._expire_stale(now):
            self._save()
        if suggested_decision not in _SUGGESTED_DECISIONS:
            return "not_allowed", None, f"Invalid suggested_decision {suggested_decision!r}."
        stored = self._joins.get(join_id)
        if stored is None:
            return "not_found", None, f"Host join {join_id!r} was not found."
        if stored["state"] != "pending":
            return "already_decided", self._public_join(stored), f"Host join {join_id!r} is already {stored['state']}."
        ts = format_timestamp(_utc(now))
        rec: dict[str, Any] = {
            "suggested_decision": suggested_decision,
            "summary": str(summary).strip()[:500],
            "recommended_by_runtime": recommended_by_runtime,
            "recommended_at": ts,
        }
        if notes:
            rec["notes"] = str(notes).strip()[:1000]
        stored["recommendation"] = rec
        stored["updated_at"] = ts
        self._save()
        return "ok", self._public_join(stored), ""


__all__ = [
    "DEFAULT_PENDING_JOIN_TTL_SECONDS",
    "DEFAULT_RETRY_AFTER_SECONDS",
    "HOST_JOINS_FILENAME",
    "HostJoinStore",
    "InviteCheckResult",
    "derive_review_code",
    "public_key_fingerprint_sha256",
    "scope_fits_within",
    "validate_scope_bounds",
]
