"""Opaque delivery references: where a person is reached, without naming the chat (contract ``delivery_ref``).

A schedule list for one chat names that chat with a ``delivery_ref``: ``dr_`` and a keyed
hash of the gateway's session key. Frames never carry session keys, chat ids or account
ids (a Signal chat id is a phone number), and only the gateway resolves a reference, by
comparing it with the references of its own sessions.

The team services, which read the stored schedules, need the same reference for a
schedule's session to filter a chat's list. So both compute it with one key: the launcher
creates it in the instance's trust folder (``InstanceLayout.trust_delivery_ref_key_path``,
mode 0600, beside the hosts' keys) before any host starts, and the gateway and the team
services read it. An unkeyed hash would let anyone holding a frame test a guessed chat id.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from custom_transport.protocol1.host_keys import _KEY_FILE_VERSION, _read_private, _write_exclusively
from runtime_settings.instance_layout import InstanceLayout

DELIVERY_REF_PREFIX = "dr_"
# Maximum delivery_refs carried by one team.delete_person_data request (matches schema maxItems).
MAX_DELIVERY_REFS_PER_REQUEST = 1000
_DOMAIN = b"universal-agents/delivery-ref/v1\n"
_OWNER_DEFAULT_REF_VERSION = 1


def ensure_delivery_ref_key(layout: InstanceLayout) -> bool:
    """Create the instance's delivery reference key when missing; returns whether this call made it."""

    path = layout.trust_delivery_ref_key_path
    if path.exists():
        return False
    return _write_exclusively(path, {"version": _KEY_FILE_VERSION, "key": secrets.token_urlsafe(32)})


@dataclass(frozen=True)
class DeliveryRefs:
    """Delivery references for one team, with the instance's key."""

    team: str
    key: bytes

    @classmethod
    def load(cls, layout: InstanceLayout, team: str) -> "DeliveryRefs":
        return cls.from_path(layout.trust_delivery_ref_key_path, team)

    @classmethod
    def from_path(cls, path: Path, team: str) -> "DeliveryRefs":
        return cls(team, str(_read_private(path)["key"]).encode())

    def ref(self, session_key: str) -> str:
        """The reference of one gateway session (43 base64url characters after ``dr_``)."""

        digest = hmac.new(self.key, _DOMAIN + f"{self.team}\n{session_key}".encode(), hashlib.sha256).digest()
        return DELIVERY_REF_PREFIX + base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def default_target_session_key(
    *,
    proactive_base_session_key: str,
    interactive_default_session_key: str,
) -> str:
    """Dedicated proactive session key for the owner's configured default delivery target (C54).

    Never aliases ``user.default_session_key`` (which interactive CLI and unscoped
    requests own), so resolving ``notify_user(target='default')`` or fallback owner
    notices never overwrites an active CLI session in SQLite and never gets matched as
    the active interactive CLI session.
    """

    base = str(proactive_base_session_key or "").strip()
    interactive = str(interactive_default_session_key or "").strip()
    if base and base != interactive:
        return base
    return f"{interactive or 'default'}:default_target"


def write_owner_default_delivery_ref(
    layout: InstanceLayout,
    *,
    team_id: str,
    owner_canonical_user_id: str,
    default_session_key: str,
    delivery_refs: Optional[DeliveryRefs] = None,
) -> str:
    """Compute and publish the configured owner's opaque default-target delivery reference.

    Called only by trusted gateway/launcher code that already owns the dedicated proactive
    default-target session key (``default_target_session_key``) and
    ``trust/delivery-ref.key.json``. Persists only the opaque ``dr_`` reference (never
    the raw session key or key material) to ``layout.default_delivery_ref_path`` so agent
    runtimes can route default-target and fallback owner notices on protocol 1.
    """

    refs = delivery_refs if delivery_refs is not None else DeliveryRefs.load(layout, team_id)
    owner_ref = refs.ref(default_session_key)
    path = layout.default_delivery_ref_path
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = json.dumps(
        {
            "version": _OWNER_DEFAULT_REF_VERSION,
            "team_id": team_id,
            "owner_canonical_user_id": owner_canonical_user_id,
            "delivery_ref": owner_ref,
        },
        sort_keys=True,
    ) + "\n"
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return owner_ref


def read_owner_default_delivery_ref(
    layout: InstanceLayout,
    *,
    team_id: str,
    owner_canonical_user_id: str,
) -> Optional[str]:
    """Read the owner's opaque default delivery reference if published for this team and owner."""

    path = getattr(layout, "default_delivery_ref_path", None)
    if path is None or not isinstance(path, Path) or not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("team_id") != team_id or raw.get("owner_canonical_user_id") != owner_canonical_user_id:
        return None
    value = raw.get("delivery_ref")
    if isinstance(value, str) and value.startswith(DELIVERY_REF_PREFIX) and len(value) > len(DELIVERY_REF_PREFIX):
        return value
    return None
