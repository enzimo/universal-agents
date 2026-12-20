"""Write-once per-instance secret for privacy-safe prompt-cache scope keys.

Kept in ``ua_kernel`` with zero dependency on ``strands`` or ``custom_agents`` so
process launchers (``docker.message_hosts``) can provision the 0600 key file
before agent hosts start without importing the model runtime.
"""

from __future__ import annotations

import json
import os
import secrets
from typing import Optional

from ua_kernel.instance_layout import InstanceLayout

PROMPT_CACHE_SCOPE_KEY_FILE_VERSION = 1


def ensure_prompt_cache_scope_key(layout: InstanceLayout) -> bool:
    """Create the instance's prompt-cache scope HMAC key (0600) if missing.

    Returns ``True`` when this call created the file and ``False`` when it
    already existed. Never touches ``trust_delivery_ref_key_path``.
    """

    path = layout.trust_prompt_cache_scope_key_path
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = (
        json.dumps(
            {
                "version": PROMPT_CACHE_SCOPE_KEY_FILE_VERSION,
                "key": secrets.token_urlsafe(32),
            },
            sort_keys=True,
        ).encode("utf-8")
        + b"\n"
    )
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    try:
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)
    return True


def load_prompt_cache_scope_key(layout: InstanceLayout | None) -> Optional[bytes]:
    """Read the instance's prompt-cache scope key from disk, or ``None`` if absent/unreadable."""

    if layout is None:
        return None
    path = layout.trust_prompt_cache_scope_key_path
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    key_text = raw.get("key")
    if not isinstance(key_text, str) or not key_text.strip():
        return None
    return key_text.encode("utf-8")


__all__ = [
    "PROMPT_CACHE_SCOPE_KEY_FILE_VERSION",
    "ensure_prompt_cache_scope_key",
    "load_prompt_cache_scope_key",
]
