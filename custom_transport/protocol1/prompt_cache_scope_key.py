"""Write-once per-instance secret for privacy-safe prompt-cache scope keys.

Lives alongside ``custom_transport.protocol1.delivery_refs`` and reuses the
trust kernel's ``custom_transport.protocol1.private_files`` helpers so both
secrets in ``trust/`` share one symlink-safe, atomic 0600 file implementation
without pulling in ``strands`` or ``custom_agents`` during launcher startup.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import secrets
import stat
from typing import Optional

from custom_transport.protocol1.private_files import (
    NotAPrivateFile,
    read_private_file,
    write_private_file,
)
from ua_kernel.instance_layout import InstanceLayout

logger = logging.getLogger(__name__)

PROMPT_CACHE_SCOPE_KEY_FILE_VERSION = 1

_TRUST_DIR_MODE = 0o700
_KEY_FILE_MODE = 0o600
_NOFOLLOW_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def _tighten_existing_trust_dir(folder: Path) -> None:
    """Tighten an already-existing trust folder to 0700 without following symlinks."""

    try:
        st = os.lstat(folder)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise NotAPrivateFile(f"{folder} is not a private directory")
    if st.st_mode & 0o077:
        os.chmod(folder, _TRUST_DIR_MODE)


def _parse_scope_key_bytes(raw_bytes: bytes) -> Optional[bytes]:
    """Decode a JSON scope-key document into key bytes, or ``None`` if malformed."""

    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    key_text = raw.get("key")
    if not isinstance(key_text, str) or not key_text.strip():
        return None
    return key_text.encode("utf-8")


def _new_scope_key_payload() -> bytes:
    return (
        json.dumps(
            {
                "version": PROMPT_CACHE_SCOPE_KEY_FILE_VERSION,
                "key": secrets.token_urlsafe(32),
            },
            sort_keys=True,
        ).encode("utf-8")
        + b"\n"
    )


def ensure_prompt_cache_scope_key(layout: InstanceLayout) -> bool:
    """Create or repair the instance's prompt-cache scope HMAC key (0600).

    Returns ``True`` when this call created or replaced a damaged key file and
    ``False`` when a valid key file already existed (or when a symlink /
    non-regular path was refused). Never touches ``trust_delivery_ref_key_path``.
    """

    path = layout.trust_prompt_cache_scope_key_path
    try:
        existing_stat = os.lstat(path)
    except FileNotFoundError:
        _tighten_existing_trust_dir(path.parent)
        return write_private_file(path, _new_scope_key_payload(), exclusive=True)

    if stat.S_ISLNK(existing_stat.st_mode) or not stat.S_ISREG(existing_stat.st_mode):
        logger.warning(
            "Refusing to follow or overwrite non-regular prompt-cache scope key path. "
            "event=prompt_cache_scope_key_unsafe_path path=%s",
            path,
        )
        return False

    _tighten_existing_trust_dir(path.parent)
    if existing_stat.st_mode & 0o077:
        try:
            descriptor = os.open(path, _NOFOLLOW_READ_FLAGS)
        except OSError:
            return False
        try:
            if stat.S_ISREG(os.fstat(descriptor).st_mode):
                os.fchmod(descriptor, _KEY_FILE_MODE)
        finally:
            os.close(descriptor)

    try:
        existing_bytes = read_private_file(path)
    except (OSError, NotAPrivateFile):
        existing_bytes = b""

    if _parse_scope_key_bytes(existing_bytes) is not None:
        return False

    logger.warning(
        "Replacing damaged or empty prompt-cache scope key file atomically. "
        "event=prompt_cache_scope_key_damaged_replaced path=%s",
        path,
    )
    write_private_file(path, _new_scope_key_payload(), exclusive=False)
    return True


def load_prompt_cache_scope_key(layout: InstanceLayout | None) -> Optional[bytes]:
    """Read the instance's prompt-cache scope key via ``private_files.read_private_file``."""

    if layout is None:
        return None
    path = layout.trust_prompt_cache_scope_key_path
    try:
        raw_bytes = read_private_file(path)
    except FileNotFoundError:
        return None
    except NotAPrivateFile as exc:
        logger.warning(
            "Refusing unsafe prompt-cache scope key file; falling back to unkeyed scope. "
            "event=prompt_cache_scope_key_unsafe_path path=%s reason=%s",
            path,
            exc,
        )
        return None
    except OSError:
        return None

    loaded = _parse_scope_key_bytes(raw_bytes)
    if loaded is None:
        logger.warning(
            "Prompt-cache scope key file is damaged or empty; falling back to unkeyed scope. "
            "event=prompt_cache_scope_key_damaged path=%s",
            path,
        )
    return loaded


__all__ = [
    "PROMPT_CACHE_SCOPE_KEY_FILE_VERSION",
    "ensure_prompt_cache_scope_key",
    "load_prompt_cache_scope_key",
]
