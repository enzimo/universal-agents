"""Write-once per-instance secret for privacy-safe prompt-cache scope keys.

Kept in ``ua_kernel`` with zero dependency on ``strands`` or ``custom_agents`` so
process launchers (``docker.message_hosts``) can provision the 0600 key file
before agent hosts start without importing the model runtime.
"""

from __future__ import annotations

import errno
import json
import logging
import os
from pathlib import Path
import secrets
import stat
from typing import Optional

from ua_kernel.instance_layout import InstanceLayout

logger = logging.getLogger(__name__)

PROMPT_CACHE_SCOPE_KEY_FILE_VERSION = 1

_TRUST_DIR_MODE = 0o700
_KEY_FILE_MODE = 0o600
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_WRITE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC


def _ensure_private_trust_dir(folder: Path) -> None:
    """Create ``folder`` (and missing parents) with mode 0700 and tighten overly open modes."""

    missing: list[Path] = []
    current = folder
    while not os.path.lexists(current):
        missing.append(current)
        current = current.parent
    for path in reversed(missing):
        try:
            os.mkdir(path, _TRUST_DIR_MODE)
        except FileExistsError:
            continue
        os.chmod(path, _TRUST_DIR_MODE)

    st = os.lstat(folder)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"{folder} is not a private directory")
    if st.st_mode & 0o077:
        os.chmod(folder, _TRUST_DIR_MODE)


def _sync_directory(folder: Path) -> None:
    """Flush a directory's entries so published files survive a power loss."""

    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_private_regular_file(path: Path) -> bytes:
    """Read ``path`` without following symlinks, requiring a 0600 regular file."""

    try:
        descriptor = os.open(path, _READ_FLAGS)
    except OSError as exc:
        if isinstance(exc, FileNotFoundError):
            raise
        if exc.errno in (errno.ELOOP, errno.EMLINK):
            raise ValueError(f"{path} is a symlink") from exc
        raise
    try:
        mode = os.fstat(descriptor).st_mode
        if not stat.S_ISREG(mode):
            raise ValueError(f"{path} is not a regular file")
        if mode & 0o077:
            raise ValueError(f"{path} is readable by group or other users")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 16):
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(descriptor)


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


def _atomic_write_private_key(path: Path, payload: bytes, *, exclusive: bool) -> bool:
    """Atomically publish ``payload`` as a complete 0600 key file."""

    _ensure_private_trust_dir(path.parent)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    descriptor = os.open(temporary, _WRITE_FLAGS, _KEY_FILE_MODE)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            os.fchmod(handle.fileno(), _KEY_FILE_MODE)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if exclusive:
            try:
                os.link(temporary, path, follow_symlinks=False)
            except FileExistsError:
                return False
        else:
            os.replace(temporary, path)
        _sync_directory(path.parent)
        return True
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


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
        return _atomic_write_private_key(path, _new_scope_key_payload(), exclusive=True)

    if stat.S_ISLNK(existing_stat.st_mode) or not stat.S_ISREG(existing_stat.st_mode):
        logger.warning(
            "Refusing to follow or overwrite non-regular prompt-cache scope key path. "
            "event=prompt_cache_scope_key_unsafe_path path=%s",
            path,
        )
        return False

    _ensure_private_trust_dir(path.parent)
    if existing_stat.st_mode & 0o077:
        try:
            descriptor = os.open(path, _READ_FLAGS)
        except OSError:
            return False
        try:
            if stat.S_ISREG(os.fstat(descriptor).st_mode):
                os.fchmod(descriptor, _KEY_FILE_MODE)
        finally:
            os.close(descriptor)

    try:
        existing_bytes = _read_private_regular_file(path)
    except (OSError, ValueError):
        existing_bytes = b""

    if _parse_scope_key_bytes(existing_bytes) is not None:
        return False

    logger.warning(
        "Replacing damaged or empty prompt-cache scope key file atomically. "
        "event=prompt_cache_scope_key_damaged_replaced path=%s",
        path,
    )
    _atomic_write_private_key(path, _new_scope_key_payload(), exclusive=False)
    return True


def load_prompt_cache_scope_key(layout: InstanceLayout | None) -> Optional[bytes]:
    """Read the instance's prompt-cache scope key via a symlink-safe checked 0600 reader."""

    if layout is None:
        return None
    path = layout.trust_prompt_cache_scope_key_path
    try:
        raw_bytes = _read_private_regular_file(path)
    except FileNotFoundError:
        return None
    except ValueError as exc:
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
