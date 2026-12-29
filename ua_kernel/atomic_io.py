"""Atomic file-write and SHA-256 byte digest primitives (zero project dependencies)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Final
import uuid

# Matches id_generation.RANDOM_ID_SUFFIX_LENGTH (12 hex characters).
_TEMP_SUFFIX_HEX_LENGTH: Final[int] = 12


def sha256_bytes(value: bytes) -> str:
    """Return the lowercase SHA-256 digest of exact bytes."""

    return hashlib.sha256(value).hexdigest()


def atomic_write_bytes(path: Path, content: bytes, *, immutable: bool = False) -> None:
    """Atomically replace one file, optionally making the completed artifact read-only.

    The content is flushed to disk before the rename. A rename can reach the disk before
    the data it names: after a power loss the file then exists under its final name but is
    empty or cut short, and the content it replaced is gone too. The instance configuration
    and its backups are written through here, so that would lose every saved setting.
    """

    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:_TEMP_SUFFIX_HEX_LENGTH]}.tmp")
    try:
        with open(temporary, "wb") as writer:
            writer.write(content)
            writer.flush()
            os.fsync(writer.fileno())  # the content is on disk before the name points at it
        if immutable:
            # Complete permission changes before publication. A failed
            # chmod must not leave a visible record callers treat as committed.
            temporary.chmod(0o444)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = ["atomic_write_bytes", "sha256_bytes"]
