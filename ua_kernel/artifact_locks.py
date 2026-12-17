"""Advisory file locking for content-addressed execution artifact stores."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import stat

# Advisory flock file at the artifact store root coordinating put_bytes (LOCK_SH)
# with execution_artifacts_sweep unlink / empty-shard cleanup (LOCK_EX).
ARTIFACT_SWEEP_LOCK_FILENAME = ".artifact_sweep.lock"


class ArtifactIntegrityError(RuntimeError):
    """An immutable artifact no longer matches its trusted reference."""


@contextmanager
def artifact_store_lock(root: Path, *, exclusive: bool) -> Iterator[None]:
    """Coordinate content-addressed artifact writers (``LOCK_SH``) with sweep unlinks (``LOCK_EX``).

    Opens ``<root>/.artifact_sweep.lock`` with ``O_NOFOLLOW`` and verifies it is a
    regular file so symlinks cannot be abused for lock redirection.
    """

    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ARTIFACT_SWEEP_LOCK_FILENAME
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(lock_path, flags, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ArtifactIntegrityError("Artifact sweep lock path is not a regular file.")
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


__all__ = [
    "ARTIFACT_SWEEP_LOCK_FILENAME",
    "ArtifactIntegrityError",
    "artifact_store_lock",
]
