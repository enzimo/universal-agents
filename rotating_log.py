"""Symlink-safe, size-based rotating log writer for runtime-owned log files.

Used by broker-owned hosted MCP sidecar logs (``secure_tool_broker.mcp_hosting_runtime``)
and optional context-engine diagnostics (``custom_agents.context_engine.plugins``).

Every directory hop and file open uses ``dir_fd`` with ``O_NOFOLLOW`` and
``O_NONBLOCK``, verifies single-link regular files via ``fstat``, holds an
exclusive ``flock`` on the opened parent directory across checks, rotation, and
appends, and preserves restrictive file permissions (``0o600`` by default).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import errno
import fcntl
import os
from pathlib import Path
import stat

from access_control import safe_open
from access_control.safe_open import UnsafePath

_LOG_OPEN_FLAGS = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_APPEND
    | os.O_CLOEXEC
    | os.O_NOFOLLOW
    | os.O_NONBLOCK
)


def _validate_limits(max_bytes: int, backup_count: int) -> None:
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}.")
    if backup_count < 0:
        raise ValueError(f"backup_count must be zero or greater, got {backup_count}.")


def _split_target(root: Path, parts: tuple[str, ...]) -> tuple[tuple[str, ...], str, Path]:
    if not parts:
        raise UnsafePath(f"A folder is not a log file: {root}", reason=safe_open.REASON_NOT_REGULAR_FILE)
    for part in parts:
        if part in {"", ".", ".."} or "/" in part or "\x00" in part:
            raise UnsafePath(f"Unsafe log path component: {part!r}", reason=safe_open.REASON_UNSAFE_NAME)
    return parts[:-1], parts[-1], root.joinpath(*parts)


def _require_single_link_regular(info: os.stat_result, shown: Path) -> None:
    if stat.S_ISLNK(info.st_mode):
        raise UnsafePath(f"A link on this path is not followed: {shown}", reason=safe_open.REASON_LINK)
    if not stat.S_ISREG(info.st_mode):
        raise UnsafePath(f"Not a regular file: {shown}", reason=safe_open.REASON_NOT_REGULAR_FILE)
    if info.st_nlink != 1:
        raise UnsafePath(
            f"Files with more than one hard link are not opened: {shown}",
            reason=safe_open.REASON_SEVERAL_LINKS,
        )


def _stat_optional_regular(dir_fd: int, name: str, shown: Path) -> os.stat_result | None:
    try:
        info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise UnsafePath(f"Cannot inspect {shown}: {exc.strerror}", reason=safe_open.REASON_OPEN_FAILED) from exc
    _require_single_link_regular(info, shown)
    return info


def _check_backup_slots(dir_fd: int, name: str, folder_shown: Path, *, backup_count: int) -> None:
    for index in range(1, backup_count + 1):
        backup_name = f"{name}.{index}"
        _stat_optional_regular(dir_fd, backup_name, folder_shown / backup_name)


def _rotate_files(dir_fd: int, name: str, folder_shown: Path, *, backup_count: int) -> None:
    """Rotate ``name`` -> ``name.1`` -> ... -> ``name.<backup_count>`` without following links."""

    _check_backup_slots(dir_fd, name, folder_shown, backup_count=backup_count)
    if _stat_optional_regular(dir_fd, name, folder_shown / name) is None:
        return
    if backup_count == 0:
        try:
            os.unlink(name, dir_fd=dir_fd)
        except FileNotFoundError:
            pass
        return
    oldest = f"{name}.{backup_count}"
    try:
        os.unlink(oldest, dir_fd=dir_fd)
    except FileNotFoundError:
        pass
    for index in range(backup_count - 1, 0, -1):
        src = f"{name}.{index}"
        dst = f"{name}.{index + 1}"
        try:
            os.rename(src, dst, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except FileNotFoundError:
            continue
    os.rename(name, f"{name}.1", src_dir_fd=dir_fd, dst_dir_fd=dir_fd)


def _translate_open_error(exc: OSError, shown: Path) -> UnsafePath:
    if exc.errno == errno.ELOOP:
        return UnsafePath(f"A link on this path is not followed: {shown}", reason=safe_open.REASON_LINK)
    if exc.errno in {errno.ENXIO, errno.EISDIR}:
        return UnsafePath(f"Not a regular file: {shown}", reason=safe_open.REASON_NOT_REGULAR_FILE)
    return UnsafePath(f"Cannot open {shown}: {exc.strerror}", reason=safe_open.REASON_OPEN_FAILED)


def _open_append_fd(dir_fd: int, name: str, shown: Path, *, mode: int) -> int:
    try:
        fd = os.open(name, _LOG_OPEN_FLAGS, mode, dir_fd=dir_fd)
    except OSError as exc:
        raise _translate_open_error(exc, shown) from exc
    try:
        _require_single_link_regular(os.fstat(fd), shown)
        os.fchmod(fd, mode)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _write_all(fd: int, chunk: memoryview) -> None:
    total = 0
    while total < len(chunk):
        written = os.write(fd, chunk[total:])
        if written <= 0:
            raise OSError(errno.EIO, "Short write while appending to rotating log")
        total += written


@contextmanager
def _locked_log_dir(root: Path, folder_parts: tuple[str, ...]) -> Iterator[int]:
    dir_fd = safe_open.open_directory(root, folder_parts, create=True)
    try:
        fcntl.flock(dir_fd, fcntl.LOCK_EX)
        yield dir_fd
    finally:
        os.close(dir_fd)


def prepare_rotating_log(
    root: Path,
    parts: tuple[str, ...],
    *,
    max_bytes: int,
    backup_count: int,
    mode: int = 0o600,
) -> int:
    """Validate and rotate ``root/parts`` if already at ``max_bytes``, returning its current byte offset."""

    _validate_limits(max_bytes, backup_count)
    folder_parts, name, shown = _split_target(root, parts)
    folder_shown = root.joinpath(*folder_parts)
    with _locked_log_dir(root, folder_parts) as dir_fd:
        _check_backup_slots(dir_fd, name, folder_shown, backup_count=backup_count)
        info = _stat_optional_regular(dir_fd, name, shown)
        if info is not None and info.st_size >= max_bytes:
            _rotate_files(dir_fd, name, folder_shown, backup_count=backup_count)
        fd = _open_append_fd(dir_fd, name, shown, mode=mode)
        try:
            return os.fstat(fd).st_size
        finally:
            os.close(fd)


def append_rotating_log(
    root: Path,
    parts: tuple[str, ...],
    data: bytes,
    *,
    max_bytes: int,
    backup_count: int,
    mode: int = 0o600,
) -> int:
    """Append ``data`` to ``root/parts``, rotating at ``max_bytes`` with ``backup_count`` backups."""

    _validate_limits(max_bytes, backup_count)
    folder_parts, name, shown = _split_target(root, parts)
    if not data:
        return 0
    folder_shown = root.joinpath(*folder_parts)
    remaining = memoryview(data)
    with _locked_log_dir(root, folder_parts) as dir_fd:
        while len(remaining) > 0:
            info = _stat_optional_regular(dir_fd, name, shown)
            current_size = info.st_size if info is not None else 0
            if current_size >= max_bytes or (current_size > 0 and current_size + len(remaining) > max_bytes):
                _rotate_files(dir_fd, name, folder_shown, backup_count=backup_count)
            chunk = remaining[:max_bytes]
            fd = _open_append_fd(dir_fd, name, shown, mode=mode)
            try:
                _write_all(fd, chunk)
            finally:
                os.close(fd)
            remaining = remaining[len(chunk) :]
    return len(data)


__all__ = [
    "append_rotating_log",
    "prepare_rotating_log",
]
