"""Open files below a trusted folder without following links.

Agents' code may create symbolic links in the folders it can write, and it runs
at the same time as trusted code. A tool that checks a path and then opens it
by name can therefore be sent somewhere else between the check and the open,
or through a link planted beforehand. The rules here close both:

- a path is opened from a trusted root one component at a time, relative to
  the folder opened before it, with ``O_NOFOLLOW``, so a link anywhere on the
  path fails instead of being followed, whenever it appeared;
- only regular files without multiple links are read; replacement requires
  exactly one link, so a hard link cannot expose or change a file elsewhere;
- new content is written to a new temporary file (``O_EXCL``) in the same
  folder, which then replaces the file in one ``rename``; folders are created
  with ``mkdirat``;
- the temporary file has a name in that same folder, which agents' code can
  swap while the content is written. Putting it in place never follows a link
  at that name: a rename moves the link itself, the hard link of an
  ``exclusive`` write is made with ``follow_symlinks=False``, and the copy made
  where hard links are unsupported reads only a regular file opened with
  ``O_NOFOLLOW``. A swap can therefore put only what agents' code could have
  put in its own folder anyway, never a file from elsewhere.

Why replace by rename: a person's requests can run at the same time (parallel
threads), and two of them may write one file. Writing into the existing file
let a reader see it empty or half written, and two writers could mix their
content. A rename is atomic: readers see the old content or the new, the last
writer to finish wins with its whole content, and a write that fails part way
leaves the file as it was. Only ``exclusive`` writes, which never replace a
file, still create their file in place (``writable_file``).

Callers decide which root and which path are allowed; this module only
guarantees that the file opened is the one below that root. The agent file
library (``custom_tools.file_access``), the broker's staged CLI files
(``secure_tool_broker.task_files``), the gateway workspace browser and the
holding of a removed person's folder (``access_control.held_person_folders``),
the deletion of a removed person's credentials folder
(``secure_tool_broker.credential_state``) and the measuring of people's
stored data (``custom_agents.storage_usage_runtime``) use it.
"""

from __future__ import annotations

import errno
import logging
import os
import secrets
import shutil
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

REASON_NOT_FOUND = "not_found"
REASON_LINK = "link"
REASON_NOT_DIRECTORY = "not_directory"
REASON_NOT_REGULAR_FILE = "not_regular_file"
REASON_SEVERAL_LINKS = "several_links"
REASON_TOO_LARGE = "too_large"
REASON_TOO_DEEP = "too_deep"
REASON_UNSAFE_NAME = "unsafe_name"
REASON_ROOT_UNAVAILABLE = "root_unavailable"
REASON_OPEN_FAILED = "open_failed"
REASON_DESTINATION_EXISTS = "destination_exists"

_DIRECTORY_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
# A planted pipe must not wait for a writer before fstat can reject it.
# O_NONBLOCK leaves regular-file reads unchanged; validate the opened file,
# rather than checking its name before opening it, which would race a rename.
_FILE_READ_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
_FILE_WRITE_FLAGS = os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW
_NEW_FILE_MODE = 0o644
_NEW_DIRECTORY_MODE = 0o777  # narrowed by the process umask, as mkdir does
_COPY_CHUNK = 1024 * 1024
_FALLBACK_COPY_CHUNK = 65536
# Characters of the target's name kept in its temporary file's name, so the
# temporary name stays far below the file system's 255-byte limit.
_TEMPORARY_NAME_HEAD = 40

logger = logging.getLogger(__name__)


class UnsafePath(OSError):
    """A path below a root cannot be opened safely; ``reason`` says why."""

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def _checked_parts(parts: tuple[str, ...]) -> tuple[str, ...]:
    for part in parts:
        if part in {"", ".", ".."} or "/" in part or "\x00" in part:
            raise UnsafePath(f"Unsafe path component: {part!r}", reason=REASON_UNSAFE_NAME)
    return parts


def _display(root: Path, parts: tuple[str, ...]) -> Path:
    return root.joinpath(*parts)


def _is_link(name: str, directory: int) -> bool:
    try:
        return stat.S_ISLNK(os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode)
    except OSError:
        return False


def _open_error(exc: OSError, name: str, directory: int, shown: Path) -> UnsafePath:
    """Translate an ``open`` failure into a reason a person can act on."""

    if exc.errno == errno.ENOENT:
        return UnsafePath(f"Not found: {shown}", reason=REASON_NOT_FOUND)
    # O_NOFOLLOW reports a link as ELOOP, or as ENOTDIR when a folder was expected.
    if exc.errno == errno.ELOOP or (exc.errno == errno.ENOTDIR and _is_link(name, directory)):
        return UnsafePath(f"A link on this path is not followed: {shown}", reason=REASON_LINK)
    if exc.errno == errno.ENOTDIR:
        return UnsafePath(f"Not a folder: {shown}", reason=REASON_NOT_DIRECTORY)
    return UnsafePath(f"Cannot open {shown}: {exc.strerror}", reason=REASON_OPEN_FAILED)


def open_root(root: Path) -> int:
    """Open a trusted root folder. The root itself may be reached through links."""

    try:
        return os.open(root, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY)
    except OSError as exc:
        raise UnsafePath(f"The folder is unavailable: {root}", reason=REASON_ROOT_UNAVAILABLE) from exc


def open_directory(root: Path, parts: tuple[str, ...], *, create: bool = False) -> int:
    """Open ``root/parts`` as a folder without following links; the caller closes it.

    With ``create`` missing folders are made, never through a link.
    """

    parts = _checked_parts(parts)
    current = open_root(root)
    try:
        for index, part in enumerate(parts):
            shown = _display(root, parts[: index + 1])
            if create:
                try:
                    os.mkdir(part, _NEW_DIRECTORY_MODE, dir_fd=current)
                except FileExistsError:
                    pass  # an existing folder is opened below; a link fails there
                except OSError as exc:
                    raise UnsafePath(f"Cannot create {shown}: {exc.strerror}", reason=REASON_OPEN_FAILED) from exc
            try:
                following = os.open(part, _DIRECTORY_FLAGS, dir_fd=current)
            except OSError as exc:
                raise _open_error(exc, part, current, shown) from exc
            os.close(current)
            current = following
        return current
    except BaseException:
        os.close(current)
        raise


def _require_single_link_regular(descriptor: int, shown: Path) -> os.stat_result:
    # Atomic replacement may unlink this already-open inode before fstat.
    # Its descriptor still holds the complete old file and follows no link.
    return _single_link_regular(os.fstat(descriptor), shown, allow_unlinked=True)


def _single_link_regular(
    info: os.stat_result, shown: Path, *, allow_unlinked: bool = False,
) -> os.stat_result:
    if not stat.S_ISREG(info.st_mode):
        raise UnsafePath(f"Not a regular file: {shown}", reason=REASON_NOT_REGULAR_FILE)
    if info.st_nlink != 1 and not (allow_unlinked and info.st_nlink == 0):
        raise UnsafePath(
            f"Files with more than one hard link are not opened: {shown}. Copy it to a new file first.",
            reason=REASON_SEVERAL_LINKS,
        )
    return info


def _split(parts: tuple[str, ...], root: Path) -> tuple[tuple[str, ...], str]:
    if not parts:
        raise UnsafePath(f"A folder is not a file: {root}", reason=REASON_NOT_REGULAR_FILE)
    return parts[:-1], parts[-1]


@contextmanager
def opened_file(root: Path, parts: tuple[str, ...]) -> Iterator[tuple[int, os.stat_result]]:
    """A regular-file read descriptor and status, retained across atomic replacement."""

    folder_parts, name = _split(_checked_parts(parts), root)
    shown = _display(root, parts)
    directory = open_directory(root, folder_parts)
    try:
        try:
            descriptor = os.open(name, _FILE_READ_FLAGS, dir_fd=directory)
        except OSError as exc:
            raise _open_error(exc, name, directory, shown) from exc
    finally:
        os.close(directory)
    try:
        info = _require_single_link_regular(descriptor, shown)
        yield descriptor, info
    finally:
        os.close(descriptor)


@contextmanager
def opened_staged_file(root: Path, parts: tuple[str, ...], *, max_links: int = 2) -> Iterator[tuple[int, os.stat_result]]:
    """Open a regular staging file without following links, allowing up to ``max_links`` hard links.

    Restoring a staged removal links the staging inode back to its target name
    before unlinking the staging name, so a crash between those two calls leaves
    ``st_nlink == 2``.
    """

    folder_parts, name = _split(_checked_parts(parts), root)
    shown = _display(root, parts)
    directory = open_directory(root, folder_parts)
    try:
        try:
            descriptor = os.open(name, _FILE_READ_FLAGS, dir_fd=directory)
        except OSError as exc:
            raise _open_error(exc, name, directory, shown) from exc
    finally:
        os.close(directory)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafePath(f"Not a regular file: {shown}", reason=REASON_NOT_REGULAR_FILE)
        if info.st_nlink > max_links:
            raise UnsafePath(
                f"Files with more than {max_links} hard links are not opened: {shown}.",
                reason=REASON_SEVERAL_LINKS,
            )
        yield descriptor, info
    finally:
        os.close(descriptor)


def read_bytes(root: Path, parts: tuple[str, ...], *, max_bytes: int | None = None) -> bytes:
    """The contents of ``root/parts``; larger than ``max_bytes`` is refused."""

    too_large = UnsafePath(
        f"The file is larger than {max_bytes} bytes: {_display(root, parts)}", reason=REASON_TOO_LARGE
    )
    with opened_file(root, parts) as (descriptor, info):
        if max_bytes is not None and info.st_size > max_bytes:
            raise too_large
        with os.fdopen(os.dup(descriptor), "rb") as reader:
            if max_bytes is None:
                return reader.read()
            data = reader.read(max_bytes + 1)  # it may have grown since the size check
    if len(data) > max_bytes:
        raise too_large
    return data


def entry_status(root: Path, parts: tuple[str, ...]) -> os.stat_result | None:
    """The status of ``root/parts`` itself (a link is reported, not followed); None if missing."""

    if not parts:
        descriptor = open_root(root)
        try:
            return os.fstat(descriptor)
        finally:
            os.close(descriptor)
    folder_parts, name = _split(_checked_parts(parts), root)
    try:
        directory = open_directory(root, folder_parts)
    except UnsafePath as exc:
        if exc.reason == REASON_NOT_FOUND:
            return None
        raise
    try:
        return os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return None
    finally:
        os.close(directory)


@contextmanager
def writable_file(
    root: Path,
    parts: tuple[str, ...],
    *,
    create_directories: bool = False,
    exclusive: bool = False,
    expected_identity: tuple[int, ...] | None = None,
    before_rename: Callable[[], None] | None = None,
    around_rename: Callable[[Callable[[], None]], None] | None = None,
) -> Iterator[BinaryIO]:
    """A binary writer for ``root/parts``: a new file, or new content for an existing one.

    The content goes to a temporary file beside the target that replaces it
    in one rename when the block ends (module docstring). An existing file
    must be a one-link regular file; the new one keeps its mode and owner. A
    block that raises leaves the file as it was and removes the temporary
    file. When ``expected_identity`` is given as ``(st_dev, st_ino)`` or
    ``(st_dev, st_ino, st_size, st_mtime_ns)`` (or ``(-1, -1)`` expecting the
    target not to exist), ``_replacing`` verifies the target did not change
    immediately before renaming. ``before_rename``, when provided, runs after
    ``os.fsync`` and before the rename. ``around_rename``, when provided, wraps
    the identity check and atomic rename/exclusive-link step so callers can hold
    a short database lock only around the commit rather than during disk I/O (C17).

    With ``exclusive`` the file must not exist at all: without ``around_rename``
    it is created and written in its place (``_create_new``); with ``around_rename``
    it is written and fsynced to a sibling temporary file first, then atomically
    linked into place (never overwriting an existing destination) inside
    ``around_rename``.
    """

    folder_parts, name = _split(_checked_parts(parts), root)
    shown = _display(root, parts)
    directory = open_directory(root, folder_parts, create=create_directories)
    try:
        if exclusive and around_rename is None:
            with os.fdopen(_create_new(directory, name, shown), "wb") as writer:
                yield writer
        else:
            with _replacing(
                directory,
                name,
                shown,
                exclusive=exclusive,
                expected_identity=expected_identity,
                before_rename=before_rename,
                around_rename=around_rename,
            ) as writer:
                yield writer
    finally:
        os.close(directory)


def _create_new(directory: int, name: str, shown: Path) -> int:
    """Create ``name`` in ``directory``; anything already there, a link included, is refused."""

    try:
        return os.open(name, _FILE_WRITE_FLAGS | os.O_CREAT | os.O_EXCL, _NEW_FILE_MODE, dir_fd=directory)
    except FileExistsError:
        raise UnsafePath(f"Already exists: {shown}", reason=REASON_OPEN_FAILED) from None
    except OSError as exc:
        raise _open_error(exc, name, directory, shown) from exc


def _replaceable(directory: int, name: str, shown: Path) -> os.stat_result | None:
    """The status of the file a write replaces (None when there is none); refuses what is not replaced.

    A link, a folder or a file with several links keeps its place. The rename
    itself never follows a link: if one is swapped in after this check, the
    rename replaces the link and leaves what it points at alone.
    """

    try:
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _open_error(exc, name, directory, shown) from exc
    if stat.S_ISLNK(info.st_mode):
        raise UnsafePath(f"A link on this path is not followed: {shown}", reason=REASON_LINK)
    return _single_link_regular(info, shown)


@contextmanager
def _replacing(
    directory: int,
    name: str,
    shown: Path,
    *,
    exclusive: bool = False,
    expected_identity: tuple[int, ...] | None = None,
    before_rename: Callable[[], None] | None = None,
    around_rename: Callable[[Callable[[], None]], None] | None = None,
) -> Iterator[BinaryIO]:
    """A writer for a temporary file beside ``name`` that replaces (or exclusively links) it at the end."""

    replaced = None if exclusive else _replaceable(directory, name, shown)
    if exclusive:
        try:
            os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise UnsafePath(f"Already exists: {shown}", reason=REASON_OPEN_FAILED)
    temporary = f".{name[:_TEMPORARY_NAME_HEAD]}.{secrets.token_hex(8)}.tmp"
    try:
        descriptor = os.open(
            temporary, _FILE_WRITE_FLAGS | os.O_CREAT | os.O_EXCL, _NEW_FILE_MODE, dir_fd=directory
        )
    except OSError as exc:
        raise UnsafePath(
            f"Cannot write {shown}: its folder does not allow a new file ({exc.strerror}).",
            reason=REASON_OPEN_FAILED,
        ) from exc
    renamed = False
    try:
        with os.fdopen(descriptor, "wb") as writer:
            if replaced is not None:
                _keep_owner_and_mode(writer.fileno(), replaced, shown)
            yield writer
            writer.flush()
            os.fsync(writer.fileno())  # the content is on disk before the name points at it

        def _do_finalize() -> None:
            nonlocal renamed
            if expected_identity is not None:
                current = _replaceable(directory, name, shown)
                if len(expected_identity) == 4:
                    actual_identity: tuple[int, ...] = (
                        (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
                        if current is not None
                        else (-1, -1, -1, -1)
                    )
                else:
                    actual_identity = (current.st_dev, current.st_ino) if current is not None else (-1, -1)
                if actual_identity != expected_identity:
                    raise UnsafePath(
                        f"Target file {shown} changed concurrently before atomic replacement.",
                        reason=REASON_OPEN_FAILED,
                    )
            if callable(before_rename):
                before_rename()
            if exclusive:
                try:
                    # Never follow a link here. The temporary name sits in a folder agents' code
                    # can write, for as long as the content takes to write. With the default
                    # (follow_symlinks=True, AT_SYMLINK_FOLLOW once a dir_fd is given) a link
                    # swapped in at that name made this call hard-link the file the link pointed
                    # at, anywhere on the file system, into the agent's folder. Without following,
                    # a swapped-in link is itself what gets the new name, as with the rename below.
                    os.link(
                        temporary,
                        name,
                        src_dir_fd=directory,
                        dst_dir_fd=directory,
                        follow_symlinks=False,
                    )
                except FileExistsError as exc:
                    raise UnsafePath(f"Already exists: {shown}", reason=REASON_OPEN_FAILED) from exc
                except OSError as exc:
                    if exc.errno in {errno.EPERM, errno.EOPNOTSUPP, getattr(errno, "ENOTSUP", errno.EOPNOTSUPP)}:
                        # C23: Some filesystems (vfat, exFAT, FUSE/SMB mounts) disallow hard links.
                        # Fall back to O_CREAT|O_EXCL destination creation and copy from the staged temp file.
                        logger.warning(
                            "Hard link unsupported on destination filesystem; falling back to O_EXCL copy. "
                            "event=safe_open_exclusive_link_fallback path=%s errno=%s",
                            shown,
                            exc.errno,
                        )
                        _copy_temporary_exclusive(directory, temporary, name, shown)
                    else:
                        raise UnsafePath(f"Cannot create {shown}: {exc.strerror}", reason=REASON_OPEN_FAILED) from exc
                renamed = True
                _remove_temporary(directory, temporary, shown)
            else:
                try:
                    os.rename(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
                except OSError as exc:
                    raise UnsafePath(f"Cannot replace {shown}: {exc.strerror}", reason=REASON_OPEN_FAILED) from exc
                renamed = True

        if callable(around_rename):
            around_rename(_do_finalize)
        else:
            _do_finalize()
    except BaseException:
        if not renamed:
            _remove_temporary(directory, temporary, shown)
        raise


def _copy_temporary_exclusive(directory: int, temporary: str, name: str, shown: Path) -> None:
    """Fallback for exclusive creation when ``os.link`` is unsupported on the destination mount (C23).

    Linking also fails this way when agents' code swapped a folder in at the temporary name,
    so what is opened there is checked: only a regular file is copied.
    """

    try:
        dst_fd = os.open(
            name, _FILE_WRITE_FLAGS | os.O_CREAT | os.O_EXCL, _NEW_FILE_MODE, dir_fd=directory
        )
    except FileExistsError as exc:
        raise UnsafePath(f"Already exists: {shown}", reason=REASON_OPEN_FAILED) from exc
    except OSError as exc:
        raise UnsafePath(f"Cannot create {shown}: {exc.strerror}", reason=REASON_OPEN_FAILED) from exc
    try:
        # The destination is the regular file created above, so wrapping it cannot fail and
        # the wrapper owns its descriptor from here on. The temporary name is checked after
        # it is opened: agents' code can swap it, and wrapping a descriptor of a folder
        # raises without closing it, which leaked this descriptor and the destination's.
        with os.fdopen(dst_fd, "wb") as writer:
            try:
                src_fd = os.open(temporary, _FILE_READ_FLAGS, dir_fd=directory)
            except OSError as exc:
                raise UnsafePath(
                    f"Cannot read temporary file for {shown}: {exc.strerror}", reason=REASON_OPEN_FAILED
                ) from exc
            try:
                if not stat.S_ISREG(os.fstat(src_fd).st_mode):
                    raise UnsafePath(
                        f"Cannot read temporary file for {shown}: it is no longer a regular file.",
                        reason=REASON_NOT_REGULAR_FILE,
                    )
                while chunk := os.read(src_fd, _FALLBACK_COPY_CHUNK):
                    writer.write(chunk)
            finally:
                os.close(src_fd)
            writer.flush()
            os.fsync(writer.fileno())
    except BaseException:
        _remove_temporary(directory, name, shown)
        raise


def _remove_temporary(directory: int, temporary: str, shown: Path) -> None:
    try:
        os.unlink(temporary, dir_fd=directory)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning(
            "The temporary file of a failed write was left behind. event=safe_open_temporary_left "
            "path=%s temporary=%s error=%s",
            shown,
            temporary,
            exc,
        )


def _keep_owner_and_mode(descriptor: int, replaced: os.stat_result, shown: Path) -> None:
    """Give the new file the replaced file's owner and mode, as a write in place kept them."""

    own = os.fstat(descriptor)
    if (own.st_uid, own.st_gid) != (replaced.st_uid, replaced.st_gid):
        try:
            os.fchown(descriptor, replaced.st_uid, replaced.st_gid)
        except PermissionError as exc:
            logger.warning(
                "The replacement was refused because its owner and group could not be preserved. "
                "event=safe_open_owner_preservation_failed path=%s former_uid=%s former_gid=%s",
                shown,
                replaced.st_uid,
                replaced.st_gid,
            )
            raise UnsafePath(
                f"Cannot replace {shown}: its owner and group cannot be preserved.",
                reason=REASON_OPEN_FAILED,
            ) from exc
    os.fchmod(descriptor, stat.S_IMODE(replaced.st_mode))  # after fchown, which may clear set-id bits


def write_bytes(root: Path, parts: tuple[str, ...], data: bytes, *, create_directories: bool = False) -> int:
    """Write ``data`` to ``root/parts``; returns the number of bytes written."""

    with writable_file(root, parts, create_directories=create_directories) as writer:
        writer.write(data)
    return len(data)


def write_bytes_exclusive(root: Path, parts: tuple[str, ...], data: bytes, *, create_directories: bool = False) -> int:
    """Write ``data`` atomically to ``root/parts`` only if nothing exists there (never following links)."""

    folder_parts, name = _split(_checked_parts(parts), root)
    shown = _display(root, parts)
    directory = open_directory(root, folder_parts, create=create_directories)
    try:
        temporary = f".{name[:_TEMPORARY_NAME_HEAD]}.{secrets.token_hex(8)}.tmp"
        try:
            descriptor = os.open(
                temporary, _FILE_WRITE_FLAGS | os.O_CREAT | os.O_EXCL, _NEW_FILE_MODE, dir_fd=directory
            )
        except OSError as exc:
            raise UnsafePath(
                f"Cannot write {shown}: its folder does not allow a new file ({exc.strerror}).",
                reason=REASON_OPEN_FAILED,
            ) from exc
        try:
            with os.fdopen(descriptor, "wb") as writer:
                writer.write(data)
                writer.flush()
                os.fsync(writer.fileno())
            try:
                os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
            except FileExistsError:
                raise UnsafePath(f"Already exists: {shown}", reason=REASON_DESTINATION_EXISTS) from None
            except OSError as exc:
                raise UnsafePath(f"Cannot write {shown}: {exc.strerror}", reason=REASON_OPEN_FAILED) from exc
        finally:
            _remove_temporary(directory, temporary, shown)
        return len(data)
    finally:
        os.close(directory)


def copy_file(root: Path, parts: tuple[str, ...], destination: Path, *, max_bytes: int | None = None) -> int:
    """Copy ``root/parts`` to a new file at ``destination`` (a trusted path)."""

    with opened_file(root, parts) as (descriptor, info):
        if max_bytes is not None and info.st_size > max_bytes:
            raise UnsafePath(
                f"The file is larger than {max_bytes} bytes: {_display(root, parts)}", reason=REASON_TOO_LARGE
            )
        copied = 0
        created = False
        try:
            with os.fdopen(os.dup(descriptor), "rb") as reader, open(destination, "xb") as writer:
                created = True
                while chunk := reader.read(_COPY_CHUNK):
                    copied += len(chunk)
                    if max_bytes is not None and copied > max_bytes:
                        raise UnsafePath(
                            f"The file grew past {max_bytes} bytes while it was copied: {_display(root, parts)}",
                            reason=REASON_TOO_LARGE,
                        )
                    writer.write(chunk)
        except BaseException:
            if created:
                destination.unlink(missing_ok=True)
            raise
        return copied


def remove_file(
    root: Path, parts: tuple[str, ...], *, expected_identity: tuple[int, int, int, int] | None = None
) -> bool:
    """Remove the regular file ``root/parts`` (never a link, a folder, or a path through a link).

    Returns ``True`` when the file was unlinked and ``False`` when it was kept
    because ``expected_identity`` no longer matched.
    """

    folder_parts, name = _split(_checked_parts(parts), root)
    shown = _display(root, parts)
    directory = open_directory(root, folder_parts)
    try:
        try:
            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError as exc:
            raise UnsafePath(f"Not found: {shown}", reason=REASON_NOT_FOUND) from exc
        if stat.S_ISLNK(info.st_mode):
            raise UnsafePath(f"A link is not removed through this path: {shown}", reason=REASON_LINK)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafePath(f"Not a regular file: {shown}", reason=REASON_NOT_REGULAR_FILE)
        if expected_identity is not None and (
            info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns
        ) != expected_identity:
            return False  # changed after the caller checked its ownership/content
        try:
            os.unlink(name, dir_fd=directory)
        except FileNotFoundError as exc:
            raise UnsafePath(f"Not found: {shown}", reason=REASON_NOT_FOUND) from exc
        return True
    finally:
        os.close(directory)


def move_file(
    root: Path,
    source_parts: tuple[str, ...],
    destination_parts: tuple[str, ...],
    *,
    expected_identity: tuple[int, int, int, int] | None = None,
) -> bool:
    """Move a single-link regular file atomically without following links or overwriting an existing destination.

    Returns ``True`` when the file was renamed and ``False`` when it was left
    in place because ``expected_identity`` no longer matched.
    """

    source_folder, source_name = _split(_checked_parts(source_parts), root)
    destination_folder, destination_name = _split(_checked_parts(destination_parts), root)
    shown = _display(root, source_parts)
    source = open_directory(root, source_folder)
    try:
        try:
            info = os.stat(source_name, dir_fd=source, follow_symlinks=False)
        except FileNotFoundError as exc:
            raise UnsafePath(f"Not found: {shown}", reason=REASON_NOT_FOUND) from exc
        if stat.S_ISLNK(info.st_mode):
            raise UnsafePath(f"A link is not moved through this path: {shown}", reason=REASON_LINK)
        _single_link_regular(info, shown)
        if expected_identity is not None and (
            info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns
        ) != expected_identity:
            return False
        destination = open_directory(root, destination_folder)
        try:
            try:
                os.stat(destination_name, dir_fd=destination, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                target = _display(root, destination_parts)
                raise UnsafePath(f"Already exists: {target}", reason=REASON_DESTINATION_EXISTS)
            try:
                os.rename(source_name, destination_name, src_dir_fd=source, dst_dir_fd=destination)
            except FileNotFoundError as exc:
                raise UnsafePath(f"Not found: {shown}", reason=REASON_NOT_FOUND) from exc
            except OSError as exc:
                target = _display(root, destination_parts)
                raise UnsafePath(f"Cannot move {shown} to {target}: {exc.strerror}", reason=REASON_OPEN_FAILED) from exc
            return True
        finally:
            os.close(destination)
    finally:
        os.close(source)


def restore_staged_file(
    root: Path,
    staging_parts: tuple[str, ...],
    target_parts: tuple[str, ...],
    *,
    expected_device: int,
    expected_inode: int,
) -> None:
    """Restore a staged regular file to ``target_parts`` without following links or overwriting anything.

    Uses ``os.link`` followed by ``os.unlink`` of the staging name so an
    existing target entry (file, link, or folder) always fails atomically with
    ``REASON_DESTINATION_EXISTS`` and is never overwritten.
    """

    staging_folder, staging_name = _split(_checked_parts(staging_parts), root)
    target_folder, target_name = _split(_checked_parts(target_parts), root)
    shown_staging = _display(root, staging_parts)
    shown_target = _display(root, target_parts)
    source = open_directory(root, staging_folder)
    try:
        try:
            info = os.stat(staging_name, dir_fd=source, follow_symlinks=False)
        except FileNotFoundError as exc:
            raise UnsafePath(f"Not found: {shown_staging}", reason=REASON_NOT_FOUND) from exc
        if stat.S_ISLNK(info.st_mode):
            raise UnsafePath(f"A link is not restored as a staged file: {shown_staging}", reason=REASON_LINK)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafePath(f"Not a regular file: {shown_staging}", reason=REASON_NOT_REGULAR_FILE)
        if (info.st_dev, info.st_ino) != (expected_device, expected_inode):
            raise UnsafePath(
                f"Staged file identity does not match: {shown_staging}",
                reason=REASON_OPEN_FAILED,
            )
        destination = open_directory(root, target_folder)
        try:
            try:
                os.link(
                    staging_name,
                    target_name,
                    src_dir_fd=source,
                    dst_dir_fd=destination,
                    follow_symlinks=False,
                )
            except FileExistsError:
                raise UnsafePath(f"Already exists: {shown_target}", reason=REASON_DESTINATION_EXISTS) from None
            except OSError as exc:
                raise UnsafePath(
                    f"Cannot restore {shown_target}: {exc.strerror}", reason=REASON_OPEN_FAILED
                ) from exc
        finally:
            os.close(destination)
        try:
            os.unlink(staging_name, dir_fd=source)
        except FileNotFoundError:
            pass
    finally:
        os.close(source)


def move_directory(
    source_root: Path,
    source_parts: tuple[str, ...],
    destination_root: Path,
    destination_parts: tuple[str, ...],
) -> None:
    """Move the folder ``source_root/source_parts`` to ``destination_root/destination_parts`` in one rename.

    Both parent folders are opened without following links (the destination's
    are created), the source must be a real folder, not a link, and the move
    is a single ``rename`` of the folder entry, so nothing inside the folder
    is opened or followed and a link planted inside moves as a link. The
    destination must not exist, or be an empty folder. Both roots must be on
    the same file system.
    """

    source_folder, source_name = _split(_checked_parts(source_parts), source_root)
    destination_folder, destination_name = _split(_checked_parts(destination_parts), destination_root)
    shown = _display(source_root, source_parts)
    source = open_directory(source_root, source_folder)
    try:
        try:
            info = os.stat(source_name, dir_fd=source, follow_symlinks=False)
        except FileNotFoundError as exc:
            raise UnsafePath(f"Not found: {shown}", reason=REASON_NOT_FOUND) from exc
        if stat.S_ISLNK(info.st_mode):
            raise UnsafePath(f"A link is not moved as a folder: {shown}", reason=REASON_LINK)
        if not stat.S_ISDIR(info.st_mode):
            raise UnsafePath(f"Not a folder: {shown}", reason=REASON_NOT_DIRECTORY)
        destination = open_directory(destination_root, destination_folder, create=True)
        try:
            os.rename(source_name, destination_name, src_dir_fd=source, dst_dir_fd=destination)
        except OSError as exc:
            target = _display(destination_root, destination_parts)
            reason = REASON_DESTINATION_EXISTS if exc.errno in {errno.ENOTEMPTY, errno.EEXIST} else REASON_OPEN_FAILED
            raise UnsafePath(f"Cannot move {shown} to {target}: {exc.strerror}", reason=reason) from exc
        finally:
            os.close(destination)
    finally:
        os.close(source)


def remove_directory(root: Path, parts: tuple[str, ...]) -> bool:
    """Delete the folder ``root/parts`` and everything in it; False when it does not exist.

    The parent folders are opened without following links and the folder must
    be a real folder: a link in its place is refused, not removed, so the
    caller hears about it. The removal walks by file descriptor
    (``shutil.rmtree`` with ``dir_fd``), so a link inside is deleted as a link
    and what it points at is never touched.
    """

    if not shutil.rmtree.avoids_symlink_attacks:
        # Every supported platform walks by descriptor; refuse rather than risk following a link.
        raise RuntimeError("This platform cannot delete a folder without following links.")
    folder_parts, name = _split(_checked_parts(parts), root)
    shown = _display(root, parts)
    try:
        directory = open_directory(root, folder_parts)
    except UnsafePath as exc:
        if exc.reason == REASON_NOT_FOUND:
            return False
        raise
    try:
        try:
            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(info.st_mode):
            raise UnsafePath(f"A link is not deleted as a folder: {shown}", reason=REASON_LINK)
        if not stat.S_ISDIR(info.st_mode):
            raise UnsafePath(f"Not a folder: {shown}", reason=REASON_NOT_DIRECTORY)
        shutil.rmtree(name, dir_fd=directory)
        return True
    finally:
        os.close(directory)

# Measurement fails rather than returning a partial size beyond this depth.
FOLDER_BYTES_MAX_DEPTH = 64


def folder_bytes(root: Path, parts: tuple[str, ...] = ()) -> int:
    """Total size in bytes of the regular files in ``root/parts`` and below; 0 when it does not exist.

    Each folder is opened relative to the one before it with ``O_NOFOLLOW``,
    so a link, or a folder swapped for one while the walk runs, is never
    followed and nothing outside the folder is counted. Links, devices and
    other entries count nothing; a file with several hard links counts in
    full each time it is seen. Unreadable entries and folders deeper than
    ``FOLDER_BYTES_MAX_DEPTH`` fail the measurement instead of returning a
    partial total. For measuring, not for deciding access.
    """

    try:
        directory = open_directory(root, parts)
    except UnsafePath as exc:
        if exc.reason == REASON_NOT_FOUND or (
            exc.reason == REASON_ROOT_UNAVAILABLE and isinstance(exc.__cause__, FileNotFoundError)
        ):
            return 0
        raise
    try:
        return _folder_bytes(directory, depth=0)
    finally:
        os.close(directory)


def _folder_bytes(directory: int, *, depth: int) -> int:
    total = 0
    for name in os.listdir(directory):
        try:
            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            continue  # removed while listing
        if stat.S_ISREG(info.st_mode):
            total += info.st_size
        elif stat.S_ISDIR(info.st_mode):
            if depth >= FOLDER_BYTES_MAX_DEPTH:
                raise UnsafePath(f"Folder measurement is too deep: {name}", reason=REASON_TOO_DEEP)
            try:
                child = os.open(name, _DIRECTORY_FLAGS, dir_fd=directory)
            except OSError as exc:
                if exc.errno in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}:
                    continue  # removed, or replaced by a link or file, since the listing
                raise
            try:
                total += _folder_bytes(child, depth=depth + 1)
            finally:
                os.close(child)
    return total


def list_directory(root: Path, parts: tuple[str, ...]) -> list[tuple[str, os.stat_result]]:
    """Entries of the folder ``root/parts`` with their own status (links not followed)."""

    directory = open_directory(root, parts)
    try:
        entries: list[tuple[str, os.stat_result]] = []
        for name in os.listdir(directory):
            try:
                entries.append((name, os.stat(name, dir_fd=directory, follow_symlinks=False)))
            except OSError:
                continue  # removed while listing
        return entries
    finally:
        os.close(directory)


__all__ = [
    "FOLDER_BYTES_MAX_DEPTH",
    "REASON_DESTINATION_EXISTS",
    "REASON_LINK",
    "REASON_NOT_DIRECTORY",
    "REASON_NOT_FOUND",
    "REASON_NOT_REGULAR_FILE",
    "REASON_OPEN_FAILED",
    "REASON_ROOT_UNAVAILABLE",
    "REASON_SEVERAL_LINKS",
    "REASON_TOO_LARGE",
    "REASON_TOO_DEEP",
    "REASON_UNSAFE_NAME",
    "UnsafePath",
    "copy_file",
    "entry_status",
    "folder_bytes",
    "list_directory",
    "move_directory",
    "move_file",
    "open_directory",
    "open_root",
    "opened_file",
    "opened_staged_file",
    "read_bytes",
    "remove_directory",
    "remove_file",
    "restore_staged_file",
    "writable_file",
    "write_bytes",
    "write_bytes_exclusive",
]
