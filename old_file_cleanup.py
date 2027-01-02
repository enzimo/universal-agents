"""Remove old files below an opened folder, never following a link.

The trusted cleanups that keep folders from growing forever share these walks:
people's and agents' scratch folders (``storage.scratch_retention``),
the gateway's chat uploads (``assistant_gateway.upload_retention``), saved
tool outputs (``custom_agents.saved_output_retention``) and the files of a removed
person's held conversation artifacts (``remove_listed_file``).

Agents' code can write scratch folders and may plant links in them, so no
walk follows a link: every folder is opened relative to the one before it
with ``O_NOFOLLOW``, and files are removed by name inside the folder that was
opened. Following a planted link could delete files anywhere the process can
write. Three walks:

- ``remove_old_files`` decides file by file by when each was last changed.
  Links, devices, sockets and other unusual entries are left alone and logged
  with the caller's event name (``OldFilesRemoved.SKIPPED_EVENT``).
- ``remove_folder_tree`` deletes one folder that is old as a whole (a saved
  tool result, a research result), with everything in it. A link inside is
  removed as a link; what it points at is never touched.
- ``remove_listed_file`` deletes one file a record names, only when it lies
  inside the given folder.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import logging
import os
import re
import stat
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from ua_kernel import safe_open
from ua_kernel.safe_open import UnsafePath

logger = logging.getLogger(__name__)

SECONDS_PER_DAY = 24 * 60 * 60
# Fixed maximum age (days) for disposable converted-document Markdown caches.
CONVERTED_DOCUMENTS_MAX_AGE_DAYS = 7
# Private staging root prefix and per-conversion lock file for sandboxed document conversion.
CONVERSION_STAGING_PREFIX = "ua-anydoc-"
CONVERSION_STAGING_LOCK_FILENAME = ".conversion.lock"
CONVERSION_STAGING_GRACE_SECONDS = 60.0
# Deeper folders are left alone (and logged); the cleaned trees are shallow.
MAX_DEPTH = 32
FOLDER_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW

SKIPPED_NOT_FILE_OR_FOLDER = "not_a_regular_file_or_folder"
SKIPPED_TOO_DEEP = "too_deep"
SKIPPED_CANNOT_OPEN = "cannot_open"
SKIPPED_CANNOT_REMOVE = "cannot_remove"
SKIPPED_OUTSIDE_FOLDER = "outside_cleaned_folder"
SKIPPED_PROTECTED_ARTIFACT = "protected_artifact"
SKIP_SILENT_REASON = "managed"
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}\Z")


@dataclass
class OldFilesRemoved:
    """What a walk removed and what it left in place.

    With ``dry_run`` the walks remove nothing: they count the files (and
    their bytes) and the whole folders they would remove, with the same
    decisions, so a dry run tells what a real one would delete. Folders that
    a real walk removes only because it emptied them are not counted.
    """

    # Log event for entries left in place; each cleanup names its own.
    SKIPPED_EVENT: ClassVar[str] = "old_file_skipped"

    files_removed: int = 0
    bytes_removed: int = 0
    folders_removed: int = 0
    skipped: int = 0
    protected_kept: int = 0
    dry_run: bool = False
    # Expected skips (links, busy builds) differ from an incomplete filesystem walk.
    failures: int = 0


def retention_cutoff(retention_days: int, now: float | None = None) -> float:
    """The time before which a file is older than ``retention_days``."""

    return (time.time() if now is None else now) - retention_days * SECONDS_PER_DAY


def _handle_skip_decision(
    decision: bool | str, counts: OldFilesRemoved, path: Path
) -> bool:
    """Return True when ``path`` should be skipped; count only genuinely in-use entries in ``protected_kept``."""
    if not decision:
        return False
    if decision != SKIP_SILENT_REASON:
        note_protected_kept(counts, path)
    return True


def remove_old_files(
    folder: int,
    shown: Path,
    cutoff: float,
    counts: OldFilesRemoved,
    *,
    depth: int = 0,
    skip_path: Callable[[Path], bool | str] | None = None,
) -> None:
    """Delete regular files last changed before ``cutoff`` in the open ``folder`` and below it.

    ``shown`` is the folder's path, for logs only. When ``skip_path`` is
    supplied and returns True for an old file or folder, that entry is left in
    place and logged as a protected artifact. A folder below is removed when it
    is empty afterwards and either this walk emptied it or it is itself older
    than the cutoff; ``folder`` itself stays.
    """

    for name in os.listdir(folder):
        try:
            info = os.stat(name, dir_fd=folder, follow_symlinks=False)
        except FileNotFoundError:
            continue  # removed while we looked
        if stat.S_ISREG(info.st_mode):
            remove_file_if_old(folder, name, info, shown, cutoff, counts, skip_path=skip_path)
        elif stat.S_ISDIR(info.st_mode):
            _remove_subfolder(folder, name, info, shown, cutoff, counts, depth=depth, skip_path=skip_path)
        else:
            note_skipped(counts, shown / name, SKIPPED_NOT_FILE_OR_FOLDER)


def remove_folder_tree(
    parent: int,
    name: str,
    shown: Path,
    counts: OldFilesRemoved,
    *,
    first: str | None = None,
    last: str | None = None,
    depth: int = 0,
) -> bool:
    """Delete the folder ``name`` in the open ``parent`` and everything in it; True when it is gone.

    ``shown`` is the folder's path, for logs only. ``first`` names an entry
    to delete before any other, so a reader that finds the folder half
    deleted finds that entry missing first (a saved tool result's
    ``manifest.json``). ``last`` names one to delete after all the others,
    whatever the listing order (a build folder's lock file, which keeps a new
    build out until the rest is gone). A link inside is removed as a link and never
    followed; a link in place of the folder itself is left alone. Regular
    files count as files removed (with their bytes), folders as folders
    removed. When something cannot be removed the folder stays, and the
    entry is logged.
    """

    if depth >= MAX_DEPTH:
        note_skipped(counts, shown, SKIPPED_TOO_DEEP, failed=True)
        return False
    try:
        folder = os.open(name, FOLDER_FLAGS, dir_fd=parent)
    except FileNotFoundError:
        return True
    except OSError as exc:
        note_open_failure(counts, shown, exc)
        return False
    try:
        names = os.listdir(folder)
        if first in names:
            names.remove(first)
            names.insert(0, first)
        if last in names:
            names.remove(last)
            names.append(last)
        for entry in names:
            _remove_entry(folder, entry, shown / entry, counts, depth=depth)
    finally:
        os.close(folder)
    if counts.dry_run:
        counts.folders_removed += 1
        return True
    try:
        os.rmdir(name, dir_fd=parent)
    except FileNotFoundError:
        return True
    except OSError as exc:
        if exc.errno not in {errno.ENOTEMPTY, errno.EEXIST}:
            note_skipped(counts, shown, SKIPPED_CANNOT_REMOVE, failed=True)
        return False  # something could not be removed (logged) or was added meanwhile
    counts.folders_removed += 1
    return True


def _remove_entry(folder: int, name: str, shown: Path, counts: OldFilesRemoved, *, depth: int) -> None:
    try:
        info = os.stat(name, dir_fd=folder, follow_symlinks=False)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(info.st_mode):
        remove_folder_tree(folder, name, shown, counts, depth=depth + 1)
        return
    try:
        # unlink removes the entry itself: a link goes, its target stays.
        if not counts.dry_run:
            os.unlink(name, dir_fd=folder)
    except FileNotFoundError:
        return
    except OSError:
        note_skipped(counts, shown, SKIPPED_CANNOT_REMOVE, failed=True)
        return
    if stat.S_ISREG(info.st_mode):
        counts.files_removed += 1
        counts.bytes_removed += info.st_size


def remove_listed_file(
    root: Path,
    path: Path,
    counts: OldFilesRemoved,
    *,
    skip_path: Callable[[Path], bool | str] | None = None,
) -> None:
    """Delete the regular file a record names, only inside ``root``, then its folder if that is now empty.

    ``root`` is the trusted folder the records' files are kept in (the
    gateway's uploads, conversation artifacts). A path outside it, or one
    through a link, is left alone and logged. A file already gone is not
    counted. ``root`` itself is never removed.
    """

    root = root.expanduser().resolve()
    try:
        parts = Path(os.path.abspath(path)).relative_to(root).parts
    except ValueError:
        note_skipped(counts, path, SKIPPED_OUTSIDE_FOLDER)
        return
    if not parts:
        note_skipped(counts, path, SKIPPED_OUTSIDE_FOLDER)
        return
    if skip_path is not None and _handle_skip_decision(skip_path(root.joinpath(*parts)), counts, root.joinpath(*parts)):
        return
    try:
        info = safe_open.entry_status(root, parts)
        if info is None:
            return  # already gone
        if counts.dry_run:
            if not stat.S_ISREG(info.st_mode):
                raise UnsafePath(f"Not a regular file: {path}", reason=safe_open.REASON_NOT_REGULAR_FILE)
        else:
            safe_open.remove_file(root, parts)
    except UnsafePath as exc:
        if exc.reason != safe_open.REASON_NOT_FOUND:
            note_open_failure(counts, path, exc)
        return
    counts.files_removed += 1
    counts.bytes_removed += info.st_size
    if not counts.dry_run:
        _remove_emptied_folder(root, parts[:-1], counts)


def _remove_emptied_folder(root: Path, parts: tuple[str, ...], counts: OldFilesRemoved) -> None:
    """Remove the folder a listed file was in when that left it empty; ``root`` stays."""

    if not parts:
        return
    try:
        parent = safe_open.open_directory(root, parts[:-1])
    except UnsafePath:
        return
    try:
        os.rmdir(parts[-1], dir_fd=parent)  # only an empty folder, never through a link
    except OSError:
        return  # not empty, or no longer a folder: leave it
    finally:
        os.close(parent)
    counts.folders_removed += 1


def note_skipped(counts: OldFilesRemoved, path: Path, reason: str, *, failed: bool = False) -> None:
    counts.skipped += 1
    counts.failures += int(failed)
    logger.log(
        logging.WARNING if failed else logging.INFO,
        "A cleanup left an entry in place. event=%s reason=%s path=%s", counts.SKIPPED_EVENT, reason, path
    )


def note_protected_kept(counts: OldFilesRemoved, path: Path) -> None:
    """Record an entry intentionally kept because an active reference or hold still protects it."""
    counts.protected_kept += 1
    logger.info(
        "A cleanup kept a referenced or held artifact in place. event=%s reason=%s path=%s",
        counts.SKIPPED_EVENT,
        SKIPPED_PROTECTED_ARTIFACT,
        path,
    )


def remove_artifact_output_path(
    storage_path: str | Path,
    *,
    tool_results_dir: Path | None,
    conversation_artifacts_dir: Path | None,
    counts: OldFilesRemoved,
    manifest_filename: str = "manifest.json",
) -> tuple[bool, str]:
    """Safely remove one tracked artifact file or tool-result folder inside trusted output roots.

    Never follows symlinks and never unlinks paths outside ``tool_results_dir``
    or ``conversation_artifacts_dir``. Returns ``(confirmed_absent, kind)``
    where ``kind`` is ``"tool_result"``, ``"conversation_artifact"``, or
    ``"outside"``.
    """
    raw = str(storage_path or "").strip()
    if not raw:
        return True, "outside"
    target = Path(os.path.abspath(raw))

    if tool_results_dir is not None:
        tool_root = tool_results_dir.expanduser().resolve()
        try:
            rel_tool = target.relative_to(tool_root).parts
        except ValueError:
            rel_tool = ()
        if rel_tool:
            if target.name == manifest_filename and len(rel_tool) >= 2:
                result_dir = target.parent
                result_parts = rel_tool[:-1]
                if not os.path.lexists(result_dir):
                    return True, "tool_result"
                failures_before = counts.failures
                try:
                    parent_fd = (
                        safe_open.open_root(tool_root)
                        if len(result_parts) == 1
                        else safe_open.open_directory(tool_root, result_parts[:-1])
                    )
                except UnsafePath as exc:
                    if exc.reason == safe_open.REASON_NOT_FOUND:
                        return True, "tool_result"
                    note_open_failure(counts, result_dir, exc)
                    return False, "tool_result"
                try:
                    removed = remove_folder_tree(
                        parent_fd,
                        result_parts[-1],
                        result_dir,
                        counts,
                        first=manifest_filename,
                    )
                finally:
                    os.close(parent_fd)
                if not removed or counts.failures > failures_before or os.path.lexists(result_dir):
                    return False, "tool_result"
                if len(result_parts) == 2 and not counts.dry_run:
                    _remove_emptied_folder(tool_root, (result_parts[0],), counts)
                return True, "tool_result"
            if not os.path.lexists(target):
                return True, "tool_result"
            failures_before = counts.failures
            remove_listed_file(tool_root, target, counts)
            return (counts.failures == failures_before and not os.path.lexists(target)), "tool_result"

    if conversation_artifacts_dir is not None:
        conv_root = conversation_artifacts_dir.expanduser().resolve()
        try:
            rel_conv = target.relative_to(conv_root).parts
        except ValueError:
            rel_conv = ()
        if rel_conv:
            if not os.path.lexists(target):
                return True, "conversation_artifact"
            failures_before = counts.failures
            remove_listed_file(conv_root, target, counts)
            return (counts.failures == failures_before and not os.path.lexists(target)), "conversation_artifact"

    if not os.path.lexists(target):
        return True, "outside"
    logger.warning(
        "Refusing to unlink purged artifact outside managed output roots. "
        "event=artifact_purge_path_outside_roots path=%s",
        target,
    )
    return False, "outside"


def remove_converted_document_cache(converted_dir: Path, sha256_hex: str) -> bool:
    """Delete the cached converted-document folder for one SHA-256 digest without following links.

    Returns ``True`` when the cache folder for ``sha256_hex`` is absent (either
    deleted or already missing), and ``False`` when it could not be removed.
    Raises ``ValueError`` if ``sha256_hex`` is not a 64-character hexadecimal digest.
    """

    digest = str(sha256_hex or "").strip().lower()
    if not _SHA256_HEX.fullmatch(digest):
        raise ValueError(f"Invalid SHA-256 hex digest for converted-document cache: {sha256_hex!r}")
    counts = OldFilesRemoved()
    try:
        root_fd = safe_open.open_root(converted_dir)
    except UnsafePath as exc:
        cause = exc.__cause__ if isinstance(exc.__cause__, OSError) else exc
        if cause.errno == errno.ENOENT or exc.reason == safe_open.REASON_NOT_FOUND:
            return True
        note_open_failure(counts, converted_dir, exc)
        return False
    try:
        return remove_folder_tree(root_fd, digest, converted_dir / digest, counts)
    finally:
        os.close(root_fd)


def converted_documents_staging_dir(
    converted_dir: Path | None, *, base_tmp: Path | None = None
) -> Path:
    """Return the deterministic private staging root for sandboxed document conversions.

    Lives under ``TMPDIR`` (outside the instance root so ``code_sandbox`` never
    relaxes its ``is_instance_private`` guard) and is keyed by UID and the
    resolved cache directory so every process of the same instance finds and
    sweeps the same abandoned staging folders.
    """

    tmp_root = Path(os.path.realpath(str(base_tmp) if base_tmp is not None else tempfile.gettempdir()))
    uid = os.getuid()
    if converted_dir is None:
        return tmp_root / f"ua-anydoc-staging-{uid}"
    key = hashlib.sha256(os.path.realpath(str(converted_dir)).encode("utf-8")).hexdigest()[:12]
    return tmp_root / f"ua-anydoc-staging-{uid}-{key}"


def ensure_private_staging_dir(staging_dir: Path) -> Path:
    """Create ``staging_dir`` (mode 0700) and verify it is a real, owner-private directory."""

    try:
        os.mkdir(staging_dir, 0o700)
    except FileExistsError:
        pass
    info = os.lstat(staging_dir)
    if not stat.S_ISDIR(info.st_mode):
        raise PermissionError(f"Document conversion staging path is not a directory: {staging_dir}")
    if info.st_uid != os.getuid():
        raise PermissionError(f"Document conversion staging directory is owned by another user: {staging_dir}")
    if stat.S_IMODE(info.st_mode) & 0o077:
        os.chmod(staging_dir, 0o700)
    return staging_dir


def _try_lock_exclusive_now(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in {errno.EWOULDBLOCK, errno.EAGAIN}:
            return False
        raise
    return True


def _sweep_abandoned_staging_folder(
    parent_fd: int,
    name: str,
    shown: Path,
    *,
    now: float,
    grace_seconds: float,
    counts: OldFilesRemoved,
) -> None:
    """Delete one ``ua-anydoc-*`` staging folder only when no live conversion holds its lock."""

    try:
        folder_fd = os.open(name, FOLDER_FLAGS, dir_fd=parent_fd)
    except FileNotFoundError:
        return
    except OSError as exc:
        note_open_failure(counts, shown, exc)
        return
    try:
        folder_info = os.fstat(folder_fd)
        try:
            lock_fd = os.open(
                CONVERSION_STAGING_LOCK_FILENAME,
                os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=folder_fd,
            )
        except FileNotFoundError:
            # No lock file yet: leave fresh folders alone to avoid racing with startup,
            # and remove older abandoned folders.
            if folder_info.st_mtime < now - grace_seconds:
                remove_folder_tree(parent_fd, name, shown, counts)
            return
        except OSError as exc:
            note_open_failure(counts, shown / CONVERSION_STAGING_LOCK_FILENAME, exc)
            return
        try:
            lock_info = os.fstat(lock_fd)
            if not stat.S_ISREG(lock_info.st_mode) or lock_info.st_nlink != 1:
                note_skipped(counts, shown / CONVERSION_STAGING_LOCK_FILENAME, SKIPPED_NOT_FILE_OR_FOLDER)
                return
            if not _try_lock_exclusive_now(lock_fd):
                return  # A live conversion currently holds this staging folder.
            # If the owner wrote to the lock file, it finished initialization and exited
            # (normally or via crash) without cleaning up, so it can be removed at once.
            # An empty lock file still respects the grace window.
            if lock_info.st_size > 0 or folder_info.st_mtime < now - grace_seconds:
                remove_folder_tree(
                    parent_fd,
                    name,
                    shown,
                    counts,
                    last=CONVERSION_STAGING_LOCK_FILENAME,
                )
        finally:
            os.close(lock_fd)
    finally:
        os.close(folder_fd)


def sweep_converted_documents(
    converted_dir: Path,
    *,
    max_age_days: int = CONVERTED_DOCUMENTS_MAX_AGE_DAYS,
    now: float | None = None,
    staging_dir: Path | None = None,
    staging_grace_seconds: float = CONVERSION_STAGING_GRACE_SECONDS,
    counts: OldFilesRemoved | None = None,
) -> OldFilesRemoved:
    """Remove expired converted-document caches and abandoned converter staging folders.

    Shared by ``team_services.blobs.BlobService.maintain``, manager startup, and
    ``custom_agents.saved_output_retention`` so caches expire and crashed
    conversion work folders are reclaimed even when the maintenance schedule is
    turned off, without ever deleting a folder held by a live conversion.
    """

    moment = time.time() if now is None else now
    result = OldFilesRemoved() if counts is None else counts
    cutoff = retention_cutoff(max_age_days, moment)

    try:
        cache_root_fd = safe_open.open_root(converted_dir)
    except UnsafePath as exc:
        note_open_failure(result, converted_dir, exc)
    else:
        try:
            remove_old_files(cache_root_fd, converted_dir, cutoff, result)
        finally:
            os.close(cache_root_fd)

    resolved_staging = (
        converted_documents_staging_dir(converted_dir)
        if staging_dir is None
        else staging_dir
    )
    try:
        staging_root_fd = safe_open.open_root(resolved_staging)
    except UnsafePath as exc:
        note_open_failure(result, resolved_staging, exc)
        return result
    try:
        root_info = os.fstat(staging_root_fd)
        if root_info.st_uid != os.getuid():
            note_skipped(result, resolved_staging, SKIPPED_CANNOT_OPEN, failed=True)
            return result
        for name in sorted(os.listdir(staging_root_fd)):
            if not name.startswith(CONVERSION_STAGING_PREFIX):
                continue
            try:
                entry_info = os.stat(name, dir_fd=staging_root_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(entry_info.st_mode):
                note_skipped(result, resolved_staging / name, SKIPPED_NOT_FILE_OR_FOLDER)
                continue
            _sweep_abandoned_staging_folder(
                staging_root_fd,
                name,
                resolved_staging / name,
                now=moment,
                grace_seconds=staging_grace_seconds,
                counts=result,
            )
    finally:
        os.close(staging_root_fd)
    return result


def note_open_failure(counts: OldFilesRemoved, path: Path, exc: OSError) -> None:
    """Record expected missing/link races separately from errors that prevent a complete walk."""

    reason = exc.reason if isinstance(exc, UnsafePath) else SKIPPED_CANNOT_OPEN
    cause = exc.__cause__ if isinstance(exc.__cause__, OSError) else exc
    if cause.errno == errno.ENOENT or reason == safe_open.REASON_NOT_FOUND:
        return
    expected = cause.errno in {errno.ELOOP, errno.ENOTDIR} or reason in {
        safe_open.REASON_LINK, safe_open.REASON_NOT_DIRECTORY,
        safe_open.REASON_NOT_REGULAR_FILE, safe_open.REASON_SEVERAL_LINKS,
    }
    note_skipped(counts, path, reason, failed=not expected)


def remove_file_if_old(
    folder: int,
    name: str,
    info: os.stat_result,
    shown: Path,
    cutoff: float,
    counts: OldFilesRemoved,
    *,
    skip_path: Callable[[Path], bool | str] | None = None,
) -> None:
    """Delete the regular file ``name`` in the open ``folder`` (path ``shown``) when ``info`` says it is old."""

    if info.st_mtime >= cutoff:
        return
    if skip_path is not None and _handle_skip_decision(skip_path(shown / name), counts, shown / name):
        return
    try:
        # unlink never follows a link: if the file was swapped for one, the
        # link itself is removed and its target is untouched.
        if not counts.dry_run:
            os.unlink(name, dir_fd=folder)
    except FileNotFoundError:
        return
    except OSError:
        note_skipped(counts, shown / name, SKIPPED_CANNOT_REMOVE, failed=True)
        return
    counts.files_removed += 1
    counts.bytes_removed += info.st_size


def _remove_subfolder(
    folder: int,
    name: str,
    info: os.stat_result,
    shown: Path,
    cutoff: float,
    counts: OldFilesRemoved,
    *,
    depth: int,
    skip_path: Callable[[Path], bool | str] | None = None,
) -> None:
    path = shown / name
    if depth >= MAX_DEPTH:
        note_skipped(counts, path, SKIPPED_TOO_DEEP, failed=True)
        return
    try:
        child = os.open(name, FOLDER_FLAGS, dir_fd=folder)
    except OSError as exc:
        note_open_failure(counts, path, exc)
        return
    removed_before = counts.files_removed + counts.folders_removed
    try:
        remove_old_files(child, path, cutoff, counts, depth=depth + 1, skip_path=skip_path)
        empty = not os.listdir(child)
    finally:
        os.close(child)
    emptied_now = counts.files_removed + counts.folders_removed > removed_before
    if counts.dry_run or not empty or not (emptied_now or info.st_mtime < cutoff):
        return
    if skip_path is not None and _handle_skip_decision(skip_path(path), counts, path):
        return
    try:
        os.rmdir(name, dir_fd=folder)
    except OSError:
        return  # something was added meanwhile, or it is no longer a folder: leave it
    counts.folders_removed += 1


__all__ = [
    "CONVERSION_STAGING_GRACE_SECONDS",
    "CONVERSION_STAGING_LOCK_FILENAME",
    "CONVERSION_STAGING_PREFIX",
    "CONVERTED_DOCUMENTS_MAX_AGE_DAYS",
    "FOLDER_FLAGS",
    "MAX_DEPTH",
    "SECONDS_PER_DAY",
    "SKIPPED_CANNOT_OPEN",
    "SKIPPED_NOT_FILE_OR_FOLDER",
    "SKIPPED_OUTSIDE_FOLDER",
    "SKIPPED_PROTECTED_ARTIFACT",
    "SKIP_SILENT_REASON",
    "OldFilesRemoved",
    "converted_documents_staging_dir",
    "ensure_private_staging_dir",
    "note_protected_kept",
    "note_skipped",
    "note_open_failure",
    "remove_artifact_output_path",
    "remove_converted_document_cache",
    "remove_file_if_old",
    "remove_folder_tree",
    "remove_listed_file",
    "remove_old_files",
    "retention_cutoff",
    "sweep_converted_documents",
]
