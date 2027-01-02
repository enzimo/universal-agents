"""Link-safe maintenance cleanup for finished ``runtime/team-import/review`` folders.

Kept as a leaf module inside ``team_transfer`` so manager maintenance
(``custom_agents.internal_improvement_runtime``) can invoke it without creating
an import cycle with ``team_transfer.schedules`` / ``team_transfer.service``.
"""

from __future__ import annotations

from dataclasses import dataclass
import errno
import fcntl
import logging
import os
from pathlib import Path
import stat
from typing import ClassVar

from ua_kernel import safe_open
from ua_kernel.safe_open import UnsafePath
from old_file_cleanup import (
    FOLDER_FLAGS,
    MAX_DEPTH,
    SKIPPED_NOT_FILE_OR_FOLDER,
    SKIPPED_TOO_DEEP,
    OldFilesRemoved,
    note_open_failure,
    note_skipped,
    remove_folder_tree,
    retention_cutoff,
)
from ua_kernel.instance_layout import (
    RUNTIME_DIRNAME,
    TEAM_IMPORT_DIRNAME,
    TEAM_IMPORT_MARKER_FILENAME,
    TEAM_IMPORT_REVIEW_DIRNAME,
    InstanceLayout,
)

logger = logging.getLogger(__name__)

TEAM_IMPORT_REVIEW_RETENTION_DAYS = 30
_LOCK_OPEN_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
_SKIPPED_IMPORT_IN_PROGRESS = "import_in_progress"
_SKIPPED_LOCKED = "import_locked"


@dataclass(kw_only=True)
class TeamImportReviewPruneResult(OldFilesRemoved):
    """What one cleanup of finished ``runtime/team-import/review`` folders removed."""

    SKIPPED_EVENT: ClassVar[str] = "team_import_review_prune_skipped"

    retention_days: int = TEAM_IMPORT_REVIEW_RETENTION_DAYS
    reviews_removed: int = 0

    def instruction_sentence(self) -> str:
        """One sentence for InternalImprovementAgent's run instructions."""

        if self.retention_days <= 0:
            return "Finished team-import review cleanup is turned off."
        return (
            f"Before this review, trusted maintenance removed {self.reviews_removed} finished "
            f"team-import review folders ({self.files_removed} files, {self.bytes_removed} bytes) "
            f"older than {self.retention_days} days after their import receipt and left "
            f"{self.skipped} active, locked, or unusual entries in place."
        )


def _open_import_dir(layout: InstanceLayout, result: TeamImportReviewPruneResult) -> int | None:
    try:
        return safe_open.open_directory(layout.root, (RUNTIME_DIRNAME, TEAM_IMPORT_DIRNAME))
    except UnsafePath as exc:
        if exc.reason == safe_open.REASON_NOT_FOUND or (
            exc.reason == safe_open.REASON_ROOT_UNAVAILABLE and isinstance(exc.__cause__, FileNotFoundError)
        ):
            return None
        note_open_failure(result, layout.team_import_dir, exc)
        return None


def _open_review_dir(
    import_fd: int, review_dir: Path, result: TeamImportReviewPruneResult
) -> int | None:
    try:
        return os.open(TEAM_IMPORT_REVIEW_DIRNAME, FOLDER_FLAGS, dir_fd=import_fd)
    except FileNotFoundError:
        return None
    except OSError as exc:
        note_open_failure(result, review_dir, exc)
        return None


def _receipt_is_ready(
    import_fd: int,
    layout: InstanceLayout,
    cutoff: float,
    result: TeamImportReviewPruneResult,
) -> bool:
    """True only when no import is in progress and receipt.json is a regular file older than ``cutoff``."""

    try:
        os.stat(TEAM_IMPORT_MARKER_FILENAME, dir_fd=import_fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    except OSError as exc:
        note_open_failure(result, layout.team_import_marker_path, exc)
        return False
    else:
        note_skipped(result, layout.team_import_marker_path, _SKIPPED_IMPORT_IN_PROGRESS)
        return False

    try:
        receipt_info = os.stat(
            layout.team_import_receipt_path.name, dir_fd=import_fd, follow_symlinks=False
        )
    except FileNotFoundError:
        return False
    except OSError as exc:
        note_open_failure(result, layout.team_import_receipt_path, exc)
        return False

    if not stat.S_ISREG(receipt_info.st_mode):
        note_skipped(result, layout.team_import_receipt_path, SKIPPED_NOT_FILE_OR_FOLDER)
        return False
    return receipt_info.st_mtime < cutoff


def _try_lock_import_file(
    import_fd: int, lock_path: Path, result: TeamImportReviewPruneResult
) -> tuple[bool, int | None]:
    """Acquire non-blocking flock on existing ``import.lock`` without following links or blocking on FIFOs."""

    try:
        lock_fd = os.open(lock_path.name, _LOCK_OPEN_FLAGS, dir_fd=import_fd)
    except FileNotFoundError:
        return True, None
    except OSError as exc:
        if exc.errno == errno.ENXIO:
            note_skipped(result, lock_path, SKIPPED_NOT_FILE_OR_FOLDER)
        else:
            note_open_failure(result, lock_path, exc)
        return False, None
    try:
        info = os.fstat(lock_fd)
        if not stat.S_ISREG(info.st_mode):
            note_skipped(result, lock_path, SKIPPED_NOT_FILE_OR_FOLDER)
            os.close(lock_fd)
            return False, None
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock_fd)
        note_skipped(result, lock_path, _SKIPPED_LOCKED)
        return False, None
    except OSError as exc:
        os.close(lock_fd)
        note_open_failure(result, lock_path, exc)
        return False, None
    return True, lock_fd


def _latest_folder_mtime(
    parent_fd: int,
    name: str,
    shown: Path,
    result: TeamImportReviewPruneResult,
    *,
    depth: int = 0,
) -> float | None:
    """Latest mtime across ``name`` and its subtree, or ``None`` if any entry cannot be safely inspected."""

    if depth >= MAX_DEPTH:
        note_skipped(result, shown, SKIPPED_TOO_DEEP, failed=True)
        return None
    try:
        folder_fd = os.open(name, FOLDER_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        note_open_failure(result, shown, exc)
        return None
    try:
        latest = os.fstat(folder_fd).st_mtime
        for entry_name in os.listdir(folder_fd):
            entry_path = shown / entry_name
            try:
                info = os.stat(entry_name, dir_fd=folder_fd, follow_symlinks=False)
            except OSError as exc:
                note_open_failure(result, entry_path, exc)
                return None
            if stat.S_ISDIR(info.st_mode):
                child_mtime = _latest_folder_mtime(
                    folder_fd, entry_name, entry_path, result, depth=depth + 1
                )
                if child_mtime is None:
                    return None
                latest = max(latest, child_mtime)
            else:
                latest = max(latest, info.st_mtime)
        return latest
    except OSError as exc:
        note_open_failure(result, shown, exc)
        return None
    finally:
        os.close(folder_fd)


def _sweep_review_entries(
    review_fd: int,
    review_dir: Path,
    cutoff: float,
    result: TeamImportReviewPruneResult,
) -> None:
    for name in os.listdir(review_fd):
        entry_path = review_dir / name
        try:
            info = os.stat(name, dir_fd=review_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError as exc:
            note_open_failure(result, entry_path, exc)
            continue
        if not stat.S_ISDIR(info.st_mode):
            note_skipped(result, entry_path, SKIPPED_NOT_FILE_OR_FOLDER)
            continue
        latest_mtime = _latest_folder_mtime(review_fd, name, entry_path, result)
        if latest_mtime is None or latest_mtime >= cutoff:
            continue
        if remove_folder_tree(review_fd, name, entry_path, result):
            result.reviews_removed += 1


def prune_finished_team_import_reviews(
    layout: InstanceLayout,
    *,
    retention_days: int = TEAM_IMPORT_REVIEW_RETENTION_DAYS,
    now: float | None = None,
) -> TeamImportReviewPruneResult:
    """Remove finished ``runtime/team-import/review`` folders older than ``retention_days`` after receipt.

    Preserves all review folders when no receipt exists, when ``in-progress.json`` exists,
    when ``receipt.json`` is newer than ``retention_days``, when an active import or review
    lock is held, or when any file inside a review folder was modified within ``retention_days``.
    Never follows symlinks or deletes anything outside ``layout.team_import_review_dir``.
    """

    result = TeamImportReviewPruneResult(retention_days=retention_days)
    if retention_days <= 0:
        logger.info(
            "Team-import review cleanup is turned off. event=team_import_review_prune_disabled retention_days=%s",
            retention_days,
        )
        return result
    import_fd = _open_import_dir(layout, result)
    if import_fd is None:
        return result
    try:
        review_dir = layout.team_import_review_dir
        review_fd = _open_review_dir(import_fd, review_dir, result)
        if review_fd is None:
            return result
        cutoff = retention_cutoff(retention_days, now)
        lock_fd: int | None = None
        try:
            if not _receipt_is_ready(import_fd, layout, cutoff, result):
                return result
            try:
                fcntl.flock(review_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                note_skipped(result, review_dir, _SKIPPED_LOCKED)
                return result
            except OSError as exc:
                note_open_failure(result, review_dir, exc)
                return result
            locked, lock_fd = _try_lock_import_file(import_fd, layout.team_import_lock_path, result)
            if not locked:
                return result
            if not _receipt_is_ready(import_fd, layout, cutoff, result):
                return result
            _sweep_review_entries(review_fd, review_dir, cutoff, result)
        finally:
            if lock_fd is not None:
                os.close(lock_fd)
            os.close(review_fd)
    finally:
        os.close(import_fd)
    logger.info(
        "Old finished team-import review folders were pruned. event=team_import_reviews_pruned "
        "retention_days=%s reviews_removed=%s files_removed=%s bytes_removed=%s folders_removed=%s skipped=%s",
        result.retention_days,
        result.reviews_removed,
        result.files_removed,
        result.bytes_removed,
        result.folders_removed,
        result.skipped,
    )
    return result


__all__ = [
    "TEAM_IMPORT_REVIEW_RETENTION_DAYS",
    "TeamImportReviewPruneResult",
    "prune_finished_team_import_reviews",
]
