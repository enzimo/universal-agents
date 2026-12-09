"""The gateway's cleanup of old chat uploads.

Files people send in any chat app are saved in ``state/uploads`` (a folder per
conversation) and recorded in the gateway database (``gateway_attachments``).
Nothing else deletes them except removing their owner, so without this they
would pile up forever. The gateway deletes uploads older than
``interactive_apps.plugins.builtin.internal_website.settings.attachments.retention_days``
(90 by default; 0 keeps them) when it starts and every ``CLEANUP_INTERVAL`` after:

1. records created before the cutoff, oldest first and in batches, then their
   files. The record goes first, so a file that cannot be removed is left
   without a record, never a record without its file;
2. every file under ``state/uploads`` last changed before the cutoff, which
   also removes files left without a record (by a failed removal, or by
   earlier versions that saved files for sends they then refused), and the
   folders left empty.

The gateway is the only writer of ``state/uploads``. Agents copy an upload into
their own folder to work on it (``custom_tools.user_attachment_tools``), and
those copies are not touched. No link is followed (``old_file_cleanup``,
``access_control.safe_open``).

Administrators change the number of days in Settings > Team
(``assistant_gateway.file_retention``); the next run uses the new number.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import ClassVar, Protocol

from access_control import safe_open
from access_control.safe_open import UnsafePath
from assistant_gateway.attachments import (
    AttachmentCopiesSweepResult,
    sweep_orphaned_attachment_copies,
)
from old_file_cleanup import (
    SECONDS_PER_DAY,
    OldFilesRemoved,
    remove_listed_file,
    remove_old_files,
)
from storage.config import StorageSettings
from storage.gateway_retention import build_gateway_retention_handlers
from storage.retention_rules import RetentionProcess, RetentionSettingGroup, rules_for_owner
from storage.retention_runner import (
    RetentionPassResult,
    ensure_row_retention_run_record,
    run_retention_pass,
)

logger = logging.getLogger(__name__)

CLEANUP_INTERVAL = timedelta(hours=6)
RECORD_BATCH = 500


class UploadRecords(Protocol):
    """The gateway database's upload records (``storage.gateway_state_repository``)."""

    def delete_uploads_created_before(self, cutoff: str, *, uploads_dir: str, limit: int) -> tuple[str, ...]: ...


@dataclass(kw_only=True)
class UploadPruneResult(OldFilesRemoved):
    """What one upload cleanup did."""

    SKIPPED_EVENT: ClassVar[str] = "upload_prune_skipped"

    retention_days: int
    records_removed: int = 0


def prune_uploads(
    *,
    records: UploadRecords,
    uploads_dir: Path,
    retention_days: int,
    now: datetime | None = None,
) -> UploadPruneResult:
    """Delete upload records and files older than ``retention_days``; 0 deletes nothing."""

    result = UploadPruneResult(retention_days=retention_days)
    if retention_days <= 0:
        logger.info("Upload cleanup is turned off. event=upload_prune_disabled retention_days=%s", retention_days)
        return result
    cutoff = (now or datetime.now(timezone.utc)).timestamp() - retention_days * SECONDS_PER_DAY
    root = uploads_dir.expanduser().resolve()
    _remove_old_records(records, root, datetime.fromtimestamp(cutoff, timezone.utc).isoformat(), result)
    _remove_old_files(root, cutoff, result)
    logger.info(
        "Old chat uploads were removed. event=upload_pruned retention_days=%s records_removed=%s "
        "files_removed=%s bytes_removed=%s folders_removed=%s skipped=%s",
        result.retention_days,
        result.records_removed,
        result.files_removed,
        result.bytes_removed,
        result.folders_removed,
        result.skipped,
    )
    return result


def _remove_old_records(records: UploadRecords, root: Path, cutoff: str, result: UploadPruneResult) -> None:
    while True:
        paths = records.delete_uploads_created_before(cutoff, uploads_dir=str(root), limit=RECORD_BATCH)
        result.records_removed += len(paths)
        for path in paths:
            if path:
                remove_listed_file(root, Path(path), result)
        if len(paths) < RECORD_BATCH:
            return


def _remove_old_files(root: Path, cutoff: float, result: UploadPruneResult) -> None:
    try:
        folder = safe_open.open_root(root)
    except UnsafePath:
        return  # nothing uploaded yet
    try:
        remove_old_files(folder, root, cutoff, result)
    finally:
        os.close(folder)


@dataclass(frozen=True)
class GatewayRowRetentionConfig:
    """Configuration for the gateway database's 6-hourly row-retention pass."""

    storage_settings: StorageSettings
    record_path: Path
    grace_state_path: Path
    audit_history_days: int = 90


class UploadRetention:
    """Runs upload cleanup, attachment-copy sweeps, and gateway DB row retention at start and every ``CLEANUP_INTERVAL``.

    ``retention_days`` may change while it runs (Settings > Team); each run
    reads the current number. Crashed temporary copies in ``state/attachment_copies``
    are swept independently whenever ``attachment_copies_dir`` is configured.
    Gateway database row retention runs on the same cadence when ``row_retention``
    is configured, reading the manager's grace state read-only and writing only
    ``state/retention_run_gateway.json``.
    """

    def __init__(
        self,
        *,
        records: UploadRecords,
        uploads_dir: Path,
        retention_days: int,
        interval: timedelta = CLEANUP_INTERVAL,
        attachment_copies_dir: Path | None = None,
        row_retention: GatewayRowRetentionConfig | None = None,
    ) -> None:
        self._records = records
        self._uploads_dir = uploads_dir
        self._attachment_copies_dir = attachment_copies_dir
        self._row_retention = row_retention
        self._interval = interval
        self.retention_days = retention_days

    def ensure_row_retention_record(self, *, now: datetime | None = None) -> None:
        """Create ``state/retention_run_gateway.json`` at gateway start so Status tracks overdue passes."""

        if self._row_retention is None:
            return
        try:
            ensure_row_retention_run_record(
                self._row_retention.record_path,
                owner=RetentionProcess.GATEWAY,
                now=now,
            )
        except OSError:
            logger.exception(
                "The gateway database row-retention record could not be started. "
                "event=row_retention_record_failed path=%s",
                self._row_retention.record_path,
            )

    async def run(self, stop_event: asyncio.Event) -> None:
        self.ensure_row_retention_record()
        while not stop_event.is_set():
            await self.run_once()
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self._interval.total_seconds())
            except TimeoutError:
                pass

    async def run_once(self) -> UploadPruneResult | None:
        result: UploadPruneResult | None = None
        try:
            result = await asyncio.to_thread(
                prune_uploads,
                records=self._records,
                uploads_dir=self._uploads_dir,
                retention_days=self.retention_days,
            )
        except Exception:
            logger.exception(
                "The upload cleanup failed; it runs again later. event=upload_prune_failed uploads_dir=%s",
                self._uploads_dir,
            )
        await self.sweep_attachment_copies()
        await self.run_gateway_row_retention()
        return result

    async def run_gateway_row_retention(self, *, now: datetime | None = None) -> RetentionPassResult | None:
        if self._row_retention is None:
            return None
        cfg = self._row_retention
        try:
            return await asyncio.to_thread(
                run_retention_pass,
                owner=RetentionProcess.GATEWAY,
                rules=rules_for_owner(RetentionProcess.GATEWAY),
                handlers=build_gateway_retention_handlers(cfg.storage_settings),
                group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: cfg.audit_history_days},
                record_path=cfg.record_path,
                grace_state_path=cfg.grace_state_path,
                sqlite_db_path=cfg.storage_settings.sqlite_path,
                now=now,
            )
        except Exception:
            logger.exception(
                "Gateway database row retention failed; it runs again later. "
                "event=store_retention_failed owner=gateway",
            )
            return None

    async def sweep_attachment_copies(self) -> AttachmentCopiesSweepResult | None:
        if self._attachment_copies_dir is None:
            return None
        try:
            return await asyncio.to_thread(
                sweep_orphaned_attachment_copies,
                self._attachment_copies_dir,
            )
        except Exception:
            logger.exception(
                "The orphaned attachment-copy sweep failed; it runs again later. "
                "event=attachment_copies_sweep_failed attachment_copies_dir=%s",
                self._attachment_copies_dir,
            )
            return None


__all__ = [
    "CLEANUP_INTERVAL",
    "GatewayRowRetentionConfig",
    "UploadPruneResult",
    "UploadRecords",
    "UploadRetention",
    "prune_uploads",
]
