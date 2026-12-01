"""Execution control-plane run-attempt pruning and mark-and-sweep artifact cleanup (#10).

Implements the two execution retention rules declared in ``storage.retention_rules``:

- ``execution_run_attempts``: prunes terminal run attempts older than the configured
  retention period (default 60 days) while never deleting active, pending, claimed,
  starting, running, or leased attempts.
- ``execution_artifacts_sweep``: marks every ``storage_key`` referenced by any of
  the 8 execution tables (``execution_code_artifacts``,
  ``execution_build_attestations``, ``execution_revisions``,
  ``execution_ssh_interactions``, ``execution_automation_jobs``,
  ``execution_run_attempts``, ``execution_managed_services``,
  ``execution_interactive_sessions``) and sweeps unreferenced regular files under
  ``state/execution_artifacts`` whose mtime is older than ``mark_started_at - 24h``.

Safety invariants:
- **Fail-closed mark phase (C03)**: if any regular artifact file exists on disk and
  any of the 8 execution tables is missing, unreadable, or contains unparseable JSON,
  the sweep aborts with ``RuntimeError`` and unlinks zero files.
- **Dedup reuse race guard (C01)**: ``mark_started_at`` is captured *before* scanning
  the database tables; only files with ``st_mtime < mark_started_at - 24h`` are
  eligible, and ``safe_open.remove_file`` re-checks ``(st_dev, st_ino, st_mtime_ns,
  st_ctime_ns)`` at unlink time so a concurrent ``FilesystemArtifactStore.put_bytes``
  dedup refresh (``os.utime``) prevents deletion.
- **No symlink traversal**: every directory walk and unlink uses ``O_NOFOLLOW`` via
  ``access_control.safe_open``; symlinks are logged and skipped, never followed or
  removed, and empty shard directories are cleaned up atomically with ``os.rmdir``.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from access_control import safe_open
from runtime_hosting.artifacts import artifact_store_lock
from runtime_hosting.execution_contracts import TERMINAL_RUN_ATTEMPT_STATUSES
from storage.config import StorageSettings
from storage.retention_runner import (
    RetentionRuleContext,
    RetentionRuleHandler,
    RetentionRuleOutcome,
    connect_for_retention,
    storage_dialect,
    table_exists,
)
from storage.sql_dialect import SqlDialect

logger = logging.getLogger(__name__)

# 24-hour mtime safety window for in-flight/reused execution artifacts (C01).
EXECUTION_ARTIFACT_MTIME_SAFETY_SECONDS = 24 * 3600

# All 8 execution tables that can hold ArtifactReferenceV1 objects (C03).
EXECUTION_ARTIFACT_REFERENCE_TABLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("execution_code_artifacts", ("record_json",)),
    ("execution_build_attestations", ("record_json",)),
    ("execution_revisions", ("record_json",)),
    ("execution_ssh_interactions", ("record_json", "delegation_json")),
    ("execution_automation_jobs", ("record_json",)),
    ("execution_run_attempts", ("record_json",)),
    ("execution_managed_services", ("record_json",)),
    ("execution_interactive_sessions", ("record_json",)),
)

TERMINAL_ATTEMPT_STATUS_VALUES: tuple[str, ...] = tuple(
    sorted(status.value for status in TERMINAL_RUN_ATTEMPT_STATUSES)
)

_DIR_NOFOLLOW_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW


@dataclass(frozen=True)
class _DiskArtifact:
    parts: tuple[str, str, str]
    storage_key: str
    size_bytes: int
    mtime: float
    identity: tuple[int, int, int, int]


def build_execution_retention_handlers(
    settings: StorageSettings,
    *,
    artifacts_dir: Path,
) -> dict[str, RetentionRuleHandler]:
    """Return handlers for ``execution_run_attempts`` and ``execution_artifacts_sweep``."""

    resolved_dir = Path(artifacts_dir)
    return {
        "execution_run_attempts": lambda ctx: _prune_execution_run_attempts(settings, ctx),
        "execution_artifacts_sweep": lambda ctx: _sweep_execution_artifacts(settings, resolved_dir, ctx),
    }


def _placeholders(dialect: SqlDialect, count: int) -> str:
    return ", ".join([dialect.bind] * count)


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _empty_outcome(ctx: RetentionRuleContext) -> RetentionRuleOutcome:
    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table=ctx.rule.table,
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        dry_run=ctx.dry_run,
    )


def _prune_execution_run_attempts(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Prune terminal ``execution_run_attempts`` older than cutoff; never prune active/pending/leased."""

    dialect = storage_dialect(settings)
    p = dialect.bind
    status_in = _placeholders(dialect, len(TERMINAL_ATTEMPT_STATUS_VALUES))
    scan_limit = max(ctx.batch_size, 500)
    cursor_scheduled = ""
    cursor_run_id = ""
    total_rows = 0
    more_remaining = False
    batches = 0

    while True:
        if batches > 0 and ctx.budget_exhausted():
            more_remaining = True
            break
        # Scan terminal run attempts on a read connection; open a write transaction only when deleting (F2, F5).
        with connect_for_retention(settings) as read_conn:
            if not table_exists(read_conn, dialect, "execution_run_attempts"):
                return _empty_outcome(ctx)
            rows = read_conn.execute(
                f"SELECT run_id, scheduled_for_utc, record_json FROM execution_run_attempts "
                f"WHERE status IN ({status_in}) "
                f"AND lease_owner IS NULL "
                f"AND scheduled_for_utc < {p} "
                f"AND (scheduled_for_utc > {p} OR (scheduled_for_utc = {p} AND run_id > {p})) "
                f"ORDER BY scheduled_for_utc ASC, run_id ASC LIMIT {p}",
                (
                    *TERMINAL_ATTEMPT_STATUS_VALUES,
                    ctx.cutoff_iso,
                    cursor_scheduled,
                    cursor_scheduled,
                    cursor_run_id,
                    scan_limit,
                ),
            ).fetchall()
        if not rows:
            break
        cursor_scheduled = str(rows[-1][1] or "")
        cursor_run_id = str(rows[-1][0] or "")

        eligible_ids: list[str] = []
        for row in rows:
            run_id = row[0]
            scheduled_for_utc = row[1]
            record_json = row[2]
            finished_dt: datetime | None = None
            if isinstance(record_json, str) and record_json:
                try:
                    doc = json.loads(record_json)
                except (TypeError, ValueError):
                    doc = None
                if isinstance(doc, dict):
                    finished_dt = _parse_iso_utc(doc.get("finished_at_utc"))
            effective_dt = finished_dt or _parse_iso_utc(scheduled_for_utc)
            if effective_dt is None or effective_dt >= ctx.cutoff:
                continue
            eligible_ids.append(str(run_id))

        if ctx.dry_run:
            total_rows += len(eligible_ids)
        elif eligible_ids:
            with connect_for_retention(settings) as conn:
                conn.begin_write()
                for i in range(0, len(eligible_ids), 200):
                    chunk = eligible_ids[i : i + 200]
                    cur = conn.execute(
                        f"DELETE FROM execution_run_attempts "
                        f"WHERE run_id IN ({_placeholders(dialect, len(chunk))})",
                        tuple(chunk),
                    )
                    total_rows += int(cur.rowcount or 0)
                conn.commit()
        batches += 1
        if len(rows) < scan_limit:
            break

    oldest = None
    with connect_for_retention(settings) as conn:
        if table_exists(conn, dialect, "execution_run_attempts"):
            row = conn.execute("SELECT MIN(scheduled_for_utc) FROM execution_run_attempts").fetchone()
            if row and row[0] is not None:
                oldest = str(row[0])

    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table="execution_run_attempts",
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        rows=total_rows,
        dry_run=ctx.dry_run,
        oldest_kept=oldest,
        more_remaining=more_remaining and not ctx.dry_run,
    )


def _extract_storage_keys(node: Any, keys: set[str]) -> None:
    """Recursively collect every ``storage_key`` string from a decoded JSON value."""

    if isinstance(node, dict):
        raw_key = node.get("storage_key")
        if isinstance(raw_key, str) and raw_key.strip():
            keys.add(raw_key.strip().lstrip("/"))
        for value in node.values():
            if isinstance(value, (dict, list)):
                _extract_storage_keys(value, keys)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                _extract_storage_keys(item, keys)


def _collect_referenced_storage_keys(settings: StorageSettings) -> set[str]:
    """Read all 8 execution tables and return every referenced artifact ``storage_key``.

    Fails closed (raises ``RuntimeError``) if any of the 8 tables is missing,
    cannot be queried, or contains invalid JSON (C03).
    """

    dialect = storage_dialect(settings)
    referenced: set[str] = set()
    with connect_for_retention(settings) as conn:
        for table, columns in EXECUTION_ARTIFACT_REFERENCE_TABLES:
            if not table_exists(conn, dialect, table):
                raise RuntimeError(
                    f"Execution artifact sweep aborted fail-closed: required table {table!r} "
                    "is missing while artifact files exist on disk."
                )
            col_sql = ", ".join(columns)
            rows = conn.execute(f"SELECT {col_sql} FROM {table}").fetchall()
            for row in rows:
                for col_idx, col_name in enumerate(columns):
                    raw = row[col_idx]
                    if raw is None or raw == "":
                        continue
                    if not isinstance(raw, str):
                        raise RuntimeError(
                            f"Execution artifact sweep aborted fail-closed: non-text JSON value in {table}.{col_name}."
                        )
                    try:
                        parsed = json.loads(raw)
                    except ValueError as exc:
                        raise RuntimeError(
                            f"Execution artifact sweep aborted fail-closed: invalid JSON in {table}.{col_name}."
                        ) from exc
                    _extract_storage_keys(parsed, referenced)
    return referenced


def _collect_disk_artifacts(artifacts_root: Path) -> list[_DiskArtifact]:
    """Walk ``<kind>/<shard>/<name>`` under ``artifacts_root`` without following symlinks."""

    try:
        root_fd = safe_open.open_root(artifacts_root)
    except safe_open.UnsafePath as exc:
        if exc.reason == safe_open.REASON_ROOT_UNAVAILABLE and isinstance(exc.__cause__, FileNotFoundError):
            return []
        raise

    artifacts: list[_DiskArtifact] = []
    try:
        for kind_name in sorted(os.listdir(root_fd)):
            if kind_name.startswith("."):
                continue
            kind_fd = _open_child_dir_nofollow(root_fd, kind_name, display=artifacts_root / kind_name)
            if kind_fd is None:
                continue
            try:
                for shard_name in sorted(os.listdir(kind_fd)):
                    if shard_name.startswith("."):
                        continue
                    shard_fd = _open_child_dir_nofollow(
                        kind_fd, shard_name, display=artifacts_root / kind_name / shard_name
                    )
                    if shard_fd is None:
                        continue
                    try:
                        for file_name in sorted(os.listdir(shard_fd)):
                            if file_name.startswith("."):
                                continue
                            try:
                                info = os.stat(file_name, dir_fd=shard_fd, follow_symlinks=False)
                            except FileNotFoundError:
                                continue
                            if stat.S_ISLNK(info.st_mode):
                                logger.warning(
                                    "Skipping symlink inside execution artifacts directory. "
                                    "event=execution_artifact_symlink_skipped path=%s",
                                    artifacts_root / kind_name / shard_name / file_name,
                                )
                                continue
                            if not stat.S_ISREG(info.st_mode):
                                continue
                            artifacts.append(
                                _DiskArtifact(
                                    parts=(kind_name, shard_name, file_name),
                                    storage_key=f"{kind_name}/{shard_name}/{file_name}",
                                    size_bytes=int(info.st_size),
                                    mtime=float(info.st_mtime),
                                    identity=(info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns),
                                )
                            )
                    finally:
                        os.close(shard_fd)
            finally:
                os.close(kind_fd)
    finally:
        os.close(root_fd)
    return artifacts


def _open_child_dir_nofollow(parent_fd: int, name: str, *, display: Path) -> int | None:
    try:
        info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode):
        logger.warning(
            "Skipping symlink directory inside execution artifacts directory. "
            "event=execution_artifact_symlink_skipped path=%s",
            display,
        )
        return None
    if not stat.S_ISDIR(info.st_mode):
        return None
    try:
        return os.open(name, _DIR_NOFOLLOW_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}:
            if exc.errno == errno.ELOOP:
                logger.warning(
                    "Refused to follow symlink directory during execution artifact sweep. "
                    "event=execution_artifact_symlink_skipped path=%s",
                    display,
                )
            return None
        raise


def _cleanup_empty_shards(artifacts_root: Path, shards: Sequence[tuple[str, str]]) -> None:
    """Atomically remove empty ``<kind>/<shard>`` directories without following symlinks."""

    for kind_name, shard_name in sorted(set(shards)):
        try:
            kind_fd = safe_open.open_directory(artifacts_root, (kind_name,))
        except safe_open.UnsafePath:
            continue
        try:
            try:
                info = os.stat(shard_name, dir_fd=kind_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                continue
            try:
                os.rmdir(shard_name, dir_fd=kind_fd)
            except OSError:
                # Non-empty or concurrently populated shard: keep it.
                pass
        finally:
            os.close(kind_fd)


def _sweep_execution_artifacts(
    settings: StorageSettings,
    artifacts_dir: Path,
    ctx: RetentionRuleContext,
) -> RetentionRuleOutcome:
    """Mark-and-sweep unreferenced execution artifacts under ``artifacts_dir``."""

    # Capture mark start BEFORE scanning DB tables so any concurrent put_bytes /
    # dedup mtime refresh falls strictly inside the 24h safety window (C01).
    mark_started_at = ctx.now.timestamp()
    safe_cutoff = mark_started_at - EXECUTION_ARTIFACT_MTIME_SAFETY_SECONDS

    disk_artifacts = _collect_disk_artifacts(artifacts_dir)
    if not disk_artifacts:
        return _empty_outcome(ctx)

    # Fail-closed mark across all 8 execution tables (C03).
    referenced_keys = _collect_referenced_storage_keys(settings)

    candidates = [
        item
        for item in disk_artifacts
        if item.storage_key not in referenced_keys and item.mtime < safe_cutoff
    ]

    if ctx.dry_run:
        return RetentionRuleOutcome(
            rule_id=ctx.rule.rule_id,
            table=ctx.rule.table,
            setting_group=ctx.rule.setting_group.value,
            retention_days=ctx.retention_days,
            dry_run=True,
            files_removed=len(candidates),
            bytes_removed=sum(item.size_bytes for item in candidates),
        )

    files_removed = 0
    bytes_removed = 0
    more_remaining = False
    touched_shards: list[tuple[str, str]] = []

    # Acquire exclusive flock (LOCK_EX) around unlink and empty-shard cleanup so
    # concurrent FilesystemArtifactStore.put_bytes (LOCK_SH) cannot reuse a blob
    # between safe_open's stat check and unlink (F7).
    if candidates:
        with artifact_store_lock(artifacts_dir, exclusive=True):
            for index, item in enumerate(candidates):
                if index > 0 and (index >= ctx.batch_size and ctx.budget_exhausted()):
                    more_remaining = True
                    break
                try:
                    removed = safe_open.remove_file(
                        artifacts_dir,
                        item.parts,
                        expected_identity=item.identity,
                    )
                except safe_open.UnsafePath as exc:
                    if exc.reason == safe_open.REASON_LINK:
                        logger.warning(
                            "Refused to unlink symlink during execution artifact sweep. "
                            "event=execution_artifact_symlink_skipped path=%s",
                            artifacts_dir.joinpath(*item.parts),
                        )
                    elif exc.reason != safe_open.REASON_NOT_FOUND:
                        raise
                    continue
                if removed:
                    files_removed += 1
                    bytes_removed += item.size_bytes
                    touched_shards.append((item.parts[0], item.parts[1]))

            if touched_shards:
                _cleanup_empty_shards(artifacts_dir, touched_shards)

    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table=ctx.rule.table,
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        dry_run=False,
        files_removed=files_removed,
        bytes_removed=bytes_removed,
        more_remaining=more_remaining,
    )


__all__ = [
    "EXECUTION_ARTIFACT_MTIME_SAFETY_SECONDS",
    "EXECUTION_ARTIFACT_REFERENCE_TABLES",
    "TERMINAL_ATTEMPT_STATUS_VALUES",
    "build_execution_retention_handlers",
]
