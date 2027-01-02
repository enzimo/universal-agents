"""Change-ledger integration for agent-covered file tools (R1c, C05, C15, C17, C20).

Covers ``file_write``, ``file_edit``, ``file_move``, and ``python_env`` (``write_file`` and
``delete``). Every file is a whole-file record of kind ``file``, keyed by its
canonical folder target id from ``access_control.folders`` (``users/<folder>/...``,
``team/...``, ``agents/...``, ``data/<name>/...``), never by a host path.

Atomicity & scalability (C05, C15, C17, C20):
- Disk I/O (streaming SHA-256 of existing files up to ``MAX_MOVE_BYTES``,
  copying and ``os.fsync`` of the temporary file, and recursive deletion of an
  unlinked Python environment trash directory) runs OUTSIDE the database write
  transaction so SQLite's main write lock is never held across slow disk copies.
- Inside ``safe_open.writable_file(..., around_rename=...)``, ONE short database
  write transaction (``BEGIN IMMEDIATE`` on SQLite; transaction-scoped
  ``pg_advisory_xact_lock`` per file on PostgreSQL) wraps ``check_change``,
  ``record_change``, the ``expected_identity`` verification + atomic rename (or
  exclusive hard-link for ``file_move``), and ``conn.commit()``.
- If ``check_change`` refuses, the transaction rolls back without touching the
  target file, the temporary file is unlinked, and the pending review is saved
  in a separate transaction.
- If ``expected_identity`` detects a concurrent replacement or ``os.rename``
  fails, the temporary file is unlinked and the DB transaction rolls back.
- If ``conn.commit()`` fails after ``os.rename`` succeeded, an explicit error
  event ``file_change_ledger_post_rename_commit_failed`` is logged.
- For ``file_move`` onto an existing destination (C20), ``move_file`` never
  overwrites, so the ledger check is skipped and the exclusive write refuses
  directly without opening an unusable review case.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import shutil
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from ua_kernel import safe_open
from access_control.folders import FolderRoots
from ua_kernel.safe_open import REASON_TOO_LARGE, UnsafePath
from custom_agents.change_writers import agent_change_writer
from custom_messages.enums import ChangeRecordKind
import custom_tools.file_access as file_access
from custom_tools._ports import RECORD_BUSY_ENRICHMENT_PORT, TOOLS_TURN_CONTEXT_PORT
from custom_tools.file_access import FileLocation, MAX_MOVE_BYTES, _for_writing, _safely, locate
from custom_tools.path_policy import ensure_allowed_path
from custom_tools.path_rules import is_same_or_child, lazy_data_folders
from custom_tools.workspace_scope import current_workspace_scope
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.change_ledger_schema import ALL_FIELDS, ensure_ledger_tables
from storage.change_ledger import (
    ChangeRefused,
    ChangeType,
    ChangeWriter,
    PlannedChange,
    RecordRef,
    check_change,
    record_change,
    save_review,
)
from storage.config import StorageSettings
from storage.postgres_connection import connect_postgres
from storage.read_only import repositories_are_read_only
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite

logger = logging.getLogger(__name__)

_HASH_CHUNK_BYTES = 64 * 1024
_PREVIEW_HEAD_BYTES = 4096
_ABSENT_IDENTITY = (-1, -1, -1, -1)
_INITIALIZED_STORES: set[tuple[str, str]] = set()


@dataclass(frozen=True)
class _FileSnapshot:
    """Identity, whole-file SHA-256 version, and short brief preview read without holding a DB lock."""

    identity: tuple[int, int, int, int]
    exists: bool
    version: str
    preview: str
    size_bytes: int


def file_content_version(data: bytes) -> str:
    """Exact SHA-256 hex digest of file bytes (matches contract record_version)."""

    return hashlib.sha256(data).hexdigest()


def file_preview_from_head(head: bytes, total_bytes: int) -> str:
    """Short UTF-8 preview of file content (or binary label), keeping brief payloads bounded (C15)."""

    truncated = total_bytes > len(head)
    sample = head
    text: Optional[str] = None
    # When truncated mid-codepoint at _PREVIEW_HEAD_BYTES, trim up to 3 trailing bytes before calling it binary.
    max_trim = 3 if truncated else 0
    for trim in range(max_trim + 1):
        candidate = sample[: len(sample) - trim] if trim else sample
        try:
            text = candidate.decode("utf-8")
            used = len(candidate)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        return f"<binary file, {total_bytes} bytes>"
    if truncated:
        remaining = max(0, total_bytes - used)
        return f"{text} ... ({remaining} bytes more)"
    return text


def file_preview(data: bytes) -> str:
    """Human-readable preview of file content for change briefs (capped & redacted by change_ledger)."""

    return file_preview_from_head(data[:_PREVIEW_HEAD_BYTES], len(data))


def _storage_for_agent(agent: Any) -> Optional[StorageSettings]:
    if agent is None:
        return None
    tm = getattr(agent, "task_manager", None)
    settings = getattr(tm, "storage_settings", None)
    if isinstance(settings, StorageSettings):
        return settings
    return None


def _dialect_for(settings: StorageSettings) -> SqlDialect:
    return POSTGRES if settings.backend == STORAGE_BACKEND_POSTGRES else SQLITE


def _connect(settings: StorageSettings) -> Any:
    if settings.backend == STORAGE_BACKEND_POSTGRES and settings.postgres_dsn:
        return connect_postgres(settings.postgres_dsn)
    if settings.backend == STORAGE_BACKEND_SQLITE and settings.sqlite_path:
        return connect_sqlite(settings.sqlite_path, logger=logger)
    raise RuntimeError(f"Unsupported storage backend for file change ledger: {settings.backend!r}")


def _store_key(settings: StorageSettings) -> tuple[str, str]:
    target = settings.postgres_dsn if settings.backend == STORAGE_BACKEND_POSTGRES else settings.sqlite_path
    return (str(settings.backend), str(target or ""))


def _ensure_tables(settings: StorageSettings) -> None:
    if repositories_are_read_only():
        return
    key = _store_key(settings)
    if key in _INITIALIZED_STORES:
        return
    dialect = _dialect_for(settings)
    with _connect(settings) as conn:
        conn.begin_write()
        ensure_ledger_tables(conn, dialect)
        conn.commit()
    _INITIALIZED_STORES.add(key)


def _lock_file_keys(conn: Any, dialect: SqlDialect, team_id: str, record_keys: tuple[str, ...]) -> None:
    if dialect is not POSTGRES:
        return
    for key in sorted(set(record_keys)):
        lock_id = json.dumps([team_id, key], separators=(",", ":"))
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"file_change:{lock_id}",))


@contextmanager
def _ledger_write_tx(
    settings: StorageSettings,
    *,
    team_id: str,
    record_keys: tuple[str, ...],
) -> Iterator[tuple[Any, SqlDialect]]:
    _ensure_tables(settings)
    dialect = _dialect_for(settings)
    try:
        with _connect(settings) as conn:
            conn.begin_write()
            _lock_file_keys(conn, dialect, team_id, record_keys)
            yield conn, dialect
    except ChangeRefused as refused:
        _save_file_review(settings, refused)
        raise


def _save_file_review(settings: StorageSettings, refused: ChangeRefused) -> None:
    if refused.review is None or repositories_are_read_only():
        return
    dialect = _dialect_for(settings)
    try:
        with _connect(settings) as conn:
            conn.begin_write()
            save_review(conn, dialect, refused.review)
            conn.commit()
    except Exception:
        logger.exception(
            "Could not save what a refused file request was shown. "
            "event=file_change_ledger_review_failed request_id=%s case_id=%s",
            refused.review.request_id,
            refused.review.case_id,
        )


def canonical_file_key(location: FileLocation, agent: Any) -> Optional[str]:
    """Canonical ``access_control.folders`` target key for ``location`` (never a host path)."""

    scope = current_workspace_scope(agent)
    real_workspaces = Path(os.path.realpath(scope.workspaces_dir))
    real_target = location.path
    data_folders = () if is_same_or_child(real_target, real_workspaces) else lazy_data_folders(agent)()
    roots = FolderRoots(real_workspaces, data_folders)
    return roots.folder_id_of(real_target)


def _ledger_context(
    agent: Any,
) -> Optional[tuple[StorageSettings, str, ChangeWriter]]:
    if agent is None:
        return None
    settings = _storage_for_agent(agent)
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    if settings is None or not team_id:
        return None
    if settings.backend not in (STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_POSTGRES):
        return None
    if settings.backend == STORAGE_BACKEND_SQLITE and not settings.sqlite_path:
        return None
    if settings.backend == STORAGE_BACKEND_POSTGRES and not settings.postgres_dsn:
        return None
    return settings, team_id, agent_change_writer(agent)


def _snapshot_existing_file(
    location: FileLocation,
    *,
    max_bytes: int = MAX_MOVE_BYTES,
) -> _FileSnapshot:
    """Stream-hash an existing file in 64 KiB chunks via ``safe_open.opened_file`` (C15).

    Returns ``exists=False`` with ``_ABSENT_IDENTITY`` when missing. Caps total
    size at ``max_bytes`` (default ``MAX_MOVE_BYTES`` = 256 MiB), never at 1 MiB,
    and retains only the first ``_PREVIEW_HEAD_BYTES`` for the brief preview.
    """

    st = safe_open.entry_status(location.root, location.parts)
    if st is None:
        return _FileSnapshot(identity=_ABSENT_IDENTITY, exists=False, version="", preview="", size_bytes=0)
    if not stat.S_ISREG(st.st_mode):
        return _FileSnapshot(
            identity=(st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns),
            exists=False,
            version="",
            preview="",
            size_bytes=0,
        )
    hasher = hashlib.sha256()
    head = bytearray()
    total = 0
    with safe_open.opened_file(location.root, location.parts) as (fd, info):
        if info.st_size > max_bytes:
            raise UnsafePath(
                f"The file is larger than {max_bytes} bytes: {location.path}",
                reason=REASON_TOO_LARGE,
            )
        identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        with os.fdopen(os.dup(fd), "rb") as reader:
            while True:
                chunk = reader.read(_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise UnsafePath(
                        f"The file is larger than {max_bytes} bytes: {location.path}",
                        reason=REASON_TOO_LARGE,
                    )
                hasher.update(chunk)
                if len(head) < _PREVIEW_HEAD_BYTES:
                    need = _PREVIEW_HEAD_BYTES - len(head)
                    head.extend(chunk[:need])
    return _FileSnapshot(
        identity=identity,
        exists=True,
        version=hasher.hexdigest(),
        preview=file_preview_from_head(bytes(head), total),
        size_bytes=total,
    )


def checked_write_bytes(
    raw: str | Path,
    data: bytes,
    *,
    create_directories: bool = True,
    agent: Any = None,
) -> FileLocation:
    """Write ``data`` to ``raw`` with short-lock single-transaction ledger enforcement (C05, C15, C17)."""

    resolved_agent = agent if agent is not None else TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
    ctx = _ledger_context(resolved_agent)
    if ctx is None:
        return file_access.write_bytes(raw, data, create_directories=create_directories, agent=resolved_agent)

    settings, team_id, writer = ctx
    location = _for_writing(raw, resolved_agent)
    record_key = canonical_file_key(location, resolved_agent)
    if not record_key:
        return file_access.write_bytes(raw, data, create_directories=create_directories, agent=resolved_agent)

    # C15 + C17: Stream-hash existing target and write+fsync temp file BEFORE acquiring the DB write lock.
    with _safely(location):
        snapshot = _snapshot_existing_file(location)

    new_version = file_content_version(data)
    new_preview = file_preview(data)
    label = record_key
    if not snapshot.exists:
        planned = PlannedChange(
            RecordRef(ChangeRecordKind.FILE, record_key),
            ChangeType.CREATE,
            label=label,
            fields=frozenset({ALL_FIELDS}),
            planned={"content": new_preview},
            planned_canonical={"content_sha256": new_version},
            coordination_key=(f"file:{record_key}", ""),
        )
    else:
        planned = PlannedChange(
            RecordRef(ChangeRecordKind.FILE, record_key),
            ChangeType.CHANGE,
            label=label,
            fields=frozenset({ALL_FIELDS}),
            current={"content": snapshot.preview},
            planned={"content": new_preview},
            current_version=snapshot.version,
            planned_canonical={"content_sha256": new_version},
            coordination_key=(f"file:{record_key}", ""),
        )

    def _commit_under_lock(do_rename: Callable[[], None]) -> None:
        now = datetime.now(timezone.utc)
        with _ledger_write_tx(settings, team_id=team_id, record_keys=(record_key,)) as (conn, dialect):
            # F7: Verify file identity under the ledger lock BEFORE check_change so a
            # concurrent writer between _snapshot_existing_file and lock acquisition
            # never produces a stale conflict brief or unusable version_shown.
            cur_entry = safe_open.entry_status(location.root, location.parts)
            actual_identity = (
                (cur_entry.st_dev, cur_entry.st_ino, cur_entry.st_size, cur_entry.st_mtime_ns)
                if cur_entry is not None
                else _ABSENT_IDENTITY
            )
            if actual_identity != snapshot.identity:
                raise UnsafePath(
                    f"Target file {location.path} changed concurrently before write.",
                    reason=safe_open.REASON_OPEN_FAILED,
                )
            check_change(conn, dialect, team_id=team_id, writer=writer, change=planned, now=now)
            record_change(
                conn,
                dialect,
                team_id=team_id,
                writer=writer,
                change=planned,
                version=new_version,
                now=now,
            )
            do_rename()
            try:
                conn.commit()
            except Exception:
                logger.exception(
                    "Committed file rename on disk but failed to commit change-ledger transaction. "
                    "event=file_change_ledger_post_rename_commit_failed team_id=%s record_key=%s request_id=%s",
                    team_id,
                    record_key,
                    writer.request_id,
                )
                raise

    with _safely(location):
        with safe_open.writable_file(
            location.root,
            location.parts,
            create_directories=create_directories,
            expected_identity=snapshot.identity,
            around_rename=_commit_under_lock,
        ) as fh:
            fh.write(data)
    return location


def checked_write_text(
    raw: str | Path,
    text: str,
    *,
    create_directories: bool = True,
    errors: str = "strict",
    agent: Any = None,
) -> FileLocation:
    return checked_write_bytes(
        raw,
        text.encode("utf-8", errors=errors),
        create_directories=create_directories,
        agent=agent,
    )


def checked_move_file(
    source: str | Path,
    destination: str | Path,
    *,
    keep_original: bool = False,
    agent: Any = None,
) -> tuple[FileLocation, FileLocation]:
    """Copy or move one file with short-lock ledger checks (C05, C15, C17, C20)."""

    resolved_agent = agent if agent is not None else TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
    ctx = _ledger_context(resolved_agent)
    if ctx is None:
        return file_access.move_file(source, destination, keep_original=keep_original, agent=resolved_agent)

    settings, team_id, writer = ctx
    ensure_allowed_path(str(source), for_write=not keep_original, agent=resolved_agent)
    ensure_allowed_path(str(destination), for_write=True, agent=resolved_agent)
    origin = locate(source, for_write=not keep_original, agent=resolved_agent)
    target = _for_writing(destination, resolved_agent)
    origin_key = canonical_file_key(origin, resolved_agent)
    target_key = canonical_file_key(target, resolved_agent)
    if not target_key:
        return file_access.move_file(source, destination, keep_original=keep_original, agent=resolved_agent)

    # C20: move_file never overwrites (exclusive=True). If destination already exists,
    # skip the ledger check and let the exclusive write refuse directly with no case/brief.
    with _safely(target):
        if safe_open.entry_status(target.root, target.parts) is not None:
            return file_access.move_file(source, destination, keep_original=keep_original, agent=resolved_agent)

    # C15 + C17: Stream-copy source into destination's temporary file and hash OUTSIDE the DB lock.
    hasher = hashlib.sha256()
    head = bytearray()
    total = 0
    src_identity = _ABSENT_IDENTITY
    lock_keys = tuple(k for k in (origin_key, target_key) if k)

    def _commit_move_under_lock(do_exclusive_link: Callable[[], None]) -> None:
        now = datetime.now(timezone.utc)
        data_version = hasher.hexdigest()
        data_preview = file_preview_from_head(bytes(head), total)
        dest_planned = PlannedChange(
            RecordRef(ChangeRecordKind.FILE, target_key),
            ChangeType.CREATE,
            label=target_key,
            fields=frozenset({ALL_FIELDS}),
            planned={"content": data_preview},
            planned_canonical={"content_sha256": data_version},
            coordination_key=(f"file:{target_key}", ""),
        )
        src_planned: Optional[PlannedChange] = None
        if not keep_original and origin_key:
            src_planned = PlannedChange(
                RecordRef(ChangeRecordKind.FILE, origin_key),
                ChangeType.CHANGE,
                label=origin_key,
                fields=frozenset({ALL_FIELDS}),
                current={"content": data_preview},
                current_version=data_version,
                coordination_key=(f"file:{origin_key}", ""),
            )
        with _ledger_write_tx(settings, team_id=team_id, record_keys=lock_keys) as (conn, dialect):
            if not keep_original:
                cur_src = safe_open.entry_status(origin.root, origin.parts)
                actual_src = (
                    (cur_src.st_dev, cur_src.st_ino, cur_src.st_size, cur_src.st_mtime_ns)
                    if cur_src is not None
                    else _ABSENT_IDENTITY
                )
                if actual_src != src_identity:
                    raise UnsafePath(
                        f"Source file {origin.path} changed concurrently before move.",
                        reason=safe_open.REASON_OPEN_FAILED,
                    )
            check_change(conn, dialect, team_id=team_id, writer=writer, change=dest_planned, now=now)
            if src_planned is not None:
                check_change(conn, dialect, team_id=team_id, writer=writer, change=src_planned, now=now)
            do_exclusive_link()
            record_change(
                conn,
                dialect,
                team_id=team_id,
                writer=writer,
                change=dest_planned,
                version=data_version,
                now=now,
            )
            if not keep_original:
                safe_open.remove_file(origin.root, origin.parts)
                if src_planned is not None:
                    record_change(
                        conn,
                        dialect,
                        team_id=team_id,
                        writer=writer,
                        change=src_planned,
                        version=f"deleted_{data_version}",
                        now=now,
                    )
            try:
                conn.commit()
            except Exception:
                logger.exception(
                    "Completed file move on disk but failed to commit change-ledger transaction. "
                    "event=file_change_ledger_post_rename_commit_failed team_id=%s record_key=%s request_id=%s",
                    team_id,
                    target_key,
                    writer.request_id,
                )
                raise

    with _safely(origin):
        with safe_open.opened_file(origin.root, origin.parts) as (src_fd, src_info):
            if src_info.st_size > MAX_MOVE_BYTES:
                raise UnsafePath(
                    f"The file is larger than {MAX_MOVE_BYTES} bytes: {origin.path}",
                    reason=REASON_TOO_LARGE,
                )
            src_identity = (src_info.st_dev, src_info.st_ino, src_info.st_size, src_info.st_mtime_ns)
            with _safely(target):
                with safe_open.writable_file(
                    target.root,
                    target.parts,
                    create_directories=True,
                    exclusive=True,
                    around_rename=_commit_move_under_lock,
                ) as dst_fh:
                    with os.fdopen(os.dup(src_fd), "rb") as src_fh:
                        while True:
                            chunk = src_fh.read(_HASH_CHUNK_BYTES)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > MAX_MOVE_BYTES:
                                raise UnsafePath(
                                    f"The file is larger than {MAX_MOVE_BYTES} bytes: {origin.path}",
                                    reason=REASON_TOO_LARGE,
                                )
                            hasher.update(chunk)
                            if len(head) < _PREVIEW_HEAD_BYTES:
                                head.extend(chunk[: _PREVIEW_HEAD_BYTES - len(head)])
                            dst_fh.write(chunk)
    return origin, target


def checked_remove_env_tree(env_dir: Path, *, agent: Any = None) -> FileLocation:
    """Check and record removals for tracked user files under a Python env without holding the DB lock during rmtree (C15, C17)."""

    resolved_agent = agent if agent is not None else TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
    ctx = _ledger_context(resolved_agent)
    if ctx is None:
        return file_access.remove_tree(env_dir, agent=resolved_agent)

    settings, team_id, writer = ctx
    location = locate(env_dir, for_write=True, agent=resolved_agent, is_file=None)
    if not location.parts:
        return file_access.remove_tree(env_dir, agent=resolved_agent)

    # C15 + C17: Walk and stream-hash all tracked files OUTSIDE the DB write lock.
    tracked_snapshots: list[tuple[FileLocation, str, _FileSnapshot]] = []
    if location.path.exists() and location.path.is_dir():
        for root_str, dirnames, filenames in os.walk(location.path, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in {".venv", "__pycache__"})
            for filename in sorted(filenames):
                if filename == ".manifest.json":
                    continue
                candidate = Path(root_str) / filename
                if candidate.is_symlink():
                    continue
                rel_parts = (*location.parts, *candidate.relative_to(location.path).parts)
                file_loc = FileLocation(location.root, rel_parts, location.task_folder)
                key = canonical_file_key(file_loc, resolved_agent)
                if not key:
                    continue
                with _safely(file_loc):
                    snap = _snapshot_existing_file(file_loc)
                if snap.exists:
                    tracked_snapshots.append((file_loc, key, snap))

    if not tracked_snapshots:
        return file_access.remove_tree(env_dir, agent=resolved_agent)

    now = datetime.now(timezone.utc)
    lock_keys = tuple(key for _loc, key, _snap in tracked_snapshots)
    trash_name: Optional[str] = None
    parent_fd: Optional[int] = None
    with _safely(location):
        parent_fd = safe_open.open_directory(location.root, location.parts[:-1])
    try:
        with _ledger_write_tx(settings, team_id=team_id, record_keys=lock_keys) as (conn, dialect):
            planned_removals: list[tuple[PlannedChange, str]] = []
            for file_loc, key, snap in tracked_snapshots:
                with _safely(file_loc):
                    cur = safe_open.entry_status(file_loc.root, file_loc.parts)
                actual = (
                    (cur.st_dev, cur.st_ino, cur.st_size, cur.st_mtime_ns)
                    if cur is not None
                    else _ABSENT_IDENTITY
                )
                if actual != snap.identity:
                    with _safely(file_loc):
                        snap = _snapshot_existing_file(file_loc)
                    if not snap.exists:
                        continue
                planned = PlannedChange(
                    RecordRef(ChangeRecordKind.FILE, key),
                    ChangeType.CHANGE,
                    label=key,
                    fields=frozenset({ALL_FIELDS}),
                    current={"content": snap.preview},
                    current_version=snap.version,
                    coordination_key=(f"file:{key}", ""),
                )
                check_change(conn, dialect, team_id=team_id, writer=writer, change=planned, now=now)
                planned_removals.append((planned, f"deleted_{snap.version}"))
            # O(1) atomic rename out of the active name inside the short DB lock; recursive rmtree runs AFTER commit.
            env_name = location.parts[-1]
            candidate_trash = f".{env_name[:32]}.removing.{secrets.token_hex(6)}"
            try:
                os.rename(env_name, candidate_trash, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                trash_name = candidate_trash
            except FileNotFoundError:
                trash_name = None
            for planned, deleted_ver in planned_removals:
                record_change(
                    conn,
                    dialect,
                    team_id=team_id,
                    writer=writer,
                    change=planned,
                    version=deleted_ver,
                    now=now,
                )
            try:
                conn.commit()
            except Exception:
                if trash_name is not None:
                    try:
                        os.rename(trash_name, env_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                        trash_name = None
                    except OSError:
                        pass
                logger.exception(
                    "Renamed python_env tree for deletion but failed to commit change-ledger transaction. "
                    "event=file_change_ledger_post_rename_commit_failed team_id=%s record_key=%s request_id=%s",
                    team_id,
                    lock_keys[0],
                    writer.request_id,
                )
                raise
        # Recursive tree removal runs completely outside the DB lock (C17).
        if trash_name is not None:
            try:
                st_trash = os.stat(trash_name, dir_fd=parent_fd, follow_symlinks=False)
                if stat.S_ISDIR(st_trash.st_mode):
                    shutil.rmtree(trash_name, dir_fd=parent_fd)
                else:
                    os.unlink(trash_name, dir_fd=parent_fd)
            except FileNotFoundError:
                pass
    finally:
        if parent_fd is not None:
            os.close(parent_fd)
    return location


def file_refusal_result(refusal: ChangeRefused) -> dict[str, Any]:
    """Format a ``ChangeRefused`` from a covered file tool with structured reason_code, case_id, and brief."""

    details = RECORD_BUSY_ENRICHMENT_PORT.require().refusal_details(
        TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref(), refusal.reason, refusal.details
    )
    payload: dict[str, Any] = {
        "error": refusal.message,
        "error_code": refusal.reason.value,
        "reason_code": refusal.reason.value,
        **details,
    }
    return {
        "status": "error",
        "reason_code": refusal.reason.value,
        **{k: v for k, v in details.items() if k in {"case_id", "brief", "claim", "holder_description", "notes", "choices", "external_text_notice"}},
        "content": [{"text": json.dumps(payload)}],
    }


__all__ = [
    "canonical_file_key",
    "checked_move_file",
    "checked_remove_env_tree",
    "checked_write_bytes",
    "checked_write_text",
    "file_content_version",
    "file_preview",
    "file_preview_from_head",
    "file_refusal_result",
]
