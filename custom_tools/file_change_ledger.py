"""Change-ledger integration for agent-covered file tools (R1c, C05).

Covers ``file_write``, ``file_move``, and ``python_env`` (``write_file`` and
``delete``). Every file is a whole-file record of kind ``file``, keyed by its
canonical folder target id from ``access_control.folders`` (``users/<folder>/...``,
``team/...``, ``agents/...``, ``data/<name>/...``), never by a host path.

Atomicity (C05):
- Each write holds ONE database write transaction across ``check_change``,
  ``safe_open.writable_file(..., expected_identity=..., before_rename=record_change)``,
  and ``conn.commit()``.
- On SQLite, ``BEGIN IMMEDIATE`` serializes writers; on PostgreSQL, a
  transaction-scoped advisory lock keyed by ``(team_id, record_key)`` serializes
  concurrent writes to the same file without holding locks on unrelated files.
- If ``check_change`` refuses, the transaction rolls back without touching the
  filesystem and the pending review is saved in a separate transaction.
- If ``expected_identity`` detects a concurrent swap or ``os.rename`` fails,
  ``safe_open.writable_file`` unlinks the temp file and the DB transaction rolls
  back so the ledger never records a write that did not happen.
- If ``conn.commit()`` fails after ``os.rename`` succeeded, an explicit error
  event ``file_change_ledger_post_rename_commit_failed`` is logged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from access_control import safe_open
from access_control.folders import FolderRoots
from custom_agents.change_writers import agent_change_writer
from custom_messages.enums import ChangeRecordKind
from custom_tools import file_access
from custom_tools.file_access import FileLocation, MAX_MOVE_BYTES, _for_writing, _safely, locate
from custom_tools.path_policy import ensure_allowed_path
from custom_tools.path_rules import is_same_or_child, lazy_data_folders
from custom_tools.runtime_context import get_agent_ref
from custom_tools.workspace_scope import current_workspace_scope
from storage.backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.change_ledger import (
    ALL_FIELDS,
    ChangeRefused,
    ChangeType,
    ChangeWriter,
    PlannedChange,
    RecordRef,
    check_change,
    ensure_ledger_tables,
    record_change,
    save_review,
)
from storage.config import StorageSettings
from storage.postgres_connection import connect_postgres
from storage.read_only import repositories_are_read_only
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite

logger = logging.getLogger(__name__)

_PREVIEW_READ_MAX_BYTES = 1024 * 1024  # 1 MiB cap for reading existing file digest/preview in brief
_INITIALIZED_STORES: set[tuple[str, str]] = set()


def file_content_version(data: bytes) -> str:
    """Exact SHA-256 hex digest of file bytes (matches contract record_version)."""

    return hashlib.sha256(data).hexdigest()


def file_preview(data: bytes) -> str:
    """Human-readable preview of file content for change briefs (capped & redacted by change_ledger)."""

    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return f"<binary file, {len(data)} bytes>"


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


def _read_existing_state(location: FileLocation) -> tuple[tuple[int, int], Optional[bytes]]:
    """Inspect existing file identity and bytes via safe_open; returns ``((-1, -1), None)`` if absent."""

    st = safe_open.entry_status(location.root, location.parts)
    if st is None:
        return (-1, -1), None
    if not stat.S_ISREG(st.st_mode):
        return (st.st_dev, st.st_ino), None
    data = safe_open.read_bytes(location.root, location.parts, max_bytes=_PREVIEW_READ_MAX_BYTES)
    return (st.st_dev, st.st_ino), data


def checked_write_bytes(
    raw: str | Path,
    data: bytes,
    *,
    create_directories: bool = True,
    agent: Any = None,
) -> FileLocation:
    """Write ``data`` to ``raw`` with single-transaction change-ledger enforcement (C05)."""

    resolved_agent = agent if agent is not None else get_agent_ref()
    ctx = _ledger_context(resolved_agent)
    if ctx is None:
        return file_access.write_bytes(raw, data, create_directories=create_directories, agent=resolved_agent)

    settings, team_id, writer = ctx
    location = _for_writing(raw, resolved_agent)
    record_key = canonical_file_key(location, resolved_agent)
    if not record_key:
        return file_access.write_bytes(raw, data, create_directories=create_directories, agent=resolved_agent)

    now = datetime.now(timezone.utc)
    new_version = file_content_version(data)
    new_preview = file_preview(data)
    label = record_key

    with _ledger_write_tx(settings, team_id=team_id, record_keys=(record_key,)) as (conn, dialect):
        with _safely(location):
            expected_id, current_bytes = _read_existing_state(location)
        if current_bytes is None:
            planned = PlannedChange(
                RecordRef(ChangeRecordKind.FILE, record_key),
                ChangeType.CREATE,
                label=label,
                fields=frozenset({ALL_FIELDS}),
                planned={"content": new_preview},
            )
        else:
            planned = PlannedChange(
                RecordRef(ChangeRecordKind.FILE, record_key),
                ChangeType.CHANGE,
                label=label,
                fields=frozenset({ALL_FIELDS}),
                current={"content": file_preview(current_bytes)},
                planned={"content": new_preview},
                current_version=file_content_version(current_bytes),
            )
        check_change(conn, dialect, team_id=team_id, writer=writer, change=planned, now=now)

        def _record_before_rename() -> None:
            record_change(
                conn,
                dialect,
                team_id=team_id,
                writer=writer,
                change=planned,
                version=new_version,
                now=now,
            )

        with _safely(location):
            with safe_open.writable_file(
                location.root,
                location.parts,
                create_directories=create_directories,
                expected_identity=expected_id,
                before_rename=_record_before_rename,
            ) as fh:
                fh.write(data)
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
    """Copy or move one file with single-transaction change-ledger checks on destination and source (C05)."""

    resolved_agent = agent if agent is not None else get_agent_ref()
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

    lock_keys = tuple(k for k in (origin_key, target_key) if k)
    now = datetime.now(timezone.utc)

    with _ledger_write_tx(settings, team_id=team_id, record_keys=lock_keys) as (conn, dialect):
        with _safely(origin):
            data = safe_open.read_bytes(origin.root, origin.parts, max_bytes=MAX_MOVE_BYTES)
        data_version = file_content_version(data)
        data_preview = file_preview(data)

        with _safely(target):
            _dest_id, dest_bytes = _read_existing_state(target)
        if dest_bytes is not None:
            # C05: moving onto an existing destination is checked as CHANGE with ALL_FIELDS
            # before file_move's exclusive write fails, so concurrent edits surface as conflicts.
            dest_planned = PlannedChange(
                RecordRef(ChangeRecordKind.FILE, target_key),
                ChangeType.CHANGE,
                label=target_key,
                fields=frozenset({ALL_FIELDS}),
                current={"content": file_preview(dest_bytes)},
                planned={"content": data_preview},
                current_version=file_content_version(dest_bytes),
            )
        else:
            dest_planned = PlannedChange(
                RecordRef(ChangeRecordKind.FILE, target_key),
                ChangeType.CREATE,
                label=target_key,
                fields=frozenset({ALL_FIELDS}),
                planned={"content": data_preview},
            )
        check_change(conn, dialect, team_id=team_id, writer=writer, change=dest_planned, now=now)

        src_planned: Optional[PlannedChange] = None
        if not keep_original and origin_key:
            src_planned = PlannedChange(
                RecordRef(ChangeRecordKind.FILE, origin_key),
                ChangeType.CHANGE,
                label=origin_key,
                fields=frozenset({ALL_FIELDS}),
                current={"content": data_preview},
                current_version=data_version,
            )
            check_change(conn, dialect, team_id=team_id, writer=writer, change=src_planned, now=now)

        with _safely(target):
            with safe_open.writable_file(target.root, target.parts, create_directories=True, exclusive=True) as fh:
                fh.write(data)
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
            with _safely(origin):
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
    return origin, target


def checked_remove_env_tree(env_dir: Path, *, agent: Any = None) -> FileLocation:
    """Check and record removals for tracked user files under a Python env before removing its tree."""

    resolved_agent = agent if agent is not None else get_agent_ref()
    ctx = _ledger_context(resolved_agent)
    if ctx is None:
        return file_access.remove_tree(env_dir, agent=resolved_agent)

    settings, team_id, writer = ctx
    location = locate(env_dir, for_write=True, agent=resolved_agent, is_file=None)
    tracked_files: list[tuple[FileLocation, str]] = []
    if location.path.exists() and location.path.is_dir():
        for root_str, dirnames, filenames in os.walk(location.path, followlinks=False):
            # Skip virtual environment binaries/site-packages and runtime manifest bookkeeping.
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
                if key:
                    tracked_files.append((file_loc, key))

    if not tracked_files:
        return file_access.remove_tree(env_dir, agent=resolved_agent)

    now = datetime.now(timezone.utc)
    lock_keys = tuple(key for _loc, key in tracked_files)
    with _ledger_write_tx(settings, team_id=team_id, record_keys=lock_keys) as (conn, dialect):
        planned_removals: list[tuple[PlannedChange, str]] = []
        for file_loc, key in tracked_files:
            with _safely(file_loc):
                _ident, cur_bytes = _read_existing_state(file_loc)
            if cur_bytes is None:
                continue
            cur_ver = file_content_version(cur_bytes)
            planned = PlannedChange(
                RecordRef(ChangeRecordKind.FILE, key),
                ChangeType.CHANGE,
                label=key,
                fields=frozenset({ALL_FIELDS}),
                current={"content": file_preview(cur_bytes)},
                current_version=cur_ver,
            )
            check_change(conn, dialect, team_id=team_id, writer=writer, change=planned, now=now)
            planned_removals.append((planned, f"deleted_{cur_ver}"))
        removed = file_access.remove_tree(env_dir, agent=resolved_agent)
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
            logger.exception(
                "Removed python_env tree on disk but failed to commit change-ledger transaction. "
                "event=file_change_ledger_post_rename_commit_failed team_id=%s record_key=%s request_id=%s",
                team_id,
                lock_keys[0],
                writer.request_id,
            )
            raise
    return removed


def file_refusal_result(refusal: ChangeRefused) -> dict[str, Any]:
    """Format a ``ChangeRefused`` from a covered file tool with structured reason_code, case_id, and brief."""

    payload: dict[str, Any] = {
        "error": refusal.message,
        "error_code": refusal.reason.value,
        "reason_code": refusal.reason.value,
        **refusal.details,
    }
    return {
        "status": "error",
        "reason_code": refusal.reason.value,
        **{k: v for k, v in refusal.details.items() if k in {"case_id", "brief"}},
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
    "file_refusal_result",
]
