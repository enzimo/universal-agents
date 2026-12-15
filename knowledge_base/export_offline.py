"""Offline store reader and safe filesystem writers for Knowledge Base exports.

Reads a consistent single-transaction snapshot through ``KnowledgeRepository``
under ``storage.read_only.read_only_repositories()`` (never initializing or
mutating tables), stages folder exports atomically with ``0700`` directories
and ``0600`` files, preserves Obsidian's ``.obsidian`` folder on ``--overwrite``,
and refuses to overwrite folders containing files the exporter did not create.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
import sqlite3
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from access_control import safe_open
from knowledge_base.exporter import (
    EXPORTER_ID,
    EXPORT_SCHEMA_VERSION,
    ExportBundle,
    ExportFormat,
    ExportNote,
    ExportOptions,
    ExportPage,
    ExportRevision,
    ExportSpace,
    KnowledgeExportError,
    format_editor_label,
    render_export_files,
    validate_archive_relpath,
    validate_slug_component,
    zip_export_files,
)
from knowledge_base.records import KnowledgeExportSnapshot
from knowledge_base.vocabulary import KnowledgeSpace
from storage.config import StorageSettings
from storage.knowledge_repository import create_knowledge_repository
from storage.read_only import read_only_repositories

logger = logging.getLogger(__name__)

EXPORT_MARKER_FILENAME = ".ua-knowledge-export-marker.json"
_OBSIDIAN_DIRNAME = ".obsidian"
_IGNORED_OS_METADATA_FILES = frozenset({".ds_store", "thumbs.db", "desktop.ini"})
_DIR_MODE = 0o700
_FILE_MODE = 0o600
_MAX_MARKER_BYTES = 10 * 1024 * 1024
_MAX_UNEXPECTED_REPORTED = 5


@dataclass(frozen=True)
class ExportResult:
    output_path: Path
    format: ExportFormat
    page_count: int
    file_count: int
    truncated: bool
    team_page_count: int = 0
    personal_page_count: int = 0


@dataclass(frozen=True)
class _ExistingTargetPlan:
    replace_existing: bool
    preserve_obsidian: bool
    had_marker: bool = False


def _selected_spaces(space: ExportSpace) -> tuple[KnowledgeSpace, ...]:
    if space is ExportSpace.TEAM:
        return (KnowledgeSpace.TEAM,)
    if space is ExportSpace.PERSONAL:
        return (KnowledgeSpace.PERSONAL,)
    return (KnowledgeSpace.TEAM, KnowledgeSpace.PERSONAL)


def _is_schema_incompatible_error(exc: Exception) -> bool:
    if isinstance(exc, sqlite3.OperationalError):
        text = str(exc).lower()
        return "no such table" in text or "no such column" in text
    sqlstate = getattr(exc, "sqlstate", None)
    return sqlstate in {"42P01", "42703"}


def _is_missing_sqlite_file_error(exc: Exception) -> bool:
    return isinstance(exc, sqlite3.OperationalError) and "unable to open database file" in str(exc).lower()


def _is_readonly_sqlite_error(exc: Exception) -> bool:
    return isinstance(exc, sqlite3.OperationalError) and "readonly database" in str(exc).lower()


def _sqlite_open_error_message(storage_settings: StorageSettings) -> str:
    """Distinguish a missing SQLite file from an existing file the caller cannot read (C31)."""

    sqlite_path = storage_settings.sqlite_path
    if storage_settings.backend == "sqlite" and sqlite_path:
        path = Path(sqlite_path).expanduser()
        missing = False
        try:
            os.lstat(path)
        except FileNotFoundError:
            missing = True
        except PermissionError:
            pass
        if not missing:
            return (
                f"Cannot read the knowledge database at {path}: permission denied. "
                "Run the command as the user that owns the instance files."
            )
    return "The knowledge database file was not found yet. Start the instance once before exporting."


def _bundle_from_snapshot(
    snapshot: KnowledgeExportSnapshot,
    *,
    space: ExportSpace,
    include_archived: bool,
    include_notes: bool,
    include_history: bool,
    exported_at_utc: str,
) -> ExportBundle:
    export_pages: list[ExportPage] = []
    for page in snapshot.pages:
        validate_slug_component(page.slug)
        notes = tuple(
            ExportNote(
                note_id=note.note_id,
                body=note.body,
                status=note.status.value,
                author=format_editor_label(note.actor_kind, note.actor_agent_type),
                created_at_utc=note.created_at_utc,
            )
            for note in snapshot.notes_by_page_id.get(page.page_id, ())
        )
        revisions = tuple(
            ExportRevision(
                revision=rev.revision,
                title=rev.title,
                page_type=rev.page_type,
                summary=rev.summary,
                tags=rev.tags,
                body=rev.body,
                status=rev.status,
                change_kind=rev.change_kind.value,
                change_summary=rev.change_summary,
                author=format_editor_label(rev.actor_kind, rev.actor_agent_type),
                created_at_utc=rev.created_at_utc,
            )
            for rev in snapshot.revisions_by_page_id.get(page.page_id, ())
        )
        export_pages.append(
            ExportPage(
                space=page.space,
                slug=page.slug,
                title=page.title,
                page_type=page.page_type,
                summary=page.summary,
                tags=page.tags,
                body=page.body,
                status=page.status,
                revision=page.revision,
                created_at_utc=page.created_at_utc,
                updated_at_utc=page.updated_at_utc,
                updated_by=format_editor_label(page.updated_by_kind, page.updated_by_agent_type),
                notes=notes if include_notes else (),
                revisions=revisions if include_history else (),
            )
        )
    return ExportBundle(
        team_id=snapshot.team_id,
        space=space,
        exported_at_utc=exported_at_utc,
        pages=tuple(export_pages),
        redirects=dict(snapshot.redirects),
        include_archived=include_archived,
        include_notes=include_notes,
        include_history=include_history,
    )


def collect_export_bundle_from_storage(
    storage_settings: StorageSettings,
    *,
    team_id: str,
    space: ExportSpace = ExportSpace.TEAM,
    person_id: str = "",
    include_archived: bool = False,
    include_notes: bool = True,
    include_history: bool = False,
    exported_at_utc: str | None = None,
) -> ExportBundle:
    """Read a consistent read-only knowledge snapshot from the configured store."""

    cleaned_team = (team_id or "").strip()
    if not cleaned_team:
        raise KnowledgeExportError("A team ID is required to export knowledge pages.")
    cleaned_person = (person_id or "").strip()
    if space in {ExportSpace.PERSONAL, ExportSpace.ALL} and not cleaned_person:
        raise KnowledgeExportError(
            "--person-id is required when exporting personal knowledge pages. "
            "Run '/user list' in chat to find a person's ID."
        )

    spaces = _selected_spaces(space)
    stamp = exported_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with read_only_repositories():
            repository = create_knowledge_repository(storage_settings, logger=logger)
            snapshot = repository.export_snapshot(
                team_id=cleaned_team,
                spaces=spaces,
                owner_person_id=cleaned_person if KnowledgeSpace.PERSONAL in spaces else "",
                include_archived=include_archived,
                include_notes=include_notes,
                include_history=include_history,
            )
    except KnowledgeExportError:
        raise
    except Exception as exc:
        if _is_missing_sqlite_file_error(exc):
            raise KnowledgeExportError(_sqlite_open_error_message(storage_settings)) from exc
        if _is_readonly_sqlite_error(exc):
            raise KnowledgeExportError(
                "The database folder must be writable when the instance is stopped; "
                "run the command as the owner of the instance files or mount the data folder writable."
            ) from exc
        if _is_schema_incompatible_error(exc):
            raise KnowledgeExportError(
                "This instance's knowledge database tables are missing or from an older release. "
                "Start the instance once to upgrade it (or use 'assistant_cli team export') before exporting."
            ) from exc
        raise KnowledgeExportError(f"Could not read knowledge database: {exc}") from exc

    return _bundle_from_snapshot(
        snapshot,
        space=space,
        include_archived=include_archived,
        include_notes=include_notes,
        include_history=include_history,
        exported_at_utc=stamp,
    )


def collect_offline_export_bundle(
    config_path: str | Path,
    *,
    team_id: str | None = None,
    space: ExportSpace = ExportSpace.TEAM,
    person_id: str = "",
    include_archived: bool = False,
    include_notes: bool = True,
    include_history: bool = False,
    exported_at_utc: str | None = None,
) -> ExportBundle:
    """Locate the manager database via ``instance_config.yaml`` and collect an offline export bundle."""

    from assistant_gateway.config import GatewayInstanceConfig, inspect_instance_config_version

    resolved = Path(config_path).expanduser()
    if not resolved.is_file():
        raise KnowledgeExportError(f"Instance configuration file not found: {resolved}")
    try:
        version_status = inspect_instance_config_version(resolved)
    except ValueError as exc:
        raise KnowledgeExportError(f"Cannot read instance configuration {resolved}: {exc}") from exc
    if version_status.needs_migration:
        raise KnowledgeExportError(
            f"Instance configuration {resolved} uses older schema version {version_status.detected_version} "
            f"(current version is {version_status.latest_version}). "
            "Start the instance once or run 'assistant_cli migrate-config' before exporting."
        )
    try:
        config = GatewayInstanceConfig.load_for_process(resolved)
    except Exception as exc:
        raise KnowledgeExportError(f"Failed to load instance configuration {resolved}: {exc}") from exc

    effective_team = (team_id or "").strip() or config.gateway.team_id
    return collect_export_bundle_from_storage(
        config.manager_storage_settings,
        team_id=effective_team,
        space=space,
        person_id=person_id,
        include_archived=include_archived,
        include_notes=include_notes,
        include_history=include_history,
        exported_at_utc=exported_at_utc,
    )


def _read_existing_export_marker_files(output_dir: Path) -> set[str]:
    try:
        raw = safe_open.read_bytes(output_dir, (EXPORT_MARKER_FILENAME,), max_bytes=_MAX_MARKER_BYTES)
    except safe_open.UnsafePath as exc:
        raise KnowledgeExportError(
            f"Refusing --overwrite on {output_dir}: it does not contain a valid Universal Agents "
            "knowledge export marker. Choose a new folder or empty it manually."
        ) from exc
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KnowledgeExportError(
            f"Refusing --overwrite on {output_dir}: the export marker file is unreadable."
        ) from exc
    if not isinstance(payload, dict) or payload.get("exporter") != EXPORTER_ID:
        raise KnowledgeExportError(
            f"Refusing --overwrite on {output_dir}: it was not created by the knowledge exporter."
        )
    recorded = payload.get("files")
    if not isinstance(recorded, list) or not all(isinstance(item, str) for item in recorded):
        raise KnowledgeExportError(
            f"Refusing --overwrite on {output_dir}: the export marker does not list the exported files. "
            "Choose a new folder or empty it manually."
        )
    return {item for item in recorded} | {EXPORT_MARKER_FILENAME}


def _expected_parent_dirs(expected_files: set[str]) -> set[str]:
    expected_dirs: set[str] = set()
    for relpath in expected_files:
        parts = relpath.split("/")
        for depth in range(1, len(parts)):
            expected_dirs.add("/".join(parts[:depth]))
    return expected_dirs


def _is_ignored_os_metadata_file(entry: os.DirEntry[str]) -> bool:
    return (
        not entry.is_symlink()
        and not entry.is_dir(follow_symlinks=False)
        and entry.name.lower() in _IGNORED_OS_METADATA_FILES
    )


def _walk_unexpected_entries(
    current: Path,
    prefix: str,
    *,
    expected_files: set[str],
    expected_dirs: set[str],
    unexpected: list[str],
) -> bool:
    has_obsidian = False
    with os.scandir(current) as entries:
        items = [entry for entry in entries if not _is_ignored_os_metadata_file(entry)]
    if prefix and not items and prefix not in expected_dirs:
        unexpected.append(f"{prefix}/")
        return False
    for entry in items:
        rel = f"{prefix}/{entry.name}" if prefix else entry.name
        if entry.is_symlink():
            unexpected.append(rel)
            continue
        if not prefix and entry.name == _OBSIDIAN_DIRNAME and entry.is_dir(follow_symlinks=False):
            has_obsidian = True
            _scan_obsidian_for_symlinks(Path(entry.path), rel, unexpected)
            continue
        if entry.is_dir(follow_symlinks=False):
            _walk_unexpected_entries(
                Path(entry.path),
                rel,
                expected_files=expected_files,
                expected_dirs=expected_dirs,
                unexpected=unexpected,
            )
            continue
        if rel not in expected_files:
            unexpected.append(rel)
    return has_obsidian


def _scan_unexpected_entries(
    output_dir: Path,
    expected_files: set[str],
) -> tuple[bool, list[str]]:
    """Inspect ``output_dir`` without following symlinks; report ``.obsidian`` and extra entries."""

    unexpected: list[str] = []
    has_obsidian = _walk_unexpected_entries(
        output_dir,
        "",
        expected_files=expected_files,
        expected_dirs=_expected_parent_dirs(expected_files),
        unexpected=unexpected,
    )
    unexpected.sort()
    return has_obsidian, unexpected


def _scan_obsidian_for_symlinks(current: Path, prefix: str, unexpected: list[str]) -> None:
    with os.scandir(current) as entries:
        for entry in entries:
            rel = f"{prefix}/{entry.name}"
            if entry.is_symlink():
                unexpected.append(rel)
            elif entry.is_dir(follow_symlinks=False):
                _scan_obsidian_for_symlinks(Path(entry.path), rel, unexpected)


def _check_directory_target(output_dir: Path, *, overwrite: bool) -> _ExistingTargetPlan:
    """Validate ``output_dir`` before staging and determine whether to replace and keep ``.obsidian``."""

    try:
        info = os.lstat(output_dir)
    except FileNotFoundError:
        return _ExistingTargetPlan(replace_existing=False, preserve_obsidian=False)
    if stat.S_ISLNK(info.st_mode):
        raise KnowledgeExportError(f"Refusing to write export to symbolic link: {output_dir}")
    if not stat.S_ISDIR(info.st_mode):
        raise KnowledgeExportError(f"Output path exists and is not a directory: {output_dir}")
    with os.scandir(output_dir) as entries:
        has_non_metadata_entries = any(not _is_ignored_os_metadata_file(entry) for entry in entries)
    if not has_non_metadata_entries:
        return _ExistingTargetPlan(replace_existing=True, preserve_obsidian=False)
    if not overwrite:
        raise KnowledgeExportError(
            f"Output directory {output_dir} is not empty. Pass --overwrite to replace a previous knowledge export."
        )
    expected_files = _read_existing_export_marker_files(output_dir)
    has_obsidian, unexpected = _scan_unexpected_entries(output_dir, expected_files)
    if unexpected:
        sample = ", ".join(unexpected[:_MAX_UNEXPECTED_REPORTED])
        extra = f" (and {len(unexpected) - _MAX_UNEXPECTED_REPORTED} more)" if len(unexpected) > _MAX_UNEXPECTED_REPORTED else ""
        raise KnowledgeExportError(
            f"Refusing --overwrite on {output_dir}: found files not created by the knowledge exporter "
            f"({sample}{extra}). Move those files out or choose a new output folder."
        )
    return _ExistingTargetPlan(replace_existing=True, preserve_obsidian=has_obsidian, had_marker=True)


def _write_staged_file(root: Path, parts: tuple[str, ...], content: bytes) -> None:
    current = root
    for segment in parts[:-1]:
        current = current / segment
        if not current.exists():
            os.mkdir(current, _DIR_MODE)
            os.chmod(current, _DIR_MODE)
    target = current / parts[-1]
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(target, flags, _FILE_MODE)
    try:
        os.fchmod(fd, _FILE_MODE)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if fd >= 0:
            os.close(fd)


def _copy_obsidian_dir_recursive(backup_root: Path, dest_root: Path, rel_parts: tuple[str, ...]) -> None:
    dest_dir = dest_root.joinpath(*rel_parts)
    if not dest_dir.exists():
        os.mkdir(dest_dir, _DIR_MODE)
        os.chmod(dest_dir, _DIR_MODE)
    dir_fd = safe_open.open_directory(backup_root, rel_parts)
    try:
        entries = sorted(os.listdir(dir_fd))
        for name in entries:
            child_stat = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            if stat.S_ISLNK(child_stat.st_mode):
                raise KnowledgeExportError(
                    f"Refusing to carry over symbolic link inside {_OBSIDIAN_DIRNAME}: {name}"
                )
            if not stat.S_ISDIR(child_stat.st_mode) and name.lower() in _IGNORED_OS_METADATA_FILES:
                continue
            child_parts = (*rel_parts, name)
            if stat.S_ISDIR(child_stat.st_mode):
                _copy_obsidian_dir_recursive(backup_root, dest_root, child_parts)
            elif stat.S_ISREG(child_stat.st_mode):
                data = safe_open.read_bytes(backup_root, child_parts)
                _write_staged_file(dest_root, child_parts, data)
    finally:
        os.close(dir_fd)


def _copy_obsidian_tree_safe(backup_root: Path, dest_root: Path) -> None:
    """Copy ``.obsidian`` settings from ``backup_root`` to ``dest_root`` via ``safe_open`` (F11)."""

    _copy_obsidian_dir_recursive(backup_root, dest_root, (_OBSIDIAN_DIRNAME,))


def _ensure_parent_dir(output_path: Path) -> Path:
    parent = output_path.parent
    if parent.exists():
        info = os.lstat(parent)
        if stat.S_ISLNK(info.st_mode):
            if not parent.is_dir():
                raise KnowledgeExportError(f"Parent path is not a directory: {parent}")
        elif not stat.S_ISDIR(info.st_mode):
            raise KnowledgeExportError(f"Parent path is not a directory: {parent}")
    else:
        parent.mkdir(parents=True, exist_ok=True, mode=_DIR_MODE)
    return parent


def write_export_directory(
    files: Mapping[str, bytes],
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Stage an export in a sibling temp directory (0700 dirs, 0600 files) and swap atomically."""

    target = Path(output_dir).expanduser()
    parent = _ensure_parent_dir(target)
    plan = _check_directory_target(target, overwrite=overwrite)

    file_list = sorted(files)
    marker_bytes = (
        json.dumps(
            {
                "exporter": EXPORTER_ID,
                "schema_version": EXPORT_SCHEMA_VERSION,
                "files": file_list,
            },
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    all_files = dict(files)
    all_files[EXPORT_MARKER_FILENAME] = marker_bytes

    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.ua-export-", dir=parent))
    os.chmod(staging, _DIR_MODE)
    try:
        for relpath in sorted(all_files):
            parts = validate_archive_relpath(relpath)
            _write_staged_file(staging, parts, all_files[relpath])
        if not plan.replace_existing:
            os.rename(staging, target)
            return target
        backup = parent / f".{target.name}.ua-export-old-{secrets.token_hex(6)}"
        os.rename(target, backup)
        try:
            os.rename(staging, target)
        except BaseException:
            try:
                os.rename(backup, target)
            except OSError:
                logger.error(
                    "Failed to restore previous export after swap error. event=knowledge_export_restore_failed backup=%s",
                    backup,
                )
            raise
        # Re-scan backup after swap to detect notes added during staging and copy latest .obsidian safely (F11).
        unexpected: list[str] = []
        has_obsidian = False
        marker_ok = True
        if plan.had_marker:
            try:
                backup_expected = _read_existing_export_marker_files(backup)
                has_obsidian, unexpected = _scan_unexpected_entries(backup, backup_expected)
            except (KnowledgeExportError, OSError):
                marker_ok = False
        else:
            has_obsidian, unexpected = _scan_unexpected_entries(backup, set())

        obsidian_has_unexpected = any(
            item == _OBSIDIAN_DIRNAME or item.startswith(f"{_OBSIDIAN_DIRNAME}/")
            for item in unexpected
        )
        obsidian_copy_ok = True
        if has_obsidian and not obsidian_has_unexpected:
            try:
                _copy_obsidian_tree_safe(backup, target)
            except (KnowledgeExportError, safe_open.UnsafePath, OSError) as exc:
                obsidian_copy_ok = False
                logger.warning(
                    "Could not carry over %s from previous export; keeping backup folder %s (%s). "
                    "event=knowledge_export_obsidian_copy_failed backup=%s",
                    _OBSIDIAN_DIRNAME,
                    backup,
                    exc,
                    backup,
                )

        if not marker_ok or unexpected or not obsidian_copy_ok:
            sample = ", ".join(unexpected[:_MAX_UNEXPECTED_REPORTED])
            extra = (
                f" (and {len(unexpected) - _MAX_UNEXPECTED_REPORTED} more)"
                if len(unexpected) > _MAX_UNEXPECTED_REPORTED
                else ""
            )
            logger.warning(
                "Kept previous export backup at %s because files changed during staging%s. "
                "Move any files you want to keep into %s, then delete %s. "
                "event=knowledge_export_backup_retained backup=%s unexpected_count=%d",
                backup,
                f" ({sample}{extra})" if sample else "",
                target,
                backup,
                backup,
                len(unexpected),
            )
            return target

        shutil.rmtree(backup)
        return target
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


def _check_zip_target(target: Path, *, overwrite: bool) -> None:
    """Validate a destination ZIP path before staging or collecting."""

    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode):
        raise KnowledgeExportError(f"Refusing to write ZIP archive to symbolic link: {target}")
    if not stat.S_ISREG(info.st_mode):
        raise KnowledgeExportError(f"Output path exists and is not a regular file: {target}")
    if not overwrite:
        raise KnowledgeExportError(f"Output file already exists: {target}. Pass --overwrite to replace it.")


def write_export_zip_file(
    zip_bytes: bytes,
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a ZIP archive atomically with mode 0600, refusing symlinks."""

    target = Path(output_path).expanduser()
    parent = _ensure_parent_dir(target)
    _check_zip_target(target, overwrite=overwrite)

    temp_name = parent / f".{target.name}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(temp_name, flags, _FILE_MODE)
    replaced = False
    try:
        os.fchmod(fd, _FILE_MODE)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(zip_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
        replaced = True
        return target
    finally:
        if fd >= 0:
            os.close(fd)
        if not replaced:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass


def _format_empty_export_error(
    *,
    team_id: str,
    space: ExportSpace,
    person_id: str,
    include_archived: bool,
) -> str:
    details = [f"team={team_id!r}", f"space={space.value!r}"]
    if person_id.strip():
        details.append(f"person_id={person_id.strip()!r}")
    hints = ["Check --team-id"]
    if space in {ExportSpace.PERSONAL, ExportSpace.ALL}:
        hints.append("verify --person-id (run '/user list' in chat to list person IDs)")
    if not include_archived:
        hints.append("or pass --include-archived if all matching pages are archived")
    return f"No knowledge pages matched ({', '.join(details)}). {'; '.join(hints)}."


def export_knowledge_offline(
    *,
    config_path: str | Path,
    output_path: str | Path,
    options: ExportOptions,
    person_id: str = "",
    team_id: str | None = None,
    as_zip: bool = False,
    overwrite: bool = False,
    allow_empty: bool = False,
) -> ExportResult:
    """End-to-end offline export from ``instance_config.yaml`` to directory or ZIP."""

    # Pre-check the destination before reading the database so refused targets fail fast (C27).
    target = Path(output_path).expanduser()
    if as_zip:
        _check_zip_target(target, overwrite=overwrite)
    else:
        _check_directory_target(target, overwrite=overwrite)

    bundle = collect_offline_export_bundle(
        config_path,
        team_id=team_id,
        space=options.space,
        person_id=person_id,
        include_archived=options.include_archived,
        include_notes=options.include_notes,
        include_history=options.include_history,
    )
    if not bundle.pages and not allow_empty:
        raise KnowledgeExportError(
            _format_empty_export_error(
                team_id=bundle.team_id,
                space=options.space,
                person_id=person_id,
                include_archived=options.include_archived,
            )
        )
    files = render_export_files(bundle, options)
    if as_zip:
        written = write_export_zip_file(zip_export_files(files), target, overwrite=overwrite)
    else:
        written = write_export_directory(files, target, overwrite=overwrite)
    team_count = sum(1 for page in bundle.pages if page.space is KnowledgeSpace.TEAM)
    personal_count = sum(1 for page in bundle.pages if page.space is KnowledgeSpace.PERSONAL)
    return ExportResult(
        output_path=written,
        format=options.format,
        page_count=len(bundle.pages),
        file_count=len(files),
        truncated=bundle.truncated,
        team_page_count=team_count,
        personal_page_count=personal_count,
    )
