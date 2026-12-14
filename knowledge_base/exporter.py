"""Open-format Knowledge Base exporter (Obsidian/Quiet Markdown vault and static HTML).

Used in two modes with one shared rendering and packaging pipeline:
- Offline CLI (``assistant_cli knowledge export`` / ``scripts/export_knowledge.py``):
  locates the manager database through ``--config`` and reads a consistent
  single-transaction snapshot through ``KnowledgeRepository.export_snapshot``
  under ``storage.read_only.read_only_repositories()``, with zero schema setup
  or mutation.
- Gateway browser download (``GET /api/web-chat/knowledge/export``): builds an
  ``ExportBundle`` from existing ``knowledge.*`` commands and calls
  ``build_export_zip_bytes``.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import secrets
import shutil
import sqlite3
import stat
import sys
import tempfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from access_control import safe_open
from knowledge_base.export_html import render_static_html_files
from knowledge_base.export_links import PageTarget, rewrite_vault_wikilinks
from knowledge_base.records import KnowledgeExportSnapshot
from knowledge_base.vocabulary import ActorKind, KnowledgeSpace, PageStatus
from storage.config import StorageSettings
from storage.knowledge_repository import create_knowledge_repository
from storage.read_only import read_only_repositories

logger = logging.getLogger(__name__)

EXPORTER_ID = "universal-agents-knowledge-export"
EXPORT_SCHEMA_VERSION = 1
EXPORT_MARKER_FILENAME = ".ua-knowledge-export-marker.json"
DEFAULT_MAX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
_DIR_MODE = 0o700
_FILE_MODE = 0o600
_ZIP_MEMBER_MODE = 0o644
_ZIP_FIXED_DATE_TIME = (2026, 1, 1, 0, 0, 0)
_MAX_SLUG_LENGTH = 120


class KnowledgeExportError(Exception):
    """Plain-language error raised when a knowledge export cannot proceed."""


class ExportFormat(StrEnum):
    MARKDOWN = "markdown"
    HTML = "html"


class ExportSpace(StrEnum):
    TEAM = "team"
    PERSONAL = "personal"
    ALL = "all"


@dataclass(frozen=True)
class ExportNote:
    note_id: str
    body: str
    status: str
    author: str
    created_at_utc: str


@dataclass(frozen=True)
class ExportRevision:
    revision: int
    title: str
    page_type: str
    summary: str
    tags: tuple[str, ...]
    body: str
    status: PageStatus
    change_kind: str
    change_summary: str
    author: str
    created_at_utc: str


@dataclass(frozen=True)
class ExportPage:
    space: KnowledgeSpace
    slug: str
    title: str
    page_type: str
    summary: str
    tags: tuple[str, ...]
    body: str
    status: PageStatus
    revision: int
    created_at_utc: str
    updated_at_utc: str
    updated_by: str
    notes: tuple[ExportNote, ...] = ()
    revisions: tuple[ExportRevision, ...] = ()


@dataclass(frozen=True)
class ExportBundle:
    team_id: str
    space: ExportSpace
    exported_at_utc: str
    pages: tuple[ExportPage, ...]
    redirects: dict[PageTarget, PageTarget] = field(default_factory=dict)
    include_archived: bool = False
    include_notes: bool = True
    include_history: bool = False
    truncated: bool = False
    page_limit: int | None = None
    total_available_pages: int | None = None


@dataclass(frozen=True)
class ExportOptions:
    format: ExportFormat = ExportFormat.MARKDOWN
    space: ExportSpace = ExportSpace.TEAM
    include_archived: bool = False
    include_notes: bool = True
    include_history: bool = False
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES


@dataclass(frozen=True)
class ExportResult:
    output_path: Path
    format: ExportFormat
    page_count: int
    file_count: int
    truncated: bool


def format_editor_label(kind: str, agent_type: str = "") -> str:
    """Derive a portable editor label strictly from ``kind`` and ``agent_type``.

    Never returns ``"You"``, display names, or raw person IDs, so offline CLI
    exports and gateway browser exports produce identical attribution.
    """

    normalized_kind = (kind or "").strip().lower()
    if normalized_kind == ActorKind.AGENT.value:
        cleaned_agent = (agent_type or "").strip()
        return cleaned_agent or "Agent"
    if normalized_kind == ActorKind.PERSON.value:
        return "Person"
    if normalized_kind == ActorKind.SYSTEM.value:
        return "System"
    return "Unknown"


def validate_slug_component(slug: str) -> str:
    """Verify a page slug is a single safe path component."""

    if (
        not slug
        or slug in {".", ".."}
        or "/" in slug
        or "\\" in slug
        or "\x00" in slug
        or len(slug) > _MAX_SLUG_LENGTH
    ):
        raise KnowledgeExportError(f"Unsafe page slug in export: {slug!r}")
    return slug


def _validate_archive_relpath(relpath: str) -> tuple[str, ...]:
    if not relpath or relpath.startswith("/") or "\\" in relpath or "\x00" in relpath:
        raise KnowledgeExportError(f"Unsafe export path: {relpath!r}")
    parts = tuple(relpath.split("/"))
    for part in parts:
        if part in {"", ".", ".."}:
            raise KnowledgeExportError(f"Unsafe export path segment in {relpath!r}")
    return parts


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
        raise KnowledgeExportError("--person-id is required when exporting personal knowledge pages.")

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
            raise KnowledgeExportError(
                "The knowledge database file was not found yet. Start the instance once before exporting."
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


def build_export_manifest(bundle: ExportBundle, fmt: ExportFormat) -> dict[str, Any]:
    """Structured export manifest included in every archive and directory export."""

    return {
        "exporter": EXPORTER_ID,
        "schema_version": EXPORT_SCHEMA_VERSION,
        "format": fmt.value,
        "team_id": bundle.team_id,
        "scope": bundle.space.value,
        "exported_at_utc": bundle.exported_at_utc,
        "page_count": len(bundle.pages),
        "truncated": bundle.truncated,
        "page_limit": bundle.page_limit,
        "total_available_pages": bundle.total_available_pages,
        "include_archived": bundle.include_archived,
        "include_notes": bundle.include_notes,
        "include_history": bundle.include_history,
    }


def _vault_target_stem(page: ExportPage) -> str:
    validate_slug_component(page.slug)
    if page.status is PageStatus.ARCHIVED:
        return f"archived/{page.space.value}/{page.slug}"
    return f"{page.space.value}/{page.slug}"


def _render_front_matter(fields: Mapping[str, Any]) -> str:
    dumped = yaml.safe_dump(dict(fields), sort_keys=False, allow_unicode=True)
    return f"---\n{dumped}---\n\n"


def _render_vault_readme(bundle: ExportBundle) -> str:
    lines = [
        "# Knowledge Base Export",
        "",
        f"- **Team:** `{bundle.team_id}`",
        f"- **Scope:** `{bundle.space.value}`",
        f"- **Exported at (UTC):** `{bundle.exported_at_utc}`",
        f"- **Pages included:** {len(bundle.pages)}",
        f"- **Archived pages included:** {'yes' if bundle.include_archived else 'no'}",
        f"- **Open notes included:** {'yes' if bundle.include_notes else 'no'}",
        f"- **Revision history included:** {'yes' if bundle.include_history else 'no'}",
        f"- **Truncated:** {'yes' if bundle.truncated else 'no'}",
    ]
    if bundle.truncated:
        limit_display = bundle.page_limit if bundle.page_limit is not None else len(bundle.pages)
        total_hint = (
            f" (of {bundle.total_available_pages} available)"
            if bundle.total_available_pages is not None
            else ""
        )
        lines.extend(
            [
                "",
                f"> **Warning:** This export was cut short at the {limit_display}-page limit"
                f"{total_hint}. Use `assistant_cli knowledge export --config <instance_config.yaml>` "
                "for a complete export with full revision history.",
            ]
        )
    lines.extend(
        [
            "",
            "## Folder layout",
            "",
            "- `team/<slug>.md` — active team knowledge pages",
            "- `personal/<slug>.md` — active personal knowledge pages (when exported)",
            "- `archived/<space>/<slug>.md` — archived pages (when `--include-archived` is enabled)",
            "- `_history/<space>/<slug>/rev-NNNN.md` — historical revisions (when `--include-history` is enabled)",
            "- `manifest.json` — machine-readable export summary",
            "",
            "Open this folder as an Obsidian vault or with any Markdown editor.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_markdown_page(
    page: ExportPage,
    *,
    vault_paths: Mapping[PageTarget, str],
    redirects: Mapping[PageTarget, PageTarget],
    include_notes: bool,
) -> str:
    front_matter = _render_front_matter(
        {
            "title": page.title,
            "slug": page.slug,
            "space": page.space.value,
            "type": page.page_type,
            "status": page.status.value,
            "revision": page.revision,
            "summary": page.summary,
            "tags": list(page.tags),
            "created_at": page.created_at_utc,
            "updated_at": page.updated_at_utc,
            "updated_by": page.updated_by,
        }
    )
    body = rewrite_vault_wikilinks(
        page.space,
        page.body,
        vault_paths=vault_paths,
        redirects=redirects,
    ).rstrip()
    parts = [front_matter, body, "\n"]
    if include_notes and page.notes:
        note_lines = ["\n## Open notes\n"]
        for note in page.notes:
            cleaned = note.body.replace("\r\n", "\n").strip()
            note_lines.append(f"- **{note.author}** ({note.created_at_utc}): {cleaned}\n")
        parts.extend(note_lines)
    return "".join(parts)


def _render_markdown_revision(
    page: ExportPage,
    rev: ExportRevision,
    *,
    vault_paths: Mapping[PageTarget, str],
    redirects: Mapping[PageTarget, PageTarget],
) -> str:
    front_matter = _render_front_matter(
        {
            "title": rev.title,
            "slug": page.slug,
            "space": page.space.value,
            "type": rev.page_type,
            "status": rev.status.value,
            "revision": rev.revision,
            "change_kind": rev.change_kind,
            "change_summary": rev.change_summary,
            "summary": rev.summary,
            "tags": list(rev.tags),
            "created_at": rev.created_at_utc,
            "updated_by": rev.author,
        }
    )
    body = rewrite_vault_wikilinks(
        page.space,
        rev.body,
        vault_paths=vault_paths,
        redirects=redirects,
    ).rstrip()
    return f"{front_matter}{body}\n"


def render_markdown_vault_files(
    bundle: ExportBundle,
    *,
    manifest_bytes: bytes,
) -> dict[str, bytes]:
    """Build the Obsidian / Quiet.md Markdown vault file map."""

    vault_paths: dict[PageTarget, str] = {
        (page.space, page.slug): _vault_target_stem(page) for page in bundle.pages
    }
    files: dict[str, bytes] = {
        "README.md": _render_vault_readme(bundle).encode("utf-8"),
        "manifest.json": manifest_bytes,
    }
    for page in bundle.pages:
        stem = vault_paths[(page.space, page.slug)]
        files[f"{stem}.md"] = _render_markdown_page(
            page,
            vault_paths=vault_paths,
            redirects=bundle.redirects,
            include_notes=bundle.include_notes,
        ).encode("utf-8")
        if bundle.include_history:
            for rev in page.revisions:
                hist_path = f"_history/{page.space.value}/{page.slug}/rev-{rev.revision:04d}.md"
                files[hist_path] = _render_markdown_revision(
                    page,
                    rev,
                    vault_paths=vault_paths,
                    redirects=bundle.redirects,
                ).encode("utf-8")
    return files


def render_export_files(bundle: ExportBundle, options: ExportOptions) -> dict[str, bytes]:
    """Render an ``ExportBundle`` to validated relative POSIX file paths and enforce size limits."""

    for page in bundle.pages:
        validate_slug_component(page.slug)
    manifest_bytes = (
        json.dumps(build_export_manifest(bundle, options.format), indent=2, sort_keys=False) + "\n"
    ).encode("utf-8")
    if options.format is ExportFormat.MARKDOWN:
        files = render_markdown_vault_files(bundle, manifest_bytes=manifest_bytes)
    else:
        files = render_static_html_files(bundle, manifest_bytes=manifest_bytes)

    total_bytes = 0
    for relpath, content in files.items():
        _validate_archive_relpath(relpath)
        total_bytes += len(content)
        if total_bytes > options.max_uncompressed_bytes:
            raise KnowledgeExportError(
                f"Export exceeds maximum uncompressed size limit ({options.max_uncompressed_bytes} bytes)."
            )
    return files


def _zip_files(files: Mapping[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relpath in sorted(files):
            _validate_archive_relpath(relpath)
            info = zipfile.ZipInfo(filename=relpath, date_time=_ZIP_FIXED_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | _ZIP_MEMBER_MODE) << 16
            archive.writestr(info, files[relpath])
    return buf.getvalue()


def build_export_zip_bytes(bundle: ExportBundle, options: ExportOptions) -> bytes:
    """Build a deterministic, zip-slip-safe ZIP archive in memory."""

    return _zip_files(render_export_files(bundle, options))


def _verify_existing_export_marker(output_dir: Path) -> None:
    try:
        raw = safe_open.read_bytes(output_dir, (EXPORT_MARKER_FILENAME,), max_bytes=4096)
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


def _check_directory_target(output_dir: Path, *, overwrite: bool) -> bool:
    """Validate ``output_dir`` before staging. Returns True when an existing directory will be replaced."""

    try:
        info = os.lstat(output_dir)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode):
        raise KnowledgeExportError(f"Refusing to write export to symbolic link: {output_dir}")
    if not stat.S_ISDIR(info.st_mode):
        raise KnowledgeExportError(f"Output path exists and is not a directory: {output_dir}")
    has_entries = any(output_dir.iterdir())
    if not has_entries:
        return True
    if not overwrite:
        raise KnowledgeExportError(
            f"Output directory {output_dir} is not empty. Pass --overwrite to replace a previous knowledge export."
        )
    _verify_existing_export_marker(output_dir)
    return True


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


def _ensure_parent_dir(output_path: Path) -> Path:
    parent = output_path.parent
    if parent.exists():
        info = os.lstat(parent)
        if stat.S_ISLNK(info.st_mode):
            # Follow parent only if it resolves to an existing directory (e.g., /var -> /private/var on macOS).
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
    replace_existing = _check_directory_target(target, overwrite=overwrite)

    marker_bytes = (
        json.dumps({"exporter": EXPORTER_ID, "schema_version": EXPORT_SCHEMA_VERSION}, indent=2) + "\n"
    ).encode("utf-8")
    all_files = dict(files)
    all_files[EXPORT_MARKER_FILENAME] = marker_bytes

    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.ua-export-", dir=parent))
    os.chmod(staging, _DIR_MODE)
    try:
        for relpath in sorted(all_files):
            parts = _validate_archive_relpath(relpath)
            _write_staged_file(staging, parts, all_files[relpath])
        if not replace_existing:
            os.rename(staging, target)
            return target
        backup = parent / f".{target.name}.ua-export-old-{secrets.token_hex(6)}"
        os.rename(target, backup)
        try:
            os.rename(staging, target)
        except BaseException:
            # Restore the previous export if final rename fails.
            try:
                os.rename(backup, target)
            except OSError:
                logger.error(
                    "Failed to restore previous export after swap error. event=knowledge_export_restore_failed backup=%s",
                    backup,
                )
            raise
        shutil.rmtree(backup)
        return target
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


def write_export_zip_file(
    zip_bytes: bytes,
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a ZIP archive atomically with mode 0600, refusing symlinks."""

    target = Path(output_path).expanduser()
    parent = _ensure_parent_dir(target)
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        info = None
    if info is not None:
        if stat.S_ISLNK(info.st_mode):
            raise KnowledgeExportError(f"Refusing to write ZIP archive to symbolic link: {target}")
        if not stat.S_ISREG(info.st_mode):
            raise KnowledgeExportError(f"Output path exists and is not a regular file: {target}")
        if not overwrite:
            raise KnowledgeExportError(f"Output file already exists: {target}. Pass --overwrite to replace it.")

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


def export_knowledge_offline(
    *,
    config_path: str | Path,
    output_path: str | Path,
    options: ExportOptions,
    person_id: str = "",
    team_id: str | None = None,
    as_zip: bool = False,
    overwrite: bool = False,
) -> ExportResult:
    """End-to-end offline export from ``instance_config.yaml`` to directory or ZIP."""

    bundle = collect_offline_export_bundle(
        config_path,
        team_id=team_id,
        space=options.space,
        person_id=person_id,
        include_archived=options.include_archived,
        include_notes=options.include_notes,
        include_history=options.include_history,
    )
    files = render_export_files(bundle, options)
    if as_zip:
        written = write_export_zip_file(_zip_files(files), output_path, overwrite=overwrite)
    else:
        written = write_export_directory(files, output_path, overwrite=overwrite)
    return ExportResult(
        output_path=written,
        format=options.format,
        page_count=len(bundle.pages),
        file_count=len(files),
        truncated=bundle.truncated,
    )


def add_export_arguments(parser: argparse.ArgumentParser) -> None:
    """Register CLI flags shared by ``assistant_cli knowledge export`` and ``scripts/export_knowledge.py``."""

    parser.add_argument(
        "--config",
        required=True,
        help="Path to instance_config.yaml (database location is read from this configuration)",
    )
    parser.add_argument(
        "--env",
        default=None,
        help="Optional .env file to load before reading instance configuration",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Destination folder (or .zip file path when --zip is set)",
    )
    parser.add_argument(
        "--format",
        choices=(ExportFormat.MARKDOWN.value, ExportFormat.HTML.value),
        default=ExportFormat.MARKDOWN.value,
        help="Export format: Obsidian/Quiet Markdown vault (default) or self-contained offline HTML",
    )
    parser.add_argument(
        "--space",
        choices=(ExportSpace.TEAM.value, ExportSpace.PERSONAL.value, ExportSpace.ALL.value),
        default=ExportSpace.TEAM.value,
        help="Knowledge space to export: team (default), personal, or all",
    )
    parser.add_argument(
        "--person-id",
        default="",
        help="Person ID whose personal pages to export (required for --space personal or all)",
    )
    parser.add_argument(
        "--team-id",
        default=None,
        help="Optional team ID override (defaults to the configured gateway.team_id)",
    )
    parser.add_argument(
        "--include-archived",
        action="store_true",
        help="Include archived pages alongside active pages",
    )
    parser.add_argument(
        "--no-notes",
        action="store_true",
        help="Exclude open notes from exported pages",
    )
    parser.add_argument(
        "--include-history",
        action="store_true",
        help="Include full page revision history",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Write a single .zip archive instead of an output folder",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing knowledge export folder (verified by its export marker) or existing ZIP file",
    )


def add_knowledge_parsers(subparsers: Any) -> None:
    """Register ``assistant_cli knowledge ...`` subcommands."""

    knowledge = subparsers.add_parser(
        "knowledge",
        help="Export knowledge base pages to open formats (Markdown vault or offline HTML)",
    )
    commands = knowledge.add_subparsers(dest="knowledge_command", required=True)
    export_cmd = commands.add_parser(
        "export",
        help="Export knowledge pages offline to an Obsidian/Quiet Markdown vault or static HTML wiki",
    )
    add_export_arguments(export_cmd)


def run_export_cli_args(args: argparse.Namespace) -> ExportResult:
    """Execute ``knowledge export`` from parsed argparse arguments."""

    options = ExportOptions(
        format=ExportFormat(args.format),
        space=ExportSpace(args.space),
        include_archived=bool(args.include_archived),
        include_notes=not bool(args.no_notes),
        include_history=bool(args.include_history),
    )
    try:
        result = export_knowledge_offline(
            config_path=args.config,
            output_path=args.output,
            options=options,
            person_id=str(args.person_id or ""),
            team_id=args.team_id,
            as_zip=bool(args.zip),
            overwrite=bool(args.overwrite),
        )
    except KnowledgeExportError as exc:
        raise SystemExit(str(exc)) from exc
    print(
        f"Exported {result.page_count} page(s) ({result.file_count} file(s), "
        f"format={result.format.value}) to {result.output_path}"
    )
    return result


def run_knowledge_command(args: argparse.Namespace) -> None:
    """Dispatch ``assistant_cli knowledge <subcommand>``."""

    if args.knowledge_command == "export":
        run_export_cli_args(args)
        return
    raise SystemExit(f"Unhandled knowledge command: {args.knowledge_command}")


def run_export_cli(argv: list[str] | None = None) -> int:
    """Standalone CLI entrypoint for ``scripts/export_knowledge.py``."""

    parser = argparse.ArgumentParser(
        prog="export_knowledge",
        description=(
            "Export Universal Agents knowledge pages offline (safe when UA is stopped or running) "
            "to an Obsidian/Quiet Markdown vault or self-contained static HTML wiki."
        ),
    )
    add_export_arguments(parser)
    args = parser.parse_args(argv)
    if args.env:
        try:
            from dotenv import load_dotenv
        except ImportError:
            load_dotenv = None
        if load_dotenv is not None:
            load_dotenv(args.env, override=False)
    try:
        run_export_cli_args(args)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        print(str(exc), file=sys.stderr)
        return 1
    return 0
