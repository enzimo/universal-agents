"""Open-format Knowledge Base exporter core (data model, renderers, and ZIP builder).

This module stays free of database, filesystem, and CLI imports so the gateway
can import ``build_export_zip_bytes`` and ``format_editor_label`` without
pulling in offline storage or argparse dependencies. Offline store collection
and directory writing live in ``knowledge_base.export_offline``; the command
line lives in ``assistant_gateway.knowledge_export_cli``.
"""

from __future__ import annotations

import io
import json
import logging
import stat
import threading
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from knowledge_base.export_errors import (
    ExportCancelledError,
    ExportSizeLimitError,
    KnowledgeExportError,
    check_export_cancelled,
    wrap_page_render_error,
)
from knowledge_base.export_html import render_static_html_files
from knowledge_base.export_links import PageTarget, rewrite_vault_wikilinks
from ua_kernel.knowledge.vocabulary import ActorKind, KnowledgeSpace, PageStatus
from visual_language.design import render_merged_front_matter

LOGGER = logging.getLogger(__name__)

EXPORTER_ID = "universal-agents-knowledge-export"
EXPORT_SCHEMA_VERSION = 1
DEFAULT_MAX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
_ZIP_MEMBER_MODE = 0o644
_ZIP_FIXED_DATE_TIME = (2026, 1, 1, 0, 0, 0)
_MAX_SLUG_LENGTH = 120

__all__ = [
    "DEFAULT_MAX_UNCOMPRESSED_BYTES",
    "EXPORTER_ID",
    "EXPORT_SCHEMA_VERSION",
    "ExportBundle",
    "ExportCancelledError",
    "ExportFormat",
    "ExportNote",
    "ExportOptions",
    "ExportPage",
    "ExportRevision",
    "ExportSizeLimitError",
    "ExportSpace",
    "KnowledgeExportError",
    "build_export_manifest",
    "build_export_zip_bytes",
    "format_editor_label",
    "render_export_files",
    "render_markdown_vault_files",
    "validate_archive_relpath",
    "validate_slug_component",
    "zip_export_files",
]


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
    incomplete: bool = False
    failed_reads: int = 0
    notes_per_page_limit: int | None = None
    page_limit: int | None = None
    total_available_pages: int | None = None


@dataclass(frozen=True)
class ExportOptions:
    format: ExportFormat = ExportFormat.MARKDOWN
    space: ExportSpace = ExportSpace.TEAM
    include_archived: bool = False
    include_notes: bool = True
    include_history: bool = False
    max_uncompressed_bytes: int | None = DEFAULT_MAX_UNCOMPRESSED_BYTES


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


def validate_archive_relpath(relpath: str) -> tuple[str, ...]:
    """Verify a relative POSIX archive path has no traversal or empty segments."""

    if not relpath or relpath.startswith("/") or "\\" in relpath or "\x00" in relpath:
        raise KnowledgeExportError(f"Unsafe export path: {relpath!r}")
    parts = tuple(relpath.split("/"))
    for part in parts:
        if part in {"", ".", ".."}:
            raise KnowledgeExportError(f"Unsafe export path segment in {relpath!r}")
    return parts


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
        "incomplete": bundle.incomplete,
        "failed_reads": bundle.failed_reads,
        "page_limit": bundle.page_limit,
        "total_available_pages": bundle.total_available_pages,
        "include_archived": bundle.include_archived,
        "include_notes": bundle.include_notes,
        "notes_per_page_limit": bundle.notes_per_page_limit,
        "include_history": bundle.include_history,
    }


def _vault_target_stem(page: ExportPage) -> str:
    validate_slug_component(page.slug)
    if page.status is PageStatus.ARCHIVED:
        return f"archived/{page.space.value}/{page.slug}"
    return f"{page.space.value}/{page.slug}"


def _render_vault_readme(bundle: ExportBundle) -> str:
    if not bundle.include_notes:
        notes_line = "no"
    elif bundle.notes_per_page_limit is not None:
        notes_line = (
            f"up to the {bundle.notes_per_page_limit} newest open notes per page "
            "(the offline CLI export includes all)"
        )
    else:
        notes_line = "yes"
    lines = [
        "# Knowledge Base Export",
        "",
        f"- **Team:** `{bundle.team_id}`",
        f"- **Scope:** `{bundle.space.value}`",
        f"- **Exported at (UTC):** `{bundle.exported_at_utc}`",
        f"- **Pages included:** {len(bundle.pages)}",
        f"- **Archived pages included:** {'yes' if bundle.include_archived else 'no'}",
        f"- **Open notes included:** {notes_line}",
        f"- **Revision history included:** {'yes' if bundle.include_history else 'no'}",
        f"- **Truncated:** {'yes' if bundle.truncated else 'no'}",
    ]
    if bundle.incomplete:
        lines.append("- **Incomplete export:** yes")
    if bundle.failed_reads > 0:
        lines.append(f"- **Failed reads:** {bundle.failed_reads}")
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
    if bundle.incomplete:
        failed_hint = (
            f" ({bundle.failed_reads} page(s) could not be read)"
            if bundle.failed_reads > 0
            else ""
        )
        lines.extend(
            [
                "",
                f"> **Warning:** The page list changed while this export was collected{failed_hint}, so some pages "
                "may be missing or out of date. Run the export again or use "
                "`assistant_cli knowledge export --config <instance_config.yaml>` for a consistent snapshot.",
            ]
        )
    lines.extend(
        [
            "",
            "## Folder layout",
            "",
            "- `team/<slug>.md` — active team knowledge pages",
            "- `personal/<slug>.md` — active personal knowledge pages (when exported)",
            "- `archived/<space>/<slug>.md` — archived pages (when `--include-archived` is enabled; "
            "merged pages are omitted because their names redirect to the kept target page)",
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
    def _rewrite_links(text: str) -> str:
        return rewrite_vault_wikilinks(
            page.space,
            text,
            vault_paths=vault_paths,
            redirects=redirects,
        )

    front_matter, stripped_body = render_merged_front_matter(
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
        },
        page.body,
        value_transform=_rewrite_links,
    )
    body = _rewrite_links(stripped_body).rstrip()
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
    def _rewrite_links(text: str) -> str:
        return rewrite_vault_wikilinks(
            page.space,
            text,
            vault_paths=vault_paths,
            redirects=redirects,
        )

    front_matter, stripped_body = render_merged_front_matter(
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
        },
        rev.body,
        value_transform=_rewrite_links,
    )
    body = _rewrite_links(stripped_body).rstrip()
    return f"{front_matter}{body}\n"


def _render_vault_page_bytes(
    page: ExportPage,
    *,
    vault_paths: Mapping[PageTarget, str],
    redirects: Mapping[PageTarget, PageTarget],
    include_notes: bool,
) -> bytes:
    try:
        rendered = _render_markdown_page(
            page,
            vault_paths=vault_paths,
            redirects=redirects,
            include_notes=include_notes,
        )
    except KnowledgeExportError:
        raise
    except Exception as exc:
        raise wrap_page_render_error(
            f"{page.space.value}/{page.slug}",
            exc,
            logger=LOGGER,
            event="knowledge_export_vault_render_failed",
        ) from exc
    return rendered.encode("utf-8")


def _render_vault_revision_bytes(
    page: ExportPage,
    rev: ExportRevision,
    *,
    vault_paths: Mapping[PageTarget, str],
    redirects: Mapping[PageTarget, PageTarget],
) -> bytes:
    try:
        rendered = _render_markdown_revision(
            page,
            rev,
            vault_paths=vault_paths,
            redirects=redirects,
        )
    except KnowledgeExportError:
        raise
    except Exception as exc:
        raise wrap_page_render_error(
            f"{page.space.value}/{page.slug}@rev-{rev.revision}",
            exc,
            logger=LOGGER,
            event="knowledge_export_vault_render_failed",
        ) from exc
    return rendered.encode("utf-8")


def render_markdown_vault_files(
    bundle: ExportBundle,
    *,
    manifest_bytes: bytes,
    on_file_bytes: Callable[[int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, bytes]:
    """Build the Obsidian / Quiet.md Markdown vault file map."""

    check_export_cancelled(cancel_event)
    vault_paths: dict[PageTarget, str] = {
        (page.space, page.slug): _vault_target_stem(page) for page in bundle.pages
    }
    files: dict[str, bytes] = {}

    def _add(relpath: str, payload: bytes) -> None:
        check_export_cancelled(cancel_event)
        if on_file_bytes is not None:
            on_file_bytes(len(payload))
        files[relpath] = payload

    _add("README.md", _render_vault_readme(bundle).encode("utf-8"))
    _add("manifest.json", manifest_bytes)
    for page in bundle.pages:
        check_export_cancelled(cancel_event)
        stem = vault_paths[(page.space, page.slug)]
        _add(
            f"{stem}.md",
            _render_vault_page_bytes(
                page,
                vault_paths=vault_paths,
                redirects=bundle.redirects,
                include_notes=bundle.include_notes,
            ),
        )
        if bundle.include_history:
            for rev in page.revisions:
                check_export_cancelled(cancel_event)
                hist_path = f"_history/{page.space.value}/{page.slug}/rev-{rev.revision:04d}.md"
                _add(
                    hist_path,
                    _render_vault_revision_bytes(
                        page,
                        rev,
                        vault_paths=vault_paths,
                        redirects=bundle.redirects,
                    ),
                )
    return files


def _raise_size_limit_error(limit: int) -> None:
    limit_mb = max(1, (limit + (1024 * 1024) - 1) // (1024 * 1024))
    raise ExportSizeLimitError(
        limit,
        f"Export exceeds maximum uncompressed size limit ({limit} bytes, ~{limit_mb} MiB). "
        "Raise the limit with --max-size-mb (offline CLI) or omit --include-history.",
    )


def _estimate_raw_bundle_bytes(bundle: ExportBundle) -> int:
    """Fast raw-text size pre-check so clearly oversized bundles fail before rendering (C45, C50)."""

    total = 0
    for page in bundle.pages:
        total += len(page.body.encode("utf-8"))
        if bundle.include_notes:
            for note in page.notes:
                total += len(note.body.encode("utf-8"))
        if bundle.include_history:
            for rev in page.revisions:
                total += len(rev.body.encode("utf-8"))
    return total


def _make_size_checker(limit: int | None) -> Callable[[int], None] | None:
    if limit is None:
        return None
    total = 0

    def _check(byte_count: int) -> None:
        nonlocal total
        total += byte_count
        if total > limit:
            _raise_size_limit_error(limit)

    return _check


def render_export_files(
    bundle: ExportBundle,
    options: ExportOptions,
    *,
    cancel_event: threading.Event | None = None,
) -> dict[str, bytes]:
    """Render an ``ExportBundle`` to validated relative POSIX file paths and enforce size limits."""

    check_export_cancelled(cancel_event)
    for page in bundle.pages:
        validate_slug_component(page.slug)
    if (
        options.max_uncompressed_bytes is not None
        and _estimate_raw_bundle_bytes(bundle) > options.max_uncompressed_bytes
    ):
        _raise_size_limit_error(options.max_uncompressed_bytes)
    manifest_bytes = (
        json.dumps(build_export_manifest(bundle, options.format), indent=2, sort_keys=False) + "\n"
    ).encode("utf-8")
    check_size = _make_size_checker(options.max_uncompressed_bytes)
    if options.format is ExportFormat.MARKDOWN:
        files = render_markdown_vault_files(
            bundle,
            manifest_bytes=manifest_bytes,
            on_file_bytes=check_size,
            cancel_event=cancel_event,
        )
    else:
        files = render_static_html_files(
            bundle,
            manifest_bytes=manifest_bytes,
            on_file_bytes=check_size,
            cancel_event=cancel_event,
        )

    for relpath in files:
        validate_archive_relpath(relpath)
    return files


def zip_export_files(
    files: Mapping[str, bytes],
    *,
    cancel_event: threading.Event | None = None,
) -> bytes:
    """Pack a validated file map into a deterministic, zip-slip-safe ZIP archive."""

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relpath in sorted(files):
            check_export_cancelled(cancel_event)
            validate_archive_relpath(relpath)
            info = zipfile.ZipInfo(filename=relpath, date_time=_ZIP_FIXED_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | _ZIP_MEMBER_MODE) << 16
            archive.writestr(info, files[relpath])
    return buf.getvalue()


def build_export_zip_bytes(
    bundle: ExportBundle,
    options: ExportOptions,
    *,
    cancel_event: threading.Event | None = None,
) -> bytes:
    """Build a deterministic, zip-slip-safe ZIP archive in memory."""

    return zip_export_files(
        render_export_files(bundle, options, cancel_event=cancel_event),
        cancel_event=cancel_event,
    )
