"""Gateway Wiki Health and browser export collector over existing ``knowledge.*`` commands.

This service never touches the database or Protocol 1 wire definitions directly.
Every read flows through ``GatewayKnowledgePages.run`` for the signed-in person,
preserving per-person isolation, blob resolution, and Protocol 1 boundaries while
enforcing:

- single-flight per-person Wiki Health scans with a 60-second TTL cache and
  immediate cancellation when all waiting clients disconnect (C07);
- a gateway-wide concurrency cap on browser ZIP exports (C07);
- server-resolved broken links and backlinks, shared 180-day staleness threshold
  (``DEFAULT_STALE_DAYS``), ``home`` exclusion from orphans, and partial-read
  reporting (C08);
- portable editor labels derived strictly from ``editor.kind`` and
  ``editor.agent_type`` via ``knowledge_base.exporter.format_editor_label``,
  matching offline CLI exports (C08).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from assistant_gateway.application.knowledge_pages import (
    KNOWLEDGE_OFF_TEXT,
    SIGN_IN_TEXT,
    GatewayKnowledgeRefused,
)
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.team_commands import (
    TeamCommandRefused,
    TeamServicesUnavailable,
)
from custom_messages.contracts.control_v1 import (
    KNOWLEDGE_PAGE_SIZE,
    KnowledgeCommandAction,
    KnowledgeCommandPayload,
    KnowledgePageDetailPayload,
    KnowledgePageSummaryPayload,
)
from knowledge_base.exporter import (
    ExportBundle,
    ExportFormat,
    ExportNote,
    ExportOptions,
    ExportPage,
    ExportSpace,
    build_export_zip_bytes,
    format_editor_label,
)
from knowledge_base.vocabulary import DEFAULT_STALE_DAYS, KnowledgeSpace, PageStatus

LOGGER = logging.getLogger(__name__)

HEALTH_MAX_PAGES = 500
EXPORT_MAX_PAGES = 200
READ_CONCURRENCY = 6
HEALTH_CACHE_TTL_SECONDS = 60.0
HEALTH_CACHE_MAX_ENTRIES = 256
MAX_CONCURRENT_EXPORTS = 2

EXPORT_BUSY_TEXT = "Another knowledge export is already running. Try again shortly."
HISTORY_NOT_SUPPORTED_TEXT = (
    "Revision history is not included in browser exports. "
    "Use `assistant_cli knowledge export --config <instance_config.yaml> --include-history` for full history."
)

_FATAL_REFUSAL_CODES = frozenset({"knowledge_off", "authorization_denied"})


class KnowledgeExportBusyError(Exception):
    """Raised when the gateway is already building the maximum number of concurrent exports."""


@dataclass(frozen=True)
class GatewayExportResult:
    """Built ZIP archive bytes plus manifest metadata returned in download headers."""

    zip_bytes: bytes
    filename: str
    scope: str
    format: str
    page_count: int
    truncated: bool
    page_limit: int
    total_available_pages: int
    failed_reads: int


@dataclass
class _InFlightHealthScan:
    task: asyncio.Task[dict[str, Any]]
    waiters: int = 0


@dataclass(frozen=True)
class _ListedPages:
    summaries: tuple[KnowledgePageSummaryPayload, ...]
    total_available: int
    truncated: bool


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(raw: str) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _spaces_for_scope(space: ExportSpace) -> tuple[Literal["team", "personal"], ...]:
    if space is ExportSpace.TEAM:
        return ("team",)
    if space is ExportSpace.PERSONAL:
        return ("personal",)
    return ("team", "personal")


async def _cancel_tasks(tasks: list[asyncio.Task[Any]]) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def _to_export_page(page: KnowledgePageDetailPayload, *, include_notes: bool) -> ExportPage:
    editor = page.last_editor
    updated_by = (
        format_editor_label(editor.kind, editor.agent_type)
        if editor is not None
        else format_editor_label("")
    )
    notes: tuple[ExportNote, ...] = ()
    if include_notes and page.open_notes:
        notes = tuple(
            ExportNote(
                note_id=note.note_id,
                body=note.body,
                status="open",
                author=format_editor_label(note.editor.kind, note.editor.agent_type),
                created_at_utc=note.created_at_utc,
            )
            for note in page.open_notes
        )
    return ExportPage(
        space=KnowledgeSpace(page.space),
        slug=page.page,
        title=page.title,
        page_type=page.page_type,
        summary=page.summary,
        tags=tuple(page.tags),
        body=page.body,
        status=PageStatus(page.status),
        revision=page.revision,
        created_at_utc=page.created_at_utc,
        updated_at_utc=page.updated_at_utc,
        updated_by=updated_by,
        notes=notes,
        revisions=(),
    )


def _append_broken_links(
    page: KnowledgePageDetailPayload,
    broken_links: list[dict[str, Any]],
    seen_broken: set[tuple[str, str, str, str]],
) -> None:
    for link in page.links:
        if link.exists:
            continue
        key = (page.space, page.page, link.space, link.page)
        if key in seen_broken:
            continue
        seen_broken.add(key)
        broken_links.append(
            {
                "source_space": page.space,
                "source_page": page.page,
                "source_title": page.title,
                "written": link.written,
                "target_space": link.space,
                "target_page": link.page,
            }
        )


def _summarize_health(
    pages: list[KnowledgePageDetailPayload],
    *,
    space: ExportSpace,
    now: datetime,
    total_pages: int,
    page_limit: int,
    truncated: bool,
    failed_reads: int,
) -> dict[str, Any]:
    stale_cutoff = now - timedelta(days=DEFAULT_STALE_DAYS)
    broken_links: list[dict[str, Any]] = []
    seen_broken: set[tuple[str, str, str, str]] = set()
    orphans: list[dict[str, Any]] = []
    stale_pages: list[dict[str, Any]] = []
    open_notes: list[dict[str, Any]] = []
    frozen_pages: list[dict[str, Any]] = []

    for page in pages:
        _append_broken_links(page, broken_links, seen_broken)
        if not page.backlinks and page.page != "home":
            orphans.append(
                {
                    "space": page.space,
                    "page": page.page,
                    "title": page.title,
                    "updated_at_utc": page.updated_at_utc,
                }
            )
        updated_dt = _parse_utc(page.updated_at_utc)
        if updated_dt is not None and updated_dt < stale_cutoff:
            stale_pages.append(
                {
                    "space": page.space,
                    "page": page.page,
                    "title": page.title,
                    "updated_at_utc": page.updated_at_utc,
                    "age_days": max(0, (now - updated_dt).days),
                }
            )
        if page.open_notes:
            open_notes.append(
                {
                    "space": page.space,
                    "page": page.page,
                    "title": page.title,
                    "open_note_count": len(page.open_notes),
                    "updated_at_utc": page.updated_at_utc,
                }
            )
        frozen_dt = _parse_utc(page.frozen_until_utc)
        if frozen_dt is not None and frozen_dt > now:
            frozen_pages.append(
                {
                    "space": page.space,
                    "page": page.page,
                    "title": page.title,
                    "frozen_until_utc": page.frozen_until_utc,
                }
            )

    broken_links.sort(
        key=lambda item: (
            item["source_space"],
            item["source_page"],
            item["target_space"],
            item["target_page"],
        )
    )
    orphans.sort(key=lambda item: (item["space"], item["page"]))
    stale_pages.sort(key=lambda item: (item["updated_at_utc"], item["space"], item["page"]))
    open_notes.sort(key=lambda item: (-item["open_note_count"], item["space"], item["page"]))
    frozen_pages.sort(key=lambda item: (item["frozen_until_utc"], item["space"], item["page"]))

    return {
        "status": "ok",
        "space": space.value,
        "generated_at_utc": _format_utc(now),
        "cached": False,
        "stale_days": DEFAULT_STALE_DAYS,
        "scanned_pages": len(pages),
        "total_pages": total_pages,
        "page_limit": page_limit,
        "truncated": truncated,
        "partial": failed_reads > 0,
        "failed_reads": failed_reads,
        "counts": {
            "broken_links": len(broken_links),
            "orphans": len(orphans),
            "stale_pages": len(stale_pages),
            "open_notes": len(open_notes),
            "frozen_pages": len(frozen_pages),
        },
        "broken_links": broken_links,
        "orphans": orphans,
        "stale_pages": stale_pages,
        "open_notes": open_notes,
        "frozen_pages": frozen_pages,
    }


class GatewayKnowledgeHealthAndExport:
    """Bounded Wiki Health scanner and browser ZIP export builder."""

    def __init__(
        self,
        *,
        knowledge: Any = None,
        knowledge_provider: Callable[[], Any] | None = None,
        health_max_pages: int = HEALTH_MAX_PAGES,
        export_max_pages: int = EXPORT_MAX_PAGES,
        read_concurrency: int = READ_CONCURRENCY,
        health_cache_ttl_seconds: float = HEALTH_CACHE_TTL_SECONDS,
        max_concurrent_exports: int = MAX_CONCURRENT_EXPORTS,
        now_fn: Callable[[], datetime] = _utc_now,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if knowledge is None and knowledge_provider is None:
            raise ValueError("Provide either knowledge or knowledge_provider.")
        self._knowledge_provider: Callable[[], Any] = (
            knowledge_provider if knowledge_provider is not None else (lambda: knowledge)
        )
        self._health_max_pages = max(1, int(health_max_pages))
        self._export_max_pages = max(1, int(export_max_pages))
        self._read_concurrency = max(1, int(read_concurrency))
        self._health_cache_ttl = max(0.0, float(health_cache_ttl_seconds))
        self._max_concurrent_exports = max(1, int(max_concurrent_exports))
        self._now = now_fn
        self._monotonic = monotonic_fn
        self._health_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
        self._inflight_health: dict[tuple[str, str], _InFlightHealthScan] = {}
        self._active_exports = 0

    @property
    def _knowledge(self) -> Any:
        return self._knowledge_provider()

    def _require_ready(self, context: GatewayRouteContextV1) -> str:
        person_id = str(context.canonical_user_id or "").strip()
        if not person_id:
            raise PermissionError(SIGN_IN_TEXT)
        if not self._knowledge.enabled:
            raise GatewayKnowledgeRefused("knowledge_off", KNOWLEDGE_OFF_TEXT)
        return person_id

    def _cached_health(self, key: tuple[str, str]) -> dict[str, Any] | None:
        entry = self._health_cache.get(key)
        if entry is None:
            return None
        cached_at, report = entry
        if self._monotonic() - cached_at >= self._health_cache_ttl:
            self._health_cache.pop(key, None)
            return None
        return {**report, "cached": True}

    def _store_health_cache(self, key: tuple[str, str], report: dict[str, Any]) -> None:
        if self._health_cache_ttl <= 0.0:
            return
        now_mono = self._monotonic()
        if len(self._health_cache) >= HEALTH_CACHE_MAX_ENTRIES:
            expired = [
                cache_key
                for cache_key, (ts, _) in self._health_cache.items()
                if now_mono - ts >= self._health_cache_ttl
            ]
            for cache_key in expired:
                self._health_cache.pop(cache_key, None)
            if len(self._health_cache) >= HEALTH_CACHE_MAX_ENTRIES:
                oldest_key = min(self._health_cache, key=lambda k: self._health_cache[k][0])
                self._health_cache.pop(oldest_key, None)
        self._health_cache[key] = (now_mono, report)

    def _acquire_health_scan(
        self,
        cache_key: tuple[str, str],
        context: GatewayRouteContextV1,
        *,
        space: ExportSpace,
    ) -> _InFlightHealthScan:
        entry = self._inflight_health.get(cache_key)
        if entry is None or entry.task.done():
            task = asyncio.create_task(self._scan_health(context, space=space))
            task.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
            entry = _InFlightHealthScan(task=task, waiters=0)
            self._inflight_health[cache_key] = entry
        entry.waiters += 1
        return entry

    def _release_health_scan(
        self,
        cache_key: tuple[str, str],
        entry: _InFlightHealthScan,
        *,
        cancel_if_unused: bool = False,
    ) -> None:
        entry.waiters -= 1
        if cancel_if_unused and entry.waiters <= 0 and not entry.task.done():
            entry.task.cancel()
            if self._inflight_health.get(cache_key) is entry:
                self._inflight_health.pop(cache_key, None)
            return
        if self._inflight_health.get(cache_key) is entry and entry.task.done():
            self._inflight_health.pop(cache_key, None)

    async def health(
        self,
        context: GatewayRouteContextV1,
        *,
        space: ExportSpace = ExportSpace.TEAM,
        refresh: bool = False,
    ) -> dict[str, Any]:
        """Compute Wiki Health with single-flight coalescing, TTL cache, and disconnect cancellation."""

        person_id = self._require_ready(context)
        cache_key = (person_id, space.value)
        if refresh:
            self._health_cache.pop(cache_key, None)
        else:
            cached = self._cached_health(cache_key)
            if cached is not None:
                return cached

        entry = self._acquire_health_scan(cache_key, context, space=space)
        try:
            report = await asyncio.shield(entry.task)
        except asyncio.CancelledError:
            self._release_health_scan(cache_key, entry, cancel_if_unused=True)
            raise
        except BaseException:
            self._release_health_scan(cache_key, entry)
            raise
        self._release_health_scan(cache_key, entry)
        if not report["partial"]:
            self._store_health_cache(cache_key, report)
        return {**report, "cached": False}

    async def build_export_zip(
        self,
        context: GatewayRouteContextV1,
        *,
        fmt: ExportFormat = ExportFormat.MARKDOWN,
        space: ExportSpace = ExportSpace.TEAM,
        include_archived: bool = False,
        include_notes: bool = True,
    ) -> GatewayExportResult:
        """Collect pages via ``knowledge.*`` commands and build a ZIP archive under the concurrency cap."""

        self._require_ready(context)
        if self._active_exports >= self._max_concurrent_exports:
            raise KnowledgeExportBusyError(EXPORT_BUSY_TEXT)

        self._active_exports += 1
        try:
            statuses: tuple[Literal["active", "archived"], ...] = (
                ("active", "archived") if include_archived else ("active",)
            )
            listed = await self._list_pages(
                context,
                spaces=_spaces_for_scope(space),
                statuses=statuses,
                max_pages=self._export_max_pages,
            )
            details, failed_reads = await self._read_pages_bounded(
                context,
                listed.summaries,
                allow_partial=False,
            )
            export_pages = tuple(
                _to_export_page(detail, include_notes=include_notes) for detail in details
            )
            team_id = str(getattr(self._knowledge, "team_id", "team") or "team")
            bundle = ExportBundle(
                team_id=team_id,
                space=space,
                exported_at_utc=_format_utc(self._now()),
                pages=export_pages,
                redirects={},
                include_archived=include_archived,
                include_notes=include_notes,
                include_history=False,
                truncated=listed.truncated,
                page_limit=self._export_max_pages,
                total_available_pages=listed.total_available,
            )
            options = ExportOptions(
                format=fmt,
                space=space,
                include_archived=include_archived,
                include_notes=include_notes,
                include_history=False,
            )
            zip_bytes = await asyncio.to_thread(build_export_zip_bytes, bundle, options)
            filename = f"knowledge-{space.value}-{fmt.value}.zip"
            return GatewayExportResult(
                zip_bytes=zip_bytes,
                filename=filename,
                scope=space.value,
                format=fmt.value,
                page_count=len(export_pages),
                truncated=listed.truncated,
                page_limit=self._export_max_pages,
                total_available_pages=listed.total_available,
                failed_reads=failed_reads,
            )
        finally:
            self._active_exports -= 1

    async def _scan_health(
        self,
        context: GatewayRouteContextV1,
        *,
        space: ExportSpace,
    ) -> dict[str, Any]:
        listed = await self._list_pages(
            context,
            spaces=_spaces_for_scope(space),
            statuses=("active",),
            max_pages=self._health_max_pages,
        )
        details, failed_reads = await self._read_pages_bounded(
            context,
            listed.summaries,
            allow_partial=True,
        )
        return _summarize_health(
            details,
            space=space,
            now=self._now(),
            total_pages=listed.total_available,
            page_limit=self._health_max_pages,
            truncated=listed.truncated,
            failed_reads=failed_reads,
        )

    async def _list_pages(
        self,
        context: GatewayRouteContextV1,
        *,
        spaces: tuple[Literal["team", "personal"], ...],
        statuses: tuple[Literal["active", "archived"], ...],
        max_pages: int,
    ) -> _ListedPages:
        collected: list[KnowledgePageSummaryPayload] = []
        total_available = 0
        truncated = False

        for target_space in spaces:
            for status in statuses:
                slice_collected, slice_total, slice_truncated = await self._list_slice(
                    context,
                    space=target_space,
                    status=status,
                    remaining=max_pages - len(collected),
                )
                collected.extend(slice_collected)
                total_available += slice_total
                if slice_truncated:
                    truncated = True

        return _ListedPages(
            summaries=tuple(collected),
            total_available=total_available,
            truncated=truncated or total_available > max_pages,
        )

    async def _list_slice(
        self,
        context: GatewayRouteContextV1,
        *,
        space: Literal["team", "personal"],
        status: Literal["active", "archived"],
        remaining: int,
    ) -> tuple[list[KnowledgePageSummaryPayload], int, bool]:
        if remaining <= 0:
            probe = await self._knowledge.run(
                context,
                KnowledgeCommandPayload(
                    action=KnowledgeCommandAction.LIST,
                    space=space,
                    status=status,
                    offset=0,
                    limit=1,
                ),
            )
            return [], int(probe.total), probe.total > 0

        items: list[KnowledgePageSummaryPayload] = []
        offset = 0
        slice_total = 0
        while len(items) < remaining:
            batch_limit = min(KNOWLEDGE_PAGE_SIZE, remaining - len(items))
            result = await self._knowledge.run(
                context,
                KnowledgeCommandPayload(
                    action=KnowledgeCommandAction.LIST,
                    space=space,
                    status=status,
                    offset=offset,
                    limit=batch_limit,
                ),
            )
            if offset == 0:
                slice_total = int(result.total)
            batch = list(result.pages)
            if not batch:
                break
            items.extend(batch)
            offset += len(batch)
            if offset >= slice_total or len(batch) < batch_limit:
                break
        return items, slice_total, slice_total > len(items)

    async def _read_pages_bounded(
        self,
        context: GatewayRouteContextV1,
        summaries: tuple[KnowledgePageSummaryPayload, ...],
        *,
        allow_partial: bool,
    ) -> tuple[list[KnowledgePageDetailPayload], int]:
        if not summaries:
            return [], 0

        ordered: list[KnowledgePageDetailPayload | None] = [None] * len(summaries)
        failed_reads = 0
        next_index = 0

        async def _worker() -> None:
            nonlocal next_index, failed_reads
            while True:
                idx = next_index
                if idx >= len(summaries):
                    return
                next_index += 1
                summary = summaries[idx]
                detail, failed = await self._read_single_page(
                    context, summary, allow_partial=allow_partial
                )
                if failed:
                    failed_reads += 1
                elif detail is not None:
                    ordered[idx] = detail

        worker_count = min(self._read_concurrency, len(summaries))
        workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
        try:
            await asyncio.gather(*workers)
        except BaseException:
            await _cancel_tasks(workers)
            raise

        return [page for page in ordered if page is not None], failed_reads

    async def _read_single_page(
        self,
        context: GatewayRouteContextV1,
        summary: KnowledgePageSummaryPayload,
        *,
        allow_partial: bool,
    ) -> tuple[KnowledgePageDetailPayload | None, bool]:
        payload = KnowledgeCommandPayload(
            action=KnowledgeCommandAction.READ,
            space=summary.space,
            page=summary.page,
        )
        try:
            result = await self._knowledge.run(context, payload)
        except GatewayKnowledgeRefused as exc:
            if exc.code in _FATAL_REFUSAL_CODES:
                raise
            if allow_partial or exc.code == "not_found":
                LOGGER.warning(
                    "Skipping unreadable page during knowledge scan. "
                    "event=web_knowledge_scan_read_failed space=%s page=%s code=%s",
                    summary.space,
                    summary.page,
                    exc.code,
                )
                return None, True
            raise
        except (TeamCommandRefused, TeamServicesUnavailable) as exc:
            if allow_partial:
                LOGGER.warning(
                    "Skipping page after transport failure during Wiki Health scan. "
                    "event=web_knowledge_health_read_failed space=%s page=%s reason=%s",
                    summary.space,
                    summary.page,
                    exc,
                )
                return None, True
            raise
        return result.page, result.page is None


__all__ = [
    "EXPORT_BUSY_TEXT",
    "EXPORT_MAX_PAGES",
    "GatewayExportResult",
    "GatewayKnowledgeHealthAndExport",
    "HEALTH_CACHE_TTL_SECONDS",
    "HEALTH_MAX_PAGES",
    "HISTORY_NOT_SUPPORTED_TEXT",
    "KnowledgeExportBusyError",
    "MAX_CONCURRENT_EXPORTS",
    "READ_CONCURRENCY",
]
