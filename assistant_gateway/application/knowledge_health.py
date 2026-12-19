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
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, TypeVar

from assistant_gateway.application.knowledge_pages import (
    KNOWLEDGE_OFF_TEXT,
    SIGN_IN_TEXT,
    GatewayKnowledgeRefused,
)
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.team_commands import (
    TeamCommandRefused,
    TeamServicesNoAnswer,
)
from ua_kernel.team_services_errors import TeamServicesUnavailable
from custom_messages.contracts.control_v1 import (
    KNOWLEDGE_PAGE_SIZE,
    KnowledgeCommandAction,
    KnowledgeCommandPayload,
    KnowledgePageDetailPayload,
    KnowledgePageSummaryPayload,
)
from knowledge_base.export_links import PageTarget, extract_wikilinks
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
from ua_kernel.knowledge.vocabulary import (
    DEFAULT_STALE_DAYS,
    OPEN_NOTES_READ_LIMIT,
    KnowledgeSpace,
    PageStatus,
)
from visual_language.ask_conversation import is_saved_ask_conversation_page

LOGGER = logging.getLogger(__name__)

HEALTH_MAX_PAGES = 500
EXPORT_MAX_PAGES = 200
READ_CONCURRENCY = 6
HEALTH_CACHE_TTL_SECONDS = 60.0
HEALTH_CACHE_MAX_ENTRIES = 256
HEALTH_LINK_CACHE_MAX_ENTRIES = 2048
HEALTH_LINK_CACHE_MAX_TARGETS = 100_000
HEALTH_LINK_CACHE_MAX_TARGETS_PER_PAGE = 2_000
HEALTH_MAX_FINDINGS_PER_CATEGORY = 1_000
HEALTH_SCAN_TIMEOUT_SECONDS = 90.0
HEALTH_MAX_CONSECUTIVE_UNAVAILABLE = 3
LIST_MAX_PASSES = 3
EXPORT_MAX_REDIRECT_PROBES = 100
MAX_CONCURRENT_EXPORTS = 2

EXPORT_BUSY_TEXT = "Another knowledge export is already running. Try again shortly."
NO_PAGES_READ_TEXT = (
    "Wiki Health could not read any pages from the team services. Try again in a moment."
)
HISTORY_NOT_SUPPORTED_TEXT = (
    "Revision history is not included in browser exports. "
    "Use `assistant_cli knowledge export --config <instance_config.yaml> --include-history` for full history."
)

_FATAL_REFUSAL_CODES = frozenset({"knowledge_off", "authorization_denied"})
_ReadOutcome = Literal["none", "page", "unavailable"]
_T = TypeVar("_T")


class _ScanCancelledError(Exception):
    """Internal signal raised in worker threads when an off-loop scan is cancelled."""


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
    incomplete: bool = False


@dataclass
class _InFlightHealthScan:
    task: asyncio.Task[dict[str, Any]]
    waiters: int = 0


@dataclass(frozen=True)
class _ListedPages:
    summaries: tuple[KnowledgePageSummaryPayload, ...]
    total_available: int
    truncated: bool
    incomplete: bool = False


@dataclass(frozen=True)
class _ListPassResult:
    items: list[KnowledgePageSummaryPayload]
    first_total: int
    latest_total: int
    saw_duplicate: bool
    total_changed: bool


async def _run_off_loop(
    work: Callable[[], _T],
    *,
    stop_event: threading.Event,
    on_abandoned_done: Callable[[], None] | None = None,
) -> _T:
    """Run CPU-bound work in a thread, setting ``stop_event`` if the caller cancels (C47, C48)."""

    thread_task = asyncio.create_task(asyncio.to_thread(work))
    try:
        return await asyncio.shield(thread_task)
    except asyncio.CancelledError:
        stop_event.set()

        def _finish(done: asyncio.Task[Any]) -> None:
            if not done.cancelled():
                done.exception()
            if on_abandoned_done is not None:
                on_abandoned_done()

        thread_task.add_done_callback(_finish)
        raise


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


def _is_saved_ask_summary(summary: KnowledgePageSummaryPayload) -> bool:
    """Return True when a personal page summary represents a read-only saved Ask conversation (C11, F20)."""

    return summary.space == "personal" and summary.ask_conversation is not None


def _is_saved_ask_page(page: KnowledgePageDetailPayload) -> bool:
    """Return True when a personal page detail represents a read-only saved Ask conversation (C11, F3, F20)."""

    return is_saved_ask_conversation_page(
        space=page.space,
        body=page.body,
        tags=page.tags,
    )


def _non_code_wikilink_targets(page: KnowledgePageDetailPayload) -> set[tuple[str, str]]:
    """Targets of ``[[wikilinks]]`` in ``page.body`` outside inline code, fences, and math (C44)."""

    return {
        (link.target_space.value, link.target_slug)
        for link in extract_wikilinks(KnowledgeSpace(page.space), page.body)
    }


def _append_broken_links(
    page: KnowledgePageDetailPayload,
    broken_links: list[dict[str, Any]],
    page_seen_targets: set[tuple[str, str]],
    *,
    findings_limit: int = HEALTH_MAX_FINDINGS_PER_CATEGORY,
    resolve_targets: Callable[
        [KnowledgePageDetailPayload], set[tuple[str, str]] | frozenset[tuple[str, str]]
    ] = _non_code_wikilink_targets,
) -> int:
    missing = [link for link in page.links if not link.exists]
    if not missing:
        return 0
    live_targets = resolve_targets(page)
    if not live_targets:
        return 0
    missing.sort(key=lambda link: (link.space, link.page))
    count = 0
    for link in missing:
        target = (link.space, link.page)
        if target not in live_targets or target in page_seen_targets:
            continue
        page_seen_targets.add(target)
        count += 1
        if len(broken_links) < findings_limit:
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
    return count


def _open_notes_entry(page: KnowledgePageDetailPayload) -> dict[str, Any]:
    note_count = len(page.open_notes)
    capped = note_count >= OPEN_NOTES_READ_LIMIT
    return {
        "space": page.space,
        "page": page.page,
        "title": page.title,
        "open_note_count": note_count,
        "open_note_count_capped": capped,
        "open_note_count_label": (
            f"{OPEN_NOTES_READ_LIMIT} or more" if capped else str(note_count)
        ),
        "updated_at_utc": page.updated_at_utc,
    }


def _append_page_status_findings(
    page: KnowledgePageDetailPayload,
    *,
    now: datetime,
    stale_cutoff: datetime,
    orphans: list[dict[str, Any]],
    stale_pages: list[dict[str, Any]],
    open_notes: list[dict[str, Any]],
    frozen_pages: list[dict[str, Any]],
) -> None:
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
        open_notes.append(_open_notes_entry(page))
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


def summarize_knowledge_health(
    pages: list[KnowledgePageDetailPayload],
    *,
    space: ExportSpace,
    now: datetime,
    total_pages: int,
    page_limit: int,
    truncated: bool,
    failed_reads: int,
    incomplete_listing: bool = False,
    findings_limit: int = HEALTH_MAX_FINDINGS_PER_CATEGORY,
    stop_event: threading.Event | None = None,
    resolve_targets: Callable[
        [KnowledgePageDetailPayload], set[tuple[str, str]] | frozenset[tuple[str, str]]
    ] = _non_code_wikilink_targets,
) -> dict[str, Any]:
    stale_cutoff = now - timedelta(days=DEFAULT_STALE_DAYS)
    max_findings = max(1, int(findings_limit))
    broken_links: list[dict[str, Any]] = []
    broken_links_count = 0
    prev_page_key: tuple[str, str] | None = None
    page_seen_targets: set[tuple[str, str]] = set()
    orphans: list[dict[str, Any]] = []
    stale_pages: list[dict[str, Any]] = []
    open_notes: list[dict[str, Any]] = []
    frozen_pages: list[dict[str, Any]] = []

    eligible_pages = [page for page in pages if not _is_saved_ask_page(page)]
    ordered_pages = sorted(eligible_pages, key=lambda item: (item.space, item.page))
    for page in ordered_pages:
        if stop_event is not None and stop_event.is_set():
            raise _ScanCancelledError()
        page_key = (page.space, page.page)
        if page_key != prev_page_key:
            page_seen_targets.clear()
            prev_page_key = page_key
        broken_links_count += _append_broken_links(
            page,
            broken_links,
            page_seen_targets,
            findings_limit=max_findings,
            resolve_targets=resolve_targets,
        )
        _append_page_status_findings(
            page,
            now=now,
            stale_cutoff=stale_cutoff,
            orphans=orphans,
            stale_pages=stale_pages,
            open_notes=open_notes,
            frozen_pages=frozen_pages,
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

    orphans_count = len(orphans)
    stale_pages_count = len(stale_pages)
    open_notes_count = len(open_notes)
    frozen_pages_count = len(frozen_pages)
    orphans = orphans[:max_findings]
    stale_pages = stale_pages[:max_findings]
    open_notes = open_notes[:max_findings]
    frozen_pages = frozen_pages[:max_findings]

    return {
        "status": "ok",
        "space": space.value,
        "generated_at_utc": _format_utc(now),
        "cached": False,
        "stale_days": DEFAULT_STALE_DAYS,
        "open_notes_per_page_limit": OPEN_NOTES_READ_LIMIT,
        "scanned_pages": len(eligible_pages),
        "total_pages": total_pages,
        "page_limit": page_limit,
        "truncated": truncated,
        "partial": failed_reads > 0 or incomplete_listing,
        "incomplete_listing": incomplete_listing,
        "failed_reads": failed_reads,
        "findings_limit": max_findings,
        "findings_truncated": {
            "broken_links": broken_links_count > len(broken_links),
            "orphans": orphans_count > len(orphans),
            "stale_pages": stale_pages_count > len(stale_pages),
            "open_notes": open_notes_count > len(open_notes),
            "frozen_pages": frozen_pages_count > len(frozen_pages),
        },
        "counts": {
            "broken_links": broken_links_count,
            "orphans": orphans_count,
            "stale_pages": stale_pages_count,
            "open_notes": open_notes_count,
            "frozen_pages": frozen_pages_count,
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
        health_timeout_seconds: float = HEALTH_SCAN_TIMEOUT_SECONDS,
        health_max_consecutive_unavailable: int = HEALTH_MAX_CONSECUTIVE_UNAVAILABLE,
        health_max_findings: int = HEALTH_MAX_FINDINGS_PER_CATEGORY,
        link_cache_max_targets: int = HEALTH_LINK_CACHE_MAX_TARGETS,
        link_cache_max_targets_per_page: int = HEALTH_LINK_CACHE_MAX_TARGETS_PER_PAGE,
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
        self._health_timeout_seconds = max(0.01, float(health_timeout_seconds))
        self._health_max_consecutive_unavailable = max(1, int(health_max_consecutive_unavailable))
        self._health_max_findings = max(1, int(health_max_findings))
        self._link_cache_max_targets = max(0, int(link_cache_max_targets))
        self._link_cache_max_targets_per_page = min(
            max(0, int(link_cache_max_targets_per_page)),
            self._link_cache_max_targets,
        )
        self._max_concurrent_exports = max(1, int(max_concurrent_exports))
        self._now = now_fn
        self._monotonic = monotonic_fn
        self._health_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
        self._health_write_epoch = 0
        self._inflight_health: dict[tuple[str, str], _InFlightHealthScan] = {}
        self._link_scan_lock = threading.Lock()
        self._link_scan_cache: OrderedDict[
            tuple[str, str, str, int, str, int], frozenset[tuple[str, str]]
        ] = OrderedDict()
        self._link_scan_cached_targets = 0
        self._active_exports = 0

    def _cached_non_code_wikilinks(
        self,
        person_id: str,
        page: KnowledgePageDetailPayload,
    ) -> frozenset[tuple[str, str]]:
        """Cache parsed non-code wikilink targets per page revision within entry and target bounds (C47, C52)."""

        owner = person_id if page.space == "personal" else ""
        key = (owner, page.space, page.page, page.revision, page.updated_at_utc, len(page.body))
        with self._link_scan_lock:
            cached = self._link_scan_cache.get(key)
            if cached is not None:
                self._link_scan_cache.move_to_end(key)
                return cached
        targets = frozenset(_non_code_wikilink_targets(page))
        if len(targets) > self._link_cache_max_targets_per_page:
            return targets
        with self._link_scan_lock:
            existing = self._link_scan_cache.get(key)
            if existing is not None:
                self._link_scan_cached_targets -= len(existing)
            self._link_scan_cache[key] = targets
            self._link_scan_cached_targets += len(targets)
            self._link_scan_cache.move_to_end(key)
            while (
                len(self._link_scan_cache) > HEALTH_LINK_CACHE_MAX_ENTRIES
                or self._link_scan_cached_targets > self._link_cache_max_targets
            ):
                _, evicted = self._link_scan_cache.popitem(last=False)
                self._link_scan_cached_targets -= len(evicted)
        return targets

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

    def invalidate_health_cache(
        self,
        *,
        person_id: str | None = None,
        space: str | None = None,
    ) -> None:
        """Invalidate cached Wiki Health snapshots affected by a Knowledge write (F10)."""

        self._health_write_epoch += 1
        normalized_space = (space or "").strip().lower()
        normalized_person = (person_id or "").strip()
        to_drop = [
            key
            for key in self._health_cache
            if (
                (
                    normalized_space == "personal"
                    and key[0] == normalized_person
                    and key[1] in {"personal", "all"}
                )
                or (normalized_space == "team" and key[1] in {"team", "all"})
                or (
                    not normalized_space
                    and (not normalized_person or key[0] == normalized_person or key[1] in {"team", "all"})
                )
            )
        ]
        for key in to_drop:
            self._health_cache.pop(key, None)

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

        epoch_before = self._health_write_epoch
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
        if not report["partial"] and self._health_write_epoch == epoch_before:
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
        slot_released = False
        slot_deferred = False
        cancel_event = threading.Event()

        def _release_slot() -> None:
            nonlocal slot_released
            if not slot_released:
                slot_released = True
                self._active_exports -= 1

        async def _run_export_thread(work: Callable[[], _T]) -> _T:
            nonlocal slot_deferred
            try:
                return await _run_off_loop(
                    work,
                    stop_event=cancel_event,
                    on_abandoned_done=_release_slot,
                )
            except asyncio.CancelledError:
                slot_deferred = True
                raise

        try:
            statuses: tuple[Literal["active", "archived"], ...] = (
                ("active", "archived") if include_archived else ("active",)
            )
            allowed_spaces = _spaces_for_scope(space)
            listed = await self._list_pages(
                context,
                spaces=allowed_spaces,
                statuses=statuses,
                max_pages=self._export_max_pages,
            )
            details, failed_reads = await self._read_pages_bounded(
                context,
                listed.summaries,
                allow_partial=False,
            )
            allowed_statuses = frozenset(statuses)
            deduped_details = [
                page for page in _deduplicate_details(details) if page.status in allowed_statuses
            ]
            incomplete = (
                listed.incomplete
                or failed_reads > 0
                or len(deduped_details) != len(listed.summaries)
            )
            redirects: dict[PageTarget, PageTarget] = {}
            if not listed.truncated:
                redirects = await self._resolve_export_redirects(
                    context,
                    deduped_details,
                    allowed_spaces=frozenset(allowed_spaces),
                    run_thread=_run_export_thread,
                    stop_event=cancel_event,
                )
            export_pages = tuple(
                _to_export_page(detail, include_notes=include_notes) for detail in deduped_details
            )
            team_id = str(getattr(self._knowledge, "team_id", "team") or "team")
            bundle = ExportBundle(
                team_id=team_id,
                space=space,
                exported_at_utc=_format_utc(self._now()),
                pages=export_pages,
                redirects=redirects,
                include_archived=include_archived,
                include_notes=include_notes,
                include_history=False,
                truncated=listed.truncated,
                incomplete=incomplete,
                failed_reads=failed_reads,
                notes_per_page_limit=OPEN_NOTES_READ_LIMIT if include_notes else None,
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
            zip_bytes = await _run_export_thread(
                lambda: build_export_zip_bytes(
                    bundle,
                    options,
                    cancel_event=cancel_event,
                )
            )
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
                incomplete=incomplete,
            )
        finally:
            if not slot_deferred:
                _release_slot()

    async def _scan_health(
        self,
        context: GatewayRouteContextV1,
        *,
        space: ExportSpace,
    ) -> dict[str, Any]:
        try:
            async with asyncio.timeout(self._health_timeout_seconds):
                return await self._scan_health_inner(context, space=space)
        except TimeoutError as exc:
            LOGGER.warning(
                "Wiki Health scan timed out. event=web_knowledge_health_timeout "
                "person_id=%s space=%s timeout_seconds=%s",
                context.canonical_user_id,
                space.value,
                self._health_timeout_seconds,
            )
            raise TeamServicesNoAnswer(
                "Wiki Health timed out while reading pages from the team services."
            ) from exc

    async def _scan_health_inner(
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
        # Skip reading saved Ask conversation pages in Health scans: they are read-only
        # records excluded from orphan, stale, and broken-link findings (C11).
        readable_summaries = tuple(
            summary for summary in listed.summaries if not _is_saved_ask_summary(summary)
        )
        skipped_saved_ask = len(listed.summaries) - len(readable_summaries)
        details, failed_reads = await self._read_pages_bounded(
            context,
            readable_summaries,
            allow_partial=True,
        )
        deduped_details = _deduplicate_details(details)
        active_details = [
            page
            for page in deduped_details
            if page.status == "active" and not _is_saved_ask_page(page)
        ]
        skipped_saved_ask_details = sum(
            1
            for page in deduped_details
            if page.status == "active" and _is_saved_ask_page(page)
        )
        person_id = str(context.canonical_user_id or "").strip()
        stop_event = threading.Event()
        return await _run_off_loop(
            lambda: summarize_knowledge_health(
                active_details,
                space=space,
                now=self._now(),
                total_pages=max(
                    len(active_details),
                    listed.total_available - skipped_saved_ask - skipped_saved_ask_details,
                ),
                page_limit=self._health_max_pages,
                truncated=listed.truncated,
                failed_reads=failed_reads,
                incomplete_listing=listed.incomplete,
                findings_limit=self._health_max_findings,
                stop_event=stop_event,
                resolve_targets=lambda page: self._cached_non_code_wikilinks(person_id, page),
            ),
            stop_event=stop_event,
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
        seen: set[tuple[str, str]] = set()
        total_available = 0
        truncated = False
        incomplete = False

        for target_space in spaces:
            for status in statuses:
                slice_items, slice_total, slice_truncated, slice_incomplete = await self._list_slice(
                    context,
                    space=target_space,
                    status=status,
                    remaining=max_pages - len(collected),
                )
                for item in slice_items:
                    key = (item.space, item.page)
                    if key in seen:
                        incomplete = True
                        continue
                    seen.add(key)
                    collected.append(item)
                total_available += slice_total
                truncated = truncated or slice_truncated
                incomplete = incomplete or slice_incomplete

        is_truncated = truncated or total_available > max_pages
        if not is_truncated and len(collected) != total_available:
            incomplete = True
        return _ListedPages(
            summaries=tuple(collected),
            total_available=total_available,
            truncated=is_truncated,
            incomplete=incomplete,
        )

    async def _run_single_list_pass(
        self,
        context: GatewayRouteContextV1,
        *,
        space: Literal["team", "personal"],
        status: Literal["active", "archived"],
        remaining: int,
    ) -> _ListPassResult:
        items: list[KnowledgePageSummaryPayload] = []
        seen: set[tuple[str, str]] = set()
        offset = 0
        first_total: int | None = None
        latest_total = 0
        saw_duplicate = False
        total_changed = False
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
            latest_total = int(result.total)
            if first_total is None:
                first_total = latest_total
            elif latest_total != first_total:
                total_changed = True
            batch = list(result.pages)
            if not batch:
                break
            _, batch_dup = _append_unique_summaries(items, seen, batch, max_items=remaining)
            saw_duplicate = saw_duplicate or batch_dup
            offset += len(batch)
            if offset >= latest_total or len(batch) < batch_limit:
                break
        return _ListPassResult(
            items=items,
            first_total=latest_total if first_total is None else first_total,
            latest_total=latest_total,
            saw_duplicate=saw_duplicate,
            total_changed=total_changed,
        )

    async def _list_slice(
        self,
        context: GatewayRouteContextV1,
        *,
        space: Literal["team", "personal"],
        status: Literal["active", "archived"],
        remaining: int,
    ) -> tuple[list[KnowledgePageSummaryPayload], int, bool, bool]:
        """List one (space, status) slice, re-reading from offset 0 on mid-list shifts (C42, C49, C51)."""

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
            return [], int(probe.total), probe.total > 0, False

        union_items: list[KnowledgePageSummaryPayload] = []
        union_seen: set[tuple[str, str]] = set()
        latest_total = 0
        slice_first_total: int | None = None
        any_total_changed = False

        for pass_index in range(LIST_MAX_PASSES):
            result = await self._run_single_list_pass(
                context, space=space, status=status, remaining=remaining
            )
            latest_total = result.latest_total
            if slice_first_total is None:
                slice_first_total = result.first_total
            if (
                result.total_changed
                or result.first_total != slice_first_total
                or latest_total != slice_first_total
            ):
                any_total_changed = True
            truncated = latest_total > remaining
            expected = remaining if truncated else latest_total
            pass_clean = (
                not result.saw_duplicate
                and not result.total_changed
                and len(result.items) == expected
            )
            if pass_clean:
                return result.items, latest_total, truncated, False

            added, _ = _append_unique_summaries(
                union_items, union_seen, result.items, max_items=remaining
            )
            if pass_index > 0 and added == 0 and not any_total_changed:
                settled = len(union_items) == expected
                return union_items, latest_total, truncated, not settled

        truncated = latest_total > remaining
        return union_items, latest_total, truncated, True

    async def _resolve_export_redirects(
        self,
        context: GatewayRouteContextV1,
        details: list[KnowledgePageDetailPayload],
        *,
        allowed_spaces: frozenset[str],
        run_thread: Callable[..., Any],
        stop_event: threading.Event,
    ) -> dict[PageTarget, PageTarget]:
        """Resolve merged-page aliases referenced by exported pages so wikilinks stay valid (C43, C47)."""

        candidates, capped = await run_thread(
            lambda: _collect_redirect_candidates(
                details,
                allowed_spaces=allowed_spaces,
                stop_event=stop_event,
            )
        )
        if capped:
            LOGGER.warning(
                "Capped merged-page redirect lookups during knowledge export. "
                "event=web_knowledge_export_redirect_probes_capped limit=%s",
                EXPORT_MAX_REDIRECT_PROBES,
            )
        if not candidates:
            return {}

        redirects: dict[PageTarget, PageTarget] = {}
        next_index = 0

        async def _worker() -> None:
            nonlocal next_index
            while True:
                idx = next_index
                if idx >= len(candidates):
                    return
                next_index += 1
                target_space, target_slug = candidates[idx]
                resolved = await self._probe_redirect(context, target_space, target_slug)
                if resolved is not None:
                    redirects[(target_space, target_slug)] = resolved

        worker_count = min(self._read_concurrency, len(candidates))
        workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
        try:
            await asyncio.gather(*workers)
        except BaseException:
            await _cancel_tasks(workers)
            raise
        return redirects

    async def _probe_redirect(
        self,
        context: GatewayRouteContextV1,
        space: KnowledgeSpace,
        slug: str,
    ) -> PageTarget | None:
        payload = KnowledgeCommandPayload(
            action=KnowledgeCommandAction.READ,
            space=space.value,
            page=slug,
        )
        try:
            result = await self._knowledge.run(context, payload)
        except GatewayKnowledgeRefused as exc:
            if exc.code in _FATAL_REFUSAL_CODES:
                raise
            LOGGER.warning(
                "Skipping redirect probe after non-fatal refusal. "
                "event=web_knowledge_export_redirect_probe_failed space=%s page=%s code=%s",
                space.value,
                slug,
                exc.code,
            )
            return None
        page = result.page
        if page is None or not page.redirected_from:
            return None
        return (KnowledgeSpace(page.space), page.page)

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
        state = _ReadBatchState(max_consecutive_unavailable=self._health_max_consecutive_unavailable)
        next_index = 0

        async def _worker() -> None:
            nonlocal next_index
            while True:
                if state.aborted:
                    return
                idx = next_index
                if idx >= len(summaries):
                    return
                next_index += 1
                detail, outcome, unavailable_exc = await self._read_single_page(
                    context, summaries[idx], allow_partial=allow_partial
                )
                state.record(idx, ordered, detail, outcome, unavailable_exc)

        worker_count = min(self._read_concurrency, len(summaries))
        workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
        try:
            await asyncio.gather(*workers)
        except BaseException:
            await _cancel_tasks(workers)
            raise

        pages = [page for page in ordered if page is not None]
        if allow_partial and not pages:
            if state.last_unavailable is not None:
                raise state.last_unavailable
            raise GatewayKnowledgeRefused("runtime_error", NO_PAGES_READ_TEXT)
        return pages, state.failed_reads

    async def _read_single_page(
        self,
        context: GatewayRouteContextV1,
        summary: KnowledgePageSummaryPayload,
        *,
        allow_partial: bool,
    ) -> tuple[KnowledgePageDetailPayload | None, _ReadOutcome, TeamServicesUnavailable | None]:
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
                return None, "page", None
            raise
        except TeamCommandRefused as exc:
            if allow_partial:
                LOGGER.warning(
                    "Skipping page after command refusal during Wiki Health scan. "
                    "event=web_knowledge_health_read_failed space=%s page=%s code=%s",
                    summary.space,
                    summary.page,
                    exc.code,
                )
                return None, "page", None
            raise
        except TeamServicesUnavailable as exc:
            if allow_partial:
                LOGGER.warning(
                    "Team services unavailable while reading page during Wiki Health scan. "
                    "event=web_knowledge_health_read_unavailable space=%s page=%s reason=%s",
                    summary.space,
                    summary.page,
                    exc,
                )
                return None, "unavailable", exc
            raise
        if result.page is None:
            return None, "page", None
        return result.page, "none", None


@dataclass
class _ReadBatchState:
    max_consecutive_unavailable: int
    succeeded: int = 0
    failed_reads: int = 0
    unavailable_count: int = 0
    consecutive_unavailable: int = 0
    last_unavailable: TeamServicesUnavailable | None = None
    aborted: bool = False

    def record(
        self,
        idx: int,
        ordered: list[KnowledgePageDetailPayload | None],
        detail: KnowledgePageDetailPayload | None,
        outcome: _ReadOutcome,
        unavailable_exc: TeamServicesUnavailable | None,
    ) -> None:
        if self.aborted:
            return
        if outcome == "none" and detail is not None:
            ordered[idx] = detail
            self.succeeded += 1
            self.consecutive_unavailable = 0
            return
        self.failed_reads += 1
        if outcome == "page":
            self.consecutive_unavailable = 0
            return
        self.unavailable_count += 1
        self.consecutive_unavailable += 1
        self.last_unavailable = unavailable_exc
        if unavailable_exc is not None and (
            self.consecutive_unavailable >= self.max_consecutive_unavailable
            or self.unavailable_count >= self.max_consecutive_unavailable * 2
            or (self.unavailable_count >= 2 and self.unavailable_count > self.succeeded)
        ):
            self.aborted = True
            raise unavailable_exc


def _append_unique_summaries(
    items: list[KnowledgePageSummaryPayload],
    seen: set[tuple[str, str]],
    batch: list[KnowledgePageSummaryPayload],
    *,
    max_items: int,
) -> tuple[int, bool]:
    added = 0
    saw_duplicate = False
    for summary in batch:
        key = (summary.space, summary.page)
        if key in seen:
            saw_duplicate = True
            continue
        if len(items) >= max_items:
            continue
        seen.add(key)
        items.append(summary)
        added += 1
    return added, saw_duplicate


def _deduplicate_details(
    details: list[KnowledgePageDetailPayload],
) -> list[KnowledgePageDetailPayload]:
    seen: set[tuple[str, str]] = set()
    unique: list[KnowledgePageDetailPayload] = []
    for detail in details:
        key = (detail.space, detail.page)
        if key in seen:
            continue
        seen.add(key)
        unique.append(detail)
    return unique


def _page_redirect_candidates(
    page: KnowledgePageDetailPayload,
    *,
    allowed_spaces: frozenset[str],
    exported_keys: set[PageTarget],
) -> list[PageTarget]:
    unresolved = [
        (link, (KnowledgeSpace(link.space), link.page))
        for link in page.links
        if link.exists
        and link.space in allowed_spaces
        and (KnowledgeSpace(link.space), link.page) not in exported_keys
    ]
    if not unresolved:
        return []
    live_targets = _non_code_wikilink_targets(page)
    return [
        candidate
        for link, candidate in unresolved
        if (link.space, link.page) in live_targets
    ]


def _collect_redirect_candidates(
    details: list[KnowledgePageDetailPayload],
    *,
    allowed_spaces: frozenset[str],
    stop_event: threading.Event | None = None,
) -> tuple[list[PageTarget], bool]:
    exported_keys = {(KnowledgeSpace(page.space), page.page) for page in details}
    seen: set[PageTarget] = set()
    candidates: list[PageTarget] = []
    for page in details:
        if stop_event is not None and stop_event.is_set():
            raise _ScanCancelledError()
        for candidate in _page_redirect_candidates(
            page, allowed_spaces=allowed_spaces, exported_keys=exported_keys
        ):
            if candidate in seen:
                continue
            if len(candidates) >= EXPORT_MAX_REDIRECT_PROBES:
                return candidates, True
            seen.add(candidate)
            candidates.append(candidate)
    return candidates, False


__all__ = [
    "EXPORT_BUSY_TEXT",
    "EXPORT_MAX_PAGES",
    "EXPORT_MAX_REDIRECT_PROBES",
    "GatewayExportResult",
    "GatewayKnowledgeHealthAndExport",
    "HEALTH_CACHE_TTL_SECONDS",
    "HEALTH_LINK_CACHE_MAX_ENTRIES",
    "HEALTH_MAX_CONSECUTIVE_UNAVAILABLE",
    "HEALTH_MAX_PAGES",
    "HEALTH_SCAN_TIMEOUT_SECONDS",
    "HISTORY_NOT_SUPPORTED_TEXT",
    "KnowledgeExportBusyError",
    "LIST_MAX_PASSES",
    "MAX_CONCURRENT_EXPORTS",
    "NO_PAGES_READ_TEXT",
    "READ_CONCURRENCY",
]
