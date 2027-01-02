from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any
from zoneinfo import ZoneInfo

from custom_agents.memory_plugins.base import ContextVolatility, MemoryHydrationSection, MemoryPluginContext
from custom_agents.turn_provenance import wrap_knowledge_catalog_block, wrap_recalled_memory_block
from runtime_settings.memory_config import fact_summary_min_chars, plugin_settings
from storage.pinned_memory_repository import COREMEM_BANK, USERMEM_BANK
from time_presentation import format_user_date, resolve_user_timezone
from topic_tags import TopicTagInputError, extract_topic_tags, normalize_topic_tag
from ua_kernel.memory_sensitivity import SENSITIVE_LABEL, SENSITIVE_MEMORY_RULE, shown_as_sensitive

FACT_SUMMARY_MARKER = "[summary]"


def _single_line_text(value: str) -> str:
    """Collapse embedded linebreaks into single spaces without truncating text."""
    return " ".join(part.strip() for part in str(value or "").splitlines() if part.strip())


def _format_compact_fact_line(
    row: Any,
    *,
    timezone_name: str | None = None,
    display_timezone: ZoneInfo | None = None,
    min_summary_chars: int,
) -> str:
    raw_fact = str(row.fact_text or "")
    single_line_fact = _single_line_text(raw_fact)
    current_summary = getattr(row, "current_summary_text", None)
    single_line_summary = _single_line_text(current_summary) if current_summary else ""
    summarized_text = f"{single_line_summary} {FACT_SUMMARY_MARKER}" if single_line_summary else ""
    use_summary = (
        len(raw_fact) > min_summary_chars
        and bool(single_line_summary)
        and len(summarized_text) < len(single_line_fact)
    )
    rendered_text = summarized_text if use_summary else single_line_fact
    personal = getattr(row, "bank", None) == USERMEM_BANK
    mark = f"{SENSITIVE_LABEL} " if personal and shown_as_sensitive(getattr(row, "sensitivity", None)) else ""
    resolved_timezone = display_timezone if display_timezone is not None else resolve_user_timezone(timezone_name)
    since_date = format_user_date(row.valid_from_utc, display_timezone=resolved_timezone)
    if row.invalid_after_utc:
        until_date = format_user_date(row.invalid_after_utc, display_timezone=resolved_timezone)
        date_span = f"since {since_date}, until {until_date}"
    else:
        date_span = f"since {since_date}"
    return f"[{row.memory_id}] {mark}{rendered_text} ({date_span})"


def _normalize_group_label(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().lower().split())


def _domain_group_key(row: Any) -> tuple[int, str]:
    """Derive a deterministic grouping key without exposing tags or metadata in rendered lines."""

    metadata = getattr(row, "metadata", None)
    if isinstance(metadata, Mapping):
        for field_name in ("domain", "category"):
            label = _normalize_group_label(metadata.get(field_name))
            if label:
                return (0, label)
    raw_tags = getattr(row, "tags", None)
    if isinstance(raw_tags, (list, tuple, set, frozenset)):
        normalized_tags = sorted(
            label for tag in raw_tags if (label := _normalize_group_label(tag))
        )
        if normalized_tags:
            return (0, normalized_tags[0])
    return (1, "")


def _memory_row_sort_key(row: Any) -> tuple[tuple[int, str], int, str]:
    try:
        memory_id = int(getattr(row, "memory_id", 0))
    except (TypeError, ValueError):
        memory_id = 0
    return (_domain_group_key(row), memory_id, str(getattr(row, "fact_uuid", "") or ""))


def _render_compact_memory_section(
    *,
    heading: str,
    bank: str,
    rows: list[Any],
    timezone_name: str | None,
    min_summary_chars: int,
) -> str:
    display_timezone = resolve_user_timezone(timezone_name)
    lines = [
        heading,
        f'Use read_memory_facts(bank="{bank}", memory_ids=[...]) for full text of {FACT_SUMMARY_MARKER} facts, tags, or metadata.',
    ]
    if bank == USERMEM_BANK:
        lines.append(SENSITIVE_MEMORY_RULE)
    for row in sorted(rows, key=_memory_row_sort_key):
        lines.append(
            _format_compact_fact_line(
                row,
                display_timezone=display_timezone,
                min_summary_chars=min_summary_chars,
            )
        )
    return wrap_recalled_memory_block(bank, "\n".join(lines))


class BaseHydrationPlugin:
    plugin_id = ""
    default_priority = 50
    default_pinned = False
    default_degradable = False
    scope_kind = "global"
    volatility: ContextVolatility = "turn"

    def enabled(self, config: dict[str, Any], context: MemoryPluginContext) -> bool:
        settings = plugin_settings(config, self.plugin_id)
        return bool(settings.get("enabled", True))

    def _section(self, context: MemoryPluginContext, *, name: str, text: str, source: str) -> MemoryHydrationSection:
        settings = plugin_settings(context.config or {}, self.plugin_id)
        return MemoryHydrationSection(
            name=name,
            text=text,
            priority=int(settings.get("priority", self.default_priority)),
            pinned=bool(settings.get("pinned", self.default_pinned)),
            source=source,
            plugin_id=self.plugin_id,
            scope_kind=self.scope_kind,
            degradable=bool(settings.get("degradable", self.default_degradable)),
            volatility=self.volatility,
        )


class CorememHydrationPlugin(BaseHydrationPlugin):
    plugin_id = COREMEM_BANK
    default_priority = 34
    default_pinned = True
    scope_kind = "team_id"
    volatility: ContextVolatility = "stable"

    def enabled(self, config: dict[str, Any], context: MemoryPluginContext) -> bool:
        return (
            super().enabled(config, context)
            and bool((config.get(COREMEM_BANK) or {}).get("enabled", True))
            and bool((config.get(COREMEM_BANK) or {}).get("hydrate_into_context", True))
            and bool(context.team_id)
            and context.pinned_memory_repository is not None
        )

    def hydrate(self, context: MemoryPluginContext) -> list[MemoryHydrationSection]:
        rows = context.pinned_memory_repository.list_coremem(
            team_id=context.team_id,
            now_utc=context.current_utc,
        )
        if not rows:
            return []
        text = _render_compact_memory_section(
            heading="## Core Memory",
            bank=COREMEM_BANK,
            rows=rows,
            timezone_name=context.request_timezone,
            min_summary_chars=fact_summary_min_chars(context.config),
        )
        return [self._section(context, name=COREMEM_BANK, text=text, source="PinnedMemoryRepository.list_coremem")]


class UsermemHydrationPlugin(BaseHydrationPlugin):
    """The verified person's personal facts; none for work for no person (``memory_plugins.base``)."""

    plugin_id = USERMEM_BANK
    default_priority = 35
    default_pinned = True
    scope_kind = "canonical_user_id"
    volatility: ContextVolatility = "stable"

    def enabled(self, config: dict[str, Any], context: MemoryPluginContext) -> bool:
        return (
            super().enabled(config, context)
            and bool((config.get(USERMEM_BANK) or {}).get("enabled", True))
            and bool((config.get(USERMEM_BANK) or {}).get("hydrate_into_context", True))
            and bool(context.canonical_user_id)
            and context.pinned_memory_repository is not None
        )

    def hydrate(self, context: MemoryPluginContext) -> list[MemoryHydrationSection]:
        rows = context.pinned_memory_repository.list_usermem(
            canonical_user_id=context.canonical_user_id,
            now_utc=context.current_utc,
        )
        if not rows:
            return []
        text = _render_compact_memory_section(
            heading="## User Memory",
            bank=USERMEM_BANK,
            rows=rows,
            timezone_name=context.request_timezone,
            min_summary_chars=fact_summary_min_chars(context.config),
        )
        return [self._section(context, name=USERMEM_BANK, text=text, source="PinnedMemoryRepository.list_usermem")]


class DomainTopicRecallPlugin(BaseHydrationPlugin):
    """Hints to the verified person's own earlier threads that share a topic tag with the request.

    Threads belong to people, and the store's no-person query returns
    team-level tags on anyone's threads, so work for no person gets no hints
    (``memory_plugins.base``).
    """

    plugin_id = "domain_topic_recall"
    default_priority = 44
    default_pinned = False
    default_degradable = True
    scope_kind = "team_and_user"
    volatility: ContextVolatility = "turn"

    def enabled(self, config: dict[str, Any], context: MemoryPluginContext) -> bool:
        return (
            super().enabled(config, context)
            and bool((config.get("domain") or {}).get("enabled", True))
            and bool(context.canonical_user_id)
            and context.conversation_store is not None
        )

    def hydrate(self, context: MemoryPluginContext) -> list[MemoryHydrationSection]:
        request_text = str(getattr(context.task, "problem_statement", "") or "").strip()
        if not request_text:
            return []
        domain_config = dict((context.config or {}).get("domain") or {})
        known_tags = context.conversation_store.list_known_thread_tags(
            team_id=context.team_id,
            canonical_user_id=context.canonical_user_id,
            limit=int(domain_config.get("known_tag_scan_limit", 200)),
        )
        matched_tags = self._matched_tags(request_text, [item["tag"] for item in known_tags])
        if not matched_tags:
            return []
        matches = context.conversation_store.find_threads_by_tags(
            tags=matched_tags,
            team_id=context.team_id,
            canonical_user_id=context.canonical_user_id,
            limit=int(domain_config.get("max_recall_threads", 5)),
        )
        matches = [
            item for item in matches
            if item.get("conversation_id") != context.conversation_id
        ]
        if not matches:
            return []
        lines = [
            "## Related Topic Thread Hints",
            "These are compact pointers to prior tagged threads. Do not assume the full prior thread is in context.",
        ]
        for item in matches:
            tags = ", ".join(item.get("matched_tags") or [])
            preview = str(item.get("subject_preview") or "").replace("\n", " ").strip()
            if len(preview) > 120:
                preview = preview[:117] + "..."
            lines.append(
                f"- conversation_id={item.get('conversation_id')} tags={tags} "
                f"updated_at={item.get('updated_at')} preview={preview or '-'}"
            )
        return [
            self._section(
                context,
                name="domain_topic_recall",
                text="\n".join(lines),
                source="ConversationStore.find_threads_by_tags",
            )
        ]

    @staticmethod
    def _matched_tags(request_text: str, known_tags: list[str]) -> list[str]:
        normalized_text = request_text.lower()
        explicit_tags = set(extract_topic_tags(request_text, logging.getLogger(__name__)))
        matched: list[str] = []
        for tag in known_tags:
            try:
                normalized_tag = normalize_topic_tag(tag)
            except TopicTagInputError:
                logging.getLogger(__name__).warning(
                    "Skipped an invalid recalled topic tag. event=topic_tag_skipped length=%s", len(tag))
                continue
            readable = normalized_tag.replace("-", " ")
            if normalized_tag in explicit_tags or normalized_tag in normalized_text or readable in normalized_text:
                matched.append(normalized_tag)
        return matched


class KnowledgeRecallPlugin(BaseHydrationPlugin):
    """Pointers to knowledge pages that match the request: team pages, and the verified person's own.

    Only titles and summaries, so the turn stays small; the agent reads a page
    with ``knowledge_read`` when it needs it. Personal pages come only from
    the verified person (``memory_plugins.base``); work for no person sees
    team pages only.
    """

    plugin_id = "knowledge_recall"
    default_priority = 45
    default_pinned = False
    default_degradable = True
    scope_kind = "team_and_user"
    volatility: ContextVolatility = "turn"
    default_max_pages = 5

    def enabled(self, config: dict[str, Any], context: MemoryPluginContext) -> bool:
        return super().enabled(config, context) and context.knowledge_repository is not None

    def hydrate(self, context: MemoryPluginContext) -> list[MemoryHydrationSection]:
        from custom_messages.records.knowledge import KnowledgeActor
        from knowledge_base.service import KnowledgeService
        from ua_kernel.knowledge.vocabulary import ActorKind
        from runtime_settings.knowledge import KnowledgeSettings

        request_text = str(getattr(context.task, "problem_statement", "") or "").strip()
        if not request_text or not context.team_id:
            return []
        settings = plugin_settings(context.config or {}, self.plugin_id)
        limit = int(settings.get("max_pages", self.default_max_pages))
        service = KnowledgeService(context.knowledge_repository, settings=KnowledgeSettings())
        reader = KnowledgeActor(
            kind=ActorKind.AGENT,
            actor_id=context.agent_id,
            team_id=str(context.team_id),
            agent_type=str(context.named_agent_type or ""),
            work_person_id=str(context.canonical_user_id or ""),
        )
        hits = service.search(reader, query=request_text, limit=limit)
        if not hits:
            return []
        lines = [
            "## Knowledge pages that may help",
            "Pointers only; read a page with knowledge_read before relying on it.",
        ]
        if any(hit.page.sensitive for hit in hits):
            lines.append(SENSITIVE_MEMORY_RULE)
        for hit in hits:
            summary = hit.page.summary or hit.snippet
            mark = f"{SENSITIVE_LABEL} " if hit.page.sensitive else ""
            lines.append(f"- {hit.page.reference()}: {mark}{hit.page.title}" + (f" ({summary})" if summary else ""))
        return [
            self._section(
                context,
                name="knowledge_recall",
                text=wrap_knowledge_catalog_block("\n".join(lines)),
                source="KnowledgeService.search",
            )
        ]
